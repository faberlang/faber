//! Exact integer emission for the Rust backend (d11-6 rulings 9, 10, 14, 17,
//! 19, 22 and 23).
//!
//! An integer expression computes the exact mathematical result in `i128`.
//! Every intermediate must lie in `[-2^63, 2^64 - 1]` (ruling 17a) and traps
//! outside it; the range check is the runtime helper `faber::exact::int`, which
//! `faber::exact::add`, `sub` and `mul` apply to their own result. A plain
//! `+`/`-`/`*` with a `wrapping<u64>` operand is the exception: the runner keeps
//! that result exact past the cap (promoting it to its unbounded carrier) and
//! leaves the width to the destination store, so the emitter computes in `i128`
//! without the cap check. The expression's own type comes from typecheck's
//! range rule (`expr.ty`), never from the destination: the finished value
//! converts to that type through
//! `faber::exact::fit`. An implicit store node instead applies the slot's policy to
//! the exact value (ruling 17b): trapping slots trap, `wrapping<W>` reduces,
//! `saturating<W>` clamps. A `wrapping<W>` store reduces an admitted
//! commutative tree itself; a plain sum it must read exactly — a division or
//! right-shift operand, or the unproven fallback — is not a plain result, so
//! it keeps the cap check and an overflowing sum still traps `integer
//! overflow` before the store applies its width. The MIR runner (`radix-mir-values`'s `exact_int`
//! and `radix-mir-interpreter`'s `store` modules) is the golden authority for
//! every rule here. The sibling `exact_int_range` module is this module's conservative mirror: it
//! *proves* the interval and intermediate-safety facts this emitter needs
//! before it may choose any path but the exact one.
//!
//! A proven `+` `-` `*` tree computes natively instead (need 609bd925): one
//! bounded carrier holds the whole interval and every intermediate, so plain
//! Rust operators at that width produce the exact result with no `i128`, no
//! helper and no `fit`, and no operation can overflow. The proof's value
//! envelope widens that rewrite to a strictly positive-divisor `/` or `%`:
//! the carrier holds every value the computation produces, so
//! `div_euclid`/`rem_euclid` at that width are the language's floor quotient
//! and remainder with no trap moved (a negative, zero-spanning or unknown
//! divisor keeps the envelope `None` and the exact path).
//! Operands cast to the
//! carrier before each operation, so `u8 + u8` adds in `u16` and never in
//! `u8`. An unproven signed `+` or `*` over stored operands representable at
//! the result width uses native checked arithmetic; only native overflow enters
//! the exact path, so a mathematically valid out-of-carrier result still reaches
//! its consumer before any store trap. Other unproven shapes — other operators,
//! computed operands, unknown leaves, cap-edge intervals, intermediates that
//! escape the interval, const items — keep the exact path unless a wrapping
//! store licenses reduction. The destination-width ring reduces each step
//! only when its whole value envelope is proven inside the exact cap. The
//! commuting unary wrappers `-` and `∼` can also enter the ring;
//! non-commuting operations (including right shift) remain exact leaves.
//!
//! A trapping store whose value's proven interval fits the destination cell
//! elides the per-store trap check and its argument staging: the check is
//! provably never taken, while a wide or unknown value retains checked
//! emission.

use super::exact_int_range;
use super::ops::write_narrowed_binary_operand;
use super::{
    CodegenError, ExprEmitter, HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirUnOp,
    Primitive, Type, TypeId, TypeTable, type_from_id,
};
use crate::float_cell::effective_width;
use crate::scratch::Scratch;
use radix_codegen_shared::runtime_api::{
    self, EXACT_ADD, EXACT_ADD_WIDE, EXACT_APPROX_INT, EXACT_CMP_INT_FLOAT, EXACT_CMP_SCALED_FLOAT,
    EXACT_DIV, EXACT_DIV_WORD, EXACT_FIT, EXACT_FLOOR_DIV_NATIVE, EXACT_FLOOR_REM_NATIVE,
    EXACT_INT, EXACT_MUL, EXACT_MUL_WIDE, EXACT_POW, EXACT_REM, EXACT_REM_WORD, EXACT_SHL,
    EXACT_SHR, EXACT_STORE, EXACT_STORE_INFERRED, EXACT_SUB, EXACT_SUB_WIDE, RuntimeItem,
    TRAP_OK_STATIC,
};
use radix_codegen_shared::unsupported::Target;
use radix_hir::{HirReductionOp, HirStoreKind, HirStoreSite};
use radix_intrinsics::IntrinsicId;
use radix_lexer::Symbol;
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};

/// The Rust spelling of a non-store runtime helper (`faber::exact::int`),
/// derived by the one rule in `runtime_api`; no emitter types a helper name.
pub(super) fn helper(item: &RuntimeItem) -> Result<String, CodegenError> {
    runtime_api::spell(Target::HirRust, item).map_err(|error| spelling_error(item, error))
}

/// The Rust spelling of a store-family helper (`faber::exact::store`,
/// `faber::inf::store`). The [`HirStoreSite`] is the witness that the call sits
/// at a store site: a width limit applies there and nowhere else.
pub(super) fn store_helper(
    item: &RuntimeItem,
    site: &HirStoreSite,
) -> Result<String, CodegenError> {
    runtime_api::spell_store(Target::HirRust, item, site)
        .map_err(|error| spelling_error(item, error))
}

fn spelling_error(item: &RuntimeItem, error: runtime_api::SpellError) -> CodegenError {
    CodegenError {
        message: format!(
            "runtime helper `{}.{}` has no Rust spelling: {error:?}",
            item.ns.as_str(),
            item.name
        ),
        args: Vec::new(),
    }
}

/// The store site of a `place ↑` / `↓` step: an assignment to the place.
fn step_site() -> HirStoreSite {
    HirStoreSite {
        kind: HirStoreKind::Assignment,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    }
}

/// Integer width of an `int`/`int<W>` typed expression (not a word, decimal or
/// float).
pub(super) fn integer_width(expr: &HirExpression, types: &TypeTable) -> Option<NumericWidth> {
    expr.ty.and_then(|ty| numerus_integer_width(types, ty))
}

/// A bounded integer type: `inf` has no `i128` carrier, so its expressions
/// emit through `magnus_int` instead.
fn is_bounded_integer(types: &TypeTable, ty: TypeId) -> bool {
    numerus_integer_width(types, value_ty(types, ty)).is_some_and(|width| !width.is_unbounded())
}

/// The value type of an arithmetic result: a store into a `T ∪ none` slot
/// paints its expression with the optional type, but the arithmetic itself
/// still computes (and narrows to) the payload `T`.
fn value_ty(types: &TypeTable, ty: TypeId) -> TypeId {
    crate::type_shape::option_inner_or_self(ty, types)
}

/// Whether `op` is an integer operator this module evaluates exactly.
fn is_exact_operator(op: HirBinOp) -> bool {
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

/// Whether a binary expression with this result type is exact integer
/// arithmetic. Const items keep the older checked emission because the exact
/// helpers are not `const fn`.
pub(super) fn binary_is_exact(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    result_ty: Option<TypeId>,
) -> bool {
    !emitter.policy.in_const_item
        && is_exact_operator(op)
        && result_ty.is_some_and(|ty| is_bounded_integer(emitter.types, ty))
}

/// An integer constant expression: integer literals joined by the exact
/// integer operators (ruling 12a). The checker accepts one in a float slot
/// (ruling 20), where it keeps no integer type of its own.
fn is_integer_constant(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_)) => true,
        HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, operand) => {
            is_integer_constant(operand)
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            is_exact_operator(*op) && is_integer_constant(lhs) && is_integer_constant(rhs)
        }
        _ => false,
    }
}

/// Whether `lhs op rhs` is an integer constant expression stored in a float
/// slot: it computes exactly in integers, and the finished value converts to
/// the float (`(200 + 100)` into an `f64` cell is `300.0`).
pub(super) fn is_float_slot_constant(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> bool {
    !emitter.policy.in_const_item
        && is_exact_operator(op)
        && is_integer_constant(lhs)
        && is_integer_constant(rhs)
        && result_ty.is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
            )
        })
}

/// `((exact integer constant) as f64)`.
pub(super) fn generate_float_slot_constant(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let float = result_ty
        .and_then(|ty| effective_width(emitter.types, ty))
        .map_or("f64", |width| width.rust_type());
    emitter.writer.write("((");
    write_exact_binary(emitter, op, lhs, rhs, None)?;
    emitter.writer.write(&format!(") as {float})"));
    Ok(())
}

/// Whether a unary `-`/`∼` over integers is exact arithmetic.
pub(super) fn unary_is_exact(
    emitter: &ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
    result_ty: Option<TypeId>,
) -> bool {
    !emitter.policy.in_const_item
        && matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
        && result_ty.is_some_and(|ty| is_bounded_integer(emitter.types, ty))
        && (integer_width(operand, emitter.types).is_some()
            || operand
                .ty
                .is_some_and(|ty| is_word_type(&type_from_id(ty, emitter.types))))
}

fn width_of(result_ty: Option<TypeId>, types: &TypeTable) -> Result<NumericWidth, CodegenError> {
    result_ty
        .and_then(|ty| numerus_integer_width(types, value_ty(types, ty)))
        .ok_or_else(|| CodegenError {
            message: "exact integer lowering expected an integer result type".to_owned(),
            args: Vec::new(),
        })
}

pub(super) fn wide_precision_error(width: NumericWidth) -> CodegenError {
    let marker = width.faber_marker().into_owned();
    CodegenError::not_yet(
        format!("the wide integer width `{marker}` has no carrier on the HirRust target"),
        vec![
            radix_diagnostics::DiagnosticArg::new(
                "issue",
                "wide_int_width_target_unsupported_not_yet",
            ),
            radix_diagnostics::DiagnosticArg::new("type", marker),
            radix_diagnostics::DiagnosticArg::new("target", "HirRust"),
        ],
    )
}

// Identify ordinary exact trees that need more than the native carrier.
// Their supported operations use fixed limbs; unsupported shapes are refused.
fn can_magnus_tree(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    if super::format::formatted_wide_power(emitter, expr).is_some() {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } if then_block.statements.is_empty()
            && else_block.statements.is_empty()
            && then_block.breakable.is_none()
            && else_block.breakable.is_none()
            && then_block.end.is_none()
            && else_block.end.is_none() =>
        {
            then_block
                .expr
                .as_deref()
                .zip(else_block.expr.as_deref())
                .is_some_and(|(a, b)| can_magnus_tree(emitter, a) && can_magnus_tree(emitter, b))
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if matches!(
                op,
                HirBinOp::Add
                    | HirBinOp::Sub
                    | HirBinOp::Mul
                    | HirBinOp::Div
                    | HirBinOp::Mod
                    | HirBinOp::BitAnd
                    | HirBinOp::BitOr
                    | HirBinOp::BitXor
                    | HirBinOp::Shr
                    | HirBinOp::Shl
            ) && binary_is_exact(emitter, *op, expr.ty)
                && radix_hir::word_route_for_binary(*op, lhs.ty, rhs.ty, emitter.types)
                    .is_none() =>
        {
            can_magnus_tree(emitter, lhs) && can_magnus_tree(emitter, rhs)
        }
        HirExpressionKind::Unary(op @ (HirUnOp::Neg | HirUnOp::BitNot), operand)
            if unary_is_exact(emitter, *op, operand, expr.ty) =>
        {
            can_magnus_tree(emitter, operand)
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if exact_method(
                emitter,
                receiver,
                emitter.codegen.resolve_symbol(*method),
                args,
                expr.ty,
            ) == Some(ExactMethod::Absolute) =>
        {
            can_magnus_tree(emitter, receiver)
        }
        HirExpressionKind::Binary(..)
        | HirExpressionKind::Unary(..)
        | HirExpressionKind::If { .. } => false,
        _ => {
            emitter.is_wide_local_path(expr)
                || unsigned_native_leaf(emitter, expr)
                || !integer_width(expr, emitter.types).is_some_and(|w| w.is_over_128_int())
                    && (with_prove_env(emitter.codegen, |env| {
                        super::exact_int_wide_range::prove(env, expr, emitter.types).is_some()
                    }) || matches!(expr.kind, HirExpressionKind::Call(..))
                        && integer_width(expr, emitter.types)
                            .is_some_and(|w| w.integer_range().is_some()))
        }
    }
}

pub(super) fn needs_magnus_tree(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    !emitter.policy.in_const_item
        && !emitter.in_wrapping_store_value
        && integer_width(expr, emitter.types).is_some_and(|w| w.is_wide_int())
        && can_magnus_tree(emitter, expr)
        && with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, expr, emitter.types).is_none()
        })
}

// An unsigned native leaf cannot be converted through i128 without losing its high bit.
fn unsigned_native_leaf(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Path(_) | HirExpressionKind::Call(..)
    ) && integer_width(expr, emitter.types)
        .is_some_and(|w| w.is_unsigned_int() && w.int_bit_width() == Some(128))
}

// Only descend through ordinary exact multiplication; every leaf must have
// a proven i128 envelope so no conversion can truncate a factor.
fn native_wide_operand(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    with_prove_env(emitter.codegen, |env| {
        super::exact_int_wide_range::prove(env, expr, emitter.types).is_some()
    }) || matches!(expr.kind, HirExpressionKind::Call(..))
        && integer_width(expr, emitter.types)
            .and_then(|w| w.integer_range())
            .is_some()
}

fn collect_product_factors<'a>(
    emitter: &ExprEmitter<'_, '_>,
    expr: &'a HirExpression,
    factors: &mut Vec<&'a HirExpression>,
) -> bool {
    if let HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) = &expr.kind
        && binary_is_exact(emitter, HirBinOp::Mul, expr.ty)
        && radix_hir::word_route_for_binary(HirBinOp::Mul, lhs.ty, rhs.ty, emitter.types).is_none()
    {
        return collect_product_factors(emitter, lhs, factors)
            && collect_product_factors(emitter, rhs, factors);
    }
    if native_wide_operand(emitter, expr) {
        factors.push(expr);
        true
    } else {
        false
    }
}

enum ProductStep<'a> {
    Multiply(&'a HirExpression),
    Divide(&'a HirExpression),
    Add(&'a HirExpression),
    Subtract(&'a HirExpression),
}

fn collect_product_steps<'a>(
    emitter: &ExprEmitter<'_, '_>,
    expr: &'a HirExpression,
    steps: &mut Vec<ProductStep<'a>>,
) -> bool {
    if let HirExpressionKind::Binary(op @ (HirBinOp::Add | HirBinOp::Sub), lhs, rhs) = &expr.kind
        && binary_is_exact(emitter, *op, expr.ty)
        && radix_hir::word_route_for_binary(*op, lhs.ty, rhs.ty, emitter.types).is_none()
    {
        if !native_wide_operand(emitter, rhs) || !collect_product_steps(emitter, lhs, steps) {
            return false;
        }
        steps.push(if *op == HirBinOp::Add {
            ProductStep::Add(rhs)
        } else {
            ProductStep::Subtract(rhs)
        });
        return true;
    }
    if let HirExpressionKind::Binary(HirBinOp::Div, lhs, rhs) = &expr.kind
        && binary_is_exact(emitter, HirBinOp::Div, expr.ty)
        && radix_hir::word_route_for_binary(HirBinOp::Div, lhs.ty, rhs.ty, emitter.types).is_none()
    {
        if !native_wide_operand(emitter, rhs) || !collect_product_steps(emitter, lhs, steps) {
            return false;
        }
        steps.push(ProductStep::Divide(rhs));
        return true;
    }
    let mut factors = Vec::new();
    if !collect_product_factors(emitter, expr, &mut factors) {
        return false;
    }
    steps.extend(factors.into_iter().map(ProductStep::Multiply));
    true
}

// Bound a shift count without narrowing wide operands. A zero divisor and
// negative count still trap at runtime; neither increases the maximum shift.
fn fixed_shift_bound(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
    nodes: &mut usize,
) -> Option<usize> {
    *nodes += 1;
    if *nodes > 64 {
        return None;
    }
    let bound = if native_wide_operand(emitter, expr) && !unsigned_native_leaf(emitter, expr) {
        with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, expr, emitter.types)
        })?
        .hi
        .max(0)
    } else if let HirExpressionKind::Binary(HirBinOp::Mod, _, divisor) = &expr.kind {
        with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, divisor, emitter.types)
        })?
        .hi
        .saturating_sub(1)
        .max(0)
    } else if let HirExpressionKind::Binary(HirBinOp::BitAnd, left, right) = &expr.kind {
        let mask = [left, right].into_iter().find_map(|operand| {
            let bound = with_prove_env(emitter.codegen, |env| {
                super::exact_int_wide_range::prove(env, operand, emitter.types)
            })?;
            (bound.lo >= 0).then_some(bound.hi as u128)
        })?;
        let bits = u128::BITS - mask.leading_zeros();
        if bits > 11 {
            return None;
        }
        ((1_u128 << bits) - 1) as i128
    } else if let HirExpressionKind::If {
        then_block,
        then_catch: None,
        else_block: Some(else_block),
        ..
    } = &expr.kind
        && then_block.statements.is_empty()
        && else_block.statements.is_empty()
        && then_block.breakable.is_none()
        && else_block.breakable.is_none()
        && then_block.end.is_none()
        && else_block.end.is_none()
    {
        let left = fixed_shift_bound(emitter, then_block.expr.as_deref()?, nodes)?;
        let right = fixed_shift_bound(emitter, else_block.expr.as_deref()?, nodes)?;
        return Some(left.max(right));
    } else {
        return None;
    };
    let shift = usize::try_from(bound).ok()?;
    (shift <= 2048).then_some(shift)
}

// Count a conservative number of bits for every exact intermediate, including
// carry and floor-division adjustment. Bound the walk and emitted stack usage.
fn fixed_tree_bits(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
    nodes: &mut usize,
) -> Option<usize> {
    *nodes += 1;
    if *nodes > 64 {
        return None;
    }
    if let Some((bits, _, _, _)) = super::format::formatted_wide_power(emitter, expr) {
        return Some(usize::from(bits));
    }
    if emitter.is_wide_local_path(expr) {
        return integer_width(expr, emitter.types)?
            .int_bit_width()
            .map(usize::from);
    }
    if unsigned_native_leaf(emitter, expr) {
        return Some(129);
    }
    if native_wide_operand(emitter, expr) {
        return Some(128);
    }
    if let HirExpressionKind::If {
        then_block,
        then_catch: None,
        else_block: Some(else_block),
        ..
    } = &expr.kind
        && then_block.statements.is_empty()
        && else_block.statements.is_empty()
        && then_block.breakable.is_none()
        && else_block.breakable.is_none()
        && then_block.end.is_none()
        && else_block.end.is_none()
    {
        let then_bits = fixed_tree_bits(emitter, then_block.expr.as_deref()?, nodes)?;
        let else_bits = fixed_tree_bits(emitter, else_block.expr.as_deref()?, nodes)?;
        return Some(then_bits.max(else_bits));
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && exact_method(
            emitter,
            receiver,
            emitter.codegen.resolve_symbol(*method),
            args,
            expr.ty,
        ) == Some(ExactMethod::Absolute)
    {
        return fixed_tree_bits(emitter, receiver, nodes);
    }
    if let HirExpressionKind::Unary(op @ (HirUnOp::Neg | HirUnOp::BitNot), operand) = &expr.kind
        && unary_is_exact(emitter, *op, operand, expr.ty)
    {
        let bits = fixed_tree_bits(emitter, operand, nodes)?;
        return Some(bits + usize::from(*op == HirUnOp::BitNot));
    }
    let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
        return None;
    };
    if !binary_is_exact(emitter, *op, expr.ty)
        || radix_hir::word_route_for_binary(*op, lhs.ty, rhs.ty, emitter.types).is_some()
    {
        return None;
    }
    match op {
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul => {
            let a = fixed_tree_bits(emitter, lhs, nodes)?;
            let b = fixed_tree_bits(emitter, rhs, nodes)?;
            Some(if *op == HirBinOp::Mul {
                a + b
            } else {
                a.max(b) + 1
            })
        }
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
            let a = fixed_tree_bits(emitter, lhs, nodes)?;
            let b = fixed_tree_bits(emitter, rhs, nodes)?;
            Some(a.max(b) + 1)
        }
        HirBinOp::Shl => {
            let shift = fixed_shift_bound(emitter, rhs, &mut 0)?;
            // The count tree itself may need more limbs than the result.
            let value_bits = fixed_tree_bits(emitter, lhs, nodes)?.checked_add(shift)?;
            let count_bits = fixed_tree_bits(emitter, rhs, nodes)?;
            Some(value_bits.max(count_bits))
        }
        HirBinOp::Shr
            if native_wide_operand(emitter, rhs) && !unsigned_native_leaf(emitter, rhs) =>
        {
            fixed_tree_bits(emitter, lhs, nodes)
        }
        HirBinOp::Shr => {
            let a = fixed_tree_bits(emitter, lhs, nodes)?;
            let b = fixed_tree_bits(emitter, rhs, nodes)?;
            Some(a.max(b))
        }
        HirBinOp::Div if native_wide_operand(emitter, rhs) => {
            Some(fixed_tree_bits(emitter, lhs, nodes)? + 1)
        }
        HirBinOp::Mod if native_wide_operand(emitter, rhs) => fixed_tree_bits(emitter, lhs, nodes),
        HirBinOp::Div | HirBinOp::Mod => {
            let a = fixed_tree_bits(emitter, lhs, nodes)?;
            let b = fixed_tree_bits(emitter, rhs, nodes)?;
            Some(if *op == HirBinOp::Div {
                (a + 1).max(b)
            } else {
                a.max(b)
            })
        }
        _ => None,
    }
}

pub(super) fn fixed_tree_limbs(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
    width: NumericWidth,
) -> Result<Option<usize>, CodegenError> {
    let mut nodes = 0;
    let bits = fixed_tree_bits(emitter, expr, &mut nodes);
    if nodes > 64 {
        return Err(wide_precision_error(width));
    }
    Ok(bits.map(|bits| bits.div_ceil(64).max(2)))
}

pub(super) fn write_fixed_tree(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    width: NumericWidth,
    limbs: usize,
) -> Result<(), CodegenError> {
    if let Some((bits, signed, base, exponent)) = super::format::formatted_wide_power(emitter, expr)
    {
        let power_limbs = usize::from(bits).div_ceil(64);
        emitter.writer.write(&format!(
            "{}::<{power_limbs}>(",
            helper(&runtime_api::EXACT_POW_WIDE)?
        ));
        write_exact(emitter, base, false)?;
        emitter.writer.write(", ");
        write_exact(emitter, exponent, false)?;
        emitter.writer.write(&format!(
            ", {bits}, {signed}).into_product().widen::<{limbs}>()"
        ));
        return Ok(());
    }
    if emitter.is_wide_local_path(expr) {
        emitter.wide_local_path(expr)?;
        emitter.writer.write(&format!(".widen::<{limbs}>()"));
        return Ok(());
    }
    if unsigned_native_leaf(emitter, expr) {
        emitter.writer.write(&format!(
            "{}::<{limbs}>(0).add_u128(",
            helper(&runtime_api::EXACT_PRODUCT_WIDE)?
        ));
        emitter.expr(expr)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if native_wide_operand(emitter, expr) {
        emitter.writer.write(&format!(
            "{}::<{limbs}>(",
            helper(&runtime_api::EXACT_PRODUCT_WIDE)?
        ));
        write_wide_tree(emitter, expr, width)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block: Some(else_block),
    } = &expr.kind
        && then_block.statements.is_empty()
        && else_block.statements.is_empty()
        && then_block.breakable.is_none()
        && else_block.breakable.is_none()
        && then_block.end.is_none()
        && else_block.end.is_none()
        && let (Some(then_expr), Some(else_expr)) = (&then_block.expr, &else_block.expr)
    {
        emitter.writer.write("(if ");
        emitter.expr_unwrapped(cond)?;
        emitter.writer.write(" { ");
        write_fixed_tree(emitter, then_expr, width, limbs)?;
        emitter.writer.write(" } else { ");
        write_fixed_tree(emitter, else_expr, width, limbs)?;
        emitter.writer.write(" })");
        return Ok(());
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && exact_method(
            emitter,
            receiver,
            emitter.codegen.resolve_symbol(*method),
            args,
            expr.ty,
        ) == Some(ExactMethod::Absolute)
    {
        write_fixed_tree(emitter, receiver, width, limbs)?;
        emitter.writer.write(".abs_wide()");
        return Ok(());
    }
    if let HirExpressionKind::Unary(op @ (HirUnOp::Neg | HirUnOp::BitNot), operand) = &expr.kind {
        write_fixed_tree(emitter, operand, width, limbs)?;
        emitter.writer.write(if *op == HirUnOp::Neg {
            ".neg_wide()"
        } else {
            ".bitnot_wide()"
        });
        return Ok(());
    }
    let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
        return Err(wide_precision_error(width));
    };
    if *op == HirBinOp::Mod && native_wide_operand(emitter, rhs) {
        emitter.writer.write(&format!(
            "{}::<{limbs}>(",
            helper(&runtime_api::EXACT_PRODUCT_WIDE)?
        ));
        write_fixed_tree(emitter, lhs, width, limbs)?;
        emitter.writer.write(".rem_i128(");
        write_wide_tree(emitter, rhs, width)?;
        emitter.writer.write("))");
        return Ok(());
    }
    write_fixed_tree(emitter, lhs, width, limbs)?;
    let method = match op {
        HirBinOp::Add => ".add_wide(",
        HirBinOp::Sub => ".sub_wide(",
        HirBinOp::Mul => ".mul_wide(",
        HirBinOp::BitAnd => ".bitand_wide(",
        HirBinOp::BitOr => ".bitor_wide(",
        HirBinOp::BitXor => ".bitxor_wide(",
        HirBinOp::Shr
            if native_wide_operand(emitter, rhs) && !unsigned_native_leaf(emitter, rhs) =>
        {
            ".shr_i128("
        }
        HirBinOp::Shr => ".shr_wide(",
        HirBinOp::Shl
            if native_wide_operand(emitter, rhs) && !unsigned_native_leaf(emitter, rhs) =>
        {
            ".shl_i128("
        }
        HirBinOp::Shl => ".shl_wide(",
        HirBinOp::Div if native_wide_operand(emitter, rhs) => ".div_i128(",
        HirBinOp::Div => ".div_wide(",
        HirBinOp::Mod => ".rem_wide(",
        _ => return Err(wide_precision_error(width)),
    };
    emitter.writer.write(method);
    if matches!(method, ".div_i128(" | ".shr_i128(" | ".shl_i128(") {
        write_wide_tree(emitter, rhs, width)?;
    } else {
        write_fixed_tree(emitter, rhs, width, limbs)?;
    }
    emitter.writer.write(")");
    Ok(())
}

/// An inferred wide result is an intermediate, not a Rust storage type.
/// Use i128 only when the entire envelope fits, except for a fixed-limb
/// remainder whose result is bounded by its i128 divisor.
fn write_wide_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    if matches!(op, HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor) {
        let safe = with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, lhs, emitter.types)
                .zip(super::exact_int_wide_range::prove(env, rhs, emitter.types))
                .and_then(|(left, right)| super::exact_int_wide_range::binary(op, left, right))
                .is_some()
        });
        if !safe {
            return Err(wide_precision_error(width));
        }
        emitter.writer.write("(");
        write_wide_tree(emitter, lhs, width)?;
        emitter.writer.write(match op {
            HirBinOp::BitAnd => " & ",
            HirBinOp::BitOr => " | ",
            _ => " ^ ",
        });
        write_wide_tree(emitter, rhs, width)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if matches!(op, HirBinOp::Shl | HirBinOp::Shr) {
        let safe = with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, lhs, emitter.types)
                .zip(super::exact_int_wide_range::prove(env, rhs, emitter.types))
                .and_then(|(left, right)| super::exact_int_wide_range::binary(op, left, right))
                .is_some()
        });
        if !safe {
            return Err(wide_precision_error(width));
        }
        emitter.writer.write(&format!(
            "{}(",
            helper(if op == HirBinOp::Shl {
                &runtime_api::EXACT_SHL_WIDE
            } else {
                &EXACT_SHR
            })?
        ));
        write_wide_tree(emitter, lhs, width)?;
        emitter.writer.write(", ");
        write_wide_tree(emitter, rhs, width)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if matches!(op, HirBinOp::Div | HirBinOp::Mod) {
        // Modular operands select a different zero-divisor policy. Do not
        // send them through the ordinary wide helpers.
        if radix_hir::word_route_for_binary(op, lhs.ty, rhs.ty, emitter.types).is_some() {
            return Err(wide_precision_error(width));
        }
        // Each native factor contributes at most 128 bits. Allocate enough
        // fixed limbs for the entire product, not merely its eventual store.
        if op == HirBinOp::Mod && !emitter.policy.in_const_item {
            let mut steps = Vec::new();
            if collect_product_steps(emitter, lhs, &mut steps) && native_wide_operand(emitter, rhs)
            {
                let factors = steps
                    .iter()
                    .filter(|step| matches!(step, ProductStep::Multiply(_)))
                    .count();
                // Bound generated stack use and compile-time work for hostile trees.
                if factors > 32 || steps.len() > 64 {
                    return Err(wide_precision_error(width));
                }
                if factors >= 2
                    && let Some(ProductStep::Multiply(first)) = steps.first()
                {
                    emitter.writer.write(&format!(
                        "{}::<{}>(",
                        helper(&runtime_api::EXACT_PRODUCT_WIDE)?,
                        factors * 2 + 1
                    ));
                    write_wide_tree(emitter, first, width)?;
                    emitter.writer.write(")");
                    for step in &steps[1..] {
                        let (method, operand) = match step {
                            ProductStep::Multiply(expr) => (".mul_i128(", expr),
                            ProductStep::Divide(expr) => (".div_i128(", expr),
                            ProductStep::Add(expr) => (".add_i128(", expr),
                            ProductStep::Subtract(expr) => (".sub_i128(", expr),
                        };
                        emitter.writer.write(method);
                        write_wide_tree(emitter, operand, width)?;
                        emitter.writer.write(")");
                    }
                    emitter.writer.write(".rem_i128(");
                    write_wide_tree(emitter, rhs, width)?;
                    emitter.writer.write(")");
                    return Ok(());
                }
            }
        }
        if op == HirBinOp::Mod
            && !emitter.policy.in_const_item
            && native_wide_operand(emitter, rhs)
            && let Some(limbs) = fixed_tree_limbs(emitter, lhs, width)?
        {
            write_fixed_tree(emitter, lhs, width, limbs)?;
            emitter.writer.write(".rem_i128(");
            write_wide_tree(emitter, rhs, width)?;
            emitter.writer.write(")");
            return Ok(());
        }
        // The divisor may be zero or negative. The runtime helper retains the
        // zero trap and floor semantics; exclude the only i128 division
        // overflow rather than introducing a trap absent from exact arithmetic.
        let safe = with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, lhs, emitter.types)
                .zip(super::exact_int_wide_range::prove(env, rhs, emitter.types))
                .and_then(|(left, right)| super::exact_int_wide_range::binary(op, left, right))
                .is_some()
        });
        if !safe {
            return Err(wide_precision_error(width));
        }
        emitter.writer.write(&format!(
            "{}(",
            helper(if op == HirBinOp::Div {
                &EXACT_DIV
            } else {
                &runtime_api::EXACT_REM_WIDE
            })?
        ));
        write_wide_tree(emitter, lhs, width)?;
        emitter.writer.write(", ");
        write_wide_tree(emitter, rhs, width)?;
        emitter.writer.write(")");
        return Ok(());
    }
    let item = match op {
        HirBinOp::Add => &EXACT_ADD_WIDE,
        HirBinOp::Sub => &EXACT_SUB_WIDE,
        HirBinOp::Mul => &EXACT_MUL_WIDE,
        _ => return Err(wide_precision_error(width)),
    };
    let safe = with_prove_env(emitter.codegen, |env| {
        exact_int_range::prove_binary_with(Some(env), op, lhs, rhs, emitter.types)
    });
    let proof = safe.filter(|proof| proof.envelope.is_some());
    if proof.is_none()
        && !with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, lhs, emitter.types)
                .zip(super::exact_int_wide_range::prove(env, rhs, emitter.types))
                .and_then(|(left, right)| super::exact_int_wide_range::binary(op, left, right))
                .is_some()
        })
    {
        return Err(wide_precision_error(width));
    }
    if let Some(native) = proof.as_ref().and_then(exact_int_range::native_carrier) {
        let rank = native_operator_rank(op)?;
        emitter.writer.write("((");
        write_native_tree(emitter, lhs, native, rank, false)?;
        emitter.writer.write(match op {
            HirBinOp::Add => " + ",
            HirBinOp::Sub => " - ",
            _ => " * ",
        });
        write_native_tree(emitter, rhs, native, rank, true)?;
        emitter.writer.write(") as i128)");
        return Ok(());
    }
    emitter.writer.write(&format!("{}(", helper(item)?));
    write_wide_tree(emitter, lhs, width)?;
    emitter.writer.write(", ");
    write_wide_tree(emitter, rhs, width)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_wide_unary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    let safe = with_prove_env(emitter.codegen, |env| {
        super::exact_int_wide_range::prove(env, operand, emitter.types).is_some_and(|interval| {
            match op {
                HirUnOp::Neg => interval.checked_neg().is_some(),
                HirUnOp::BitNot => true,
                _ => false,
            }
        })
    });
    if !safe {
        return Err(wide_precision_error(width));
    }
    emitter
        .writer
        .write(if op == HirUnOp::Neg { "(-" } else { "(!" });
    write_wide_tree(emitter, operand, width)?;
    emitter.writer.write(")");
    Ok(())
}

/// The enclosing proof covers every intermediate in this tree. Do not fit
/// inferred child nodes to their range-rule types or impose the narrow helper's
/// cap: MIR carries those values exactly until a real store or conversion.
fn write_wide_tree(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } if then_block.statements.is_empty()
            && else_block.statements.is_empty()
            && then_block.breakable.is_none()
            && else_block.breakable.is_none()
            && then_block.end.is_none()
            && else_block.end.is_none() =>
        {
            let safe = with_prove_env(emitter.codegen, |env| {
                super::exact_int_wide_range::prove(env, expr, emitter.types).is_some()
            });
            let (Some(then_expr), Some(else_expr)) = (&then_block.expr, &else_block.expr) else {
                return Err(wide_precision_error(width));
            };
            if !safe {
                return Err(wide_precision_error(width));
            }
            emitter.writer.write("(if ");
            emitter.expr_unwrapped(cond)?;
            emitter.writer.write(" { ");
            write_wide_tree(emitter, then_expr, width)?;
            emitter.writer.write(" } else { ");
            write_wide_tree(emitter, else_expr, width)?;
            emitter.writer.write(" })");
            Ok(())
        }
        HirExpressionKind::Binary(
            op @ (HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul),
            lhs,
            rhs,
        ) if binary_is_exact(emitter, *op, expr.ty) => {
            let item = match op {
                HirBinOp::Add => &EXACT_ADD_WIDE,
                HirBinOp::Sub => &EXACT_SUB_WIDE,
                _ => &EXACT_MUL_WIDE,
            };
            emitter.writer.write(&format!("{}(", helper(item)?));
            write_wide_tree(emitter, lhs, width)?;
            emitter.writer.write(", ");
            write_wide_tree(emitter, rhs, width)?;
            emitter.writer.write(")");
            Ok(())
        }
        HirExpressionKind::Binary(
            op @ (HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr),
            lhs,
            rhs,
        ) if binary_is_exact(emitter, *op, expr.ty) => {
            write_wide_binary(emitter, *op, lhs, rhs, width)
        }
        HirExpressionKind::Unary(HirUnOp::BitNot, operand)
            if unary_is_exact(emitter, HirUnOp::BitNot, operand, expr.ty) =>
        {
            emitter.writer.write("(!");
            write_wide_tree(emitter, operand, width)?;
            emitter.writer.write(")");
            Ok(())
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand)
            if unary_is_exact(emitter, HirUnOp::Neg, operand, expr.ty) =>
        {
            emitter.writer.write("(-");
            write_wide_tree(emitter, operand, width)?;
            emitter.writer.write(")");
            Ok(())
        }
        HirExpressionKind::If { .. } => Err(wide_precision_error(width)),
        HirExpressionKind::Binary(op, ..) if binary_is_exact(emitter, *op, expr.ty) => {
            Err(wide_precision_error(width))
        }
        HirExpressionKind::Unary(op, operand) if unary_is_exact(emitter, *op, operand, expr.ty) => {
            Err(wide_precision_error(width))
        }
        _ => write_exact(emitter, expr, true),
    }
}

/// `faber::exact::fit::<W>(inner)`: the exact `i128` value converted to the
/// expression's range-rule width.
pub(super) fn write_fit(
    emitter: &mut ExprEmitter<'_, '_>,
    width: NumericWidth,
    inner: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if width.is_over_128_int() {
        return Err(wide_precision_error(width));
    }
    // A non-native width checks its exact K-bit range inline and narrows onto
    // the native register carrier: `fit::<u8>` would hold the carrier's own
    // wider range, not the width's.
    if width.is_non_native_int()
        && let Some((lo, hi)) = width.integer_range()
    {
        let ty = crate::types::numeric_carrier_rust_type(width);
        emitter.writer.write(&format!(
            "(|__v: i128| -> {ty} {{ if __v < {lo}_i128 || __v > {hi}_i128 {{ {}\"integer overflow\") }} __v as {ty} }})(",
            super::trap_form::fail_open()
        ));
        inner(emitter)?;
        emitter.writer.write(")");
        return Ok(());
    }
    emitter.writer.write(&helper(&EXACT_FIT)?);
    emitter.writer.write("::<");
    emitter.writer.write(width.rust_type());
    emitter.writer.write(">(");
    inner(emitter)?;
    emitter.writer.write(")");
    Ok(())
}

/// Run `body` with the proof environment `codegen` carries: its interner
/// (the stems behind method symbols) and its immutable-local initializers
/// (fusion receipts perf-2026-11-04, increments 1a and 1c). Scoped to one
/// call because the environment borrows the name-resolving closure.
pub(super) fn with_prove_env<R>(
    codegen: &crate::module::RustCodegen<'_>,
    body: impl FnOnce(&exact_int_range::ProveEnv<'_, '_>) -> R,
) -> R {
    let resolve = |symbol: Symbol| codegen.resolve_symbol(symbol);
    let loop_binders = codegen.loop_binder_intervals();
    let env = exact_int_range::ProveEnv {
        method_name: &resolve,
        local_inits: codegen.local_inits(),
        loop_binders: &loop_binders,
    };
    body(&env)
}

/// The widest-and-narrowest bound of a proven-native tree when the
/// intermediate fact does not hold: the smallest width that holds the
/// proof's value envelope. A `+ − ×`/negation tree or a strictly
/// positive-divisor `/` `%` computes exactly at that width — every value the
/// computation produces (operands, intermediates, result) lands in the
/// envelope — so the carrier loses no trap the language owns. Const items
/// and unprovable shapes keep the exact `i128` path.
fn native_carrier_width(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Option<NumericWidth> {
    if emitter.policy.in_const_item {
        return None;
    }
    with_prove_env(emitter.codegen, |env| {
        let proof = exact_int_range::prove_with(Some(env), expr, emitter.types)?;
        exact_int_range::native_carrier(&proof)
    })
}

/// The carrier of a `/`/`%` expression whose proof has a positive-divisor
/// envelope. Const items and unproven shapes keep the exact path.
fn native_division_width(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<NumericWidth> {
    if emitter.policy.in_const_item {
        return None;
    }
    with_prove_env(emitter.codegen, |env| {
        let proof = exact_int_range::prove_binary_with(Some(env), op, lhs, rhs, emitter.types)?;
        exact_int_range::native_carrier(&proof)
    })
}

/// The re-proof a nested node of an envelope-carried tree must pass: the
/// proof exists, its envelope is known (`native_carrier` is `Some`), and the
/// carrier the parent chose holds it. The envelope is the hull of every
/// nested value, so a carrier that holds a node's envelope holds each
/// child's too; a node that fails this (an unprovable divisor, a cap-edge
/// interval) fails closed into the exact path's error rather than emitting
/// an unlicensed native operator.
fn native_envelope_fits(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
    width: NumericWidth,
) -> bool {
    if emitter.policy.in_const_item {
        return false;
    }
    let Some((lo, hi)) = width.integer_range() else {
        return false;
    };
    with_prove_env(emitter.codegen, |env| {
        exact_int_range::prove_with(Some(env), expr, emitter.types).is_some_and(|proof| {
            exact_int_range::native_carrier(&proof).is_some()
                && proof
                    .envelope
                    .is_some_and(|envelope| envelope.lo >= lo && envelope.hi <= hi)
        })
    })
}

/// Rust precedence rank of a proven-tree operator (the `ops` rank table):
/// additive below multiplicative, so an additive child under `*` needs parens
/// and a multiplicative child under `+` does not.
fn native_operator_rank(op: HirBinOp) -> Result<u8, CodegenError> {
    match op {
        HirBinOp::Add | HirBinOp::Sub => Ok(super::ops::RANK_ADDITIVE),
        HirBinOp::Mul => Ok(super::ops::RANK_MULTIPLICATIVE),
        HirBinOp::BitAnd => Ok(super::ops::RANK_BIT_AND),
        _ => Err(CodegenError {
            message: "native integer tree has an unsupported operator".to_owned(),
            args: Vec::new(),
        }),
    }
}

/// One node of a proven-native tree at `width`. `parent_rank` / `is_rhs`
/// reproduce the operand emitters' associativity rule (equal rank parenthesizes
/// on the right); rank 0 means the caller wraps this node itself, so no inner
/// parens are added. Leaves cast to the carrier before the operator reads
/// them — `u8 + u8` adds in `u16`, never in `u8` — and every cast is lossless
/// because the carrier holds the whole interval.
fn write_native_tree(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    width: NumericWidth,
    parent_rank: u8,
    is_rhs: bool,
) -> Result<(), CodegenError> {
    // A non-native width computes at its native register carrier: the caller
    // passes the width only when its own range (or the proof's envelope) fits
    // inside it, so the carrier loses no trap the language owns.
    let ty = crate::types::numeric_carrier_rust_type(width);
    match &expr.kind {
        HirExpressionKind::Binary(
            op @ (HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul),
            lhs,
            rhs,
        ) => {
            // The parent's proof covers this node; re-proving fails closed
            // rather than emitting an unlicensed native operator. The
            // parent's carrier holds this node's envelope (the envelope is
            // the hull of the nested values), which is the fact the
            // envelope-carried rewrite needs when the intermediate fact
            // does not hold.
            if !native_envelope_fits(emitter, expr, width) {
                return Err(CodegenError {
                    message: "proven native tree contains an unproven operator".to_owned(),
                    args: Vec::new(),
                });
            }
            let rank = native_operator_rank(*op)?;
            let parens = rank < parent_rank || (rank == parent_rank && is_rhs);
            if parens {
                emitter.writer.write("(");
            }
            write_native_tree(emitter, lhs, width, rank, false)?;
            emitter.writer.write(match op {
                HirBinOp::Add => " + ",
                HirBinOp::Sub => " - ",
                _ => " * ",
            });
            write_native_tree(emitter, rhs, width, rank, true)?;
            if parens {
                emitter.writer.write(")");
            }
            Ok(())
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            if !native_envelope_fits(emitter, expr, width) {
                return Err(CodegenError {
                    message: "proven native tree contains an unproven operator".to_owned(),
                    args: Vec::new(),
                });
            }
            // Prefix `-` binds like a unary, tighter than every binary in the
            // tree; the `-(`…`)` shape is its own parens. The proof refuses
            // the rewrite when the operand's values do not fit the negated
            // interval, so the carrier can never overflow here (`-i64::MIN`
            // leaves the interval and takes the exact path).
            emitter.writer.write("-(");
            write_native_tree(emitter, operand, width, 0, false)?;
            emitter.writer.write(")");
            Ok(())
        }
        HirExpressionKind::Binary(op @ (HirBinOp::Div | HirBinOp::Mod), lhs, rhs) => {
            // The envelope rule refused every divisor that could be zero or
            // negative, so over this tree the divisor is strictly positive
            // and `div_euclid`/`rem_euclid` are the language's floor quotient
            // and remainder with no `MIN / −1` or zero trap to move. The
            // carrier holds the operand envelope, so the operands compute
            // exactly at `width` before the division reads them. The same
            // re-proof as the additive arms fails closed. A method call is
            // postfix and binds tighter than every rank in the tree, so the
            // operands need no associativity parens and
            // `native_operator_rank` does not classify `/` `%`.
            if !native_envelope_fits(emitter, expr, width) {
                return Err(CodegenError {
                    message: "proven native tree contains an unproven operator".to_owned(),
                    args: Vec::new(),
                });
            }
            emitter.writer.write("(");
            write_native_tree(emitter, lhs, width, 0, false)?;
            emitter.writer.write(match op {
                HirBinOp::Div => ").div_euclid(",
                _ => ").rem_euclid(",
            });
            write_native_tree(emitter, rhs, width, 0, false)?;
            emitter.writer.write(")");
            Ok(())
        }
        HirExpressionKind::Literal(HirLiteral::Int(n)) => {
            emitter.writer.write(&format!("{n}_{ty}"));
            Ok(())
        }
        _ => {
            let parenthesize =
                super::ops::rust_as_operand_needs_parens(expr, emitter.types, emitter.codegen);
            if parenthesize {
                emitter.writer.write("(");
            }
            write_narrowed_binary_operand(emitter, expr)?;
            if parenthesize {
                emitter.writer.write(")");
            }
            emitter.writer.write(&format!(" as {ty}"));
            Ok(())
        }
    }
}

fn interval_beyond_exact_cap(interval: exact_int_range::Interval) -> bool {
    interval.lo < i128::from(i64::MIN) || interval.hi > i128::from(u64::MAX)
}

fn is_wide_128_i128_expr(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    !emitter.policy.in_const_item
        && !emitter.in_wrapping_store_value
        && integer_width(expr, emitter.types)
            .is_some_and(|width| width.is_wide_int() && !width.is_over_128_int())
        && with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, expr, emitter.types)
                .is_some_and(interval_beyond_exact_cap)
        })
}

fn is_wide_128_i128_binary(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    width: NumericWidth,
) -> bool {
    !emitter.policy.in_const_item
        && !emitter.in_wrapping_store_value
        && width.is_wide_int()
        && !width.is_over_128_int()
        && with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, lhs, emitter.types)
                .zip(super::exact_int_wide_range::prove(env, rhs, emitter.types))
                .and_then(|(left, right)| super::exact_int_wide_range::binary(op, left, right))
                .is_some_and(interval_beyond_exact_cap)
        })
}

fn is_wide_128_i128_unary(
    emitter: &ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
    width: NumericWidth,
) -> bool {
    !emitter.policy.in_const_item
        && !emitter.in_wrapping_store_value
        && width.is_wide_int()
        && !width.is_over_128_int()
        && with_prove_env(emitter.codegen, |env| {
            super::exact_int_wide_range::prove(env, operand, emitter.types)
                .and_then(|interval| match op {
                    HirUnOp::Neg => interval.checked_neg(),
                    HirUnOp::BitNot => Some(exact_int_range::Interval {
                        lo: !interval.hi,
                        hi: !interval.lo,
                    }),
                    _ => None,
                })
                .is_some_and(interval_beyond_exact_cap)
        })
}

/// Write an `i128` Rust expression holding the exact value of an integer
/// expression. A proven `+ − ×`/negation tree, or a proven strictly
/// positive-divisor `/` `%`, computes natively in its envelope carrier and
/// widens once to the `i128` this function's callers expect; the arithmetic
/// itself never leaves the carrier. Nested integer operators stay in `i128`;
/// anything else is a leaf converted with a lossless `as i128`. `infix`
/// parenthesizes the cast, for positions where a bare `x as i128` would bind
/// to a neighbouring operator or a trailing method (a cast cannot be followed
/// by `.clamp(…)`); call-argument positions leave it bare (rustc flags the
/// parens).
pub(super) fn write_exact(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    infix: bool,
) -> Result<(), CodegenError> {
    // A proven `+ - *`/negation tree computes natively in its carrier and
    // widens once to the `i128` this function's callers expect; the arithmetic
    // itself never leaves the carrier. The parens are required, not stylistic:
    // `as` binds tighter than every native operator, so a bare
    // `a as u16 + b as u16 as i128` would cast only `b`.
    if matches!(
        expr.kind,
        HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
    ) && let Some(width) = native_carrier_width(emitter, expr)
    {
        // `infix` wraps the whole cast for the same reason the leaf arm does:
        // a caller appending an operator or a method (`.clamp`) must read the
        // cast, not a prefix of it.
        if infix {
            emitter.writer.write("(");
        }
        emitter.writer.write("(");
        write_native_tree(emitter, expr, width, 0, false)?;
        emitter.writer.write(") as i128");
        if infix {
            emitter.writer.write(")");
        }
        return Ok(());
    }
    if let Some(width) = integer_width(expr, emitter.types).filter(|width| width.is_over_128_int())
    {
        return match &expr.kind {
            HirExpressionKind::Binary(op, lhs, rhs) => {
                write_wide_binary(emitter, *op, lhs, rhs, width)
            }
            HirExpressionKind::Unary(op, operand) => write_wide_unary(emitter, *op, operand, width),
            HirExpressionKind::If { .. } => write_wide_tree(emitter, expr, width),
            _ => Err(wide_precision_error(width)),
        };
    }
    if let Some(width) = integer_width(expr, emitter.types)
        .filter(|width| width.is_wide_int() && !width.is_over_128_int())
        && !emitter.policy.in_const_item
        && !emitter.in_wrapping_store_value
    {
        if is_wide_128_i128_expr(emitter, expr) {
            match &expr.kind {
                HirExpressionKind::Binary(op, lhs, rhs)
                    if binary_is_exact(emitter, *op, expr.ty)
                        && emitter.codegen.word_route(expr.id).is_none() =>
                {
                    return write_wide_binary(emitter, *op, lhs, rhs, width);
                }
                HirExpressionKind::Unary(op, operand)
                    if unary_is_exact(emitter, *op, operand, expr.ty) =>
                {
                    return write_wide_unary(emitter, *op, operand, width);
                }
                HirExpressionKind::If { .. } => {
                    return write_wide_tree(emitter, expr, width);
                }
                _ => {}
            }
        } else if matches!(
            &expr.kind,
            HirExpressionKind::Binary(op, lhs, rhs)
                if binary_is_exact(emitter, *op, expr.ty)
                    && emitter.codegen.word_route(expr.id).is_none()
                    && !is_plain_wrapping_u64_sum(emitter, *op, lhs, rhs)
        ) || matches!(
            &expr.kind,
            HirExpressionKind::Unary(op, operand) if unary_is_exact(emitter, *op, operand, expr.ty)
        ) {
            let fits_i128 = with_prove_env(emitter.codegen, |env| {
                super::exact_int_wide_range::prove(env, expr, emitter.types).is_some()
            });
            if !fits_i128 {
                return Err(wide_precision_error(width));
            }
        }
    }
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(n)) => {
            emitter.writer.write(&format!("{n}_i128"));
            Ok(())
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if binary_is_exact(emitter, *op, expr.ty)
                || (!emitter.policy.in_const_item && is_integer_constant(expr)) =>
        {
            let route = emitter.codegen.word_route(expr.id);
            write_exact_binary(emitter, *op, lhs, rhs, route)
        }
        HirExpressionKind::Unary(op, operand)
            if unary_is_exact(emitter, *op, operand, expr.ty)
                || (!emitter.policy.in_const_item && is_integer_constant(expr)) =>
        {
            write_exact_unary(emitter, *op, operand)
        }
        HirExpressionKind::MethodCall(receiver, ..)
            if collection_sum_cap(emitter, expr).is_some() =>
        {
            write_exact_collection_sum(emitter, receiver)
        }
        HirExpressionKind::Reduction { .. } if integer_sum_reduction_is_wide(emitter, expr) => {
            // A scalar integer `reducta via summa` yields its raw `i128`
            // accumulator; the consumer's store node narrows it (`inf`
            // converts through `Magnus::from_i128`). The reduction emitter
            // owns the fold shape, so it re-runs here in wide mode.
            super::reduction::generate_reduction_expr(emitter, expr, true)
        }
        _ => {
            if infix {
                emitter.writer.write("(");
            }
            // `as` binds tighter than every binary operator, so an operand
            // emitted as a bare infix expression (a modular-word `a ^ b`)
            // needs its own parens: `a ^ b as i128` casts only `b`.
            let parenthesize =
                super::ops::rust_as_operand_needs_parens(expr, emitter.types, emitter.codegen);
            if parenthesize {
                emitter.writer.write("(");
            }
            write_narrowed_binary_operand(emitter, expr)?;
            if parenthesize {
                emitter.writer.write(")");
            }
            emitter.writer.write(" as i128");
            if infix {
                emitter.writer.write(")");
            }
            Ok(())
        }
    }
}

/// The 64-bit-cap result type (`i64` signed, `u64` unsigned) of a list or an
/// integer-element tensor `.summa()`/`.sum()` (ruling 21), or `None` for any
/// other call.
pub(super) fn collection_sum_cap(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Option<&'static str> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    let method_name = emitter.codegen.resolve_symbol(*method);
    let is_sum = IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::Sum)
        || method_name == "sum";
    if emitter.policy.in_const_item || !args.is_empty() || !is_sum {
        return None;
    }
    let (_, payload) = emitter.types.peel_access_marker(receiver.ty?);
    match type_from_id(payload, emitter.types) {
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. }
        | Type::Tensor(elem, _) => integer_sum_cap(emitter.types, elem),
        _ => None,
    }
}

/// Whether a scalar reduction is an exact integer sum that emits its raw `i128`
/// accumulator for the consumer to narrow: `reducta via summa` over a tensor or
/// a range of bounded integer elements whose own result is a bounded integer
/// (ruling 17). A range reduction walks its bound's integer element like a
/// tensor's cell, so an out-of-`i64` total still reaches a `wrapping` store's
/// policy instead of trapping in a narrowing the source never asked for.
/// Grouped reductions keep their per-bucket store; floats, words, `inf`, `inf`
/// results and const items keep the ordinary emit.
///
/// [`collection_sum_cap`] and this share the source gating, so the reduction
/// and the tensor's `.summa()` are exact under the same rule.
pub(super) fn integer_sum_reduction_is_wide(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> bool {
    if emitter.policy.in_const_item {
        return false;
    }
    let HirExpressionKind::Reduction {
        op,
        source,
        group: None,
        ..
    } = &expr.kind
    else {
        return false;
    };
    if !matches!(op, HirReductionOp::Sum) {
        return false;
    }
    let Some(result_ty) = expr.ty else {
        return false;
    };
    let Some(source_ty) = source.ty else {
        return false;
    };
    let (_, payload) = emitter.types.peel_access_marker(source_ty);
    let source_is_integer = match type_from_id(payload, emitter.types) {
        Type::Tensor(elem, _) | Type::Range(elem, _) => {
            integer_sum_cap(emitter.types, elem).is_some()
        }
        _ => false,
    };
    source_is_integer
        && numerus_integer_width(emitter.types, result_ty)
            .is_some_and(|width| !width.is_unbounded())
}

/// The 64-bit-cap result type of a sum over `elem` elements: `i64` for signed,
/// `u64` for unsigned, `None` for a non-positive-integer or unbounded element
/// (the modulo of a word, a float, or `inf`).
fn integer_sum_cap(types: &TypeTable, elem: TypeId) -> Option<&'static str> {
    match type_from_id(elem, types) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some("i64"),
        Type::Primitive(Primitive::Unsigned) => Some("u64"),
        Type::SizedNumeric(Primitive::Int, width) => width
            .integer_range()
            .map(|(lo, _)| if lo < 0 { "i64" } else { "u64" }),
        // A trapping ranged cell sums like its width.
        Type::RangedInt {
            policy: radix_types::IntPolicy::Trapping,
            width,
            ..
        } => width
            .integer_range()
            .map(|(lo, _)| if lo < 0 { "i64" } else { "u64" }),
        _ => None,
    }
}

/// The exact `i128` total of a collection sum: a list folds through the
/// checked 64-bit-cap add; an integer tensor calls the runtime's exact
/// `summa_exacta` kernel (unit 3c2e2acf-3), which folds in `i128` and checks
/// only against the 64-bit ether. Either way the total narrows only at its
/// consumer.
pub(super) fn write_exact_collection_sum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    if receiver_is_tensor(emitter, receiver) {
        return write_exact_tensor_sum(emitter, receiver);
    }
    write_exact_list_sum(emitter, receiver)
}

/// Whether the receiver of a collection sum is a `tensor` (the runtime's own
/// exact kernel) rather than a list (the emitted fold).
fn receiver_is_tensor(emitter: &ExprEmitter<'_, '_>, receiver: &HirExpression) -> bool {
    receiver.ty.is_some_and(|ty| {
        matches!(
            type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types),
            Type::Tensor(..)
        )
    })
}

/// The exact `i128` total of an integer tensor sum through the runtime kernel:
/// `faber::trap::ok_static(recv.summa_exacta())` (`summa_exacta` returns
/// `Result<i128, &'static str>`). The consumer store narrows the exact total
/// once.
pub(super) fn write_exact_tensor_sum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&format!("{}(", helper(&TRAP_OK_STATIC)?));
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(".summa_exacta())");
    Ok(())
}

/// The exact `i128` total of a list `.summa()`, checked against the 64-bit
/// cap at every addition; it narrows only at its consumer.
pub(super) fn write_exact_list_sum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    let add = helper(&EXACT_ADD)?;
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(&format!(
        ".iter().copied().fold(0_i128, |__acc, __v| {add}(__acc, __v as i128))"
    ));
    Ok(())
}

fn write_two_operands(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    write_exact(emitter, lhs, false)?;
    emitter.writer.write(", ");
    write_exact(emitter, rhs, false)
}

/// Whether `lhs op rhs` is a plain-result sum or product over a
/// `wrapping<u64>` operand. The runner's operand-origin probe keeps such a
/// `+`/`-`/`*` exact instead of reducing it in the word ring, and a result
/// past the 64-bit cap reaches its consumer as the unbounded carrier rather
/// than trapping there; only the destination store applies a width. Every
/// `wrapping<u64>` value lies in `[0, 2^64 - 1]`, so a tree of these sums
/// and differences stays far inside `i128` and its plain operator is exact;
/// a product keeps the checked wide helper, whose only refusal is an
/// intermediate past `i128` itself.
///
/// A wrapping destination is not a plain-result consumer: the ring and store
/// tree reduce an admitted node themselves, and every node they leave to
/// `write_exact` (a division, a shift, a call, the unproven fallback) is read
/// for its exact value, which must satisfy ruling 17a's cap before the store
/// applies the destination width. `in_wrapping_store_value` keeps that
/// destination-sensitive distinction.
fn is_plain_wrapping_u64_sum(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    !emitter.in_wrapping_store_value
        && matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul)
        && (has_wrapping_u64_origin(lhs, emitter.types)
            || has_wrapping_u64_origin(rhs, emitter.types))
}

/// A positive-divisor remainder can narrow a wide arithmetic intermediate
/// without applying the ordinary cap to that intermediate. The entire
/// dividend tree must fit `i128`, not merely its final value.
fn try_write_wide_remainder(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Binary(op @ (HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul), a, b) =
        &lhs.kind
    else {
        return Ok(false);
    };
    let Some(width) = integer_width(lhs, emitter.types) else {
        return Ok(false);
    };
    let beyond_cap = |lo: i128, hi: i128| lo < i128::from(i64::MIN) || hi > i128::from(u64::MAX);
    if !width
        .integer_range()
        .is_some_and(|(lo, hi)| beyond_cap(lo, hi))
        || !with_prove_env(emitter.codegen, |env| {
            exact_int_range::prove_with(Some(env), lhs, emitter.types).is_some_and(|proof| {
                proof.envelope.is_some() && beyond_cap(proof.interval.lo, proof.interval.hi)
            }) && exact_int_range::prove_with(Some(env), rhs, emitter.types)
                .is_some_and(|proof| proof.interval.lo > 0)
        })
    {
        return Ok(false);
    }
    // Avoid forming `rhs * floor(lhs / rhs)`: even when the remainder
    // fits, that product can underflow for a dividend near i128::MIN.
    let helper = helper(match op {
        HirBinOp::Add => &EXACT_ADD_WIDE,
        HirBinOp::Sub => &EXACT_SUB_WIDE,
        _ => &EXACT_MUL_WIDE,
    })?;
    emitter.writer.write(&format!("{helper}("));
    write_two_operands(emitter, a, b)?;
    emitter.writer.write(").rem_euclid(");
    write_exact(emitter, rhs, false)?;
    emitter.writer.write(")");
    Ok(true)
}

fn write_exact_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    word_route: Option<radix_hir::WordRouteFact>,
) -> Result<(), CodegenError> {
    // A `wrapping<u64>` operand keeps the sum or product exact past the
    // 64-bit cap: the destination store owns the width, so no cap check
    // stands between them. A wrapping store does not own that cap; see
    // `is_plain_wrapping_u64_sum`.
    if !emitter.policy.in_const_item && is_plain_wrapping_u64_sum(emitter, op, lhs, rhs) {
        if op == HirBinOp::Mul {
            // A product of two `u64`-envelope values can leave `i128`, so the
            // checked wide helper (no cap) replaces the bare operator.
            let call = helper(&EXACT_MUL_WIDE)?;
            emitter.writer.write(&format!("{call}("));
            write_two_operands(emitter, lhs, rhs)?;
            emitter.writer.write(")");
            return Ok(());
        }
        emitter.writer.write("(");
        write_exact(emitter, lhs, true)?;
        emitter.writer.write(match op {
            HirBinOp::Add => " + ",
            _ => " - ",
        });
        write_exact(emitter, rhs, true)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if op == HirBinOp::Mod
        && !emitter.policy.in_const_item
        && !emitter.in_wrapping_store_value
        && word_route.is_none()
        && try_write_wide_remainder(emitter, lhs, rhs)?
    {
        return Ok(());
    }
    // A narrow result can still consume an inferred-wide operand. In
    // particular the ordinary remainder helper forms b * floor(a / b), which
    // may overflow i128 even when the remainder itself fits.
    if matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && word_route.is_none()
        && !emitter.in_wrapping_store_value
        && let Some(width) = [lhs, rhs]
            .into_iter()
            .filter_map(|expr| {
                let width = integer_width(expr, emitter.types)?;
                (width.is_over_128_int() || is_wide_128_i128_expr(emitter, expr)).then_some(width)
            })
            .next()
    {
        return write_wide_binary(emitter, op, lhs, rhs, width);
    }
    let call = |item: &RuntimeItem| helper(item).map(|name| format!("{name}("));
    let open = match op {
        HirBinOp::Add => call(&EXACT_ADD)?,
        HirBinOp::Sub => call(&EXACT_SUB)?,
        HirBinOp::Mul => call(&EXACT_MUL)?,
        HirBinOp::Div if word_route.is_some() => call(&EXACT_DIV_WORD)?,
        HirBinOp::Div => call(&EXACT_DIV)?,
        HirBinOp::Mod if word_route.is_some() => call(&EXACT_REM_WORD)?,
        HirBinOp::Mod => call(&EXACT_REM)?,
        HirBinOp::Shl => call(&EXACT_SHL)?,
        HirBinOp::Shr => call(&EXACT_SHR)?,
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
            let token = match op {
                HirBinOp::BitAnd => " & ",
                HirBinOp::BitOr => " | ",
                _ => " ^ ",
            };
            // Two's complement on unbounded integers can leave the range
            // (`i64::MIN ^ u64::MAX`), so the result is range-checked too.
            emitter
                .writer
                .write(&format!("{}(Some(", helper(&EXACT_INT)?));
            write_exact(emitter, lhs, true)?;
            emitter.writer.write(token);
            write_exact(emitter, rhs, true)?;
            emitter.writer.write("))");
            return Ok(());
        }
        _ => {
            return Err(CodegenError {
                message: "exact integer binary called for a non-integer operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    emitter.writer.write(&open);
    write_two_operands(emitter, lhs, rhs)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_exact_unary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
) -> Result<(), CodegenError> {
    // `∼x` is `-x - 1` (ruling 19b).
    emitter
        .writer
        .write(&format!("{}(Some(-(", helper(&EXACT_INT)?));
    write_exact(emitter, operand, false)?;
    emitter.writer.write(if matches!(op, HirUnOp::BitNot) {
        ") - 1))"
    } else {
        ")))"
    });
    Ok(())
}

/// A signed `+` or `*` whose operands are already stored values representable
/// at `width`. Computed operands stay exact: their unstored values need not fit
/// their own range-rule type, so narrowing them for a native operation would
/// change the mathematics.
fn checked_binary_width(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    width: NumericWidth,
) -> Option<NumericWidth> {
    if !matches!(op, HirBinOp::Add | HirBinOp::Mul) || !width.is_signed_int() {
        return None;
    }
    let (min, max) = width.integer_range()?;
    let operand_fits = |operand: &HirExpression| {
        !is_exact_computation(emitter, operand)
            && !super::narrowed_use_requires_option_unwrap(emitter, operand)
            && integer_width(operand, emitter.types)
                .and_then(NumericWidth::integer_range)
                .is_some_and(|(lo, hi)| lo >= min && hi <= max)
    };
    (operand_fits(lhs) && operand_fits(rhs)).then_some(width)
}

/// Native division carrier for a `/`/`%` over two already-stored operands:
/// the wider operand width holds every operand value, so the runtime's native
/// floor helper computes there and only the destination narrows. Computed
/// operands (their unstored values need not fit their own range-rule type),
/// optional-unwrap reads, mixed signedness, modular-word routes (their
/// zero-divisor wording differs), and const items keep the exact `i128` path.
/// No value ranges decide this (a proven `/` carrier is width-only).
fn division_native_carrier(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    word_route: Option<radix_hir::WordRouteFact>,
) -> Option<NumericWidth> {
    if !matches!(op, HirBinOp::Div | HirBinOp::Mod)
        || emitter.policy.in_const_item
        || word_route.is_some()
    {
        return None;
    }
    let operand_width = |operand: &HirExpression| {
        if is_exact_computation(emitter, operand)
            || super::narrowed_use_requires_option_unwrap(emitter, operand)
        {
            return None;
        }
        integer_width(operand, emitter.types).filter(|width| !width.is_unbounded())
    };
    let lhs_width = operand_width(lhs)?;
    let rhs_width = operand_width(rhs)?;
    if lhs_width.is_signed_int() != rhs_width.is_signed_int() {
        return None;
    }
    // Same signedness: the wider operand width is the carrier (the helpers
    // span i8..i64 and u8..u64).
    Some(if width_bits(lhs_width) >= width_bits(rhs_width) {
        lhs_width
    } else {
        rhs_width
    })
}

/// The carrier bits of an integer width, for the wider-of-two pick.
fn width_bits(width: NumericWidth) -> u8 {
    match width {
        NumericWidth::I8 | NumericWidth::U8 => 8,
        NumericWidth::I16 | NumericWidth::U16 => 16,
        NumericWidth::I32 | NumericWidth::U32 => 32,
        NumericWidth::I64 | NumericWidth::U64 => 64,
        // Unreachable: the carrier rule declines an unbounded operand above.
        NumericWidth::Inf => 128,
        _ => width.native_carrier_bits().unwrap_or(128),
    }
}

/// The Rust spelling of the native floor helper a `/`/`%` lowers to.
fn native_floor_helper(op: HirBinOp) -> Result<String, CodegenError> {
    helper(match op {
        HirBinOp::Div => &EXACT_FLOOR_DIV_NATIVE,
        _ => &EXACT_FLOOR_REM_NATIVE,
    })
}

/// Evaluate both stored operands once, in source order, at the carrier width,
/// and take the native floor helper on the hot path; the signed `MIN / -1`
/// (`None`) arm falls back to the exact division, whose value only the ether
/// holds. `fallback` writes one match arm's value from the two native temps.
fn write_native_floor_match(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    carrier: NumericWidth,
    some_arm: impl FnOnce(&mut ExprEmitter<'_, '_>, &str) -> Result<(), CodegenError>,
    none_arm: impl FnOnce(&mut ExprEmitter<'_, '_>, &str, &str) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let helper_name = native_floor_helper(op)?;
    let ty = crate::types::numeric_carrier_rust_type(carrier);
    let left = emitter.codegen.temp_name('a', lhs.id.0);
    let right = emitter.codegen.temp_name('b', rhs.id.0);
    emitter.writer.write(&format!("{{ let {left}: {ty} = ("));
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter
        .writer
        .write(&format!(") as {ty}; let {right}: {ty} = ("));
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(&format!(
        ") as {ty}; match {helper_name}({left}, {right}) {{ Some(__quotient) => "
    ));
    some_arm(emitter, "__quotient")?;
    emitter.writer.write(", None => ");
    none_arm(emitter, &left, &right)?;
    emitter.writer.write(" } }");
    Ok(())
}

/// A proven positive-divisor tree as an expression value. Widen only when
/// the caller still needs the range-rule `fit` to consume an `i128`.
fn write_native_division_tree(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    carrier: NumericWidth,
    widen: bool,
) -> Result<(), CodegenError> {
    emitter.writer.write("(");
    write_native_tree(emitter, lhs, carrier, 0, false)?;
    emitter.writer.write(match op {
        HirBinOp::Div => ").div_euclid(",
        HirBinOp::Mod => ").rem_euclid(",
        _ => {
            return Err(CodegenError {
                message: "native integer division called for an unsupported operator".to_owned(),
                args: Vec::new(),
            });
        }
    });
    write_native_tree(emitter, rhs, carrier, 0, false)?;
    emitter.writer.write(if widen { ") as i128" } else { ")" });
    Ok(())
}

/// The proven-native `/`/`%` as an expression value: the result's range-rule
/// width equals the carrier, so each arm fits through [`write_fit`].
fn write_native_floor_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    carrier: NumericWidth,
) -> Result<(), CodegenError> {
    write_native_floor_match(
        emitter,
        op,
        lhs,
        rhs,
        carrier,
        |emitter, quotient| {
            write_fit(emitter, carrier, |emitter| {
                emitter.writer.write(&format!("{quotient} as i128"));
                Ok(())
            })
        },
        |emitter, left, right| {
            write_fit(emitter, carrier, |emitter| {
                write_exact_binary_values(emitter, op, left, right)
            })
        },
    )
}

/// The proven-native `/`/`%` stored into a trapping slot narrower than (or
/// equal to) the carrier: each arm keeps the unchanged store site text and
/// inferred-slot note through [`write_trapping_store`].
fn write_native_division_store(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    carrier: NumericWidth,
    width: NumericWidth,
    site: &HirStoreSite,
) -> Result<(), CodegenError> {
    write_native_floor_match(
        emitter,
        op,
        lhs,
        rhs,
        carrier,
        |emitter, quotient| {
            write_trapping_store(emitter, width, site, |emitter| {
                emitter.writer.write(&format!("{quotient} as i128"));
                Ok(())
            })
        },
        |emitter, left, right| {
            write_trapping_store(emitter, width, site, |emitter| {
                write_exact_binary_values(emitter, op, left, right)
            })
        },
    )
}

/// Exact `lhs op rhs` over two already-staged native operands. This is the
/// cold fallback of [`write_checked_binary`] and of the native floor division
/// ([`write_native_floor_binary`], [`write_native_division_store`]), not a
/// second evaluation of the source operands.
fn write_exact_binary_values(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &str,
    rhs: &str,
) -> Result<(), CodegenError> {
    let item = match op {
        HirBinOp::Add => &EXACT_ADD,
        HirBinOp::Mul => &EXACT_MUL,
        HirBinOp::Div => &EXACT_DIV,
        HirBinOp::Mod => &EXACT_REM,
        _ => {
            return Err(CodegenError {
                message: "checked native binary called for an unsupported operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    emitter
        .writer
        .write(&format!("{}({lhs} as i128, {rhs} as i128)", helper(item)?));
    Ok(())
}

/// Evaluate both operands once, return a native checked result when it fits,
/// and otherwise let `fallback` apply the original exact operation and consumer
/// check. Native overflow is therefore not a per-operation trap: the fallback
/// still admits exact values outside the native type when the ether does.
/// Non-native widths also check successful carrier results against their K-bit range.
fn write_checked_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    width: NumericWidth,
    fallback: impl FnOnce(&mut ExprEmitter<'_, '_>, &str, &str) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let left = emitter.codegen.temp_name('a', lhs.id.0);
    let right = emitter.codegen.temp_name('b', rhs.id.0);
    let ty = crate::types::numeric_carrier_rust_type(width);
    let method = match op {
        HirBinOp::Add => "checked_add",
        HirBinOp::Mul => "checked_mul",
        _ => {
            return Err(CodegenError {
                message: "checked native binary called for an unsupported operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    emitter.writer.write(&format!("{{ let {left}: {ty} = ("));
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter
        .writer
        .write(&format!(") as {ty}; let {right}: {ty} = ("));
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(&format!(
        ") as {ty}; match {left}.{method}({right}) {{ Some(__value) => "
    ));
    if width.is_non_native_int() {
        write_fit(emitter, width, |e| {
            e.writer.write("__value as i128");
            Ok(())
        })?;
    } else {
        emitter.writer.write("__value");
    }
    emitter.writer.write(", None => ");
    fallback(emitter, &left, &right)?;
    emitter.writer.write(" } }");
    Ok(())
}

/// An integer binary expression: the exact value converted to the range-rule
/// type of the expression. A proven `+ - *` tree computes natively in its
/// carrier instead — the carrier equals the range-rule width, so the result
/// stays independent of any destination (need 609bd925).
pub(super) fn generate_exact_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    word_route: Option<radix_hir::WordRouteFact>,
) -> Result<(), CodegenError> {
    let width = width_of(result_ty, emitter.types)?;
    if width.is_over_128_int() {
        return write_wide_binary(emitter, op, lhs, rhs, width);
    }
    // `u64 * u64 → u128` (and any operands ≤64 bits whose widths sum ≤ result
    // width ≤128): native widening multiply — no `i128` detour, no fit/trap.
    if op == HirBinOp::Mul
        && word_route.is_none()
        && !emitter.policy.in_const_item
        && width.is_unsigned_int()
        && width.int_bit_width() == Some(128)
        && let Some((left_bits, right_bits)) = integer_width(lhs, emitter.types)
            .and_then(|w| w.int_bit_width())
            .zip(integer_width(rhs, emitter.types).and_then(|w| w.int_bit_width()))
        && left_bits <= 64
        && right_bits <= 64
        && left_bits.saturating_add(right_bits) <= 128
    {
        emitter.writer.write("((");
        write_narrowed_binary_operand(emitter, lhs)?;
        emitter.writer.write(" as u128) * (");
        write_narrowed_binary_operand(emitter, rhs)?;
        emitter.writer.write(" as u128))");
        return Ok(());
    }
    if word_route.is_none() && is_wide_128_i128_binary(emitter, op, lhs, rhs, width) {
        return write_fit(emitter, width, |emitter| {
            write_wide_binary(emitter, op, lhs, rhs, width)
        });
    }
    if let Some(native) =
        native_infix_width(op, lhs, rhs, result_ty, emitter.codegen, emitter.types)
    {
        let rank = native_operator_rank(op)?;
        // This expression can be an operand to a narrowing `as` emitted by
        // its consumer. Parenthesize the whole native tree so the cast cannot
        // bind to only the final leaf.
        emitter.writer.write("(");
        write_native_tree(emitter, lhs, native, rank, false)?;
        emitter.writer.write(match op {
            HirBinOp::Add => " + ",
            HirBinOp::Sub => " - ",
            HirBinOp::Mul => " * ",
            HirBinOp::BitAnd => " & ",
            _ => {
                return Err(CodegenError {
                    message: "native integer binary called for an unsupported operator".to_owned(),
                    args: Vec::new(),
                });
            }
        });
        write_native_tree(emitter, rhs, native, rank, true)?;
        emitter.writer.write(")");
        return Ok(());
    }
    // The range-rule result may be narrower than the operand envelope. If
    // the proof fits the result type, its fit check cannot fire; compute in
    // the envelope carrier and narrow only the completed expression.
    if matches!(op, HirBinOp::Div | HirBinOp::Mod) && !emitter.policy.in_const_item {
        let proof = with_prove_env(emitter.codegen, |env| {
            exact_int_range::prove_binary_with(Some(env), op, lhs, rhs, emitter.types)
        });
        if let Some(proof) = proof
            && let Some((lo, hi)) = width.integer_range()
            && proof.interval.lo >= lo
            && proof.interval.hi <= hi
            && let Some(carrier) = exact_int_range::native_carrier(&proof)
        {
            emitter.writer.write("(");
            write_native_division_tree(emitter, op, lhs, rhs, carrier, false)?;
            emitter.writer.write(&format!(
                ") as {}",
                crate::types::numeric_carrier_rust_type(width)
            ));
            return Ok(());
        }
    }
    if let Some(width) = checked_binary_width(emitter, op, lhs, rhs, width) {
        return write_checked_binary(emitter, op, lhs, rhs, width, |emitter, left, right| {
            write_fit(emitter, width, |emitter| {
                write_exact_binary_values(emitter, op, left, right)
            })
        });
    }
    // A proven `/`/`%` over stored operands computes natively at the wider
    // operand width when the result stays there; a narrower consumer keeps
    // the exact path for the destination check to narrow.
    if matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && let Some(carrier) = division_native_carrier(emitter, op, lhs, rhs, word_route)
        && carrier == width
    {
        return write_native_floor_binary(emitter, op, lhs, rhs, carrier);
    }
    if matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && let Some(carrier) = native_division_width(emitter, op, lhs, rhs)
    {
        return write_fit(emitter, width, |emitter| {
            write_native_division_tree(emitter, op, lhs, rhs, carrier, true)
        });
    }
    write_fit(emitter, width, |emitter| {
        write_exact_binary(emitter, op, lhs, rhs, word_route)
    })
}

/// A unary integer expression, converted like [`generate_exact_binary`].
pub(super) fn generate_exact_unary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let width = width_of(result_ty, emitter.types)?;
    if width.is_over_128_int() {
        return write_wide_unary(emitter, op, operand, width);
    }
    if is_wide_128_i128_unary(emitter, op, operand, width) {
        return write_fit(emitter, width, |emitter| {
            write_wide_unary(emitter, op, operand, width)
        });
    }
    // A negated literal that fits its type stays a plain literal (`-2_i64`).
    if matches!(op, HirUnOp::Neg)
        && let HirExpressionKind::Literal(HirLiteral::Int(n)) = &operand.kind
        && let Some((lo, _)) = width.integer_range()
        && lo < 0
        && u128::try_from(*n)
            .ok()
            .is_some_and(|n| n <= lo.unsigned_abs())
    {
        emitter.writer.write(&format!(
            "-{n}_{}",
            crate::types::numeric_carrier_rust_type(width)
        ));
        return Ok(());
    }
    // A proven negation computes natively at the range-rule width; unsafe
    // intermediates (`-x` over `u8`, the negated container bottom) and
    // cap-edge intervals keep the exact path.
    if matches!(op, HirUnOp::Neg)
        && let Some(native) = native_neg_width(operand, result_ty, emitter.codegen, emitter.types)
    {
        emitter.writer.write("-(");
        write_native_tree(emitter, operand, native, 0, false)?;
        emitter.writer.write(")");
        return Ok(());
    }
    write_fit(emitter, width, |emitter| {
        write_exact_unary(emitter, op, operand)
    })
}

/// The native carrier of `lhs op rhs` when the proof licenses the rewrite:
/// covered operator, every intermediate inside the interval, and a carrier
/// that equals the expression's range-rule width. The width equality is the
/// fail-closed guard against any divergence between the proof's intervals and
/// the range rule's (a constant-refined operand ranges narrower there): a
/// mismatch keeps the exact path, whose `fit` applies the range-rule type.
pub(super) fn native_binary_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    codegen: &crate::module::RustCodegen<'_>,
    types: &TypeTable,
) -> Option<NumericWidth> {
    let width = result_ty.and_then(|ty| numerus_integer_width(types, value_ty(types, ty)))?;
    with_prove_env(codegen, |env| {
        let proof = exact_int_range::prove_binary_with(Some(env), op, lhs, rhs, types)?;
        let native = exact_int_range::native_width(&proof)?;
        (native == width).then_some(native)
    })
}

/// The width a proven `+ - *`/mask tree emits at as plain Rust infix, or
/// `None` when the exact `i128` path keeps the expression. This is the same
/// licence [`generate_exact_binary`] uses, in one place: the proof's own
/// carrier when it equals the range-rule width, otherwise the range-rule width
/// itself when every intermediate lies inside it — `l + 1` proves `[1, 32]`
/// (carrier u8) while typed `i32` (fusion receipts perf-2026-11-04, increment
/// 1: the index step). Every intermediate lies in the interval, the interval
/// lies in the width, so width-wide operators cannot overflow and `fit`'s
/// check is provably never taken. Callers that decide Rust parentheses must
/// use this, not [`native_binary_width`] alone: the width-wide tree is infix
/// Rust, not an atomic exact call.
pub(super) fn native_infix_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    codegen: &crate::module::RustCodegen<'_>,
    types: &TypeTable,
) -> Option<NumericWidth> {
    if let Some(native) = native_binary_width(op, lhs, rhs, result_ty, codegen, types) {
        return Some(native);
    }
    if !matches!(
        op,
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::BitAnd
    ) {
        return None;
    }
    let width = result_ty.and_then(|ty| numerus_integer_width(types, value_ty(types, ty)))?;
    let (min, max) = width.integer_range()?;
    with_prove_env(codegen, |env| {
        exact_int_range::prove_binary_with(Some(env), op, lhs, rhs, types)
    })
    .filter(|proof| {
        proof.intermediates_in_interval && proof.interval.lo >= min && proof.interval.hi <= max
    })
    .map(|_| width)
}

/// [`native_binary_width`] for a unary negation.
pub(super) fn native_neg_width(
    operand: &HirExpression,
    result_ty: Option<TypeId>,
    codegen: &crate::module::RustCodegen<'_>,
    types: &TypeTable,
) -> Option<NumericWidth> {
    let width = result_ty.and_then(|ty| numerus_integer_width(types, value_ty(types, ty)))?;
    with_prove_env(codegen, |env| {
        let proof = exact_int_range::prove_neg_with(Some(env), operand, types)?;
        let native = exact_int_range::native_width(&proof)?;
        (native == width).then_some(native)
    })
}

/// The two integer method twins with no operator: `abs` and `potentia`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExactMethod {
    Absolute,
    Power,
}

/// Whether `receiver.method(args)` is an exact integer `absolutum`/`potentia`.
/// Typecheck gives the call its range type (`|i8|` is `u8`, `xⁿ` its interval,
/// a variable exponent the 64-bit cap); this module computes the exact value in
/// `i128` and converts it to that type, like the operators.
pub(super) fn exact_method(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: &str,
    args: &[radix_hir::HirCallArg],
    result_ty: Option<TypeId>,
) -> Option<ExactMethod> {
    if emitter.policy.in_const_item
        || integer_width(receiver, emitter.types).is_none()
        || !result_ty.is_some_and(|ty| is_bounded_integer(emitter.types, ty))
        || super::big_integer_int::is_inf_expr(emitter, receiver)
    {
        return None;
    }
    let canonical = if method == "__faber_glyph_power:direct" {
        "power"
    } else {
        method
    };
    match (IntrinsicId::from_canonical_key(canonical), args.len()) {
        (Some(IntrinsicId::Abs), 0) => Some(ExactMethod::Absolute),
        (Some(IntrinsicId::Power), 1) => Some(ExactMethod::Power),
        _ => None,
    }
}

/// `|x|` / `xⁿ` computed exactly and converted to the call's range type.
pub(super) fn generate_exact_method(
    emitter: &mut ExprEmitter<'_, '_>,
    kind: ExactMethod,
    receiver: &HirExpression,
    args: &[radix_hir::HirCallArg],
    result_ty: Option<TypeId>,
    direct_trap: bool,
) -> Result<(), CodegenError> {
    let width = width_of(result_ty, emitter.types)?;
    if matches!(kind, ExactMethod::Power)
        && !direct_trap
        && super::call::intrinsics::scalar_arith_is_handled_or_propagating(emitter)
    {
        let target_rust = match width {
            NumericWidth::I8 => "i8",
            NumericWidth::I16 => "i16",
            NumericWidth::I32 => "i32",
            NumericWidth::I64 => "i64",
            NumericWidth::U8 => "u8",
            NumericWidth::U16 => "u16",
            NumericWidth::U32 => "u32",
            NumericWidth::U64 => "u64",
            _ => "i64",
        };
        if emitter.policy.handled_result_label.is_some() {
            emitter.writer.write("match ");
        }
        let base = emitter.codegen.temp_name('b', receiver.id.0);
        let exp = emitter.codegen.temp_name('e', receiver.id.0);
        emitter.writer.write(&format!("{{ let {base}: i128 = "));
        write_exact(emitter, receiver, false)?;
        emitter
            .writer
            .write(&format!(" as i128; let {exp}: i128 = "));
        write_exact(emitter, &args[0].expr, false)?;
        emitter.writer.write(&format!(
            " as i128; if {exp} < 0 {{ Err(\"integer power failed: negative exponent\".to_string()) }} else {{ u32::try_from({exp}).ok().and_then(|e| {base}.checked_pow(e)).and_then(|v| {target_rust}::try_from(v).ok()).ok_or_else(|| \"integer overflow\".to_string()) }} }}"
        ));
        super::call::intrinsics::finish_scalar_arith_outcome(emitter)?;
        return Ok(());
    }
    write_fit(emitter, width, |emitter| match kind {
        ExactMethod::Absolute => {
            emitter
                .writer
                .write(&format!("{}(Some(", helper(&EXACT_INT)?));
            write_exact(emitter, receiver, true)?;
            emitter.writer.write(".abs()))");
            Ok(())
        }
        ExactMethod::Power => {
            emitter.writer.write(&format!("{}(", helper(&EXACT_POW)?));
            write_exact(emitter, receiver, false)?;
            emitter.writer.write(", ");
            write_exact(emitter, &args[0].expr, false)?;
            emitter.writer.write(")");
            Ok(())
        }
    })
}

/// Whether `place ↑`/`↓` is an exact-step store rather than `place += 1`: any
/// integer place whose slot traps (`int`, `int<W>`) or clamps (`saturating<W>`).
/// The step is exact and lands under the slot's policy, so `int<u8> y ← 255; y ↑`
/// traps instead of wrapping in release builds. (`wrapping<W>` uses the modular
/// path.)
pub(crate) fn is_exact_inc_dec(target: &HirExpression, types: &TypeTable) -> bool {
    step_slot(target, types).is_some_and(|slot| {
        matches!(
            slot,
            Slot::Trapping(_) | Slot::Saturating(_) | Slot::Ranged(..) | Slot::WitnessRanged(..)
        )
    })
}

/// The slot of a `↑`/`↓` place; a `mut`/`ref` parameter place is its payload.
fn step_slot(target: &HirExpression, types: &TypeTable) -> Option<Slot> {
    let ty = target.ty?;
    integer_slot(types.peel_access_marker(ty).1, types)
}

/// The runner's store position for a step on `target`: a named local or field
/// reads "assignment to `name`", an element just "assignment".
fn step_position(emitter: &ExprEmitter<'_, '_>, target: &HirExpression) -> String {
    match &target.kind {
        HirExpressionKind::Path(def_id) => {
            format!("assignment to `{}`", emitter.codegen.resolve_def(*def_id))
        }
        HirExpressionKind::Field(_, field) => {
            format!("assignment to `{}`", emitter.codegen.resolve_symbol(*field))
        }
        HirExpressionKind::NonNull(inner, _) => step_position(emitter, inner),
        _ => "assignment".to_owned(),
    }
}

/// The store text for one exact step on `operand`, the current value as
/// `i128` (`name.get() as i128` for a shared cell, `*place as i128` for a
/// place): a trapping slot stores through the runner helper, a
/// wrapping/saturating slot clamps in `i128` and reduces.
fn step_store(
    emitter: &ExprEmitter<'_, '_>,
    slot: &Slot,
    store_fn: &str,
    cap_fn: &str,
    step: &str,
    at: &str,
    operand: &str,
) -> String {
    // The step is an exact intermediate, so ruling 17a's 64-bit cap applies to
    // it before a saturating slot clamps: `saturating<u64>` at its maximum,
    // stepped up, traps `integer overflow` rather than clamping.
    let capped = format!("{cap_fn}(Some(({operand}) {step} 1))");
    match slot {
        Slot::Trapping(width) => format!(
            "{store_fn}::<{}>(({operand}) {step} 1, {at})",
            crate::types::numeric_carrier_rust_type(*width)
        ),
        Slot::Wrapping(width) => {
            // A non-native word reduces at its own 2^K before the native
            // carrier narrows; a native one keeps the existing tree.
            if width.is_non_native_int()
                && let Some((lo, span)) = width.integer_range().map(|(lo, hi)| (lo, hi - lo + 1))
            {
                let reduced = if width.is_unsigned_int() {
                    format!("((({operand}) {step} 1).rem_euclid({span}_i128))")
                } else {
                    format!(
                        "({lo}_i128 + (((({operand}) {step} 1) - {lo}_i128).rem_euclid({span}_i128)))"
                    )
                };
                return format!(
                    "{reduced} as {}",
                    crate::types::numeric_carrier_rust_type(*width)
                );
            }
            let ty = width.rust_type();
            format!(
                "(({operand}) {step} 1).clamp(i128::from({ty}::MIN), i128::from({ty}::MAX)) as {ty}"
            )
        }
        Slot::Saturating(width) => {
            // A non-native word clamps at the width's own K-bit bounds.
            let (min_text, max_text) = match width.integer_range() {
                Some((lo, hi)) if width.is_non_native_int() => {
                    (format!("{lo}_i128"), format!("{hi}_i128"))
                }
                _ => {
                    let ty = width.rust_type();
                    (
                        format!("i128::from({ty}::MIN)"),
                        format!("i128::from({ty}::MAX)"),
                    )
                }
            };
            let ty = crate::types::numeric_carrier_rust_type(*width);
            format!("{capped}.clamp({min_text}, {max_text}) as {ty}")
        }
        Slot::Ranged(policy, width, lo, hi) => {
            let value = if *policy == radix_types::IntPolicy::Saturating {
                capped
            } else {
                format!("({operand}) {step} 1")
            };
            ranged_store_text(*policy, *width, (*lo, *hi), &value, at, "\"\"")
        }
        Slot::WitnessRanged(policy, width, lo, hi) => {
            let value = if *policy == radix_types::IntPolicy::Saturating {
                capped
            } else {
                format!("({operand}) {step} 1")
            };
            match (
                witness_bound_text(emitter, *lo),
                witness_bound_text(emitter, *hi),
            ) {
                (Some(lo), Some(hi)) => {
                    witness_ranged_store_text(*policy, *width, &lo, &hi, &value, at, "\"\"")
                }
                // An end with no Rust value still refuses by name rather than
                // storing without its check.
                _ => "panic!(\"witness-ended step store has no Rust range end\")".to_owned(),
            }
        }
    }
}

/// `place ↑` / `↓` on an exact-step place: the place evaluates
/// once (one `get_mut`), and the element steps by one exactly, then lands under
/// the slot's policy — a trapping slot traps with the runner's assignment text,
/// a saturating slot clamps.
pub(super) fn generate_exact_inc_dec(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    increment: bool,
) -> Result<(), CodegenError> {
    let Some(slot) = step_slot(target, emitter.types) else {
        return Err(CodegenError {
            message: "increment target is not an integer slot".to_owned(),
            args: Vec::new(),
        });
    };
    if matches!(slot, Slot::Trapping(width) if width.is_unbounded()) {
        return super::big_integer_int::generate_inc_dec(emitter, target, increment);
    }
    let at = format!("{:?}", step_position(emitter, target));
    if let Slot::Trapping(width) = slot
        && let Some(bits @ (256 | 512)) = width.int_bit_width()
    {
        let HirExpressionKind::Path(def) = target.kind else {
            return Err(wide_precision_error(width));
        };
        if emitter.codegen.shared_capture(def).is_some() || !emitter.is_wide_local_path(target) {
            return Err(wide_precision_error(width));
        }
        emitter.wide_local_path(target)?;
        emitter.writer.write(" = ");
        emitter.wide_local_path(target)?;
        let limbs = usize::from(bits) / 64 + 1;
        let operation = if increment { "add_i128" } else { "sub_i128" };
        emitter
            .writer
            .write(&format!(".widen::<{limbs}>().{operation}(1)"));
        let method = match (width.is_signed_int(), width.int_bit_width()) {
            (true, Some(256)) => "store_i256",
            (false, Some(256)) => "store_u256",
            (true, Some(512)) => "store_i512",
            (false, Some(512)) => "store_u512",
            _ => return Err(wide_precision_error(width)),
        };
        emitter.writer.write(&format!(".{method}({at}, \"\")"));
        return Ok(());
    }
    let width = match &slot {
        Slot::Trapping(width)
        | Slot::Wrapping(width)
        | Slot::Saturating(width)
        | Slot::Ranged(_, width, ..)
        | Slot::WitnessRanged(_, width, ..) => *width,
    };
    if width.is_over_128_int() {
        return Err(wide_precision_error(width));
    }
    let step = if increment { "+" } else { "-" };
    // A step is an assignment store with no inferred-slot note.
    let store_fn = store_helper(&EXACT_STORE, &step_site())?;
    let cap_fn = helper(&EXACT_INT)?;
    if let HirExpressionKind::Path(def_id) = &target.kind
        && emitter
            .codegen
            .shared_capture(*def_id)
            .is_some_and(|kind| kind == crate::module::SharedCellKind::Cell)
    {
        // A shared `Rc<Cell<T>>` capture is not a place: read, step exactly,
        // and store through the cell.
        let name = emitter.codegen.resolve_def(*def_id).to_owned();
        let store = step_store(
            emitter,
            &slot,
            &store_fn,
            &cap_fn,
            step,
            &at,
            &format!("{name}.get() as i128"),
        );
        emitter.writer.write(&format!("{name}.set({store})"));
        return Ok(());
    }
    super::ops::write_modular_mutation(
        emitter,
        target,
        |_| Ok(()),
        |emitter, value| {
            let stepped = step_store(
                emitter,
                &slot,
                &store_fn,
                &cap_fn,
                step,
                &at,
                &format!("*{value} as i128"),
            );
            emitter.writer.write(&stepped);
            Ok(())
        },
    )
}

/// The policy family and width of an integer slot type.
enum Slot {
    Trapping(NumericWidth),
    Wrapping(NumericWidth),
    Saturating(NumericWidth),
    /// A ranged cell `policy<W, lo‥hi>`: policy, width and the inclusive range
    /// the store applies (need d5d00916).
    Ranged(radix_types::IntPolicy, NumericWidth, i128, i128),
    /// A ranged cell whose inclusive ends are run-time size witnesses: policy,
    /// width and the two index terms the store reads as values.
    WitnessRanged(
        radix_types::IntPolicy,
        NumericWidth,
        radix_types::IndexId,
        radix_types::IndexId,
    ),
}

/// Whether a type is a `wrapping` or `saturating` integer word, a ranged one
/// included.
pub(super) fn is_word_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt {
                policy: radix_types::IntPolicy::Wrapping | radix_types::IntPolicy::Saturating,
                ..
            }
    )
}

/// Render one inclusive end of a witness-ended range as a Rust `i128` value.
pub(super) fn witness_bound_text(
    emitter: &ExprEmitter<'_, '_>,
    index: radix_types::IndexId,
) -> Option<String> {
    fn dimension(
        emitter: &ExprEmitter<'_, '_>,
        index: radix_types::IndexId,
        depth: usize,
    ) -> Option<String> {
        if depth > 64 {
            return None;
        }
        Some(match emitter.types.get_index(index) {
            radix_types::IndexExpr::Literal(value) => format!("{value}_i128"),
            radix_types::IndexExpr::Param(param) => format!(
                "i128::from(i64::try_from({}).expect(\"size witness fits i64\"))",
                emitter.codegen.resolve_symbol(*param)
            ),
            radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(def)) => {
                format!("i128::from({})", emitter.codegen.resolve_def(*def))
            }
            radix_types::IndexExpr::Affine { base, offset } => format!(
                "(({}) + ({offset}_i128))",
                dimension(emitter, *base, depth + 1)?
            ),
            radix_types::IndexExpr::Add { lhs, rhs } => format!(
                "(({}) + ({}))",
                dimension(emitter, *lhs, depth + 1)?,
                dimension(emitter, *rhs, depth + 1)?
            ),
            radix_types::IndexExpr::Subtract { lhs, rhs } => format!(
                "(({}) - ({}))",
                dimension(emitter, *lhs, depth + 1)?,
                dimension(emitter, *rhs, depth + 1)?
            ),
            radix_types::IndexExpr::Divide { numerator, divisor } => format!(
                "(({}) / ({divisor}_i128))",
                dimension(emitter, *numerator, depth + 1)?
            ),
            _ => return None,
        })
    }
    dimension(emitter, index, 0)
}

/// The Rust expression storing the `i128` expression `value` into a witness-ended
/// ranged cell. `at` and `inferred` are already quoted Rust string literals.
pub(in crate::expr) fn witness_ranged_store_text(
    policy: radix_types::IntPolicy,
    width: NumericWidth,
    lo: &str,
    hi: &str,
    value: &str,
    at: &str,
    inferred: &str,
) -> String {
    let ty = crate::types::numeric_carrier_rust_type(width);
    // The trap text names the slot's own width spelling; the cast rides the
    // native register carrier when the width has none of its own.
    let name = format!(
        "{:?}",
        format!("{}<{}, witness range>", policy.word(), width.faber_marker())
    );
    let fail = super::trap_form::fail_open();
    let note = if width.is_unsigned_int() {
        "\" (a negative value cannot be stored in an unsigned slot)\""
    } else {
        "\"\""
    };
    let failure = format!(
        "{fail}format_args!(\"{{}} does not fit in `{{}}` ({{}}){{}}{{}}\", __v, {name}, {at}, {inferred}, \
         if __v < 0 {{ {note} }} else {{ \"\" }}))"
    );
    let width_bounds = width.integer_range().map_or(String::new(), |(wlo, whi)| {
        format!("let __lo = __lo.max({wlo}_i128); let __hi = __hi.min({whi}_i128); ")
    });
    let empty = format!("if __hi < __lo {{ {failure} }}");
    match policy {
        radix_types::IntPolicy::Trapping => format!(
            "(|__lo: i128, __hi: i128, __v: i128| -> {ty} {{ {width_bounds}if __hi < __lo || __v < __lo || __v > __hi {{ {failure} }} __v as {ty} }})({lo}, {hi}, {value})"
        ),
        radix_types::IntPolicy::Wrapping => format!(
            "(|__lo: i128, __hi: i128, __v: i128| -> {ty} {{ {width_bounds}{empty} \
             (__lo + ((__v - __lo).rem_euclid(__hi - __lo + 1))) as {ty} }})({lo}, {hi}, {value})"
        ),
        radix_types::IntPolicy::Saturating => format!(
            "(|__lo: i128, __hi: i128, __v: i128| -> {ty} {{ {width_bounds}{empty} \
             (__v.clamp(__lo, __hi) as {ty}) }})({lo}, {hi}, {value})"
        ),
    }
}

/// The Rust expression storing the `i128` expression `value` into a ranged
/// cell. `at` and `inferred` are already quoted Rust string literals. A
/// trapping cell panics with the runner's store text naming the range.
fn ranged_store_text(
    policy: radix_types::IntPolicy,
    width: NumericWidth,
    (lo, hi): (i128, i128),
    value: &str,
    at: &str,
    inferred: &str,
) -> String {
    let ty = crate::types::numeric_carrier_rust_type(width);
    match policy {
        radix_types::IntPolicy::Trapping => {
            // The trap text names the slot's own width spelling; the cast
            // rides the native register carrier when the width has none of
            // its own.
            let failure = ranged_store_failure_text(width, lo, hi, "__v", "__v < 0", at, inferred);
            format!(
                "(|__v: i128| -> {ty} {{ if __v < {lo}_i128 || __v > {hi}_i128 {{ {failure} }} __v as {ty} }})({value})"
            )
        }
        radix_types::IntPolicy::Wrapping => format!(
            "({lo}_i128 + (({value}) - {lo}_i128).rem_euclid({}_i128)) as {ty}",
            hi - lo + 1
        ),
        radix_types::IntPolicy::Saturating => {
            format!("(({value}).clamp({lo}_i128, {hi}_i128) as {ty})")
        }
    }
}

fn ranged_store_failure_text(
    width: NumericWidth,
    lo: i128,
    hi: i128,
    value: &str,
    negative: &str,
    at: &str,
    inferred: &str,
) -> String {
    // A range that is the width's whole range is the plain width marker
    // (`u6`, not `trapping<u6, 0‥64>`); a non-native width reaches this row
    // with exactly its own full range.
    let name = if width.integer_range() == Some((lo, hi)) {
        format!("{:?}", width.faber_marker())
    } else {
        format!(
            "{:?}",
            format!("trapping<{}, {lo}‥{}>", width.faber_marker(), hi + 1)
        )
    };
    let note = if width.is_unsigned_int() {
        "\" (a negative value cannot be stored in an unsigned slot)\""
    } else {
        "\"\""
    };
    format!(
        "{}format_args!(\"{{}} does not fit in `{{}}` ({{}}){{}}{{}}\", {value}, {name}, {at}, {inferred}, if {negative} {{ {note} }} else {{ \"\" }}))",
        super::trap_form::fail_open()
    )
}

fn integer_slot(target: TypeId, types: &TypeTable) -> Option<Slot> {
    // A ranged cell is checked before its width: the width alone would be the
    // plain slot of the same width.
    if let Some((policy, width, lo, hi)) = types.witness_ranged_parts(target) {
        return Some(Slot::WitnessRanged(policy, width, lo, hi));
    }
    if let Some((policy, width, lo, hi)) = types.ranged_int_parts(target) {
        return Some(Slot::Ranged(policy, width, lo, hi));
    }
    if let Some(width) = numerus_integer_width(types, target) {
        // A non-native width rides its native register carrier, whose range
        // is wider than the width's own: the exact K-bit boundary conditions
        // apply at the store, so the plain slot carries the width's own
        // trapping range and narrows onto the carrier once at the end.
        if width.is_non_native_int() {
            let (lo, hi) = width.integer_range()?;
            return Some(Slot::Ranged(
                radix_types::IntPolicy::Trapping,
                width,
                lo,
                hi,
            ));
        }
        return Some(Slot::Trapping(width));
    }
    match type_from_id(target, types) {
        Type::ModularWord(width) => Some(Slot::Wrapping(width)),
        Type::SaturatingWord(width) => Some(Slot::Saturating(width)),
        _ => None,
    }
}

/// Whether a value of this expression's type is an integer carrier the exact
/// store can read (`int`, `int<W>`, or a word).
pub(super) fn is_integer_value(expr: &HirExpression, types: &TypeTable) -> bool {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) && expr.ty.is_none() {
        return true;
    }
    expr.ty.is_some_and(|ty| {
        numerus_integer_width(types, ty).is_some()
            || types.witness_ranged_parts(ty).is_some()
            || is_word_type(&type_from_id(ty, types))
    })
}

/// Whether an implicit store node is an integer store this module emits.
pub(super) fn store_applies(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    !emitter.policy.in_const_item
        && ((integer_slot(target, emitter.types).is_some()
            && is_integer_value(source, emitter.types))
            || (matches!(source.kind, HirExpressionKind::Reduction { .. })
                && source
                    .ty
                    .and_then(|ty| crate::type_shape::optional_value_type(ty, emitter.types))
                    .is_some()
                && crate::type_shape::optional_value_type(target, emitter.types).is_some_and(
                    |ty| matches!(integer_slot(ty, emitter.types), Some(Slot::Trapping(_))),
                )))
}

/// Whether `expr` is the exact-integer emitter's implicit store node. Its own
/// emission lands the exact value at the destination's width already, so a
/// caller that casts the result again re-resolves the slot through the binding
/// table. That table holds one type per source local, so a generic body emitted
/// at two widths can read a sibling instance's width.
pub(super) fn is_implicit_store_node(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Conversion {
        route: None,
        source,
        target: super::HirConversionTarget::Type(target),
        implicit: Some(_),
        ..
    } = &expr.kind
    else {
        return false;
    };
    store_applies(emitter, source, *target)
}

/// Whether an implicit store node lands a float (or an untyped numeric
/// literal) in a checked float cell: an unranged `trapping` or `saturating`
/// cell or any ranged float cell (`trapping` or `saturating`, #509).
pub(super) fn float_store_applies(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    !emitter.policy.in_const_item
        && (crate::float_cell::trapping_float_cell(emitter.types, target).is_some()
            || crate::float_cell::saturating_float_cell(emitter.types, target).is_some()
            || crate::float_cell::ranged_float_cell(emitter.types, target).is_some())
        && (is_float_operand(source, emitter.types)
            || (source.ty.is_none()
                && matches!(
                    source.kind,
                    HirExpressionKind::Literal(
                        HirLiteral::Int(_)
                            | HirLiteral::Infinity
                            | HirLiteral::NaN
                            | HirLiteral::Float(_)
                            | HirLiteral::FloatText { .. },
                    )
                )))
}

/// The implicit float store node: converts the value to the cell's width, then
/// applies the cell's check inline (no prelude helper).
///
/// - Unranged `trapping<W>`: a non-finite result traps naming value, width and
///   slot (`inf does not fit in `f32` (declaration of `u`)`).
/// - Ranged `trapping<W, lo…hi>` / `‥`: `!(v >= lo && v <=/< hi)` traps with
///   `ranged_float_display` (NaN fails both ordered comparisons, so it traps too).
/// - Ranged `saturating<W, lo…hi>` / `‥`: NaN traps with `ranged_float_display`;
///   otherwise clamps to `[lo, hi']` using explicit IEEE `<`/`>` to preserve `-0.0`.
pub(super) fn generate_float_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
) -> Result<(), CodegenError> {
    if let Some((policy, width, lo, hi, hi_inclusive)) =
        crate::float_cell::ranged_float_cell(emitter.types, target)
    {
        let ty = width.rust_type();
        let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
        let tail = format!(
            "{:?}",
            format!(
                " does not fit in `{display}` ({})",
                store_position(emitter, site)
            )
        );
        let cell = emitter.codegen.scratch(Scratch::Cell);
        let lo_expr = crate::float_cell::float_bits_expr(width, lo);
        let fail = super::trap_form::fail_open();
        emitter.writer.write(&format!("{{ let {cell} = ("));
        emitter.expr(source)?;
        match policy {
            radix_types::FloatPolicy::Trapping => {
                let hi_expr = crate::float_cell::float_bits_expr(width, hi);
                let hi_op = if hi_inclusive { "<=" } else { "<" };
                emitter.writer.write(&format!(
                    ") as {ty}; if !({cell} >= {lo_expr} && {cell} {hi_op} {hi_expr}) {{ {fail}format_args!(\"{{}}{{}}\", {cell}, {tail})); }} {cell} }}"
                ));
            }
            radix_types::FloatPolicy::Saturating => {
                let hi_clamp =
                    crate::float_cell::ranged_float_clamp_upper_expr(width, hi, hi_inclusive);
                emitter.writer.write(&format!(
                    ") as {ty}; if {cell}.is_nan() {{ {fail}format_args!(\"{{}}{{}}\", {cell}, {tail})); }} else if {cell} < {lo_expr} {{ {lo_expr} }} else if {cell} > {hi_clamp} {{ {hi_clamp} }} else {{ {cell} }} }}"
                ));
            }
        }
        return Ok(());
    }
    if let Some(width) = crate::float_cell::saturating_float_cell(emitter.types, target) {
        let ty = width.rust_type();
        let display = format!("saturating<{}>", width.faber_spelling("float"));
        let tail = format!(
            "{:?}",
            format!(
                " does not fit in `{display}` ({})",
                store_position(emitter, site)
            )
        );
        let cell = emitter.codegen.scratch(Scratch::Cell);
        let (lo_expr, hi_expr) = crate::float_cell::unranged_saturating_bounds(width);
        let fail = super::trap_form::fail_open();
        emitter.writer.write(&format!("{{ let {cell} = ("));
        emitter.expr(source)?;
        emitter.writer.write(&format!(
            ") as {ty}; if {cell}.is_nan() {{ {fail}format_args!(\"{{}}{{}}\", {cell}, {tail})); }} else if {cell} < {lo_expr} {{ {lo_expr} }} else if {cell} > {hi_expr} {{ {hi_expr} }} else {{ {cell} }} }}"
        ));
        return Ok(());
    }
    let width = crate::float_cell::trapping_float_cell(emitter.types, target).ok_or_else(|| {
        CodegenError {
            message: "implicit store target is not a checked float cell".to_owned(),
            args: Vec::new(),
        }
    })?;
    let ty = width.rust_type();
    let tail = format!(
        "{:?}",
        format!(
            " does not fit in `{ty}` ({})",
            store_position(emitter, site)
        )
    );
    let cell = emitter.codegen.scratch(Scratch::Cell);
    emitter.writer.write(&format!("{{ let {cell} = ("));
    emitter.expr(source)?;
    emitter.writer.write(&format!(
        ") as {ty}; if !{cell}.is_finite() {{ {}format_args!(\"{{}}{{}}\", {cell}, {tail})); }} {cell} }}",
        super::trap_form::fail_open()
    ));
    Ok(())
}

fn store_position(emitter: &ExprEmitter<'_, '_>, site: &HirStoreSite) -> String {
    let slot = site
        .slot
        .map(|slot| emitter.codegen.resolve_symbol(slot).to_owned());
    match (site.kind, slot) {
        (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
        (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
        (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
        (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
        (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
        (kind, _) => store_kind_phrase(kind).to_owned(),
    }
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

/// The note the runner appends for an inferred slot type.
fn inferred_note(
    emitter: &ExprEmitter<'_, '_>,
    site: &HirStoreSite,
    width: NumericWidth,
) -> String {
    let Some(origin) = site.inferred_origin() else {
        return String::new();
    };
    let ty = width.faber_marker();
    let name = site.slot.map_or_else(
        || "the slot".to_owned(),
        |slot| emitter.codegen.resolve_symbol(slot).to_owned(),
    );
    format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
}

/// Whether an implicit store node lands a decimal value in a `d64` slot.
pub(super) fn decimal_store_applies(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    !emitter.policy.in_const_item
        && super::decimal::is_decimal(emitter, source)
        && effective_width(emitter.types, target).is_some_and(NumericWidth::is_decimal)
}

/// An implicit decimal store node: the exact value of `source` rounds
/// half-even to scale 8 and traps outside the `d64` carrier (D11.7).
pub(super) fn generate_decimal_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
) -> Result<(), CodegenError> {
    let width = effective_width(emitter.types, target).unwrap_or(NumericWidth::D64);
    let at = store_position(emitter, site);
    let inferred = inferred_note(emitter, site, width);
    super::decimal::write_stored(emitter, source, &at, &inferred)
}

/// Whether the source tree contains a plain `wrapping<u64>` value. Follow
/// arithmetic syntax, not calls or conversions that introduce a new value.
fn has_wrapping_u64_origin(expr: &HirExpression, types: &TypeTable) -> bool {
    if expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::ModularWord(NumericWidth::U64)
        )
    }) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) => {
            has_wrapping_u64_origin(lhs, types) || has_wrapping_u64_origin(rhs, types)
        }
        HirExpressionKind::Unary(_, operand) => has_wrapping_u64_origin(operand, types),
        _ => false,
    }
}

/// Only exact `u64` operations that commute with reduction may join the
/// wrapping-store tree: the arithmetic and bitwise pair operations, plus the
/// commuting unary wrappers `-` and `∼` that forward their operand into the
/// ring. Policy-typed nodes retain their own semantics; division, remainder
/// and shifts are terminal leaves, so their inputs and shift counts are never
/// reduced under the enclosing store.
fn is_wrapping_u64_store_binary(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
        )
    }) && matches!(
        expr.kind,
        HirExpressionKind::Binary(
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::BitAnd
                | HirBinOp::BitOr
                | HirBinOp::BitXor,
            ..
        ) | HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, _)
    )
}

/// Reduction commutes with the admitted operations, so evaluating them in
/// the word carrier gives the same stored bits without a cap-checked exact
/// intermediate. Leaves still compute exactly before entering the ring.
fn write_wrapping_u64_store_tree(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Unary(HirUnOp::Neg, operand) = &expr.kind
        && is_wrapping_u64_store_binary(expr, emitter.types)
    {
        emitter.writer.write("u64::wrapping_neg(");
        write_wrapping_u64_store_tree(emitter, operand)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::Unary(HirUnOp::BitNot, operand) = &expr.kind
        && is_wrapping_u64_store_binary(expr, emitter.types)
    {
        emitter.writer.write("(!");
        write_wrapping_u64_store_tree(emitter, operand)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
        && is_wrapping_u64_store_binary(expr, emitter.types)
    {
        let method = match op {
            HirBinOp::Add => Some("wrapping_add"),
            HirBinOp::Sub => Some("wrapping_sub"),
            HirBinOp::Mul => Some("wrapping_mul"),
            _ => None,
        };
        if let Some(method) = method {
            emitter.writer.write(&format!("u64::{method}("));
            write_wrapping_u64_store_tree(emitter, lhs)?;
            emitter.writer.write(", ");
            write_wrapping_u64_store_tree(emitter, rhs)?;
            emitter.writer.write(")");
        } else {
            emitter.writer.write("(");
            write_wrapping_u64_store_tree(emitter, lhs)?;
            emitter.writer.write(" ");
            emitter.writer.write(super::ops::binop_to_rust(*op)?);
            emitter.writer.write(" ");
            write_wrapping_u64_store_tree(emitter, rhs)?;
            emitter.writer.write(")");
        }
        return Ok(());
    }
    emitter.writer.write("(");
    write_exact(emitter, expr, false)?;
    emitter.writer.write(" as u64)");
    Ok(())
}

// A wide wrapping store must not bypass the cap on a wrapping-origin
// intermediate which the destination cannot reduce itself.
fn contains_wrapping_u64(expr: &HirExpression, types: &TypeTable) -> bool {
    struct Finder<'a> {
        types: &'a TypeTable,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for Finder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.found |= expr.ty.is_some_and(|ty| {
                matches!(
                    type_from_id(ty, self.types),
                    Type::ModularWord(NumericWidth::U64)
                )
            });
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        types,
        found: false,
    };
    radix_hir::visit::HirVisitor::visit_expr(&mut finder, expr);
    finder.found
}

/// Write the value of a `wrapping<W>` store: an admitted commutative tree
/// reduces at the destination width, and every other node is read exactly and
/// narrowed by the store's own policy. The caller owns
/// [`ExprEmitter::in_wrapping_store_value`].
fn write_wrapping_store_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    if width == NumericWidth::U64
        && has_wrapping_u64_origin(source, emitter.types)
        && is_wrapping_u64_store_binary(source, emitter.types)
        && native_carrier_width(emitter, source).is_some()
    {
        return write_wrapping_u64_store_tree(emitter, source);
    }
    // A wrapping store of width ≤64 whose value is an exact ring tree
    // reduces at each step. Leaves evaluate in their own native carriers
    // (an unsigned 128-bit leaf stays `u128`); ring intermediates stay
    // `u128`. Reduction mod 2^W commutes with `+ − * & | ^`, so a missing
    // language-cap proof does not force the magnus/refusal path.
    if is_wrapping_store_tree(source, emitter.types)
        && width.int_bit_width().is_some_and(|bits| bits <= 64)
        && (native_carrier_width(emitter, source).is_some()
            || wrapping_store_ring_admits_native_leaves(emitter, source))
    {
        return write_wrapping_store_ring_store(emitter, source, width);
    }
    // Non-ring wide expressions must be evaluated exactly before reducing
    // at the destination width (division in particular does not commute).
    if needs_magnus_tree(emitter, source) {
        if contains_wrapping_u64(source, emitter.types) {
            return Err(wide_precision_error(width));
        }
        let Some(limbs) = fixed_tree_limbs(emitter, source, width)? else {
            return Err(wide_precision_error(width));
        };
        let Some(bits) = width.int_bit_width() else {
            return Err(wide_precision_error(width));
        };
        emitter.writer.write("(");
        write_fixed_tree(emitter, source, width, limbs)?;
        let conversion = if width.is_unsigned_int() {
            format!("wrap_u128({bits})")
        } else {
            format!("wrap_i128({bits})")
        };
        emitter.writer.write(&format!(
            ".{conversion} as {})",
            crate::types::numeric_carrier_rust_type(width)
        ));
        return Ok(());
    }
    // A native `as` cast truncates two's-complement bits, which is
    // reduction mod 2^W. A non-native width reduces at its own 2^K
    // first (signed widths wrap into the width's own two's-complement
    // range), then narrows onto the native register carrier.
    if width.is_non_native_int()
        && let Some((lo, span)) = width.integer_range().map(|(lo, hi)| (lo, hi - lo + 1))
    {
        // Unsigned: `((SRC).rem_euclid(2^K) as u8`. Signed: the
        // reduced value shifts into the width's own two's-complement
        // range: `(((SRC).rem_euclid(2^K) + (lo)) as i8`.
        if width.is_unsigned_int() {
            emitter.writer.write("((");
            write_exact(emitter, source, true)?;
            emitter.writer.write(").rem_euclid(");
            emitter.writer.write(&format!("{span}_i128) as "));
        } else {
            // Two's-complement reduction: reduce the exact value
            // around the width's own range bottom, so the pattern
            // reinterprets as the width's signed value.
            emitter.writer.write(&format!("(({lo}_i128 + ("));
            write_exact(emitter, source, true)?;
            emitter
                .writer
                .write(&format!(" - {lo}_i128).rem_euclid({span}_i128)) as "));
        }
        emitter
            .writer
            .write(crate::types::numeric_carrier_rust_type(width));
        emitter.writer.write(")");
        return Ok(());
    }
    emitter.writer.write("(");
    write_exact(emitter, source, true)?;
    emitter.writer.write(" as ");
    emitter.writer.write(width.rust_type());
    emitter.writer.write(")");
    Ok(())
}

/// Whether a node of a wrapping store's value tree is an exact operation:
/// an arithmetic shape whose own type is an exact integer (`int`, `int<W>`,
/// `inf`, a trapping range). A policy-typed operation — a `wrapping<u8>`
/// or `saturating<u8>` addition, a wrapping or saturating range — wraps or
/// clamps at its own width, and that policy does not commute with
/// reduction modulo the destination span, so such a node never joins the
/// ring. An untyped node proves nothing and stays a leaf too.
fn is_exact_ring_operation(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty
        .is_some_and(|ty| numerus_integer_width(types, value_ty(types, ty)).is_some())
}

/// Whether a wrapping store's value is a ring tree: the root is an exact
/// operation that commutes with reduction modulo the destination width
/// (`+ - *`, the bitwise trio, or the commuting unary wrappers `-` and `∼`;
/// grouping parentheses are the tree's own structure). Interior nodes
/// recurse under the same rule; every other node — a plain operand, a call,
/// a non-commuting division or shift, a policy-typed wrapping or saturating
/// operation — is a leaf whose own value reduces once on entry.
fn is_wrapping_store_tree(expr: &HirExpression, types: &TypeTable) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Binary(
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::BitAnd
                | HirBinOp::BitOr
                | HirBinOp::BitXor,
            ..
        ) | HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, _)
    ) && is_exact_ring_operation(expr, types)
}

/// Writes the store ring: the tree with every step reduced modulo the
/// destination width's span 2^K, after proving every exact intermediate
/// fits the cap. Each step's ring values are below 2^K ≤ 2^64, so a
/// `u128` step (`(a + b) % span`, `(a * b) % span`, `a + span - b`) cannot
/// overflow; the bitwise trio of reduced values is already reduced. Every
/// node that rides the ring is an exact operation; a leaf — including a
/// policy-typed wrapping or saturating node, which keeps its own wrap or
/// clamp — still computes with its own semantics and reduces once on
/// entry.
fn write_wrapping_store_ring(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    let Some((lo, hi)) = width.integer_range() else {
        return Err(CodegenError {
            message: "wrapping store ring expected a bounded integer width".to_owned(),
            args: Vec::new(),
        });
    };
    let span = hi - lo + 1;
    let span_text = format!("{span}_u128");
    // Only exact operations ride the ring: a policy-typed wrapping or
    // saturating node keeps its own semantics and falls to the leaf arm,
    // where its own value reduces once on entry.
    let joins_ring = is_exact_ring_operation(expr, emitter.types);
    match &expr.kind {
        HirExpressionKind::Binary(
            op @ (HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor),
            lhs,
            rhs,
        ) if joins_ring => {
            emitter.writer.write("((");
            write_wrapping_store_ring(emitter, lhs, width)?;
            match op {
                HirBinOp::Add => emitter.writer.write(") + ("),
                HirBinOp::Sub => emitter.writer.write(&format!(") + {span_text} - (")),
                HirBinOp::Mul => emitter.writer.write(") * ("),
                HirBinOp::BitAnd => emitter.writer.write(") & ("),
                HirBinOp::BitOr => emitter.writer.write(") | ("),
                HirBinOp::BitXor => emitter.writer.write(") ^ ("),
                _ => {
                    return Err(CodegenError {
                        message: "a non-commuting operator reached the wrapping store ring"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
            }
            write_wrapping_store_ring(emitter, rhs, width)?;
            if matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul) {
                emitter.writer.write(&format!(")) % {span_text}"));
            } else {
                emitter.writer.write("))");
            }
            Ok(())
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) if joins_ring => {
            emitter.writer.write(&format!("({span_text} - ("));
            write_wrapping_store_ring(emitter, operand, width)?;
            emitter.writer.write(&format!(")) % {span_text}"));
            Ok(())
        }
        HirExpressionKind::Unary(HirUnOp::BitNot, operand) if joins_ring => {
            emitter.writer.write("((");
            write_wrapping_store_ring(emitter, operand, width)?;
            emitter.writer.write(&format!(") ^ {}_u128)", span - 1));
            Ok(())
        }
        _ => {
            // An unsigned 128-bit leaf cannot convert through `i128` without
            // losing its high bit: evaluate in `u128` and reduce there.
            if unsigned_native_leaf(emitter, expr)
                || integer_width(expr, emitter.types)
                    .is_some_and(|w| w.is_unsigned_int() && w.int_bit_width() == Some(128))
            {
                emitter.writer.write("((");
                write_unsigned_native_leaf(emitter, expr)?;
                emitter.writer.write(&format!(").rem_euclid({span}_u128))"));
                return Ok(());
            }
            emitter.writer.write("((");
            write_exact(emitter, expr, true)?;
            emitter
                .writer
                .write(&format!(").rem_euclid({span}_i128) as u128)"));
            Ok(())
        }
    }
}

/// Whether every leaf of a wrapping-store ring tree can evaluate in a native
/// carrier without the language-cap `i128` proof the ordinary exact path needs.
fn wrapping_store_ring_admits_native_leaves(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor,
            lhs,
            rhs,
        ) if is_exact_ring_operation(expr, emitter.types) => {
            wrapping_store_ring_admits_native_leaves(emitter, lhs)
                && wrapping_store_ring_admits_native_leaves(emitter, rhs)
        }
        HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, operand)
            if is_exact_ring_operation(expr, emitter.types) =>
        {
            wrapping_store_ring_admits_native_leaves(emitter, operand)
        }
        _ => {
            unsigned_native_leaf(emitter, expr)
                || integer_width(expr, emitter.types).is_some_and(|w| {
                    w.int_bit_width().is_some_and(|bits| bits <= 128)
                        && (w.is_unsigned_int()
                            || native_carrier_width(emitter, expr).is_some()
                            || with_prove_env(emitter.codegen, |env| {
                                exact_int_range::prove_with(Some(env), expr, emitter.types)
                                    .is_some()
                            }))
                })
                || matches!(
                    expr.kind,
                    HirExpressionKind::Literal(_)
                        | HirExpressionKind::Path(_)
                        | HirExpressionKind::Call(..)
                        | HirExpressionKind::MethodCall(..)
                        | HirExpressionKind::Field(..)
                        | HirExpressionKind::Index(..)
                        | HirExpressionKind::Conversion { .. }
                        | HirExpressionKind::ShapedConversion(..)
                )
        }
    }
}

/// Write a leaf as a `u128` value without an `i128` detour.
fn write_unsigned_native_leaf(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("(");
    let parenthesize =
        super::ops::rust_as_operand_needs_parens(expr, emitter.types, emitter.codegen);
    if parenthesize {
        emitter.writer.write("(");
    }
    write_narrowed_binary_operand(emitter, expr)?;
    if parenthesize {
        emitter.writer.write(")");
    }
    emitter.writer.write(" as u128)");
    Ok(())
}

/// The store ring's reduced `u128` reinterprets as the width's own
/// two's-complement bits: an unsigned width narrows directly, a signed width
/// shifts the ring onto the width's range bottom first.
fn write_wrapping_store_ring_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    let carrier = crate::types::numeric_carrier_rust_type(width);
    if width.is_unsigned_int() {
        emitter.writer.write("((");
        write_wrapping_store_ring(emitter, source, width)?;
        emitter.writer.write(&format!(") as {carrier})"));
        return Ok(());
    }
    let Some((lo, hi)) = width.integer_range() else {
        return Err(CodegenError {
            message: "wrapping store ring expected a bounded integer width".to_owned(),
            args: Vec::new(),
        });
    };
    // Sign extension through the same reduction the exact store uses: the
    // reduced ring value moves onto the width's own range bottom.
    let half = (hi - lo + 1) / 2;
    let span = hi - lo + 1;
    emitter.writer.write(&format!("(({half}_i128 + ("));
    write_wrapping_store_ring(emitter, source, width)?;
    emitter.writer.write(&format!(
        ") as i128) % {span}_i128 - {half}_i128) as {carrier}"
    ));
    Ok(())
}

/// The proof that elides a trapping store's check: the source's proven
/// interval lies inside the cell `[lo, hi]` and inside the cell width's own
/// range, so the bare `as W` narrowing is exact and the check is provably
/// never taken. `None` (unknown, or a too-wide interval) keeps today's
/// checked emission byte-for-byte.
fn proven_fitting_store(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: NumericWidth,
    lo: i128,
    hi: i128,
) -> Option<exact_int_range::RangeProof> {
    let (min, max) = width.integer_range()?;
    let proof = with_prove_env(emitter.codegen, |env| {
        exact_int_range::prove_with(Some(env), source, emitter.types)
    })?;
    // The width intersection guards a malformed cell whose declared range
    // leaves its own width: the narrowed store stays exact.
    (proof.interval.lo >= lo.max(min) && proof.interval.hi <= hi.min(max)).then_some(proof)
}

/// The bare narrowed store for a proven-fitting value. When the proof has a
/// native envelope carrier (64 bits or less, inside the ruling-17a cap) and
/// the cell holds the value envelope, the whole tree computes natively in the
/// cell's own width — always so when the intermediate fact holds (the envelope
/// is then the interval the store check proved the cell holds), and over a
/// strictly positive-divisor `/` `%` even when the intermediates escape the
/// interval. Otherwise a proof with an envelope carrier computes the tree in
/// the carrier and narrows once; a proof without a native carrier (such as an
/// `i128` envelope wider than every ≤64-bit carrier, matching
/// [`native_envelope_fits`]) keeps the exact computation and its cap rules,
/// and only the provably-never-taken store check disappears.
fn write_proven_fitting_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    proof: &exact_int_range::RangeProof,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    if !emitter.policy.in_const_item
        && let Some(carrier) = exact_int_range::native_carrier(proof)
    {
        if let Some(envelope) = proof.envelope
            && let Some((lo, hi)) = width.integer_range()
            && envelope.lo >= lo
            && envelope.hi <= hi
        {
            return write_native_tree(emitter, source, width, 0, false);
        }
        emitter.writer.write("(");
        // A parent rank above every operator rank makes the tree
        // parenthesize its own top level, so the narrowing cast reads the
        // whole tree and not just its rightmost leaf (`a + b - 150` at a
        // `u16` carrier must store as `(a + b - 150_u16) as u8`, since a
        // bare `150_u16 as u8` would fold the cast into the leaf).
        write_native_tree(emitter, source, carrier, u8::MAX, false)?;
        emitter.writer.write(&format!(
            " as {})",
            crate::types::numeric_carrier_rust_type(width)
        ));
        return Ok(());
    }
    emitter.writer.write("(");
    write_exact(emitter, source, true)?;
    emitter.writer.write(&format!(
        " as {})",
        crate::types::numeric_carrier_rust_type(width)
    ));
    Ok(())
}

/// A proven-fitting store may elide its ordinary check. Keep that proof-based
/// elision on the native floor-division fast arm, but retain the checked exact
/// fallback for signed `MIN / -1`, whose result escapes the operand carrier.
fn write_proven_fitting_native_division_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: NumericWidth,
    site: &HirStoreSite,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Binary(op @ (HirBinOp::Div | HirBinOp::Mod), lhs, rhs) = &source.kind
    else {
        return Ok(false);
    };
    let Some(carrier) = division_native_carrier(
        emitter,
        *op,
        lhs,
        rhs,
        emitter.codegen.word_route(source.id),
    ) else {
        return Ok(false);
    };
    write_native_floor_match(
        emitter,
        *op,
        lhs,
        rhs,
        carrier,
        |emitter, quotient| {
            emitter.writer.write(&format!(
                "({quotient} as {})",
                crate::types::numeric_carrier_rust_type(width)
            ));
            Ok(())
        },
        |emitter, left, right| {
            write_trapping_store(emitter, width, site, |emitter| {
                write_exact_binary_values(emitter, *op, left, right)
            })
        },
    )?;
    Ok(true)
}

/// Store one exact value through the ordinary trapping-slot helper, retaining
/// the site text and inferred-slot note on the checked-native fallback.
fn write_trapping_store(
    emitter: &mut ExprEmitter<'_, '_>,
    width: NumericWidth,
    site: &HirStoreSite,
    write_value: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let at = format!("{:?}", store_position(emitter, site));
    let note = inferred_note(emitter, site, width);
    // The inferred-slot note is the rare case: only it names the
    // `store_inferred` row, so the common store carries two arguments.
    let (item, tail) = if note.is_empty() {
        (&EXACT_STORE, at)
    } else {
        (&EXACT_STORE_INFERRED, format!("{at}, {note:?}"))
    };
    emitter.writer.write(&store_helper(item, site)?);
    emitter.writer.write("::<");
    emitter
        .writer
        .write(crate::types::numeric_carrier_rust_type(width));
    emitter.writer.write(">(");
    write_value(emitter)?;
    emitter.writer.write(&format!(", {tail})"));
    Ok(())
}

/// A call-argument store into a witness-ended ranged cell: the raw source and
/// the destination policy, width and inclusive index ends.
pub(super) struct WitnessArgumentStore<'e> {
    pub(super) source: &'e HirExpression,
    pub(super) policy: radix_types::IntPolicy,
    pub(super) width: NumericWidth,
    pub(super) lo: radix_types::IndexId,
    pub(super) hi: radix_types::IndexId,
}

/// The witness-ended argument store `expr` carries, when it is one the call
/// site can stage after its shape checks. An `inf` source stays with the
/// ordinary fail-closed store.
pub(super) fn witness_argument_store<'e>(
    emitter: &ExprEmitter<'_, '_>,
    expr: &'e HirExpression,
) -> Option<WitnessArgumentStore<'e>> {
    let HirExpressionKind::Conversion {
        route: None,
        source,
        target: super::HirConversionTarget::Type(target),
        implicit: Some(site),
        ..
    } = &expr.kind
    else {
        return None;
    };
    if site.kind != HirStoreKind::Argument
        || !is_integer_value(source, emitter.types)
        || super::big_integer_int::is_inf_expr(emitter, source)
    {
        return None;
    }
    let (policy, width, lo, hi) = emitter.types.witness_ranged_parts(*target)?;
    Some(WitnessArgumentStore {
        source,
        policy,
        width,
        lo,
        hi,
    })
}

/// An implicit store node: the exact value of `source` lands in the slot
/// `target` under the slot's policy (ruling 17b).
pub(crate) fn generate_implicit_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
) -> Result<(), CodegenError> {
    // A store site owns its own policy: a call argument, an element or a field
    // reached inside another store's value tree is a plain result of its own,
    // not part of the enclosing wrapping store's exact input.
    let enclosing = std::mem::replace(&mut emitter.in_wrapping_store_value, false);
    let result = write_implicit_store_value(emitter, source, target, site);
    emitter.in_wrapping_store_value = enclosing;
    result
}

fn write_wide_store_suffix(
    emitter: &mut ExprEmitter<'_, '_>,
    width: NumericWidth,
    at: &str,
    inferred: &str,
) {
    let ty = crate::types::numeric_carrier_rust_type(width);
    if width.is_unsigned_int() && width.int_bit_width() == Some(128) {
        emitter
            .writer
            .write(&format!(".store_unsigned::<{ty}>({at}, {inferred})"));
    } else if width.is_wide_int()
        && width.int_bit_width().is_some_and(|bits| bits < 128)
        && let Some((lo, hi)) = width.integer_range()
    {
        emitter.writer.write(&format!(
            ".store_bounded::<{ty}>({lo}_i128, {hi}_i128, {:?}, {}, {at}, {inferred})",
            width.faber_marker(),
            width.is_unsigned_int()
        ));
    } else {
        emitter
            .writer
            .write(&format!(".store::<{ty}>({at}, {inferred})"));
    }
}

/// Emit one store site's value and narrowing under the enclosing emitter
/// state; [`generate_implicit_store`] owns the wrapping-store scope.
fn write_implicit_store_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
) -> Result<(), CodegenError> {
    // Optional extrema keep their exact payload until a value is selected.
    // Map the checked store over Some only; an empty reduction never converts.
    if let Some(payload) = crate::type_shape::optional_value_type(target, emitter.types)
        && let Some(Slot::Trapping(width)) = integer_slot(payload, emitter.types)
    {
        emitter.writer.write("(");
        emitter.expr(source)?;
        emitter.writer.write(").map(|__faber_optional_value| ");
        write_trapping_store(emitter, width, site, |emitter| {
            emitter.writer.write("__faber_optional_value");
            Ok(())
        })?;
        emitter.writer.write(")");
        return Ok(());
    }
    let Some(slot) = integer_slot(target, emitter.types) else {
        return Err(CodegenError {
            message: "implicit store lowering expected an integer slot".to_owned(),
            args: Vec::new(),
        });
    };
    let width = match slot {
        Slot::Trapping(width)
        | Slot::Wrapping(width)
        | Slot::Saturating(width)
        | Slot::Ranged(_, width, ..)
        | Slot::WitnessRanged(_, width, ..) => width,
    };
    if width.is_over_128_int() {
        if matches!(slot, Slot::Trapping(_)) && matches!(width.int_bit_width(), Some(256 | 512)) {
            if matches!(source.kind, HirExpressionKind::Path(_))
                && integer_width(source, emitter.types) == Some(width)
            {
                return emitter.wide_local_path(source);
            }
            let Some(limbs) = fixed_tree_limbs(emitter, source, width)? else {
                return Err(wide_precision_error(width));
            };
            write_fixed_tree(emitter, source, width, limbs)?;
            let at = format!("{:?}", store_position(emitter, site));
            let inferred = format!("{:?}", inferred_note(emitter, site, width));
            let method = match (width.is_signed_int(), width.int_bit_width()) {
                (true, Some(256)) => "store_i256",
                (false, Some(256)) => "store_u256",
                (true, Some(512)) => "store_i512",
                (false, Some(512)) => "store_u512",
                _ => return Err(wide_precision_error(width)),
            };
            emitter
                .writer
                .write(&format!(".{method}({at}, {inferred})"));
            return Ok(());
        }
        return Err(wide_precision_error(width));
    }
    // A u128 local already fits another full-width u128 slot. Converting it
    // through i128 would reinterpret values above i128::MAX as negative.
    if matches!(
        slot,
        Slot::Trapping(_) | Slot::Wrapping(_) | Slot::Saturating(_)
    ) && width.is_unsigned_int()
        && width.int_bit_width() == Some(128)
        && matches!(source.kind, HirExpressionKind::Path(_))
        && source
            .ty
            .is_some_and(|ty| match type_from_id(ty, emitter.types) {
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w) => w == width,
                _ => false,
            })
    {
        return emitter.expr(source);
    }
    let slot_unbounded = matches!(
        slot,
        Slot::Trapping(width) | Slot::Wrapping(width) | Slot::Saturating(width)
            if width.is_unbounded()
    );
    if let Slot::WitnessRanged(policy, width, lo, hi) = slot {
        // A parameter's witness belongs to the callee, not the caller. Until
        // call arguments are staged after shape checks, emitting this store here
        // would use an out-of-scope bound and run it in the wrong order.
        // `witness_argument_store` peels a staged argument to its raw value, so
        // this arm is the fail-closed backstop for an unstaged one.
        if site.kind == HirStoreKind::Argument {
            return Err(CodegenError::not_yet(
                "witness-ended argument stores need call-site size bindings".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "witness_call_argument_store",
                )],
            ));
        }
        if super::big_integer_int::is_inf_expr(emitter, source) {
            return Err(CodegenError::not_yet(
                "a store from `inf` into a ranged integer cell is not built on the Rust target"
                    .to_owned(),
                Vec::new(),
            ));
        }
        let at = format!("{:?}", store_position(emitter, site));
        let inferred = format!("{:?}", inferred_note(emitter, site, width));
        let Some(lo) = witness_bound_text(emitter, lo) else {
            return Err(CodegenError::not_yet(
                "a witness-ended range end has no Rust value on this target".to_owned(),
                Vec::new(),
            ));
        };
        let Some(hi) = witness_bound_text(emitter, hi) else {
            return Err(CodegenError::not_yet(
                "a witness-ended range end has no Rust value on this target".to_owned(),
                Vec::new(),
            ));
        };
        if needs_magnus_tree(emitter, source)
            && width.int_bit_width().is_some_and(|bits| bits <= 64)
        {
            if policy == radix_types::IntPolicy::Wrapping
                && contains_wrapping_u64(source, emitter.types)
            {
                return Err(wide_precision_error(width));
            }
            let Some(limbs) = fixed_tree_limbs(emitter, source, width)? else {
                return Err(wide_precision_error(width));
            };
            let Some((wlo, whi)) = width.integer_range() else {
                return Err(wide_precision_error(width));
            };
            let ty = crate::types::numeric_carrier_rust_type(width);
            let name = format!("{}<{}, witness range>", policy.word(), width.faber_marker());
            emitter.writer.write(&format!("{{ let __lo = ({lo}).max({wlo}_i128); let __hi = ({hi}).min({whi}_i128); let __v = "));
            write_fixed_tree(emitter, source, width, limbs)?;
            emitter.writer.write(&format!("; if __hi < __lo {{ __v.store_bounded::<{ty}>(__lo, __hi, {name:?}, {}, {at}, {inferred}) }} else {{ ", width.is_unsigned_int()));
            match policy {
                radix_types::IntPolicy::Trapping => emitter.writer.write(&format!(
                    "__v.store_bounded::<{ty}>(__lo, __hi, {name:?}, {}, {at}, {inferred})",
                    width.is_unsigned_int()
                )),
                radix_types::IntPolicy::Wrapping => emitter
                    .writer
                    .write(&format!("__v.wrap_range_i128(__lo, __hi) as {ty}")),
                radix_types::IntPolicy::Saturating => emitter
                    .writer
                    .write(&format!("__v.clamp_i128(__lo, __hi) as {ty}")),
            }
            emitter.writer.write(" } }");
            return Ok(());
        }
        let text = witness_ranged_store_text(policy, width, &lo, &hi, "\u{0}", &at, &inferred);
        let (head, tail) = text.split_once('\u{0}').unwrap_or((&text, ""));
        emitter.writer.write(head);
        write_exact(emitter, source, false)?;
        emitter.writer.write(tail);
        return Ok(());
    }
    if let Slot::Ranged(policy, width, lo, hi) = slot {
        if super::big_integer_int::is_inf_expr(emitter, source) {
            if policy == radix_types::IntPolicy::Trapping {
                let at = format!("{:?}", store_position(emitter, site));
                let inferred = format!("{:?}", inferred_note(emitter, site, width));
                let ty = crate::types::numeric_carrier_rust_type(width);
                let failure = ranged_store_failure_text(
                    width,
                    lo,
                    hi,
                    "faber::Magnus::to_string(__m)",
                    "__m.is_negative()",
                    &at,
                    &inferred,
                );
                emitter.writer.write("{ let __m = ");
                super::big_integer_int::write_ref(emitter, source)?;
                emitter.writer.write(&format!(
                    "; match __m.to_i128() {{ Some(__v) if __v >= {lo}_i128 && __v <= {hi}_i128 => __v as {ty}, _ => {failure} }} }}"
                ));
                return Ok(());
            }
            // Ruling 38: an `inf` clamps or reduces into a wrapping or
            // saturating range; neither can fail.
            let big_policy = match policy {
                radix_types::IntPolicy::Saturating => super::big_integer_int::Policy::Saturating,
                radix_types::IntPolicy::Wrapping => super::big_integer_int::Policy::Wrapping,
                radix_types::IntPolicy::Trapping => {
                    return Err(CodegenError {
                        message: "a trapping inf range store bypassed its checked path".to_owned(),
                        args: Vec::new(),
                    });
                }
            };
            return super::big_integer_int::generate_into_ranged_word(
                emitter,
                source,
                big_policy,
                width,
                (lo, hi),
            );
        }
        if policy == radix_types::IntPolicy::Wrapping && needs_magnus_tree(emitter, source) {
            if contains_wrapping_u64(source, emitter.types) {
                return Err(wide_precision_error(width));
            }
            if hi
                .checked_sub(lo)
                .and_then(|span| span.checked_add(1))
                .is_none()
            {
                return Err(wide_precision_error(width));
            }
            let Some(limbs) = fixed_tree_limbs(emitter, source, width)? else {
                return Err(wide_precision_error(width));
            };
            emitter.writer.write("(");
            write_fixed_tree(emitter, source, width, limbs)?;
            emitter.writer.write(&format!(
                ".wrap_range_i128({lo}_i128, {hi}_i128) as {})",
                crate::types::numeric_carrier_rust_type(width)
            ));
            return Ok(());
        }
        if policy == radix_types::IntPolicy::Saturating
            && needs_magnus_tree(emitter, source)
            && let Some(limbs) = fixed_tree_limbs(emitter, source, width)?
        {
            emitter.writer.write("(");
            write_fixed_tree(emitter, source, width, limbs)?;
            emitter.writer.write(&format!(
                ".clamp_i128({lo}_i128, {hi}_i128) as {})",
                crate::types::numeric_carrier_rust_type(width)
            ));
            return Ok(());
        }
        if policy == radix_types::IntPolicy::Trapping
            && needs_magnus_tree(emitter, source)
            && let Some(limbs) = fixed_tree_limbs(emitter, source, width)?
        {
            let at = format!("{:?}", store_position(emitter, site));
            let inferred = format!("{:?}", inferred_note(emitter, site, width));
            write_fixed_tree(emitter, source, width, limbs)?;
            let name = if width.integer_range() == Some((lo, hi)) {
                width.faber_marker().to_string()
            } else {
                let end = hi
                    .checked_add(1)
                    .map_or_else(|| ((hi as u128) + 1).to_string(), |end| end.to_string());
                format!("trapping<{}, {lo}‥{end}>", width.faber_marker())
            };
            emitter.writer.write(&format!(
                ".store_bounded::<{}>({lo}_i128, {hi}_i128, {:?}, {}, {at}, {inferred})",
                crate::types::numeric_carrier_rust_type(width),
                name,
                width.is_unsigned_int()
            ));
            return Ok(());
        }
        // A fitting trapping cell's range check is provably never taken.
        if policy == radix_types::IntPolicy::Trapping
            && let Some(proof) = proven_fitting_store(emitter, source, width, lo, hi)
        {
            if (emitter.policy.in_const_item || exact_int_range::native_carrier(&proof).is_none())
                && write_proven_fitting_native_division_store(emitter, source, width, site)?
            {
                return Ok(());
            }
            return write_proven_fitting_store(emitter, source, &proof, width);
        }
        let at = format!("{:?}", store_position(emitter, site));
        let inferred = format!("{:?}", inferred_note(emitter, site, width));
        // `{value}` is a placeholder cut out below so the exact source is
        // written once, in place.
        let text = ranged_store_text(policy, width, (lo, hi), "\u{0}", &at, &inferred);
        let (head, tail) = text.split_once('\u{0}').unwrap_or((&text, ""));
        emitter.writer.write(head);
        write_exact(emitter, source, false)?;
        emitter.writer.write(tail);
        return Ok(());
    }
    if !slot_unbounded && super::big_integer_int::is_inf_expr(emitter, source) {
        // Ruling 38: an `inf` in a bounded slot traps, reduces or clamps
        // under the slot's policy.
        let (policy, width) = match slot {
            Slot::Trapping(width) => {
                let at = format!("{:?}", store_position(emitter, site));
                let inferred = format!("{:?}", inferred_note(emitter, site, width));
                return super::big_integer_int::generate_trapping_store(
                    emitter, source, width, &at, &inferred, site,
                );
            }
            Slot::Wrapping(width) => (super::big_integer_int::Policy::Wrapping, width),
            Slot::Saturating(width) => (super::big_integer_int::Policy::Saturating, width),
            Slot::Ranged(..) | Slot::WitnessRanged(..) => {
                return Err(CodegenError {
                    message: "a ranged integer cell reached the unranged `inf` store path"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
        };
        return super::big_integer_int::generate_store_into_bounded(emitter, source, policy, width);
    }
    match slot {
        // `inf` has no bound to trap at, wrap at or clamp to: every policy
        // word stores the exact value.
        Slot::Trapping(width) | Slot::Wrapping(width) | Slot::Saturating(width)
            if width.is_unbounded() =>
        {
            super::big_integer_int::generate_store(emitter, source)?;
        }
        // Handled above, before the `inf` source rows.
        Slot::Ranged(..) | Slot::WitnessRanged(..) => {}
        Slot::Trapping(width) => {
            if !width.is_non_native_int() && needs_magnus_tree(emitter, source) {
                let at = format!("{:?}", store_position(emitter, site));
                let inferred = format!("{:?}", inferred_note(emitter, site, width));
                let mut steps = Vec::new();
                if collect_product_steps(emitter, source, &mut steps) {
                    let factors = steps
                        .iter()
                        .filter(|s| matches!(s, ProductStep::Multiply(_)))
                        .count();
                    if factors > 32 || steps.len() > 64 {
                        return Err(wide_precision_error(
                            integer_width(source, emitter.types).unwrap_or(width),
                        ));
                    }
                    if factors >= 1
                        && let Some(ProductStep::Multiply(first)) = steps.first()
                    {
                        emitter.writer.write(&format!(
                            "{}::<{}>(",
                            helper(&runtime_api::EXACT_PRODUCT_WIDE)?,
                            factors.max(2) * 2
                        ));
                        write_wide_tree(emitter, first, width)?;
                        emitter.writer.write(")");
                        for step in &steps[1..] {
                            let (method, operand) = match step {
                                ProductStep::Multiply(expr) => (".mul_i128(", expr),
                                ProductStep::Divide(expr) => (".div_i128(", expr),
                                ProductStep::Add(expr) => (".add_i128(", expr),
                                ProductStep::Subtract(expr) => (".sub_i128(", expr),
                            };
                            emitter.writer.write(method);
                            write_wide_tree(emitter, operand, width)?;
                            emitter.writer.write(")");
                        }
                        write_wide_store_suffix(emitter, width, &at, &inferred);
                        return Ok(());
                    }
                }
                if let Some(limbs) = fixed_tree_limbs(emitter, source, width)? {
                    write_fixed_tree(emitter, source, width, limbs)?;
                    write_wide_store_suffix(emitter, width, &at, &inferred);
                    return Ok(());
                }
                return Err(wide_precision_error(
                    integer_width(source, emitter.types).unwrap_or(width),
                ));
            }
            if let Some((min, max)) = width.integer_range()
                && let Some(proof) = proven_fitting_store(emitter, source, width, min, max)
            {
                if (emitter.policy.in_const_item
                    || exact_int_range::native_carrier(&proof).is_none())
                    && write_proven_fitting_native_division_store(emitter, source, width, site)?
                {
                    return Ok(());
                }
                return write_proven_fitting_store(emitter, source, &proof, width);
            }
            if let HirExpressionKind::Binary(op, lhs, rhs) = &source.kind
                && let Some(carrier) = division_native_carrier(
                    emitter,
                    *op,
                    lhs,
                    rhs,
                    emitter.codegen.word_route(source.id),
                )
            {
                return write_native_division_store(emitter, *op, lhs, rhs, carrier, width, site);
            }
            if let HirExpressionKind::Binary(op, lhs, rhs) = &source.kind
                && let Some(width) = checked_binary_width(emitter, *op, lhs, rhs, width)
            {
                return write_checked_binary(
                    emitter,
                    *op,
                    lhs,
                    rhs,
                    width,
                    |emitter, left, right| {
                        write_trapping_store(emitter, width, site, |emitter| {
                            write_exact_binary_values(emitter, *op, left, right)
                        })
                    },
                );
            }
            write_trapping_store(emitter, width, site, |emitter| {
                write_exact(emitter, source, false)
            })?;
        }
        Slot::Wrapping(width) => {
            // The value of a wrapping store owns its width, but ruling 17a's
            // exact cap still governs every value the store cannot reduce
            // itself: a plain wrapping-origin sum loses its unchecked wide
            // route inside a wrapping store value and traps past the cap. The
            // ring and store-tree routes reduce an admitted node themselves, so
            // they never ask `write_exact` for one.
            let saved = std::mem::replace(&mut emitter.in_wrapping_store_value, true);
            let result = write_wrapping_store_value(emitter, source, width);
            emitter.in_wrapping_store_value = saved;
            result?;
        }
        Slot::Saturating(width) => {
            if width.is_unsigned_int() && needs_magnus_tree(emitter, source) {
                let Some(limbs) = fixed_tree_limbs(emitter, source, width)? else {
                    return Err(wide_precision_error(width));
                };
                let Some(bits) = width.int_bit_width() else {
                    return Err(wide_precision_error(width));
                };
                let max = if bits == 128 {
                    "u128::MAX".to_owned()
                } else {
                    format!("{}_u128", (1_u128 << bits) - 1)
                };
                emitter.writer.write("(");
                write_fixed_tree(emitter, source, width, limbs)?;
                emitter.writer.write(&format!(
                    ".clamp_u128({max}) as {})",
                    crate::types::numeric_carrier_rust_type(width)
                ));
                return Ok(());
            }
            // A non-native width clamps at the width's own K-bit bounds, not
            // the native register carrier's.
            let (min_text, max_text) = match width.integer_range() {
                Some((lo, hi)) if width.is_non_native_int() => {
                    (format!("{lo}_i128"), format!("{hi}_i128"))
                }
                _ => {
                    let ty = width.rust_type();
                    (
                        format!("i128::from({ty}::MIN)"),
                        format!("i128::from({ty}::MAX)"),
                    )
                }
            };
            let ty = crate::types::numeric_carrier_rust_type(width);
            if (width.is_signed_int() || width.int_bit_width().is_some_and(|bits| bits <= 64))
                && needs_magnus_tree(emitter, source)
                && let Some(limbs) = fixed_tree_limbs(emitter, source, width)?
            {
                emitter.writer.write("(");
                write_fixed_tree(emitter, source, width, limbs)?;
                emitter
                    .writer
                    .write(&format!(".clamp_i128({min_text}, {max_text}) as {ty})"));
                return Ok(());
            }
            emitter.writer.write("(");
            write_exact(emitter, source, true)?;
            emitter
                .writer
                .write(&format!(".clamp({min_text}, {max_text}) as {ty})"));
        }
    }
    Ok(())
}

/// Float type of an integer `÷` (ruling 23): the typechecked result type.
fn true_division_float(result_ty: Option<TypeId>, types: &TypeTable) -> &'static str {
    match result_ty.and_then(|ty| effective_width(types, ty)) {
        Some(NumericWidth::F32) => "f32",
        _ => "f64",
    }
}

/// Whether both operands of `÷` are integers (or integer constants).
pub(super) fn true_division_is_integer(
    emitter: &ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    // Ruling 23: a word operand (`wrapping`/`saturating`) is an integer whose
    // value is already reduced, so it divides like any other integer.
    let word = |ty: TypeId| is_word_type(&type_from_id(ty, emitter.types));
    let integer = |expr: &HirExpression| {
        integer_width(expr, emitter.types).is_some()
            || expr.ty.is_some_and(word)
            || (matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                && expr
                    .ty
                    .is_none_or(|ty| numerus_integer_width(emitter.types, ty).is_some()))
    };
    !emitter.policy.in_const_item && integer(lhs) && integer(rhs)
}

/// A computed integer expression: an operator over integers, whose exact value
/// may lie outside its own type's range (`int` is the 64-bit cap, so
/// `i64::MAX + 1` is a valid value, ruling 17a).
pub(super) fn is_exact_computation(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(op, ..) => binary_is_exact(emitter, *op, expr.ty),
        HirExpressionKind::Unary(op, operand) => unary_is_exact(emitter, *op, operand, expr.ty),
        HirExpressionKind::MethodCall(..) => collection_sum_cap(emitter, expr).is_some(),
        HirExpressionKind::Reduction { .. } => integer_sum_reduction_is_wide(emitter, expr),
        _ => false,
    }
}

/// Whether an ordering or `≅` comparison of two integers involves a computed
/// operand and so compares exact values, not values narrowed to a Rust type.
pub(super) fn comparison_is_exact(
    emitter: &ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let integer = |expr: &HirExpression| {
        integer_width(expr, emitter.types).is_some()
            || matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
    };
    integer(lhs)
        && integer(rhs)
        && (is_exact_computation(emitter, lhs) || is_exact_computation(emitter, rhs))
}

/// Integer `÷` (rulings 15, 19c, 23): both exact operands convert to the
/// typechecked float width and divide; a zero divisor traps.
pub(super) fn generate_integer_true_division(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let float = true_division_float(result_ty, emitter.types);
    emitter.writer.write("(");
    write_exact(emitter, lhs, false)?;
    emitter.writer.write(&format!(" as {float}) / (match "));
    write_exact(emitter, rhs, false)?;
    emitter.writer.write(&format!(
        " {{ 0 => {}\"integer division failed\"), __divisor => __divisor as {float} }})",
        super::trap_form::fail_open()
    ));
    Ok(())
}

// ---------------------------------------------------------------------------
// Ruling 22: exact comparison across number families
// ---------------------------------------------------------------------------

pub(super) fn is_float_operand(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    })
}

fn is_literal(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
                | HirLiteral::Infinity
                | HirLiteral::NaN
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. },
        )
    )
}

fn decimal_scale(expr: &HirExpression, types: &TypeTable) -> Option<i128> {
    let width = expr.ty.and_then(|ty| effective_width(types, ty))?;
    if !width.is_decimal() {
        return None;
    }
    radix_codegen_shared::decimal::decimal_scale_factor(width)
}

/// The exact-comparison shape of an operand pair, when one side is a float and
/// the other a typed integer or decimal. `swap` is true when the float is the
/// left operand.
pub(super) struct CrossFamily {
    swap: bool,
}

pub(super) fn cross_family(
    emitter: &ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<CrossFamily> {
    if emitter.policy.in_const_item {
        return None;
    }
    let types = emitter.types;
    let exact_side = |expr: &HirExpression| {
        !is_literal(expr)
            && (integer_width(expr, types).is_some() || decimal_scale(expr, types).is_some())
    };
    if is_float_operand(rhs, types) && exact_side(lhs) {
        Some(CrossFamily { swap: false })
    } else if is_float_operand(lhs, types) && exact_side(rhs) {
        Some(CrossFamily { swap: true })
    } else {
        None
    }
}

/// Whether `≈` / `≉` between these operands is the exact integer rule: both
/// are integer carriers (bounded, word or untyped constant), so neither is a
/// float or a decimal. Const items take it too: `faber::exact::approx_int` is a
/// `const fn`, so a genus `static` field above 2^53 agrees with the runner
/// instead of falling back to `f64` (audit1-e).
pub(super) fn fuzzy_is_exact(
    emitter: &ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    is_integer_value(lhs, emitter.types) && is_integer_value(rhs, emitter.types)
}

/// Integer-family `≈` / `≉` (inf-ap): `10^9 * |a - b| <= max(|a|, |b|)` over
/// the exact `i128` values, never through a float. Mirrors the runner's
/// `inf::fuzzy_equal`, the golden authority.
pub(super) fn generate_fuzzy_integer(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    if negated && wrap {
        emitter.writer.write("(");
    }
    if negated {
        emitter.writer.write("!");
    }
    emitter
        .writer
        .write(&format!("{}(", helper(&EXACT_APPROX_INT)?));
    write_exact(emitter, lhs, false)?;
    emitter.writer.write(", ");
    write_exact(emitter, rhs, false)?;
    emitter.writer.write(")");
    if negated && wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// `a <op> b` over an integer or decimal and a float, comparing true values;
/// NaN is unordered so every predicate except `≇` is false.
pub(super) fn generate_cross_family_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    shape: &CrossFamily,
    wrap: bool,
) -> Result<(), CodegenError> {
    let (exact, float) = if shape.swap { (rhs, lhs) } else { (lhs, rhs) };
    // The helper orders the exact side against the float; a float on the left
    // mirrors the operator.
    let op = if shape.swap { mirror(op) } else { op };
    let (predicate, negated) = match op {
        HirBinOp::Lt => ("Less", false),
        HirBinOp::Gt => ("Greater", false),
        HirBinOp::LtEq => ("Less | ::std::cmp::Ordering::Equal", false),
        HirBinOp::GtEq => ("Greater | ::std::cmp::Ordering::Equal", false),
        HirBinOp::ApproxEq => ("Equal", false),
        HirBinOp::ApproxNotEq => ("Equal", true),
        _ => {
            return Err(CodegenError {
                message: "cross-family comparison called for a non-comparison operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    if negated && wrap {
        emitter.writer.write("(");
    }
    if negated {
        emitter.writer.write("!");
    }
    emitter.writer.write("matches!(");
    if decimal_scale(exact, emitter.types).is_some() {
        emitter.writer.write("{ let (__c, __s) = ");
        super::decimal::write_dec(emitter, exact)?;
        emitter.writer.write(&format!(
            "; {}(__c, 10i128.pow(__s), ",
            helper(&EXACT_CMP_SCALED_FLOAT)?
        ));
    } else {
        emitter
            .writer
            .write(&format!("{}(", helper(&EXACT_CMP_INT_FLOAT)?));
        write_exact(emitter, exact, false)?;
        emitter.writer.write(", ");
    }
    write_narrowed_binary_operand(emitter, float)?;
    let close = if decimal_scale(exact, emitter.types).is_some() {
        " as f64) }"
    } else {
        " as f64)"
    };
    emitter.writer.write(close);
    emitter
        .writer
        .write(&format!(", Some(::std::cmp::Ordering::{predicate}))"));
    if negated && wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

fn mirror(op: HirBinOp) -> HirBinOp {
    match op {
        HirBinOp::Lt => HirBinOp::Gt,
        HirBinOp::Gt => HirBinOp::Lt,
        HirBinOp::LtEq => HirBinOp::GtEq,
        HirBinOp::GtEq => HirBinOp::LtEq,
        other => other,
    }
}

#[cfg(test)]
#[path = "exact_int_test.rs"]
mod exact_int_test;
