//! Operator expression emission for the Rust backend.
//!
//! Most operators are direct Rust token mappings, but this module also owns the
//! semantic exceptions: nil checks against `None`, coalescing over `Option`,
//! range membership expansion, and Faber predicate operators that Rust does not
//! have as tokens. Strict equality shares Rust `==` with ordinary equality.
//! `??`, `intra`, and `inter` are marker spellings in the token maps — callers
//! must use the specialized branches, not direct emission. Assignment operators
//! reuse binary token mapping, so only Rust-compatible assignment forms should
//! reach this backend path. The string mapping helpers are therefore only safe
//! for the simple cases that `generate_unary_expr` and `generate_binary_expr`
//! do not intercept first.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Long emitters stay single-scan by design.
// Owned-arg signatures are the emitter contract.
#![allow(
    clippy::match_same_arms,
    clippy::too_many_lines,
    clippy::needless_pass_by_value
)]
use super::call::{
    generate_binop_outer_product, generate_matrix_applica, generate_matrix_elementwise,
    generate_matrix_matmul, generate_vector_elementwise, generate_vector_productum,
    generate_vector_transversum,
};
use super::trap_form::{self, TrapKind};
use super::{
    CodegenError, ExprEmitter, HirArrayElement, HirBinOp, HirConversionTarget, HirExpression,
    HirExpressionKind, HirIncDecOp, HirLiteral, HirParamMode, HirUnOp, Primitive, RustCodegen,
    TensorLoopAccessRole, Type, TypeId, TypeTable, UseSiteOwnership, generate_array_expr,
    generate_expr_unwrapped, type_from_id, type_id_is_dynamic_value, type_id_is_option,
    type_id_is_value, use_site_ownership,
};
use crate::scratch::Scratch;
use radix_codegen_shared::runtime_api::{
    DEC_ADD, DEC_DIV, DEC_F64, DEC_MUL, DEC_NEG, DEC_OF, DEC_REM, DEC_STORE, DEC_SUB, TRAP_FAIL,
};
use radix_codegen_shared::unsupported::{self, Target};
use radix_diagnostics::DiagnosticArg;
use radix_intrinsics::IntrinsicId;

const NUMBER_OVERFLOW_MSG: &str = "integer overflow";
const NUMBER_DIVISION_FAILED_MSG: &str = "integer division failed";
const MODULAR_WORD_DIVISION_FAILED_MSG: &str = "modular division failed";

/// Return whether an ordering-comparison lhs must be wrapped before `<`/`>`.
///
/// WHY: Rust parses `expr as T < n` as a generic application on `T`, not a
/// compare. Method calls such as `textus.longitudo()` emit trailing `as i64`
/// casts and need the same parentheses as precedence-heavy binary lhs values.
fn ordering_comparison_lhs_needs_parens(
    lhs: &HirExpression,
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> bool {
    if operand_needs_parens_in_operator(
        &expr_emission_shape(lhs, types, codegen),
        RANK_COMPARISON,
        false,
    ) {
        return true;
    }
    matches!(
        lhs.kind,
        HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
    )
}

/// SCR-09P-03: Rust precedence tiers for operator-shaped emissions (higher
/// binds tighter). Mirrors the Rust reference grammar, not Faber precedence:
/// emission must round-trip through Rust's parser exactly.
pub(super) const RANK_LOGICAL_OR: u8 = 1;
pub(super) const RANK_LOGICAL_AND: u8 = 2;
pub(super) const RANK_COMPARISON: u8 = 3;
pub(super) const RANK_BIT_OR: u8 = 4;
pub(super) const RANK_BIT_XOR: u8 = 5;
pub(super) const RANK_BIT_AND: u8 = 6;
pub(super) const RANK_SHIFT: u8 = 7;
pub(super) const RANK_ADDITIVE: u8 = 8;
pub(super) const RANK_MULTIPLICATIVE: u8 = 9;
pub(super) const RANK_AS_CAST: u8 = 10;
pub(super) const RANK_UNARY: u8 = 11;

pub(super) fn rust_binop_rank(op: HirBinOp) -> u8 {
    match op {
        HirBinOp::Or => RANK_LOGICAL_OR,
        HirBinOp::And => RANK_LOGICAL_AND,
        HirBinOp::Eq
        | HirBinOp::NotEq
        | HirBinOp::StrictEq
        | HirBinOp::StrictNotEq
        | HirBinOp::ApproxEq
        | HirBinOp::ApproxNotEq
        | HirBinOp::FuzzyEq
        | HirBinOp::FuzzyNotEq
        | HirBinOp::Lt
        | HirBinOp::Gt
        | HirBinOp::LtEq
        | HirBinOp::GtEq
        | HirBinOp::Is
        | HirBinOp::IsNot => RANK_COMPARISON,
        HirBinOp::BitOr => RANK_BIT_OR,
        HirBinOp::BitXor => RANK_BIT_XOR,
        HirBinOp::BitAnd => RANK_BIT_AND,
        HirBinOp::Shl | HirBinOp::Shr => RANK_SHIFT,
        HirBinOp::Add | HirBinOp::Sub => RANK_ADDITIVE,
        HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv | HirBinOp::Mod => RANK_MULTIPLICATIVE,
        // Membership forms are method-call emissions (Value shape); the rank
        // is only consulted for operator-shaped fallbacks.
        HirBinOp::Coalesce
        | HirBinOp::InRange
        | HirBinOp::Between
        | HirBinOp::NotInRange
        | HirBinOp::NotBetween
        | HirBinOp::Contains
        | HirBinOp::NotContains => RANK_COMPARISON,
        HirBinOp::Dot
        | HirBinOp::Cross
        | HirBinOp::TensorProduct
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv => RANK_MULTIPLICATIVE,
    }
}

/// How an expression's Rust emission interacts with an enclosing operator
/// context (SCR-09P-03). `Value` emissions (calls, paths, postfix chains)
/// never need parens; `Block` emissions (`{ … }` elementwise/glyph bodies
/// and block-valued intrinsic expansions) are illegal as bare operands;
/// `Operator(rank)` emissions participate in Rust precedence and
/// parenthesize by rank.
pub(super) enum ExprEmissionShape {
    Value,
    Block,
    Operator(u8),
}

/// Classify the emission shape of an expression by the arm that renders it.
pub(super) fn expr_emission_shape(
    expr: &HirExpression,
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> ExprEmissionShape {
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            binary_emission_shape(*op, lhs, rhs, expr.ty, codegen, types)
        }
        HirExpressionKind::Unary(op, operand) => match op {
            HirUnOp::Neg if expr_is_modular_word(operand, types) => ExprEmissionShape::Value,
            HirUnOp::Neg if expr_is_number_family(operand, types) => {
                // The exact `fit(..)` and decimal-helper negations are atomic
                // calls; a proven-native negation is prefix Rust and ranks
                // unary.
                if super::exact_int::native_neg_width(operand, expr.ty, codegen, types).is_some() {
                    ExprEmissionShape::Operator(RANK_UNARY)
                } else {
                    ExprEmissionShape::Value
                }
            }
            _ => ExprEmissionShape::Operator(RANK_UNARY),
        },
        // `x as T` participates in precedence below unary and above `*`.
        HirExpressionKind::Conversion { .. } => ExprEmissionShape::Operator(RANK_AS_CAST),
        // `if`/range expressions are non-associative everywhere: parens in
        // any operator context.
        HirExpressionKind::If { .. } | HirExpressionKind::Range { .. } => {
            ExprEmissionShape::Operator(0)
        }
        // Rust `ExpressionWithBlock` forms cannot sit bare under a binary
        // token (`{ … } == x` is a parse error).
        HirExpressionKind::Block(_)
        | HirExpressionKind::Match { .. }
        | HirExpressionKind::For { .. } => ExprEmissionShape::Block,
        HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
            method_call_emission_shape(receiver, *method, args.len(), types, codegen)
        }
        _ => ExprEmissionShape::Value,
    }
}

/// Promoted intrinsic methods may expand to `{ let …; value }` blocks.
/// Those are `Block`; trailing `as T` methods are the `as`-cast rank;
/// unresolved user methods stay postfix `Value`. Conservative parentheses
/// around a postfix intrinsic are never unsound.
fn method_call_emission_shape(
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    arg_count: usize,
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> ExprEmissionShape {
    let Some(receiver_ty) = receiver.ty else {
        return ExprEmissionShape::Value;
    };
    let method_name = codegen.resolve_symbol(method);
    if crate::intrinsics::lookup_method_for_type_id(receiver_ty, types, method_name, arg_count)
        .is_none()
    {
        return ExprEmissionShape::Value;
    }
    if rust_as_method_name(method_name) {
        ExprEmissionShape::Operator(RANK_AS_CAST)
    } else {
        ExprEmissionShape::Block
    }
}

fn binary_emission_shape(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
) -> ExprEmissionShape {
    use HirBinOp::{
        Add, Between, Coalesce, Contains, Cross, Div, Dot, Eq, Gt, GtEq, Hadamard, HadamardDiv,
        InRange, Is, IsNot, Lt, LtEq, Mod, Mul, NotBetween, NotContains, NotEq, NotInRange, Shl,
        Shr, StrictEq, StrictNotEq, Sub, TensorProduct,
    };
    match op {
        Dot | Cross | TensorProduct | Hadamard | HadamardDiv => ExprEmissionShape::Block,
        // An option coalesce with an effectful fallback emits a `match { … }`
        // (the `HirBinOp::Coalesce` arm below); a bare `match { … } as T` at
        // statement start does not parse.
        Coalesce
            if lhs
                .ty
                .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Option(_)))
                && !rhs.is_effect_free_operand() =>
        {
            ExprEmissionShape::Block
        }
        Coalesce | InRange | Between | NotInRange | NotBetween | Contains | NotContains => {
            ExprEmissionShape::Value
        }
        Add | Sub
            if is_list_arithmetic_operand(lhs, rhs, types)
                || is_addita_family_operand(lhs, types)
                || is_addita_family_operand(rhs, types) =>
        {
            ExprEmissionShape::Block
        }
        Add if is_unbounded_text_concat(lhs, rhs, result_ty, types) => {
            if text_concat_is_long(lhs, rhs, types) {
                ExprEmissionShape::Block
            } else {
                ExprEmissionShape::Value
            }
        }
        Add | Sub | Mul => {
            if binary_result_is_modular_word(result_ty, types)
                || (binary_result_is_number(result_ty, types)
                    && super::exact_int::native_infix_width(
                        op, lhs, rhs, result_ty, codegen, types,
                    )
                    .is_none())
            {
                // The wrapping word call and the exact `fit(..)` emission are
                // atomic; a proven-native tree is plain Rust infix and ranks
                // like the operator it is.
                ExprEmissionShape::Value
            } else {
                ExprEmissionShape::Operator(rust_binop_rank(op))
            }
        }
        Div | Mod => {
            if binary_result_is_modular_word(result_ty, types)
                || binary_result_is_number(result_ty, types)
                || (op == Mod && binary_result_is_float(result_ty, types))
            {
                ExprEmissionShape::Value
            } else {
                ExprEmissionShape::Operator(rust_binop_rank(op))
            }
        }
        Shl | Shr => {
            if binary_result_is_modular_word(result_ty, types)
                || binary_result_is_number(result_ty, types)
            {
                ExprEmissionShape::Value
            } else {
                ExprEmissionShape::Operator(RANK_SHIFT)
            }
        }
        HirBinOp::And
            if super::narrow_shadow::null_check_target(codegen, types, lhs, true).is_some() =>
        {
            ExprEmissionShape::Block
        }
        NotEq | StrictNotEq | IsNot if binary_has_instant_operand(lhs, rhs, types) => {
            ExprEmissionShape::Operator(RANK_COMPARISON)
        }
        Eq | NotEq | StrictEq | StrictNotEq | Is | IsNot
            if binary_has_nil_equality_operand_types(lhs, rhs, types)
                && [lhs, rhs].iter().any(|expr| {
                    matches!(
                        null_operand_shape(expr, types, codegen),
                        NullOperandShape::Dynamic
                    )
                }) =>
        {
            ExprEmissionShape::Operator(RANK_COMPARISON)
        }
        Eq | NotEq | StrictEq | StrictNotEq | Lt | Gt | LtEq | GtEq | Is | IsNot
            if binary_has_instant_operand(lhs, rhs, types)
                || binary_has_nil_equality_operand_types(lhs, rhs, types) =>
        {
            ExprEmissionShape::Value
        }
        // Text comparisons emit an infix operator even when each operand is
        // widened through a call, so they retain their comparison rank.
        _ => ExprEmissionShape::Operator(rust_binop_rank(op)),
    }
}

/// Types-only nil-operand approximation for shape classification; the full
/// predicate needs codegen binding facts. A misclassification here only
/// parenthesizes conservatively, never unsoundly.
fn binary_has_nil_equality_operand_types(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> bool {
    [lhs, rhs].iter().any(|expr| {
        expr.ty.is_some_and(|ty| {
            matches!(
                type_from_id(ty, types),
                Type::Option(_) | Type::Primitive(Primitive::None)
            )
        })
    })
}

/// Parenthesis decision for one operand in an operator context.
///
/// Lower-rank operands parenthesize; equal rank parenthesizes on the right
/// (left-associative operators) and on both sides for the non-associative
/// comparison tier; `Value` never parenthesizes; `Block` always does.
pub(super) fn operand_needs_parens_in_operator(
    shape: &ExprEmissionShape,
    parent_rank: u8,
    is_rhs: bool,
) -> bool {
    match shape {
        ExprEmissionShape::Value => false,
        ExprEmissionShape::Block => true,
        ExprEmissionShape::Operator(rank) => {
            // A cast on the comparison lhs re-parses `<` as generic args
            // (`x as u32 < n`); the rhs position is unambiguous.
            if *rank == RANK_AS_CAST && parent_rank == RANK_COMPARISON && !is_rhs {
                return true;
            }
            rank < &parent_rank
                || (*rank == parent_rank && (is_rhs || parent_rank == RANK_COMPARISON))
        }
    }
}

/// Emit one operand of an operator-shaped parent, parenthesizing exactly
/// where Rust precedence (or a block-shaped emission) requires it.
///
/// A null-check-narrowed `Option` binding keeps its `Option` storage while the
/// operand's use-site type is the payload, so an ordering or equality operand
/// unwraps it through the same helper arithmetic uses. Without this, `cur ≻ 1`
/// under `for … while cur ≢ null` emits `l_cur > 1` and rustc rejects the
/// `Option<i64>`/integer mismatch.
pub(super) fn emit_operator_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
    parent_rank: u8,
    is_rhs: bool,
) -> Result<(), CodegenError> {
    let narrowed_option = matches!(operand.kind, HirExpressionKind::Path(_))
        && super::narrowed_use_requires_option_unwrap(emitter, operand);
    if operand_needs_parens_in_operator(
        &expr_emission_shape(operand, emitter.types, emitter.codegen),
        parent_rank,
        is_rhs,
    ) {
        emitter.writer.write("(");
        if narrowed_option {
            write_narrowed_binary_operand(emitter, operand)?;
        } else {
            generate_expr_unwrapped(emitter, operand)?;
        }
        emitter.writer.write(")");
        return Ok(());
    }
    if narrowed_option {
        return write_narrowed_binary_operand(emitter, operand);
    }
    generate_expr_unwrapped(emitter, operand)
}

/// Intrinsic / field names whose Rust emit ends in ` as T` (length, floor, …).
pub(super) fn rust_as_method_name(name: &str) -> bool {
    matches!(
        IntrinsicId::from_canonical_key(name),
        Some(
            IntrinsicId::Length
                | IntrinsicId::Floor
                | IntrinsicId::Round
                | IntrinsicId::Ceiling
                | IntrinsicId::Truncate
        )
    ) || matches!(name, "length" | "ceil" | "trunc")
}

/// Return whether the operand of a Rust `as` must be wrapped.
///
/// WHY: `as` binds tighter than `*` `/` `%` `+` `-`. `shifted / TAU.floor() as i64`
/// parses as `shifted / (TAU.floor() as i64)`; the intended widening is
/// `(shifted / TAU.floor()) as i64`.
pub(super) fn rust_as_operand_needs_parens(
    operand: &HirExpression,
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> bool {
    // Unary stays conservative (`(-x) as i64` reads as the HIR negation).
    matches!(operand.kind, HirExpressionKind::Unary(..))
        || operand_needs_parens_in_operator(
            &expr_emission_shape(operand, types, codegen),
            RANK_AS_CAST,
            false,
        )
}

/// Emit `<operand> as T`, parenthesizing the operand exactly where Rust
/// precedence requires it (SCR-09P-03). Operator contexts that must guard
/// the `as` token (postfix receivers, comparison lhs, unary operands)
/// parenthesize at their own sites.
pub(super) fn generate_parenthesized_as_cast(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
    rust_ty: &str,
) -> Result<(), CodegenError> {
    if rust_as_operand_needs_parens(operand, emitter.types, emitter.codegen) {
        emitter.writer.write("(");
        generate_cast_operand(emitter, operand)?;
        emitter.writer.write(")");
    } else {
        generate_cast_operand(emitter, operand)?;
    }
    emitter.writer.write(" as ");
    emitter.writer.write(rust_ty);
    Ok(())
}

pub(super) fn generate_cast_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
) -> Result<(), CodegenError> {
    if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, operand) {
        return emitter.generate_narrowed_owned(operand);
    }
    generate_expr_unwrapped(emitter, operand)
}

fn decimal_ordering_width(
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<radix_types::NumericWidth> {
    expr.ty.and_then(|ty| match type_from_id(ty, types) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(width),
        _ => None,
    })
}

fn generate_decimal_ordering_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let lhs_width = decimal_ordering_width(lhs, emitter.types);
    let rhs_width = decimal_ordering_width(rhs, emitter.types);
    // Two stored carriers of one width compare natively; anything else (a
    // computation, an integer operand) compares exactly at any scale.
    let native = matches!((lhs_width, rhs_width), (Some(lhs), Some(rhs)) if lhs == rhs)
        && !super::decimal::is_computation(emitter, lhs)
        && !super::decimal::is_computation(emitter, rhs);
    if native {
        if wrap {
            emitter.writer.write("(");
        }
        emit_operator_operand(emitter, lhs, RANK_COMPARISON, false)?;
        emitter.writer.write(" ");
        emitter.writer.write(binop_to_rust(op)?);
        emitter.writer.write(" ");
        emit_operator_operand(emitter, rhs, RANK_COMPARISON, true)?;
        if wrap {
            emitter.writer.write(")");
        }
    } else {
        super::decimal::write_comparison(emitter, binop_to_rust(op)?, lhs, rhs)?;
    }
    Ok(())
}

fn generate_ordering_comparison_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if let Some(shape) = super::exact_int::cross_family(emitter, lhs, rhs) {
        return super::exact_int::generate_cross_family_comparison(
            emitter, op, lhs, rhs, &shape, wrap,
        );
    }
    if super::exact_int::comparison_is_exact(emitter, lhs, rhs) {
        return generate_exact_integer_comparison(emitter, op, lhs, rhs, wrap);
    }
    if decimal_ordering_width(lhs, emitter.types).is_some()
        || decimal_ordering_width(rhs, emitter.types).is_some()
    {
        return generate_decimal_ordering_with_emitter(emitter, op, lhs, rhs, wrap);
    }
    let join_width = numeric_value_equality_join_width(lhs, rhs, emitter.types);
    let mixed_join = ordering_operand_needs_join_cast(lhs, join_width, emitter.types)
        || ordering_operand_needs_join_cast(rhs, join_width, emitter.types);
    // GT-4: mixed signed/unsigned ordering uses the same lossless i128 join
    // as ≅ equality — casting the unsigned operand to i64 wraps u64::MAX to
    // -1 and inverts the < / ≽ verdicts against the runner (which compares
    // the sign boundary exactly).
    let lossless_integer_join =
        numeric_value_equality_needs_lossless_integer_join(lhs, rhs, emitter.types);
    if lossless_integer_join
        && let Some(u128_is_lhs) = mixed_u128_signed_comparison(lhs, rhs, emitter.types)
    {
        return generate_mixed_u128_signed_comparison(emitter, op, lhs, rhs, u128_is_lhs, wrap);
    }
    let parent_rank = RANK_COMPARISON;
    if wrap {
        emitter.writer.write("(");
    }
    if mixed_join {
        // WHY: mixed int/float ordering joins at the numeric widen type,
        // exactly like ≅ equality — without the cast rustc rejects the
        // comparison (E0308). The cast wrapper's parens also keep `<` from
        // parsing as a generic argument on the cast's target type.
        if lossless_integer_join {
            write_numeric_operand_cast_to_i128(emitter, lhs, RANK_COMPARISON, false)?;
        } else {
            write_numeric_operand_cast_to_width(
                emitter,
                lhs,
                join_width,
                parent_rank,
                false,
                expr_is_numeric_literal(rhs),
            )?;
        }
        emitter.writer.write(" ");
        emitter.writer.write(binop_to_rust(op)?);
        emitter.writer.write(" ");
        if lossless_integer_join {
            write_numeric_operand_cast_to_i128(emitter, rhs, RANK_COMPARISON, true)?;
        } else {
            write_numeric_operand_cast_to_width(
                emitter,
                rhs,
                join_width,
                parent_rank,
                true,
                expr_is_numeric_literal(lhs),
            )?;
        }
    } else {
        if ordering_comparison_lhs_needs_parens(lhs, emitter.types, emitter.codegen) {
            emitter.writer.write("(");
            generate_expr_unwrapped(emitter, lhs)?;
            emitter.writer.write(") ");
        } else {
            emit_operator_operand(emitter, lhs, RANK_COMPARISON, false)?;
            emitter.writer.write(" ");
        }
        emitter.writer.write(binop_to_rust(op)?);
        emitter.writer.write(" ");
        emit_operator_operand(emitter, rhs, RANK_COMPARISON, true)?;
    }
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

pub(super) fn unop_to_rust(op: HirUnOp) -> &'static str {
    match op {
        HirUnOp::Neg => "-",
        HirUnOp::Not => "!",
        HirUnOp::BitNot => "!",
    }
}

/// Map ordinary operators without introducing fused float arithmetic.
///
/// TARGET: Rust float `*`, `+` and `-` round separately, including in optimized
/// builds: rustc does not grant LLVM `contract`/`fast` permissions by default.
/// Replacing a product and sum with `mul_add` would change host results.
/// `corpus/reference/type/f64/no-fused-multiply-add.fab` covers the rounding distinction.
pub(super) fn binop_to_rust(op: HirBinOp) -> Result<&'static str, CodegenError> {
    match op {
        HirBinOp::Add => Ok("+"),
        HirBinOp::Sub => Ok("-"),
        HirBinOp::Mul => Ok("*"),
        HirBinOp::Div => Ok("/"),
        HirBinOp::Mod => Ok("%"),
        HirBinOp::Eq => Ok("=="),
        HirBinOp::NotEq => Ok("!="),
        HirBinOp::ApproxEq | HirBinOp::FuzzyEq => Ok("=="),
        HirBinOp::ApproxNotEq | HirBinOp::FuzzyNotEq => Ok("!="),
        HirBinOp::StrictEq => Ok("=="),
        HirBinOp::StrictNotEq => Ok("!="),
        HirBinOp::Lt => Ok("<"),
        HirBinOp::Gt => Ok(">"),
        HirBinOp::LtEq => Ok("<="),
        HirBinOp::GtEq => Ok(">="),
        HirBinOp::And => Ok("&&"),
        HirBinOp::Or => Ok("||"),
        HirBinOp::Coalesce => Ok("??"),
        HirBinOp::BitAnd => Ok("&"),
        HirBinOp::BitOr => Ok("|"),
        HirBinOp::BitXor => Ok("^"),
        HirBinOp::Shl => Ok("<<"),
        HirBinOp::Shr => Ok(">>"),
        HirBinOp::Is => Ok("=="),
        HirBinOp::IsNot => Ok("!="),
        // Membership is routed to the interval/lowerer emitters by
        // `generate_binary_expr_with_emitter` before the token map (and the
        // words are not Rust operator tokens): reaching here is a codegen
        // contract failure, never a token.
        HirBinOp::InRange | HirBinOp::Between | HirBinOp::NotInRange | HirBinOp::NotBetween => {
            Err(CodegenError {
                message: "membership has no Rust operator token".to_owned(),
                args: Vec::new(),
            })
        }
        HirBinOp::Contains | HirBinOp::NotContains => Err(CodegenError {
            message: "reverse membership `∋` / `∌` is not yet supported on Rust".to_owned(),
            args: Vec::new(),
        }),
        // WHY: glyph products have no Rust token. `generate_binary_expr_with_emitter`
        // routes the four ops to the rank-rule emitters before the token map;
        // reaching here is a codegen contract failure (typecheck rejects the
        // unsupported shapes, so only the typechecked rank forms arrive).
        HirBinOp::Dot
        | HirBinOp::Cross
        | HirBinOp::TensorProduct
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv
        | HirBinOp::TrueDiv => Err(unsupported::glyph_binop(op, Target::HirRust)),
    }
}

fn peeled_type_from_id(type_id: TypeId, types: &radix_types::TypeTable) -> Type {
    let (_, peeled) = types.peel_access_marker(type_id);
    super::type_from_id(peeled, types)
}

pub(super) fn generate_unary_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    let operand_peeled = operand.ty.map(|ty| peeled_type_from_id(ty, emitter.types));
    match op {
        HirUnOp::BitNot if matches!(operand_peeled, Some(Type::Pages { .. })) => {
            emitter.writer.write("({ let __p = &(");
            emitter.expr(operand)?;
            emitter.writer.write("); __p.bit_not() })");
            return Ok(());
        }
        HirUnOp::Neg | HirUnOp::BitNot
            if super::big_integer_int::unary_is_big_integer(emitter, op, result_ty) =>
        {
            super::big_integer_int::generate_unary(emitter, op, operand, wrap)?;
        }
        HirUnOp::Neg | HirUnOp::BitNot
            if super::exact_int::unary_is_exact(emitter, op, operand, result_ty) =>
        {
            super::exact_int::generate_exact_unary(emitter, op, operand, result_ty)?;
        }
        HirUnOp::Neg if expr_is_modular_word(operand, emitter.types) => {
            let width = modular_word_expr_width(operand, emitter.types)?;
            if width.is_signed_int()
                && let HirExpressionKind::Literal(HirLiteral::Int(magnitude)) = &operand.kind
            {
                // A signed word's negated literal is one typed negative literal:
                // `-128_i8`, since the positive `128_i8` does not fit. A
                // non-native width folds to its carrier literal reduced to the
                // width's own K-bit range (the positive `8` does not fit `i4`,
                // and its negation wraps to `-8`).
                if width.is_non_native_int() {
                    let bits = width.int_bit_width().ok_or_else(|| CodegenError {
                        message: "modular word negation expected a fixed integer width".to_owned(),
                        args: Vec::new(),
                    })?;
                    let span = 1i128 << bits;
                    let wrapped = (span - (*magnitude as i128 % span)) % span;
                    let wrapped = if wrapped >= span / 2 {
                        wrapped - span
                    } else {
                        wrapped
                    };
                    emitter.writer.write(&format!("({wrapped}_"));
                    emitter
                        .writer
                        .write(crate::types::numeric_carrier_rust_type(width));
                    emitter.writer.write(")");
                } else {
                    emitter.writer.write("(-");
                    emitter.writer.write(&magnitude.to_string());
                    emitter.writer.write("_");
                    emitter.writer.write(width.rust_type());
                    emitter.writer.write(")");
                }
                return Ok(());
            }
            if wrap {
                emitter.writer.write("(");
            }
            if width.is_non_native_int() {
                write_word_reduced_value(emitter, width, |emitter: &mut ExprEmitter<'_, '_>| {
                    emitter
                        .writer
                        .write(crate::types::numeric_carrier_rust_type(width));
                    emitter.writer.write("::wrapping_neg(");
                    emitter.expr(operand)?;
                    emitter.writer.write(")");
                    Ok(())
                })?;
            } else {
                emitter.writer.write(width.rust_type());
                emitter.writer.write("::wrapping_neg(");
                emitter.expr(operand)?;
                emitter.writer.write(")");
            }
            if wrap {
                emitter.writer.write(")");
            }
        }
        HirUnOp::Neg if expr_is_number_family(operand, emitter.types) => {
            let width = number_expr_width(operand, emitter.types)?;
            if width.is_decimal() {
                // D11.7: negation is exact; the store rounds.
                emitter.writer.write(&format!(
                    "{}({}(",
                    super::exact_int::helper(&DEC_STORE)?,
                    super::exact_int::helper(&DEC_NEG)?
                ));
                super::decimal::write_dec(emitter, operand)?;
                emitter.writer.write("), \"\", \"\")");
                return Ok(());
            }
            if wrap {
                emitter.writer.write("(");
            }
            let in_const = emitter.policy.in_const_item;
            if in_const {
                emitter.writer.write(trap_form::const_some_open());
            } else {
                emitter.writer.write(&trap_form::some_open());
            }
            emitter.writer.write(width.rust_type());
            emitter.writer.write("::checked_neg(");
            emitter.expr(operand)?;
            emitter.writer.write(")");
            emitter.writer.write(&if in_const {
                trap_form::const_some_close(NUMBER_OVERFLOW_MSG)
            } else {
                trap_form::some_close(TrapKind::Other(NUMBER_OVERFLOW_MSG))
            });
            if wrap {
                emitter.writer.write(")");
            }
        }
        _ => {
            emitter.writer.write(unop_to_rust(op));
            // A prefix token steals any operator- or block-shaped operand:
            // `!(a && b)` and `- (…) as i64` re-parse without the parens.
            if operand_needs_parens_in_operator(
                &expr_emission_shape(operand, emitter.types, emitter.codegen),
                RANK_UNARY,
                false,
            ) || matches!(operand.kind, HirExpressionKind::Unary(..))
            {
                emitter.writer.write("(");
                generate_expr_unwrapped(emitter, operand)?;
                emitter.writer.write(")");
            } else {
                generate_expr_unwrapped(emitter, operand)?;
            }
        }
    }

    Ok(())
}

pub(super) enum NullOperandShape {
    Dynamic,
    Option,
    Nil,
    Plain,
}

fn binary_has_nil_equality_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> bool {
    matches!(
        null_operand_shape(lhs, types, codegen),
        NullOperandShape::Nil
    ) || matches!(
        null_operand_shape(rhs, types, codegen),
        NullOperandShape::Nil
    )
}

fn nil_equality_is_positive(op: HirBinOp) -> bool {
    matches!(op, HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::Is)
}

fn generate_binary_nil_equality_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let eq = nil_equality_is_positive(op);
    let lhs_shape = null_operand_shape(lhs, emitter.types, emitter.codegen);
    let rhs_shape = null_operand_shape(rhs, emitter.types, emitter.codegen);

    if wrap {
        emitter.writer.write("(");
    }

    match (lhs_shape, rhs_shape) {
        (NullOperandShape::Nil, NullOperandShape::Nil) => {
            emitter.writer.write(if eq { "true" } else { "false" });
        }
        (NullOperandShape::Nil, other) => {
            generate_nil_shape_equality_with_emitter(emitter, other, Some(rhs), eq)?;
        }
        (other, NullOperandShape::Nil) => {
            generate_nil_shape_equality_with_emitter(emitter, other, Some(lhs), eq)?;
        }
        _ => {
            return Err(CodegenError {
                message: "nil equality lowering expected a `nihil` operand".to_owned(),
                args: Vec::new(),
            });
        }
    }

    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

pub(super) fn generate_nil_shape_equality_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    shape: NullOperandShape,
    expr: Option<&HirExpression>,
    eq: bool,
) -> Result<(), CodegenError> {
    match shape {
        NullOperandShape::Plain => emitter.writer.write(if eq { "false" } else { "true" }),
        NullOperandShape::Option => {
            // Use is_none/is_some so payload types need not implement PartialEq
            // (genus Option<Matrix4> == None otherwise demands Matrix4: PartialEq).
            let operand = expr.ok_or_else(|| CodegenError {
                message: "nil equality lowering expected a non-`nihil` operand".to_owned(),
                args: Vec::new(),
            })?;
            emitter.expr(operand)?;
            emitter
                .writer
                .write(if eq { ".is_none()" } else { ".is_some()" });
        }
        NullOperandShape::Dynamic => {
            let operand = expr.ok_or_else(|| CodegenError {
                message: "nil equality lowering expected a non-`nihil` operand".to_owned(),
                args: Vec::new(),
            })?;
            emitter.expr(operand)?;
            emitter.writer.write(if eq {
                " == faber::Valor::Nihil"
            } else {
                " != faber::Valor::Nihil"
            });
        }
        NullOperandShape::Nil => emitter.writer.write(if eq { "true" } else { "false" }),
    }
    Ok(())
}

fn membership_method_for_type(ty: Option<TypeId>, types: &TypeTable) -> &'static str {
    if ty.is_some_and(|id| crate::type_shape::type_id_is_map(id, types)) {
        "contains_key"
    } else {
        "contains"
    }
}

fn write_membership_text_as_string(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    let is_option_param = matches!(
        &expr.kind,
        HirExpressionKind::Path(def_id) if emitter.codegen.binding_stores_option(*def_id)
    );
    emitter.writer.write("ToString::to_string(&(");
    if is_option_param {
        if !super::narrow_shadow::write_shadowed_ref(
            emitter.codegen,
            emitter.types,
            expr,
            emitter.writer,
        ) {
            emitter.expr(expr)?;
            emitter.writer.write(".as_ref().unwrap()");
        }
    } else {
        emitter.expr(expr)?;
    }
    emitter.writer.write("))");
    Ok(())
}

/// Emit text substring containment while binding LHS strictly before RHS into
/// owned `String` temporaries so written evaluation order, single evaluation,
/// and borrow release before RHS side effects all hold.
fn write_text_membership_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    haystack: &HirExpression,
    needle: &HirExpression,
    haystack_first: bool,
    wrap: bool,
    negated: bool,
) -> Result<(), CodegenError> {
    let (first, second, first_name, second_name) = if haystack_first {
        (haystack, needle, "__haystack", "__needle")
    } else {
        (needle, haystack, "__needle", "__haystack")
    };
    if wrap && negated {
        emitter.writer.write("(");
    }
    if negated {
        emitter.writer.write("!");
    }
    emitter.writer.write("{ let ");
    emitter.writer.write(first_name);
    emitter.writer.write(": String = ");
    write_membership_text_as_string(emitter, first)?;
    emitter.writer.write("; let ");
    emitter.writer.write(second_name);
    emitter.writer.write(": String = ");
    write_membership_text_as_string(emitter, second)?;
    emitter
        .writer
        .write("; __haystack.contains(__needle.as_str()) }");
    if wrap && negated {
        emitter.writer.write(")");
    }
    Ok(())
}

fn generate_range_membership_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    member: &HirExpression,
    range: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    // `intra` honors the range's declared inclusivity via `continet`.
    if wrap {
        emitter.writer.write("(");
    }
    let bound_width = range
        .ty
        .and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::Range(bound, _) => crate::float_cell::effective_width(emitter.types, bound),
            _ => None,
        });
    let parts = if let HirExpressionKind::Range {
        start, end, step, ..
    } = &range.kind
    {
        Some((start.as_ref(), end.as_ref(), step.as_deref()))
    } else {
        None
    };
    let is_magnus = super::control::range_value_uses_magnus(emitter, range.ty, parts);
    let inline_carrier = if is_magnus {
        None
    } else if let Some((start, end, step)) = parts {
        let widths: Option<Vec<_>> = [Some(start), Some(end), step, Some(member)]
            .into_iter()
            .flatten()
            .map(|expr| {
                expr.ty
                    .and_then(|ty| crate::float_cell::effective_width(emitter.types, ty))
            })
            .collect();
        widths.as_deref().and_then(membership_integer_join)
    } else {
        None
    };
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &range.kind
    {
        if let Some(carrier) = inline_carrier {
            emitter
                .writer
                .write(&format!("{{ let __range_start: {carrier} = ("));
            emitter.expr_unwrapped(start)?;
            emitter
                .writer
                .write(&format!(") as {carrier}; let __range_end: {carrier} = ("));
            emitter.expr_unwrapped(end)?;
            emitter.writer.write(&format!(") as {carrier}"));
            if let Some(step) = step {
                emitter
                    .writer
                    .write(&format!("; let __range_step: {carrier} = ("));
                emitter.expr_unwrapped(step)?;
                emitter.writer.write(&format!(
                    ") as {carrier}; faber::trap::require(__range_step > 0, faber::Trap::RangeStep)"
                ));
            }
            emitter.writer.write("; faber::Intervallum::");
            emitter.writer.write(match (kind, step.is_some()) {
                (radix_hir::HirRangeKind::Inclusive, false) => "inclusive",
                (radix_hir::HirRangeKind::Exclusive, false) => "exclusive",
                (radix_hir::HirRangeKind::Inclusive, true) => "inclusive_per",
                (radix_hir::HirRangeKind::Exclusive, true) => "exclusive_per",
            });
            emitter.writer.write("(__range_start, __range_end");
            if step.is_some() {
                emitter.writer.write(", __range_step");
            }
            emitter.writer.write(") }");
        } else {
            super::control::generate_range_value_with_emitter(
                emitter,
                start,
                end,
                step.as_deref(),
                *kind,
                range.ty,
            )?;
        }
    } else if range
        .ty
        .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Range(..)))
    {
        emitter.expr(range)?;
    } else {
        // Typecheck resolves `InRange` only for an intervallum right
        // operand; any other shape reaching here is a contract break,
        // never a silent `false`.
        return Err(CodegenError {
            message: "range membership reached codegen without an intervallum right operand"
                .to_owned(),
            args: Vec::new(),
        });
    }
    if is_magnus {
        emitter.writer.write(".continet(");
        super::big_integer_int::write_ref(emitter, member)?;
        emitter.writer.write(")");
    } else {
        let member_width = member
            .ty
            .and_then(|ty| crate::float_cell::effective_width(emitter.types, ty));
        let carrier = if parts.is_some() {
            inline_carrier
        } else if let (Some(bound), Some(operand)) = (bound_width, member_width) {
            let joined = membership_integer_join(&[bound, operand]);
            joined.filter(|carrier| *carrier == crate::types::numeric_carrier_rust_type(bound))
        } else {
            None
        };
        if let Some(carrier) = carrier {
            emitter.writer.write(".continet(&((");
            generate_cast_operand(emitter, member)?;
            emitter.writer.write(&format!(") as {carrier}))"));
        } else {
            emitter.writer.write(".continet(&(");
            if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, member) {
                emitter.generate_narrowed_owned(member)?;
            } else {
                emitter.expr(member)?;
            }
            emitter.writer.write("))");
        }
    }
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

fn generate_between_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some(rhs_ty) = rhs.ty {
        match peeled_type_from_id(rhs_ty, emitter.types) {
            Type::Space(_) => {
                return Err(CodegenError {
                    message: "membership over spaces is not yet supported on Rust".to_owned(),
                    args: Vec::new(),
                });
            }
            Type::Ledger(..) => {
                return Err(CodegenError {
                    message: "membership over ledger is not yet supported on Rust".to_owned(),
                    args: Vec::new(),
                });
            }
            _ => {}
        }
    }
    if is_cord_text_expr(rhs, emitter.types) {
        return write_text_membership_expr(emitter, rhs, lhs, false, false, false);
    }
    if emitter.codegen.uses_shared_collection_handles()
        && matches!(rhs.kind, HirExpressionKind::Field(..))
        && let Some(Type::Map(key_ty, _)) = rhs.ty.map(|ty| type_from_id(ty, emitter.types))
    {
        // The collection is evaluated before the key. Capture its handle
        // without borrowing the RefCell until key evaluation has completed.
        emitter.writer.write("({ let __map = (");
        super::generate_postfix_receiver(emitter, rhs)?;
        emitter.writer.write(").clone(); let __key = (");
        emitter.expr_as_type(lhs, key_ty)?;
        emitter
            .writer
            .write(").clone(); let __result = __map.borrow().contains_key(&__key); __result })");
        return Ok(());
    }
    let membership_method = membership_method_for_type(rhs.ty, emitter.types);
    // The arg must borrow the collection's element shape: an unpromoted list
    // of string literals emits `Vec<&str>`, any other string collection
    // carries owned `String` (E0308 when the operand's reference disagrees).
    let str_literal_set = matches!(&rhs.kind, HirExpressionKind::Array(elements)
        if !elements.is_empty()
            && elements.iter().all(|element| matches!(element, HirArrayElement::Expr(elem)
                if matches!(elem.kind, HirExpressionKind::Literal(HirLiteral::String(_))))));
    if membership_method == "contains"
        && !emitter.policy.in_const_item
        && lhs_is_str_like_membership_operand(emitter, lhs)
    {
        if str_literal_set
            && let HirExpressionKind::Array(elements) = &rhs.kind
            && (rhs.ty.is_none() || rhs_is_string_list(emitter, rhs))
        {
            // WHY: comparing string-literal membership against a static
            // `&[&str]` slice avoids per-check `Vec<String>` allocations and
            // accepts `String`, `&String`, `&str`, and `Ascii` operands alike.
            emitter.writer.write("({ let __haystack: &[&str] = &[");
            for (index, element) in elements.iter().enumerate() {
                if index > 0 {
                    emitter.writer.write(", ");
                }
                if let HirArrayElement::Expr(elem) = element
                    && let HirExpressionKind::Literal(HirLiteral::String(sym)) = elem.kind
                {
                    // Emit literal haystack elements as plain `&str` so bounded
                    // string literal typing (`TextusN::new(...)`) cannot leak
                    // into `&[&str]` (E0308).
                    let text = super::literal::decoded_text_payload(emitter.codegen, sym);
                    super::literal::write_rust_string_literal(&text, emitter.writer);
                }
            }
            emitter.writer.write("]; let __needle = &(");
            emitter.generate_narrowed_use(lhs)?;
            emitter.writer.write(
                "); __haystack.iter().any(|__elem| *__elem == AsRef::<str>::as_ref(__needle)) })",
            );
            return Ok(());
        }
        if rhs_is_string_list(emitter, rhs) {
            // WHY: string lists can be `Vec<String>`, `Vec<&str>`, `&[&str]`,
            // or `ListaN<String, N>`. Comparing via `AsRef<str>` handles every
            // carrier combination without E0308 mismatches or repeated lhs eval.
            emitter.writer.write("({ let __haystack = &(");
            emitter.generate_narrowed_use(rhs)?;
            emitter.writer.write("); let __needle = &(");
            emitter.generate_narrowed_use(lhs)?;
            emitter.writer.write(
                "); __haystack.iter().any(|__elem| AsRef::<str>::as_ref(__elem) == AsRef::<str>::as_ref(__needle)) })",
            );
            return Ok(());
        }
    }
    emitter.writer.write("(");
    emitter.generate_narrowed_use(rhs)?;
    emitter.writer.write(").");
    emitter.writer.write(membership_method);
    let string_elems = !str_literal_set || str_list_promotes_owned_elements(emitter, rhs);
    let borrowed_operand = matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::String(_)))
        || use_site_ownership(emitter, lhs) == UseSiteOwnership::BorrowedText;
    if membership_method == "contains" && string_elems && borrowed_operand {
        emitter.writer.write("(&(");
        emitter.generate_narrowed_use(lhs)?;
        emitter.writer.write(").to_string())");
    } else if membership_method == "contains" && !string_elems && !borrowed_operand {
        emitter.writer.write("(&(");
        emitter.generate_narrowed_use(lhs)?;
        emitter.writer.write(").as_str())");
    } else if membership_method == "contains_key"
        && let HirExpressionKind::Literal(HirLiteral::String(sym)) = lhs.kind
    {
        // Emit string literal keys as plain `&str`: bounded literal typing
        // lowers through `TextusN::new(...)`, which `HashMap::contains_key`
        // cannot borrow as `String` (E0308/E0277), and `&"k"` is `&&str`.
        let key = emitter.codegen.resolve_symbol(sym);
        emitter.writer.write("(");
        super::literal::write_rust_string_literal(key, emitter.writer);
        emitter.writer.write(")");
    } else {
        emitter.writer.write("(&(");
        emitter.generate_narrowed_use(lhs)?;
        emitter.writer.write("))");
    }
    Ok(())
}

/// Whether `rhs` is a list/bounded-list/ranged-list of `textus` elements.
fn rhs_is_string_list(emitter: &ExprEmitter<'_, '_>, rhs: &HirExpression) -> bool {
    let Some(ty) = rhs.ty else {
        return false;
    };
    let (_, ty) = emitter.types.peel_access_marker(ty);
    let ty = crate::type_shape::option_inner_or_self(ty, emitter.types);
    let inner = match type_from_id(ty, emitter.types) {
        Type::Ref(_, inner) => type_from_id(inner, emitter.types),
        other => other,
    };
    matches!(
        inner,
        Type::Array(elem_ty)
            | Type::BoundedArray {
                element: elem_ty, ..
            }
            | Type::RangedArray {
                element: elem_ty, ..
            }
            if matches!(
                type_from_id(elem_ty, emitter.types),
                Type::Primitive(Primitive::String)
            )
    )
}

/// Whether `lhs` lowers to a Rust type implementing `AsRef<str>` (`String`,
/// `&str`, `Ascii`, or references to them) after flow narrowing.
fn lhs_is_str_like_membership_operand(emitter: &ExprEmitter<'_, '_>, lhs: &HirExpression) -> bool {
    lhs.ty.is_none_or(|ty| {
        let (_, ty) = emitter.types.peel_access_marker(ty);
        let ty = if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, lhs)
        {
            crate::type_shape::option_inner_or_self(ty, emitter.types)
        } else {
            ty
        };
        let inner = match type_from_id(ty, emitter.types) {
            Type::Ref(_, inner) => type_from_id(inner, emitter.types),
            other => other,
        };
        matches!(inner, Type::Primitive(Primitive::String | Primitive::Ascii))
    })
}

/// Whether a literal list at a membership site promotes its string elements to
/// owned `String`: painted `lista<textus>` (including bounded/ranged lists)
/// promotes through `expr_as_type`, except in `const` items where elements stay
/// borrowed `&str`.
fn str_list_promotes_owned_elements(emitter: &ExprEmitter<'_, '_>, rhs: &HirExpression) -> bool {
    !emitter.policy.in_const_item
        && matches!(
            rhs.ty.map(|id| type_from_id(id, emitter.types)),
            Some(
                Type::Array(elem_ty)
                    | Type::BoundedArray {
                        element: elem_ty, ..
                    }
                    | Type::RangedArray {
                        element: elem_ty, ..
                    }
            ) if matches!(emitter.types.get(elem_ty), Type::Primitive(Primitive::String))
        )
}

pub(super) fn null_operand_shape(
    expr: &HirExpression,
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> NullOperandShape {
    let Some(ty) = expr.ty.map(|ty| types.peel_access_marker(ty).1) else {
        return NullOperandShape::Plain;
    };

    // WHY: imported helper DefIds can collide with local optional parameter DefIds.
    // The expression's resolved type is authoritative for dynamic value carriers.
    if type_id_is_dynamic_value(ty, types) || type_id_is_value(ty, types) {
        return NullOperandShape::Dynamic;
    }

    if let HirExpressionKind::Path(def_id) = &expr.kind
        && codegen.binding_stores_option(*def_id)
    {
        return NullOperandShape::Option;
    }

    if type_id_is_option(ty, types) {
        NullOperandShape::Option
    } else if matches!(type_from_id(ty, types), Type::Primitive(Primitive::None)) {
        NullOperandShape::Nil
    } else {
        NullOperandShape::Plain
    }
}

fn is_list_arithmetic_operand(lhs: &HirExpression, rhs: &HirExpression, types: &TypeTable) -> bool {
    [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        )
    })
}

/// Element type of a `lista` (array) operand type, or `None` when the operand
/// type is absent or not a `lista`.
fn list_element_type(ty: Option<TypeId>, types: &TypeTable) -> Option<TypeId> {
    match type_from_id(ty?, types) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => Some(element),
        _ => None,
    }
}

fn generate_list_elementwise_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let lhs_element = list_element_type(lhs.ty, emitter.types);
    let rhs_element = list_element_type(rhs.ty, emitter.types);
    let lhs_is_list = lhs_element.is_some();
    let rhs_is_list = rhs_element.is_some();
    let Some(element_ty) = lhs_element.or(rhs_element) else {
        return Err(CodegenError {
            message: "lista elementwise operand type is missing".to_owned(),
            args: Vec::new(),
        });
    };
    let left = emitter.codegen.temp_name('t', lhs.id.0);
    let right = emitter.codegen.temp_name('t', rhs.id.0);
    // Borrow temps: elementwise reads are read-only over Copy numerics, so
    // the operand binding borrows instead of moving (E0382 on reuse) and the
    // walk iterates `iter().copied()`. The borrow prefix stays outside
    // `generate_narrowed_use` so operator- or block-shaped operands keep the
    // receiver parens (`&(a + b)`), while value operands borrow bare (`&m`).
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    if lhs_is_list {
        emitter.writer.write("&");
    }
    emitter.generate_narrowed_use(lhs)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    if rhs_is_list {
        emitter.writer.write("&");
    }
    emitter.generate_narrowed_use(rhs)?;
    emitter.writer.write("; ");
    if lhs_is_list && rhs_is_list {
        emitter.writer.write(&trap_form::require_open());
        emitter.writer.write(&left);
        emitter.writer.write(".len() == ");
        emitter.writer.write(&right);
        emitter.writer.write(&format!(
            ".len(), {}); ",
            trap_form::kind(trap_form::TrapKind::ListLength)
        ));
        emitter.writer.write(&left);
        emitter.writer.write(".iter().copied().zip(");
        emitter.writer.write(&right);
        emitter
            .writer
            .write(".iter().copied()).map(|(left, right)| ");
        write_list_element_binary(emitter, op, element_ty, "left", "right")?;
        emitter.writer.write(").collect::<Vec<_>>()");
    } else if lhs_is_list {
        emitter.writer.write(&left);
        emitter.writer.write(".iter().copied().map(|left| ");
        write_list_element_binary(emitter, op, element_ty, "left", &right)?;
        emitter.writer.write(").collect::<Vec<_>>()");
    } else if rhs_is_list {
        emitter.writer.write(&right);
        emitter.writer.write(".iter().copied().map(|right| ");
        write_list_element_binary(emitter, op, element_ty, &left, "right")?;
        emitter.writer.write(").collect::<Vec<_>>()");
    } else {
        return Err(CodegenError {
            message: "lista elementwise lowering requires a lista operand".to_owned(),
            args: Vec::new(),
        });
    }
    emitter.writer.write(" }");
    Ok(())
}

fn write_list_element_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    element_ty: TypeId,
    lhs: &str,
    rhs: &str,
) -> Result<(), CodegenError> {
    let numeric_kind = type_from_id(element_ty, emitter.types);
    if let Type::ModularWord(width) | Type::SaturatingWord(width) = numeric_kind {
        if width.is_non_native_int() {
            let modular = matches!(numeric_kind, Type::ModularWord(_));
            let (lo, hi) = width.integer_range().ok_or_else(|| CodegenError {
                message: "list element width has no finite range".to_owned(),
                args: Vec::new(),
            })?;
            let carrier = crate::types::numeric_carrier_rust_type(width);
            emitter.writer.write(&format!(
                "{{ let (__a, __b) = (({lhs}) as i128, ({rhs}) as i128); let __value = "
            ));
            if matches!(op, HirBinOp::Div) {
                let message = if modular {
                    MODULAR_WORD_DIVISION_FAILED_MSG
                } else {
                    NUMBER_DIVISION_FAILED_MSG
                };
                emitter.writer.write(&trap_form::some_open());
                emitter.writer.write("i128::checked_div(__a, __b)");
                emitter
                    .writer
                    .write(&trap_form::some_close(TrapKind::Other(message)));
                if width.is_signed_int() {
                    emitter.writer.write("; let __value = if __a % __b != 0 && ((__a < 0) != (__b < 0)) { __value - 1 } else { __value }");
                }
            } else {
                emitter
                    .writer
                    .write(&format!("__a {} __b", binop_to_rust(op)?));
            }
            emitter.writer.write("; ");
            if modular {
                write_word_reduced_value(emitter, width, |e| {
                    e.writer.write("__value");
                    Ok(())
                })?;
            } else {
                emitter
                    .writer
                    .write(&format!("__value.clamp({lo}_i128, {hi}_i128) as {carrier}"));
            }
            emitter.writer.write(" }");
            return Ok(());
        }
    }
    let method = match (numeric_kind, op) {
        (
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _),
            HirBinOp::Add,
        ) => Some(("checked_add", NUMBER_OVERFLOW_MSG)),
        (
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _),
            HirBinOp::Sub,
        ) => Some(("checked_sub", NUMBER_OVERFLOW_MSG)),
        (
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _),
            HirBinOp::Mul,
        ) => Some(("checked_mul", NUMBER_OVERFLOW_MSG)),
        (
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _),
            HirBinOp::Div,
        ) => Some(("checked_div", NUMBER_DIVISION_FAILED_MSG)),
        _ => None,
    };
    if let Some((method, message)) = method {
        let width = number_result_width(Some(element_ty), emitter.types)?;
        if width.is_decimal() {
            // decimal-widths D5: list elementwise decimal arithmetic rides
            // the same carrier rescale as scalar decimal binops.
            write_list_decimal_element_binary(emitter, op, lhs, rhs)?;
            return Ok(());
        }
        if width.is_non_native_int() {
            let (lo, hi) = width.integer_range().ok_or_else(|| CodegenError {
                message: "list element width has no finite range".to_owned(),
                args: Vec::new(),
            })?;
            let carrier = crate::types::numeric_carrier_rust_type(width);
            let tail = format!(
                "{:?}",
                format!(
                    " does not fit in `{}` (collection element)",
                    width.faber_spelling("integer")
                )
            );
            emitter.writer.write(&format!(
                "{{ let (__a, __b) = (({lhs}) as i128, ({rhs}) as i128); let __value = "
            ));
            emitter.writer.write(&trap_form::some_open());
            emitter.writer.write(&format!("i128::{method}(__a, __b)"));
            emitter
                .writer
                .write(&trap_form::some_close(TrapKind::Other(message)));
            if matches!(op, HirBinOp::Div) && width.is_signed_int() {
                emitter.writer.write("; let __value = if __a % __b != 0 && ((__a < 0) != (__b < 0)) { __value - 1 } else { __value }");
            }
            emitter.writer.write(&format!(
                "; if __value < {lo}_i128 || __value > {hi}_i128 {{ {}format_args!(\"{{}}{{}}\", __value, {tail})); }} __value as {carrier} }}",
                trap_form::fail_open()
            ));
            return Ok(());
        }
        emitter.writer.write(&trap_form::some_open());
        emitter.writer.write(width.rust_type());
        emitter.writer.write("::");
        emitter.writer.write(method);
        emitter.writer.write("(");
        emitter.writer.write(lhs);
        emitter.writer.write(", ");
        emitter.writer.write(rhs);
        emitter.writer.write(&format!(
            "){}",
            trap_form::some_close(TrapKind::Other(message))
        ));
        return Ok(());
    }
    emitter.writer.write(lhs);
    emitter.writer.write(" ");
    emitter.writer.write(binop_to_rust(op)?);
    emitter.writer.write(" ");
    emitter.writer.write(rhs);
    Ok(())
}

/// Emit one list-elementwise decimal operation: each element pair evaluates
/// exactly and rounds at the element store (D11.7).
fn write_list_decimal_element_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &str,
    rhs: &str,
) -> Result<(), CodegenError> {
    let item = match op {
        HirBinOp::Add => &DEC_ADD,
        HirBinOp::Sub => &DEC_SUB,
        HirBinOp::Mul => &DEC_MUL,
        HirBinOp::Div => &DEC_DIV,
        HirBinOp::Mod => &DEC_REM,
        _ => {
            return Err(CodegenError {
                message: "decimal lista binary called for non-arithmetic operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    let (store, helper, of) = (
        super::exact_int::helper(&DEC_STORE)?,
        super::exact_int::helper(item)?,
        super::exact_int::helper(&DEC_OF)?,
    );
    emitter.writer.write(&format!(
        "{store}({helper}({of}({lhs}), {of}({rhs})), \"\", \"\")"
    ));
    Ok(())
}

/// `≺ ≻ ≼ ≽` over two values of one `ordo` order by declared discriminant, not
/// by declaration position: each operand becomes its `i64` discriminant through
/// a `match` over the members, then the integers compare.
fn generate_order_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let rows = emitter
        .codegen
        .order_comparison_rows(lhs.id)
        .map(<[(radix_types::DefId, i64)]>::to_vec)
        .unwrap_or_default();
    if wrap {
        emitter.writer.write("(");
    }
    for (index, operand) in [lhs, rhs].into_iter().enumerate() {
        if index == 1 {
            emitter.writer.write(" ");
            emitter.writer.write(binop_to_rust(op)?);
            emitter.writer.write(" ");
        }
        emitter.writer.write("(match &(");
        emitter.expr(operand)?;
        emitter.writer.write(") { ");
        for (variant, value) in &rows {
            super::convert::write_variant_path(emitter, *variant);
            emitter.writer.write(&format!(" => {value}i64, "));
        }
        emitter.writer.write("})");
    }
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

pub(super) fn generate_binary_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
    word_route: Option<radix_hir::WordRouteFact>,
) -> Result<(), CodegenError> {
    if super::register_lift::try_generate_register_binary(emitter, op, lhs, rhs, result_ty)? {
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
    ) && super::queue_stack::has_arithmetic_operand(lhs, rhs, emitter.types)
    {
        return super::queue_stack::generate_binary(emitter, op, lhs, rhs, result_ty);
    }
    if super::big_integer_int::binary_is_big_integer(emitter, op, lhs, rhs, result_ty) {
        return super::big_integer_int::generate_binary(emitter, op, lhs, rhs, result_ty, wrap);
    }
    if super::exact_int::is_float_slot_constant(emitter, op, lhs, rhs, result_ty) {
        return super::exact_int::generate_float_slot_constant(emitter, op, lhs, rhs, result_ty);
    }
    // Compare fixed-limb integers in a common exact envelope, including
    // stored wide locals. Never cast either operand through a native integer.
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
    ) && let (Some(lw), Some(rw)) = (
        super::exact_int::integer_width(lhs, emitter.types),
        super::exact_int::integer_width(rhs, emitter.types),
    ) && (lw.is_over_128_int()
        || rw.is_over_128_int()
        || super::exact_int::needs_magnus_tree(emitter, lhs)
        || super::exact_int::needs_magnus_tree(emitter, rhs))
        && let (Some(a), Some(b)) = (
            super::exact_int::fixed_tree_limbs(emitter, lhs, lw)?,
            super::exact_int::fixed_tree_limbs(emitter, rhs, rw)?,
        )
    {
        let limbs = a.max(b);
        emitter.writer.write("(");
        super::exact_int::write_fixed_tree(emitter, lhs, lw, limbs)?;
        emitter.writer.write(".cmp_wide(&");
        super::exact_int::write_fixed_tree(emitter, rhs, rw, limbs)?;
        emitter.writer.write(") ");
        emitter.writer.write(binop_to_rust(op)?);
        emitter.writer.write(" ::core::cmp::Ordering::Equal)");
        return Ok(());
    }
    let lhs_peeled = lhs.ty.map(|ty| peeled_type_from_id(ty, emitter.types));
    if let Some(method) = match op {
        HirBinOp::BitAnd => Some("bit_and"),
        HirBinOp::BitOr => Some("bit_or"),
        HirBinOp::BitXor => Some("bit_xor"),
        _ => None,
    } && matches!(lhs_peeled, Some(Type::Pages { .. }))
    {
        emitter.writer.write("({ let __a = &(");
        emitter.expr(lhs)?;
        emitter.writer.write("); let __b = &(");
        emitter.expr(rhs)?;
        emitter.writer.write(&format!("); __a.{method}(__b) }})"));
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    ) && matches!(lhs_peeled, Some(Type::Pages { .. }))
    {
        let eq_op = if matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq) {
            "!="
        } else {
            "=="
        };
        emitter.writer.write("({ let __a = &(");
        emitter.expr(lhs)?;
        emitter.writer.write("); let __b = &(");
        emitter.expr(rhs)?;
        // `as_bytes` auto-derefs both bindings, so an owned source and a
        // borrowed (`&Paginae<N>`) source compare as the same byte slice.
        emitter
            .writer
            .write(&format!("); __a.as_bytes() {eq_op} __b.as_bytes() }})"));
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    ) && matches!(lhs_peeled, Some(Type::Set(_)))
        && (super::lazy_const_set_def(emitter.codegen, emitter.types, lhs).is_some()
            || super::lazy_const_set_def(emitter.codegen, emitter.types, rhs).is_some())
    {
        let eq_op = if matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq) {
            "!="
        } else {
            "=="
        };
        if wrap {
            emitter.writer.write("(");
        }
        emitter.writer.write("(");
        emitter.generate_narrowed_use(lhs)?;
        emitter.writer.write(") ");
        emitter.writer.write(eq_op);
        emitter.writer.write(" (");
        emitter.generate_narrowed_use(rhs)?;
        emitter.writer.write(")");
        if wrap {
            emitter.writer.write(")");
        }
        return Ok(());
    }
    match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            if tensor_element_through_refs(emitter, lhs).is_some()
                && tensor_element_through_refs(emitter, rhs).is_some() =>
        {
            // `≡ ≢` on two tensors compare whole values (shape, then elements).
            let negated = matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq);
            emitter.writer.write(if negated { "(!" } else { "(" });
            emitter.writer.write("(");
            emitter.generate_narrowed_use(lhs)?;
            emitter.writer.write(").aequalis(&(");
            emitter.expr(rhs)?;
            emitter.writer.write(")))");
        }
        HirBinOp::TrueDiv => {
            generate_true_division_with_emitter(emitter, lhs, rhs, result_ty, wrap)?;
        }
        HirBinOp::Shl | HirBinOp::Shr if expr_bits_width(lhs, emitter.types).is_some() => {
            generate_bits_shift_with_emitter(emitter, op, lhs, rhs)?;
        }
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
            if emitter.codegen.order_comparison_rows(lhs.id).is_some() =>
        {
            generate_order_comparison(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
            if crate::ordering::is_tuple_order(emitter.types, op, lhs) =>
        {
            // D1.4: tuples order lexicographically through `FaberOrd`.
            if wrap {
                emitter.writer.write("(");
            }
            super::write_contract_compare(emitter, lhs, rhs)?;
            emitter.writer.write(" ");
            emitter.writer.write(binop_to_rust(op)?);
            emitter.writer.write(" 0");
            if wrap {
                emitter.writer.write(")");
            }
        }
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
            if is_list_arithmetic_operand(lhs, rhs, emitter.types) =>
        {
            // A bounded result is the `ListaN` carrier, not the `Vec` the walk
            // collects into; the capacity is the operands' own, so the
            // conversion cannot overflow.
            let bounded = result_ty.is_some_and(|ty| {
                matches!(type_from_id(ty, emitter.types), Type::BoundedArray { .. })
            });
            if bounded && let Some(ty) = result_ty {
                let carrier = super::type_to_rust(emitter.codegen, ty, emitter.types);
                emitter
                    .writer
                    .write(&format!("faber::trap::ok(<{carrier}>::try_from_vec("));
            }
            generate_list_elementwise_with_emitter(emitter, op, lhs, rhs)?;
            if bounded {
                emitter.writer.write("), faber::Trap::Capacity)");
            }
        }
        HirBinOp::Add | HirBinOp::Sub
            if is_addita_family_operand(lhs, emitter.types)
                || is_addita_family_operand(rhs, emitter.types) =>
        {
            generate_addita_family_binop_with_emitter(emitter, lhs, rhs, op, result_ty)?;
        }
        HirBinOp::Add if is_unbounded_text_concat(lhs, rhs, result_ty, emitter.types) => {
            if emitter.policy.in_const_item {
                // Const items cannot construct heap `String` via `format!`.
                // Literal concatenations fold to one `&'static str`.
                generate_const_text_concat(emitter, lhs, rhs)?;
            } else if text_concat_is_long(lhs, rhs, emitter.types) {
                generate_text_concat(emitter, lhs, rhs)?;
            } else {
                // Narrowed Option storage must be unwrapped at value-use sites.
                emitter.writer.write("format!(\"{}{}\", ");
                emitter.generate_narrowed_owned(lhs)?;
                emitter.writer.write(", ");
                emitter.generate_narrowed_owned(rhs)?;
                emitter.writer.write(")");
            }
        }
        HirBinOp::Coalesce => generate_coalesce_expr_with_emitter(emitter, lhs, rhs)?,
        HirBinOp::InRange => {
            generate_range_membership_with_emitter(emitter, lhs, rhs, wrap)?;
        }
        HirBinOp::Between => {
            generate_between_expr_with_emitter(emitter, lhs, rhs)?;
        }
        HirBinOp::Contains | HirBinOp::NotContains => {
            let negated = matches!(op, HirBinOp::NotContains);
            let lhs_ty = lhs.ty.map(|ty| peeled_type_from_id(ty, emitter.types));
            match lhs_ty {
                Some(Type::Space(_)) => {
                    return Err(CodegenError {
                        message: "reverse membership over spaces is not yet supported on Rust"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
                Some(Type::Ledger(..)) => {
                    return Err(CodegenError {
                        message: "reverse membership over ledger is not yet supported on Rust"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
                Some(Type::Range(..)) => {
                    if wrap {
                        emitter.writer.write("(");
                    }
                    if negated {
                        emitter.writer.write("!");
                    }
                    generate_range_membership_with_emitter(emitter, rhs, lhs, false)?;
                    if wrap {
                        emitter.writer.write(")");
                    }
                }
                _ if is_cord_text_expr(lhs, emitter.types) => {
                    write_text_membership_expr(emitter, lhs, rhs, true, wrap, negated)?;
                }
                Some(
                    Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Set(_)
                    | Type::Map(_, _),
                ) => {
                    if wrap {
                        emitter.writer.write("(");
                    }
                    if negated {
                        emitter.writer.write("!");
                    }
                    generate_between_expr_with_emitter(emitter, rhs, lhs)?;
                    if wrap {
                        emitter.writer.write(")");
                    }
                }
                _ => {
                    return Err(CodegenError {
                        message:
                            "reverse membership requires a collection, range, or text left operand"
                                .to_owned(),
                        args: Vec::new(),
                    });
                }
            }
        }
        HirBinOp::NotInRange | HirBinOp::NotBetween => {
            // `∉` is the negation of the positive form's emission: both
            // positive forms end in a method call, so a prefix `!` binds to
            // the whole membership test.
            let positive = if matches!(op, HirBinOp::NotInRange) {
                HirBinOp::InRange
            } else {
                HirBinOp::Between
            };
            if wrap {
                emitter.writer.write("(");
            }
            emitter.writer.write("!");
            generate_binary_expr_with_emitter(emitter, positive, lhs, rhs, result_ty, false, None)?;
            if wrap {
                emitter.writer.write(")");
            }
        }
        HirBinOp::ApproxEq | HirBinOp::ApproxNotEq
            if binary_has_instant_operand(lhs, rhs, emitter.types) =>
        {
            generate_instant_compare_expr_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::ApproxEq | HirBinOp::ApproxNotEq
            if is_cord_text_expr(lhs, emitter.types) && is_cord_text_expr(rhs, emitter.types) =>
        {
            // MIR widens both cord-text operands before value comparison.
            generate_text_compare_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::ApproxEq | HirBinOp::ApproxNotEq => {
            generate_numeric_value_equality_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq => {
            generate_fuzzy_numeric_equality_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        _ if word_route.is_some()
            && matches!(op, HirBinOp::Div | HirBinOp::Mod)
            && super::exact_int::binary_is_exact(emitter, op, result_ty) =>
        {
            super::exact_int::generate_exact_binary(emitter, op, lhs, rhs, result_ty, word_route)?;
        }
        _ if super::exact_int::binary_is_exact(emitter, op, result_ty) => {
            super::exact_int::generate_exact_binary(emitter, op, lhs, rhs, result_ty, None)?;
        }
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            if binary_result_is_modular_word(result_ty, emitter.types) =>
        {
            generate_wrapping_modular_word_binary_with_emitter(
                emitter, op, lhs, rhs, result_ty, wrap,
            )?;
        }
        HirBinOp::Shl | HirBinOp::Shr
            if binary_result_is_modular_word(result_ty, emitter.types) =>
        {
            generate_wrapping_modular_word_shift_with_emitter(
                emitter, op, lhs, rhs, result_ty, wrap,
            )?;
        }
        HirBinOp::Mod if binary_result_is_float(result_ty, emitter.types) => {
            generate_float_floor_rem_with_emitter(emitter, lhs, rhs, result_ty)?;
        }
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            if binary_result_is_float(result_ty, emitter.types)
                && ((is_untyped_int_constant(lhs, emitter.types)
                    && expr_is_float_family(rhs, emitter.types))
                    || (is_untyped_int_constant(rhs, emitter.types)
                        && expr_is_float_family(lhs, emitter.types))) =>
        {
            // d11-6 ruling 20: an untyped integer constant beside a float is
            // that float. Rust has no `f64 / {integer}`.
            let parent_rank = rust_binop_rank(op);
            if wrap {
                emitter.writer.write("(");
            }
            write_float_constant_operand(emitter, lhs, parent_rank, false)?;
            emitter.writer.write(" ");
            emitter.writer.write(binop_to_rust(op)?);
            emitter.writer.write(" ");
            write_float_constant_operand(emitter, rhs, parent_rank, true)?;
            if wrap {
                emitter.writer.write(")");
            }
        }
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            if binary_result_is_bare_float(result_ty, emitter.types) =>
        {
            let parent_rank = rust_binop_rank(op);
            if wrap {
                emitter.writer.write("(");
            }
            generate_float_operand_with_emitter(emitter, lhs, parent_rank, false)?;
            emitter.writer.write(" ");
            emitter.writer.write(binop_to_rust(op)?);
            emitter.writer.write(" ");
            generate_float_operand_with_emitter(emitter, rhs, parent_rank, true)?;
            if wrap {
                emitter.writer.write(")");
            }
        }
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            if binary_result_is_number(result_ty, emitter.types) =>
        {
            generate_checked_number_binary_with_emitter(emitter, op, lhs, rhs, result_ty, wrap)?;
        }
        HirBinOp::Shl | HirBinOp::Shr if binary_result_is_number(result_ty, emitter.types) => {
            generate_wrapping_number_shift_with_emitter(emitter, op, lhs, rhs, result_ty, wrap)?;
        }
        HirBinOp::Eq
        | HirBinOp::NotEq
        | HirBinOp::StrictEq
        | HirBinOp::StrictNotEq
        | HirBinOp::Is
        | HirBinOp::IsNot
        | HirBinOp::Lt
        | HirBinOp::Gt
        | HirBinOp::LtEq
        | HirBinOp::GtEq
            if is_cord_text_expr(lhs, emitter.types) && is_cord_text_expr(rhs, emitter.types) =>
        {
            generate_text_compare_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::Eq
        | HirBinOp::NotEq
        | HirBinOp::StrictEq
        | HirBinOp::StrictNotEq
        | HirBinOp::Lt
        | HirBinOp::Gt
        | HirBinOp::LtEq
        | HirBinOp::GtEq
        | HirBinOp::Is
        | HirBinOp::IsNot
            if binary_has_instant_operand(lhs, rhs, emitter.types) =>
        {
            generate_instant_compare_expr_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::Eq
        | HirBinOp::NotEq
        | HirBinOp::StrictEq
        | HirBinOp::StrictNotEq
        | HirBinOp::Is
        | HirBinOp::IsNot
            if binary_has_dynamic_value_operand(lhs, rhs, emitter.types) =>
        {
            if wrap {
                emitter.writer.write("(");
            }
            let parent_rank = rust_binop_rank(op);
            generate_binary_dynamic_value_operand_with_emitter(emitter, lhs, parent_rank, false)?;
            emitter.writer.write(" ");
            emitter.writer.write(binop_to_rust(op)?);
            emitter.writer.write(" ");
            generate_binary_dynamic_value_operand_with_emitter(emitter, rhs, parent_rank, true)?;
            if wrap {
                emitter.writer.write(")");
            }
        }
        HirBinOp::Eq
        | HirBinOp::NotEq
        | HirBinOp::StrictEq
        | HirBinOp::StrictNotEq
        | HirBinOp::Is
        | HirBinOp::IsNot
            if binary_has_nil_equality_operand(lhs, rhs, emitter.types, emitter.codegen) =>
        {
            generate_binary_nil_equality_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
            if numeric_value_comparison_operands(lhs, rhs, emitter.types) =>
        {
            generate_numeric_value_equality_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
            if emitter.codegen.current_kernel()
                && super::exact_int::comparison_is_exact(emitter, lhs, rhs) =>
        {
            // Inside a kernel, equality observes mathematical values, not a
            // bounded cell: keep computed operands exact, as ordering does.
            generate_exact_integer_comparison(emitter, op, lhs, rhs, wrap)?;
        }
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
            generate_ordering_comparison_with_emitter(emitter, op, lhs, rhs, wrap)?;
        }
        // TENSOR-GLYPHS-1B: the glyph products dispatch on the typechecked
        // static-shape families. Each emitter emits a self-contained `{ }`
        // block, so the `wrap` parens are unnecessary.
        HirBinOp::Dot => generate_glyph_dot_with_emitter(emitter, lhs, rhs)?,
        HirBinOp::Cross => generate_glyph_cross_with_emitter(emitter, lhs, rhs)?,
        HirBinOp::TensorProduct => generate_glyph_tensor_product_with_emitter(emitter, lhs, rhs)?,
        HirBinOp::Hadamard | HirBinOp::HadamardDiv => {
            generate_glyph_hadamard_with_emitter(emitter, op, lhs, rhs)?;
        }
        HirBinOp::And
            if super::narrow_shadow::null_check_target(
                emitter.codegen,
                emitter.types,
                lhs,
                true,
            )
            .is_some() =>
        {
            generate_narrowed_and_with_emitter(emitter, lhs, rhs, wrap)?;
        }
        _ => generate_plain_binary_operator(emitter, op, lhs, rhs, wrap)?,
    }

    Ok(())
}

/// Preserve place-backed optional operands, but do not clone an already-owned
/// rvalue (such as an indexed `.cloned()` read or a call result). A decided
/// ownership plan remains authoritative for both coalesce lowering shapes.
fn write_coalesce_lhs_clone_suffix(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
) -> Result<(), CodegenError> {
    let clone = match super::planned_clone_at(emitter.codegen, lhs.id)? {
        Some(planned) => planned,
        None => matches!(lhs.kind, HirExpressionKind::Path(_)),
    };
    if clone {
        emitter.writer.write(").clone()");
    } else {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Append `.clone()` to a by-value coalesce fallback operand (`?? rhs`).
/// `unwrap_or` / `or` / the `vel` match arm consume the fallback, and a plain
/// Faber value read is reusable (D-8), so a named fallback place must survive
/// for its later reads instead of moving on the first coalesce (E0382).
/// Mirrors the lhs clone suffix decision.
fn write_coalesce_rhs_owned_clone_suffix(
    emitter: &mut ExprEmitter<'_, '_>,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let clone = match super::planned_clone_at(emitter.codegen, rhs.id)? {
        Some(planned) => planned,
        None => matches!(rhs.kind, HirExpressionKind::Path(_)),
    };
    if clone {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

/// Emit `lhs ?? rhs`: coalescing preserves Option shape when the right side is
/// also an Option, otherwise it unwraps with a plain fallback value.
/// Whether a coalesce fallback must be emitted against the option payload's
/// own type: owned `textus` needs the literal widened off `&str`.
fn coalesce_recovery_needs_payload_type(inner: TypeId, types: &TypeTable) -> bool {
    matches!(
        type_from_id(inner, types),
        Type::Primitive(Primitive::String)
    )
}

fn generate_coalesce_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let lhs_ty = match (&lhs.kind, lhs.ty) {
        (HirExpressionKind::Path(def_id), Some(lhs_type))
            if !matches!(type_from_id(lhs_type, emitter.types), Type::Option(_))
                && super::narrowed_option_storage_for(emitter.codegen, emitter.types, *def_id)
                && !super::binding_declared_option(emitter.codegen, emitter.types, *def_id) =>
        {
            // A bare `optional` parameter: its checked type is the payload
            // but it stores an Option, and no null test narrowed it, so the
            // fallback stays. A binding *declared* `T ∪ nihil` that reads as
            // `T` here was narrowed by a null test: the coalesce is then a
            // direct unwrap (the `_` arm below).
            Some(Type::Option(lhs_type))
        }
        _ => lhs.ty.map(|ty| type_from_id(ty, emitter.types)),
    };
    match lhs_ty {
        // A nullable-element tensor (an unresolved shifted edge view)
        // takes its scalar fallback through the fallible runtime
        // `coalesce`; the shared lift gate admits only this form.
        Some(Type::Tensor(element, _)) => {
            if let Type::Option(inner) = type_from_id(element, emitter.types) {
                let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                emitter.expr(lhs)?;
                emitter.writer.write(".coalesce(");
                emitter.expr_as_type(rhs, inner)?;
                emitter.writer.write(")");
                super::conversion_outcome::write_result_conversion_outcome_at(
                    emitter,
                    mark,
                    None,
                    crate::runtime_contract_tensor::ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL,
                    super::conversion_outcome::ResultAbort::Ok,
                )?;
            } else {
                emitter.generate_narrowed_owned(lhs)?;
            }
        }
        Some(Type::Option(inner)) if !rhs.is_effect_free_operand() => {
            // `vel` short-circuits (operator ruling 2026-09-24): an
            // effectful fallback runs only on `None`. A `match` keeps
            // `?`/`return` inside the fallback on the enclosing fn,
            // which an `unwrap_or_else` closure would not.
            let rhs_ty = rhs.ty.map(|ty| type_from_id(ty, emitter.types));
            emitter.writer.write("match (");
            emitter.expr(lhs)?;
            write_coalesce_lhs_clone_suffix(emitter, lhs)?;
            if matches!(rhs_ty, Some(Type::Option(_))) {
                emitter
                    .writer
                    .write(" { __vel @ Some(_) => __vel, None => ");
                emitter.expr(rhs)?;
                write_coalesce_rhs_owned_clone_suffix(emitter, rhs)?;
            } else {
                emitter.writer.write(" { Some(__vel) => __vel, None => ");
                if coalesce_recovery_needs_payload_type(inner, emitter.types) {
                    emitter.expr_as_type(rhs, inner)?;
                } else {
                    emitter.expr(rhs)?;
                    write_coalesce_rhs_owned_clone_suffix(emitter, rhs)?;
                }
            }
            emitter.writer.write(" }");
        }
        Some(Type::Option(inner)) => {
            emitter.writer.write("(");
            emitter.expr(lhs)?;
            write_coalesce_lhs_clone_suffix(emitter, lhs)?;
            let rhs_ty = rhs.ty.map(|ty| type_from_id(ty, emitter.types));
            if matches!(rhs_ty, Some(Type::Option(_))) {
                emitter.writer.write(".or(");
                emitter.expr(rhs)?;
                write_coalesce_rhs_owned_clone_suffix(emitter, rhs)?;
            } else if matches!(
                type_from_id(inner, emitter.types),
                Type::Primitive(Primitive::Value)
            ) && matches!(rhs_ty, Some(Type::Primitive(Primitive::None)))
            {
                emitter.writer.write(".unwrap_or(faber::Valor::Nihil");
            } else {
                emitter.writer.write(".unwrap_or(");
                if coalesce_recovery_needs_payload_type(inner, emitter.types) {
                    emitter.expr_as_type(rhs, inner)?;
                } else {
                    emitter.expr(rhs)?;
                    write_coalesce_rhs_owned_clone_suffix(emitter, rhs)?;
                }
            }
            emitter.writer.write(")");
        }
        Some(Type::Primitive(Primitive::None)) => {
            emitter.expr(rhs)?;
        }
        _ => {
            // ER-19 / F7: after `not is null`, typecheck narrows the
            // lhs HIR type to T and this arm would otherwise print
            // the Option binding in a T position (coalesce elided).
            // Unwrap Option storage; a non-option lhs stays identity.
            emitter.generate_narrowed_owned(lhs)?;
        }
    }
    Ok(())
}

fn generate_plain_binary_operator(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if wrap {
        emitter.writer.write("(");
    }
    let parent_rank = rust_binop_rank(op);
    let equality = matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Is
            | HirBinOp::IsNot
    );
    emit_equality_aware_operand(emitter, lhs, parent_rank, false, equality)?;
    emitter.writer.write(" ");
    emitter.writer.write(binop_to_rust(op)?);
    emitter.writer.write(" ");
    emit_equality_aware_operand(emitter, rhs, parent_rank, true, equality)?;
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// An operand of `==` / `!=` that is a place-alias bind (`let Point c ← a`
/// emits `let c: &Point = &a;`) is a Rust reference. Equality compares values
/// (need 39525819), so dereference the reference-typed side: `Point == &Point`
/// has no `PartialEq` impl (E0308) while `a == (*c)` does.
fn operand_is_alias_bind_reference(emitter: &ExprEmitter<'_, '_>, operand: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &operand.kind else {
        return false;
    };
    if emitter.codegen.local_alias_bind_source(*def_id).is_none() {
        return false;
    }
    let Some(ty) = operand.ty else {
        return false;
    };
    let core = emitter.types.peel_access_marker(ty).1;
    // Tensor, map, and set aliases are owned shared handles; optional
    // containers keep their own carrier. None is a bare `&T`.
    if matches!(
        type_from_id(core, emitter.types),
        Type::Tensor(..) | Type::Map(..) | Type::Set(..) | Type::Option(_)
    ) {
        return false;
    }
    crate::stmt::local_alias_bind_type(emitter.codegen, core, emitter.types)
}

fn emit_equality_aware_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
    parent_rank: u8,
    is_rhs: bool,
    equality: bool,
) -> Result<(), CodegenError> {
    if equality && operand_is_alias_bind_reference(emitter, operand) {
        emitter.writer.write("(*");
        generate_expr_unwrapped(emitter, operand)?;
        emitter.writer.write(")");
        return Ok(());
    }
    emit_operator_operand(emitter, operand, parent_rank, is_rhs)
}

/// `x != nihil && rhs` where `rhs` reads `x` narrowed: the test becomes the
/// pattern of a `match`, so `rhs` sees the rebound value and the short circuit
/// (`false` when absent) is unchanged.
fn generate_narrowed_and_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let Some(def_id) =
        super::narrow_shadow::null_check_target(emitter.codegen, emitter.types, lhs, true)
    else {
        return generate_plain_binary_operator(emitter, HirBinOp::And, lhs, rhs, wrap);
    };
    let name = emitter.codegen.resolve_def(def_id).to_owned();
    let rebound = super::narrow_shadow::with_narrow_shadow(emitter, def_id, |emitter| {
        if wrap {
            emitter.writer.write("(");
        }
        emitter.writer.write("match &");
        emitter.writer.write(&name);
        emitter.writer.write(" { Some(");
        emitter.writer.write(&name);
        emitter.writer.write(") => ");
        emitter.expr_unwrapped(rhs)?;
        emitter.writer.write(", None => false }");
        if wrap {
            emitter.writer.write(")");
        }
        Ok(())
    })?;
    if rebound {
        return Ok(());
    }
    generate_plain_binary_operator(emitter, HirBinOp::And, lhs, rhs, wrap)
}

// ---------------------------------------------------------------------------
// TENSOR-GLYPHS-1B: glyph product binop emitters
// ---------------------------------------------------------------------------
//
// The typecheck rank rules accept the built-in shape families (vector /
// matrix / tensor), so the shape dispatch here is the same families and any
// other shape is a codegen contract failure (fail closed, never silently emit
// `*`). Tensor arms route through the shared `faber::Tensor` runtime kernels.

/// `⋅` inner product by rank: vec⋅vec → dot, matrix⋅matrix → matmul,
/// matrix⋅vector → matvec, vector⋅matrix → row-vector ⋅ matrix,
/// tensor ranks 2–4 → tensor matmul.
fn generate_glyph_dot_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let lhs_ty = lhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type("⋅"))?;
    let rhs_ty = rhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type("⋅"))?;
    match (lhs_ty, rhs_ty) {
        (Type::Vector(elem_ty, _), Type::Vector(_, _)) => {
            generate_vector_productum(emitter, lhs, elem_ty, rhs)?;
        }
        (Type::Matrix(_, lhs_shape), Type::Matrix(_, _)) => {
            let (rows, columns) =
                crate::matrix_shape::literal_matrix_shape(lhs_shape, emitter.types)
                    .ok_or_else(|| glyph_static_shape_required("⋅"))?;
            generate_matrix_matmul(emitter, lhs, rows, columns, rhs)?;
        }
        (Type::Matrix(_, lhs_shape), Type::Vector(_, _)) => {
            let (rows, columns) =
                crate::matrix_shape::literal_matrix_shape(lhs_shape, emitter.types)
                    .ok_or_else(|| glyph_static_shape_required("⋅"))?;
            generate_matrix_applica(emitter, lhs, rows, columns, rhs)?;
        }
        (Type::Vector(_, lhs_width), Type::Matrix(_, rhs_shape)) => {
            let lhs_n = crate::vector_width::literal_vector_width(lhs_width, emitter.types)
                .ok_or_else(|| glyph_static_shape_required("⋅"))?;
            let (rhs_k, rhs_p) =
                crate::matrix_shape::literal_matrix_shape(rhs_shape, emitter.types)
                    .ok_or_else(|| glyph_static_shape_required("⋅"))?;
            generate_binop_vector_matrix_dot(emitter, lhs, rhs, lhs_n, rhs_k, rhs_p)?;
        }
        // WHY: rank-2 through rank-4 tensor×tensor contractions use the shared
        // runtime tensor matmul kernel and its exact-integer counterpart.
        (Type::Tensor(_, _), Type::Tensor(_, _)) => {
            generate_glyph_tensor_matmul(emitter, lhs, rhs)?;
        }
        _ => return Err(unsupported::glyph_binop(HirBinOp::Dot, Target::HirRust)),
    }
    Ok(())
}

/// `×` cross product: 3-vectors only (width-3 pin).
fn generate_glyph_cross_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let lhs_ty = lhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type("×"))?;
    let rhs_ty = rhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type("×"))?;
    let (Type::Vector(_, lhs_width), Type::Vector(_, _)) = (lhs_ty, rhs_ty) else {
        return Err(unsupported::glyph_binop(HirBinOp::Cross, Target::HirRust));
    };
    let width = crate::vector_width::literal_vector_width(lhs_width, emitter.types)
        .ok_or_else(|| glyph_static_shape_required("×"))?;
    generate_vector_transversum(emitter, lhs, width, rhs)?;
    Ok(())
}

/// `⊗` outer product: vector⊗vector → matrix (rank sum).
fn generate_glyph_tensor_product_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let lhs_ty = lhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type("⊗"))?;
    let rhs_ty = rhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type("⊗"))?;
    let (Type::Vector(_, lhs_width), Type::Vector(_, rhs_width)) = (lhs_ty, rhs_ty) else {
        return Err(unsupported::glyph_binop(
            HirBinOp::TensorProduct,
            Target::HirRust,
        ));
    };
    let rows = crate::vector_width::literal_vector_width(lhs_width, emitter.types)
        .ok_or_else(|| glyph_static_shape_required("⊗"))?;
    let columns = crate::vector_width::literal_vector_width(rhs_width, emitter.types)
        .ok_or_else(|| glyph_static_shape_required("⊗"))?;
    generate_binop_outer_product(emitter, lhs, rhs, rows, columns)?;
    Ok(())
}

fn is_addita_family_operand(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _)
        )
    })
}

/// Numeric `+`/`-` on tensor/vector/matrix: the live `addita` / `subtrahe` ops.
fn generate_addita_family_binop_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    op: HirBinOp,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    // The conjugation tokens route on the HIR op; the dispatch guard above
    // admits only `Add`/`Sub`, anything else is a codegen contract failure.
    let (rust_op, tensor_method) = match op {
        HirBinOp::Add => ("+", "addita"),
        HirBinOp::Sub => ("-", "subtrahe"),
        _ => return Err(unsupported::addita_family(op, Target::HirRust)),
    };
    let lhs_ty = lhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| unsupported::addita_family(op, Target::HirRust))?;
    let rhs_ty = rhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| unsupported::addita_family(op, Target::HirRust))?;
    match (lhs_ty, rhs_ty) {
        (Type::Vector(_, _), Type::Vector(_, _)) => {
            generate_vector_elementwise(emitter, lhs, rust_op, rhs)?;
        }
        (Type::Matrix(_, lhs_shape), Type::Matrix(_, _)) => {
            let (rows, columns) =
                crate::matrix_shape::literal_matrix_shape(lhs_shape, emitter.types)
                    .ok_or_else(|| unsupported::addita_family(op, Target::HirRust))?;
            generate_matrix_elementwise(emitter, lhs, rows, columns, rust_op, rhs)?;
        }
        (Type::Tensor(_, _), Type::Tensor(_, _)) => {
            generate_glyph_tensor_elementwise(emitter, lhs, rhs, tensor_method, result_ty)?;
        }
        _ => return Err(unsupported::addita_family(op, Target::HirRust)),
    }
    Ok(())
}

/// Emit tensor `+`/`-` as `.addita`/`.subtrahe` — the same recoverable kernels.
///
/// WHY: math happens in the ether, so a sum of narrow integer tensors is typed
/// at the wider element the checker computed (`tu8 + tu8` is `tu16`); an operand
/// whose carrier is narrower than that element widens first, so the kernel adds
/// at the wide type and never wraps or panics at the operand's width.
fn generate_glyph_tensor_elementwise(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    tensor_method: &str,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let wide = tensor_widening_carrier(emitter, lhs, result_ty);
    let recv_temp = emitter.codegen.temp_name('t', lhs.id.0);
    let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.writer.write("{ let ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(" = &");
    write_widened_tensor_operand(emitter, lhs, wide.as_ref(), true)?;
    emitter.writer.write("; ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(".");
    emitter.writer.write(tensor_method);
    emitter.writer.write("(&(");
    write_widened_tensor_operand(emitter, rhs, wide.as_ref(), false)?;
    emitter.writer.write(")) }");
    super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)
}

/// The Rust element types `(narrow, wide)` when a tensor sum's checked element
/// is a different integer carrier than its operands'.
fn tensor_widening_carrier(
    emitter: &ExprEmitter<'_, '_>,
    operand: &HirExpression,
    result_ty: Option<TypeId>,
) -> Option<(String, String)> {
    let Type::Tensor(result_elem, _) = type_from_id(result_ty?, emitter.types) else {
        return None;
    };
    let Type::Tensor(operand_elem, _) = type_from_id(operand.ty?, emitter.types) else {
        return None;
    };
    let is_int = |ty: TypeId| match type_from_id(ty, emitter.types) {
        Type::SizedNumeric(Primitive::Int, width) => width.integer_range().is_some(),
        _ => false,
    };
    (result_elem != operand_elem && is_int(result_elem) && is_int(operand_elem)).then(|| {
        (
            super::type_to_rust(emitter.codegen, operand_elem, emitter.types),
            super::type_to_rust(emitter.codegen, result_elem, emitter.types),
        )
    })
}

/// Emit one tensor operand, widened elementwise to the sum's carrier when
/// `wide` names one and the operand's own carrier is the narrow type.
fn write_widened_tensor_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
    wide: Option<&(String, String)>,
    narrowed_use: bool,
) -> Result<(), CodegenError> {
    let operand_matches_narrow = wide.is_some_and(|(narrow, _)| {
        operand
            .ty
            .is_some_and(|ty| match type_from_id(ty, emitter.types) {
                Type::Tensor(elem, _) => {
                    super::type_to_rust(emitter.codegen, elem, emitter.types) == *narrow
                }
                _ => false,
            })
    });
    let emit = |emitter: &mut ExprEmitter<'_, '_>| -> Result<(), CodegenError> {
        if narrowed_use {
            emitter.generate_narrowed_use(operand)
        } else {
            emitter.expr(operand)
        }
    };
    match wide {
        Some((narrow, wide)) if operand_matches_narrow => {
            emitter.writer.write("faber::trap::ok_static((&(");
            emit(emitter)?;
            emitter
                .writer
                .write(&format!(")).convert_elements(|v: {narrow}| v as {wide}))"));
            Ok(())
        }
        _ => emit(emitter),
    }
}

/// `⊙` Hadamard: identical built-in shapes → elementwise multiply.
fn generate_glyph_hadamard_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let (glyph, token, method) = match op {
        HirBinOp::HadamardDiv => ("⊘", "/", "divide"),
        _ => ("⊙", "*", "multiplica"),
    };
    let lhs_ty = lhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type(glyph))?;
    let rhs_ty = rhs
        .ty
        .map(|ty| type_from_id(ty, emitter.types))
        .ok_or_else(|| glyph_missing_type(glyph))?;
    match (lhs_ty, rhs_ty) {
        (Type::Vector(_, _), Type::Vector(_, _)) => {
            generate_vector_elementwise(emitter, lhs, token, rhs)?;
        }
        (Type::Matrix(_, lhs_shape), Type::Matrix(_, _)) => {
            let (rows, columns) =
                crate::matrix_shape::literal_matrix_shape(lhs_shape, emitter.types)
                    .ok_or_else(|| glyph_static_shape_required(glyph))?;
            generate_matrix_elementwise(emitter, lhs, rows, columns, token, rhs)?;
        }
        // WHY: tensor ⊙ and ⊘ lower to the same recoverable `faber::Tensor`
        // elementwise kernels as the `multiplica` and `divide` intrinsics —
        // one host carrier for identical-shape elementwise arithmetic.
        (Type::Tensor(_, _), Type::Tensor(_, _)) => {
            generate_glyph_tensor_hadamard(emitter, method, lhs, rhs)?;
        }
        _ => {
            return Err(unsupported::glyph_binop(op, Target::HirRust));
        }
    }
    Ok(())
}

/// Emit `lhs ⊙ rhs` (or `⊘`) on tensors as `.<method>(&rhs)` with the shared
/// tensor result outcome (mirrors the `TensorMul` / `TensorDiv` intrinsic path).
fn generate_glyph_tensor_hadamard(
    emitter: &mut ExprEmitter<'_, '_>,
    method: &str,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let recv_temp = emitter.codegen.temp_name('t', lhs.id.0);
    let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.writer.write("{ let ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(lhs)?;
    emitter.writer.write("; ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(".");
    emitter.writer.write(method);
    emitter.writer.write("(&(");
    emitter.expr(rhs)?;
    emitter.writer.write(")) }");
    super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)
}

/// Emit `lhs ⋅ rhs` on tensors through the element-appropriate matmul kernel
/// and the shared tensor result outcome (mirrors `TensorMatMul`).
fn generate_glyph_tensor_matmul(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let recv_temp = emitter.codegen.temp_name('t', lhs.id.0);
    let method = tensor_element_through_refs(emitter, lhs).map_or("matmul", |element| {
        tensor_matmul_method(element, emitter.types)
    });
    let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.writer.write("{ let ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(lhs)?;
    emitter.writer.write("; ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(".");
    emitter.writer.write(method);
    emitter.writer.write("(&(");
    emitter.expr(rhs)?;
    emitter.writer.write(")) }");
    super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)
}

/// Select the tensor contraction carrier without erasing float policy types.
///
/// WHY: the parallel runtime method requires concrete `Send + Sync` cells and
/// is reserved for ordinary `f32`/`f64` tensors. Policy floats and unresolved
/// generic cells keep the serial method; bounded integer contractions keep
/// their exact carrier until the final cell store.
pub(super) fn tensor_matmul_method(element_ty: TypeId, types: &TypeTable) -> &'static str {
    if radix_types::numeric_width::numerus_integer_width(types, element_ty)
        .is_some_and(|width| !width.is_unbounded())
    {
        return "matmul_exacta";
    }

    let mut concrete_element_ty = element_ty;
    while let Type::Alias(_, inner) = types.get(concrete_element_ty) {
        concrete_element_ty = *inner;
    }

    match types.get(concrete_element_ty) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(
            Primitive::Float,
            radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64,
        ) => "matmul_parallel_float",
        _ => "matmul",
    }
}

/// Emit `lhs[k] ⋅ rhs[k][p]` — row-vector ⋅ matrix → vector of the matrix's
/// column count. `lhs_n == rhs_k` is the typechecked inner-dim contract.
fn generate_binop_vector_matrix_dot(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    _lhs_n: u8,
    rhs_k: u8,
    rhs_p: u8,
) -> Result<(), CodegenError> {
    let left = emitter.codegen.temp_name('t', lhs.id.0);
    let right = emitter.codegen.temp_name('t', rhs.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.expr(lhs)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(rhs)?;
    emitter.writer.write("; std::array::from_fn::<_, ");
    emitter.writer.write(&rhs_p.to_string());
    emitter.writer.write(", _>(|column| (0..");
    emitter.writer.write(&rhs_k.to_string());
    emitter.writer.write(").map(|k| ");
    emitter.writer.write(&left);
    emitter.writer.write("[k] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[k][column]).sum::<");
    emitter.writer.write(&vector_element_rust(emitter, lhs));
    emitter.writer.write(">()) }");
    Ok(())
}

/// Rust spelling of a vector operand's element type, for an explicit
/// `sum::<T>()` that rustc cannot infer inside `from_fn::<_, N, _>`.
fn vector_element_rust(emitter: &ExprEmitter<'_, '_>, operand: &HirExpression) -> String {
    operand
        .ty
        .map(|ty| emitter.types.peel_access_marker(ty).1)
        .and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::Vector(element, _) | Type::Tensor(element, _) => Some(
                crate::types::type_to_rust(emitter.codegen, element, emitter.types),
            ),
            _ => None,
        })
        .unwrap_or_else(|| "_".to_owned())
}

fn glyph_missing_type(op: &str) -> CodegenError {
    CodegenError {
        message: format!("glyph product operator {op} lowering expected a typed operand"),
        args: vec![DiagnosticArg::new("op", op.to_owned())],
    }
}

fn glyph_static_shape_required(op: &str) -> CodegenError {
    CodegenError {
        message: format!("glyph product operator {op} requires a concrete static shape at codegen"),
        args: vec![DiagnosticArg::new("op", op.to_owned())],
    }
}

fn generate_checked_number_binary_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    let width = number_result_width(result_ty, emitter.types)?;
    if width.is_decimal() {
        return generate_decimal_binary_with_emitter(emitter, op, lhs, rhs);
    }
    let (method, message) = match op {
        HirBinOp::Add => ("checked_add", NUMBER_OVERFLOW_MSG),
        HirBinOp::Sub => ("checked_sub", NUMBER_OVERFLOW_MSG),
        HirBinOp::Mul => ("checked_mul", NUMBER_OVERFLOW_MSG),
        HirBinOp::Div => ("checked_div", NUMBER_DIVISION_FAILED_MSG),
        HirBinOp::Mod => ("checked_rem", NUMBER_DIVISION_FAILED_MSG),
        _ => {
            return Err(CodegenError {
                message: "checked numerus binary called for non-arithmetic operator".to_owned(),
                args: Vec::new(),
            });
        }
    };

    if wrap {
        emitter.writer.write("(");
    }
    let in_const = emitter.policy.in_const_item;
    if in_const {
        emitter.writer.write(trap_form::const_some_open());
    } else {
        emitter.writer.write(&trap_form::some_open());
    }
    emitter.writer.write(width.rust_type());
    emitter.writer.write("::");
    emitter.writer.write(method);
    emitter.writer.write("(");
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter.writer.write(", ");
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(")");
    emitter.writer.write(&if in_const {
        trap_form::const_some_close(message)
    } else {
        trap_form::some_close(TrapKind::Other(message))
    });
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Emit decimal arithmetic (D11.7): the operation evaluates exactly through the
/// `faber::dec` helpers and, read without an explicit store node, rounds
/// half-even to scale 8 where it is consumed as a stored carrier. Consumers
/// that keep the exact value (display, comparison, conversion sources,
/// operands of further arithmetic) call `decimal::write_dec` instead.
fn generate_decimal_binary_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&format!("{}(", super::exact_int::helper(&DEC_STORE)?));
    super::decimal::write_dec_binary(emitter, op, lhs, rhs)?;
    emitter.writer.write(", \"\", \"\")");
    Ok(())
}

/// Emit one binary arithmetic operand (CG2-R06 seam-1). A null-check-narrowed
/// binding keeps its `Option` storage, so the operand must be the reborrowed
/// inner place, not the bare `Option`. Optional `in` storage (`Option<&mut T>`)
/// reborrows via `.as_deref_mut().unwrap()` (no `Clone` bound) and is deref'd
/// to a `T` place; optional `de` storage (`Option<&T>`) unwraps via
/// `.clone().unwrap()` and is deref'd; by-value option storage clones an owned
/// `T`. Nullable-TYPE params (`de T ∪ nihil`, non-`sponte`, Rust `&Option<T>`
/// storage) skip the deref-parens branch — the unwrap suffix still yields an
/// owned value from the deref'd `Option<T>` place. Nullable-TYPE `in` params
/// (`&mut Option<T>`) take the deref-parens branch and reborrow the inner
/// `&mut T` via `.as_deref_mut()` like the optional-`in` shape. The
/// non-narrowed fall-through is `emitter.expr`, so nested operands keep their
/// wrap parens and non-narrowed emission stays byte-identical. Shared by the
/// checked integer, wrapping modular-word, wrapping shift, and float
/// emitters.
pub(super) fn write_narrowed_binary_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = &operand.kind
        && let Some(use_site_ty) = operand.ty
        && super::narrowed_union_storage_for(emitter.codegen, emitter.types, *def_id, use_site_ty)
    {
        super::generate_narrowed_union_member_extract(emitter, operand, use_site_ty)?;
        return Ok(());
    }
    if super::narrowed_use_requires_option_unwrap(emitter, operand)
        && let HirExpressionKind::Path(def_id) = &operand.kind
    {
        let deref_parens =
            super::deref_parens_narrowed_borrow(emitter.codegen, emitter.types, *def_id);
        if deref_parens {
            emitter.writer.write("(*");
        }
        if super::binding_stores_option_in_mut_position(emitter.codegen, emitter.types, *def_id) {
            // `.as_deref_mut()` reborrows from the binding directly; emit
            // the bare path so both `Option<&mut T>` and `&mut Option<T>`
            // storage keep the `(*x.as_deref_mut().unwrap())` shape.
            emitter.writer.write(emitter.codegen.resolve_def(*def_id));
        } else {
            emitter.expr_unwrapped(operand)?;
        }
        super::write_narrowed_option_unwrap_suffix(
            emitter.codegen,
            emitter.types,
            *def_id,
            emitter.writer,
        );
        if deref_parens {
            emitter.writer.write(")");
        }
        return Ok(());
    }
    emitter.expr(operand)
}

/// Emit `value` reduced to `width`'s K-bit pattern on its native carrier
/// (`numeric_carrier_rust_type`): the low K bits of the i128 value, and for a
/// signed width sign-extended from bit K-1 (`-3` lands as -3, `MIN / -1`
/// wraps to `MIN`). Balanced (embeds anywhere an expression goes),
/// const-compatible (casts, `&` and an `if` only), and `value` is written
/// exactly once.
pub(super) fn write_word_reduced_value(
    emitter: &mut ExprEmitter<'_, '_>,
    width: radix_types::numeric_width::NumericWidth,
    write_value: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let Some(bits) = width.int_bit_width() else {
        return Err(CodegenError {
            message: "modular word reduction expected a fixed integer width".to_owned(),
            args: Vec::new(),
        });
    };
    let carrier = crate::types::numeric_carrier_rust_type(width);
    let mask = (1i128 << bits) - 1;
    emitter.writer.write("({ let __p = (");
    write_value(emitter)?;
    emitter.writer.write(&format!(") as i128 & {mask}"));
    if width.is_signed_int() {
        let sign_bound = 1i128 << (bits - 1);
        let span = mask + 1;
        emitter.writer.write(&format!(
            "; if __p >= {sign_bound}_i128 {{ __p - {span}_i128 }} else {{ __p }}"
        ));
    } else {
        emitter.writer.write("; __p");
    }
    emitter.writer.write(&format!(" }}) as {carrier}"));
    Ok(())
}

fn generate_wrapping_modular_word_binary_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    let width = modular_word_result_width(result_ty, lhs, emitter.types)?;
    if matches!(op, HirBinOp::Div | HirBinOp::Mod) && width.is_signed_int() {
        return generate_signed_modular_floor_division(emitter, op, lhs, rhs, width, wrap);
    }
    let (method, message) = match op {
        HirBinOp::Add => ("wrapping_add", None),
        HirBinOp::Sub => ("wrapping_sub", None),
        HirBinOp::Mul => ("wrapping_mul", None),
        HirBinOp::Div => ("checked_div", Some(MODULAR_WORD_DIVISION_FAILED_MSG)),
        HirBinOp::Mod => ("checked_rem", Some(MODULAR_WORD_DIVISION_FAILED_MSG)),
        _ => {
            return Err(CodegenError {
                message: "modular word binary called for non-arithmetic operator".to_owned(),
                args: Vec::new(),
            });
        }
    };

    if wrap {
        emitter.writer.write("(");
    }
    let carrier = crate::types::numeric_carrier_rust_type(width);
    let emit_call = |emitter: &mut ExprEmitter<'_, '_>| -> Result<(), CodegenError> {
        if message.is_some() {
            if emitter.policy.in_const_item {
                emitter.writer.write(trap_form::const_some_open());
            } else {
                emitter.writer.write(&trap_form::some_open());
            }
        }
        emitter.writer.write(carrier);
        emitter.writer.write("::");
        emitter.writer.write(method);
        emitter.writer.write("(");
        write_narrowed_binary_operand(emitter, lhs)?;
        emitter.writer.write(", ");
        write_narrowed_binary_operand(emitter, rhs)?;
        emitter.writer.write(")");
        if let Some(message) = message {
            emitter.writer.write(&if emitter.policy.in_const_item {
                trap_form::const_some_close(message)
            } else {
                trap_form::some_close(TrapKind::Other(message))
            });
        }
        Ok(())
    };
    if width.is_non_native_int() {
        // The carrier wraps at its own 2^C; reduce to the width's K-bit ring
        // (sign-extended for signed widths) before the value escapes. A zero
        // divisor still traps through `checked_div`/`checked_rem`'s `None`.
        write_word_reduced_value(emitter, width, emit_call)?;
    } else {
        emit_call(emitter)?;
    }
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// D11.8: signed `modulus<W>` `/` and `%` floor on the representatives, a zero
/// divisor traps, and `MIN / -1` wraps to `MIN`. Computed exactly in `i128`
/// (every signed width fits) and reduced by the final `as` cast.
fn generate_signed_modular_floor_division(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    width: radix_types::numeric_width::NumericWidth,
    wrap: bool,
) -> Result<(), CodegenError> {
    if wrap {
        emitter.writer.write("(");
    }
    emitter.writer.write("{ let (__a, __b) = ((");
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter.writer.write(") as i128, (");
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(") as i128); ");
    if emitter.policy.in_const_item {
        emitter.writer.write(&format!(
            "if __b == 0 {{ panic!({MODULAR_WORD_DIVISION_FAILED_MSG:?}) }}; "
        ));
    } else {
        emitter.writer.write(&format!(
            "{}; ",
            trap_form::require(
                "__b != 0",
                TrapKind::Other(MODULAR_WORD_DIVISION_FAILED_MSG)
            )
        ));
    }
    emitter.writer.write("let __q = if __a % __b != 0 && ((__a < 0) != (__b < 0)) { __a / __b - 1 } else { __a / __b }; ");
    if width.is_non_native_int() {
        // The exact floor quotient/remainder in i128 reduces to the width's
        // own ring (`MIN / -1` wraps to `MIN`) before riding the carrier.
        if matches!(op, HirBinOp::Div) {
            write_word_reduced_value(emitter, width, |emitter| {
                emitter.writer.write("__q");
                Ok(())
            })?;
        } else {
            write_word_reduced_value(emitter, width, |emitter| {
                emitter.writer.write("(__a - __b * __q)");
                Ok(())
            })?;
        }
    } else if matches!(op, HirBinOp::Div) {
        emitter.writer.write("__q as ");
        emitter
            .writer
            .write(crate::types::numeric_carrier_rust_type(width));
    } else {
        emitter.writer.write("(__a - __b * __q) as ");
        emitter
            .writer
            .write(crate::types::numeric_carrier_rust_type(width));
    }
    emitter.writer.write(" }");
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// `modulus<W>` shifts are pure math (d11-6 ruling 10): the count is not
/// masked, and a count at or past the word's width shifts every bit out.
/// `checked_shl`/`checked_shr` return `None` exactly there.
fn generate_wrapping_modular_word_shift_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    let method = match op {
        HirBinOp::Shl => "checked_shl",
        HirBinOp::Shr => "checked_shr",
        _ => {
            return Err(CodegenError {
                message: "modular word shift called for non-shift operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    if wrap {
        emitter.writer.write("(");
    }
    let width = modular_word_result_width(result_ty, lhs, emitter.types)?;
    if width.is_non_native_int() {
        // K is the shift boundary, not the carrier's width: a count at or
        // past the word's width is refused here and the fill applies. The
        // shift itself runs in `i128` before reduction, so intermediate bits
        // crossing the carrier's edge are retained until the K-bit mask.
        // Casting the count to u128 sends negative signed values above the
        // boundary as well, matching a failed u32 conversion without calling
        // non-const conversion or Option methods. Each operand is evaluated
        // once. A shifted value can still cross the K-bit edge,
        // so the result reduces to the width's own ring before riding the
        // carrier (the fills are already in range and reduce to themselves).
        let bits = width.int_bit_width().ok_or_else(|| CodegenError {
            message: "modular word shift expected a fixed integer width".to_owned(),
            args: Vec::new(),
        })?;
        let shift = match op {
            HirBinOp::Shl => "<<",
            _ => ">>",
        };
        let fill = if width.is_signed_int() && matches!(op, HirBinOp::Shr) {
            "if __v < 0 { -1_i128 } else { 0_i128 }"
        } else {
            "0_i128"
        };
        emitter.writer.write("{ let __v = ");
        write_narrowed_binary_operand(emitter, lhs)?;
        emitter.writer.write("; let __count = (");
        write_narrowed_binary_operand(emitter, rhs)?;
        emitter.writer.write(") as u128; ");
        write_word_reduced_value(emitter, width, |emitter| {
            emitter.writer.write(&format!(
                "if __count < {bits}u128 {{ (__v as i128) {shift} (__count as u32) }} else {{ "
            ));
            emitter.writer.write(fill);
            emitter.writer.write(" }");
            Ok(())
        })?;
        emitter.writer.write(" }");
        if wrap {
            emitter.writer.write(")");
        }
        return Ok(());
    }
    if width.is_signed_int() && matches!(op, HirBinOp::Shr) {
        // Arithmetic shift: a count past the width leaves the sign fill.
        emitter.writer.write("{ let __v = ");
        write_narrowed_binary_operand(emitter, lhs)?;
        emitter.writer.write("; u32::try_from(");
        write_narrowed_binary_operand(emitter, rhs)?;
        emitter.writer.write(").ok().and_then(|count| ");
        emitter.writer.write(width.rust_type());
        emitter
            .writer
            .write("::checked_shr(__v, count)).unwrap_or(if __v < 0 { -1 } else { 0 }) }");
        if wrap {
            emitter.writer.write(")");
        }
        return Ok(());
    }
    emitter.writer.write("u32::try_from(");
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(").ok().and_then(|count| ");
    emitter.writer.write(width.rust_type());
    emitter.writer.write("::");
    emitter.writer.write(method);
    emitter.writer.write("(");
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter.writer.write(", count)).unwrap_or(0)");
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// The raw-bits width of `expr`'s type, if it is a `bN`.
fn expr_bits_width(expr: &HirExpression, types: &TypeTable) -> Option<radix_types::BitsWidth> {
    match type_from_id(expr.ty?, types) {
        Type::Bits(width) => Some(width),
        _ => None,
    }
}

/// `bN` shifts act at the type's width (operator ruling 2026-10-10, need
/// 6a13d711): bits shifted past the edge are dropped, a right shift fills with
/// zeros, a count at or past `N` gives all zeros (the count is not wrapped) and
/// a negative count is the runtime trap. `checked_shl`/`checked_shr` return
/// `None` exactly when the count reaches the width.
fn generate_bits_shift_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let Some(width) = expr_bits_width(lhs, emitter.types) else {
        return Err(CodegenError {
            message: "bits shift called for a non-bits operand".to_owned(),
            args: Vec::new(),
        });
    };
    let method = if matches!(op, HirBinOp::Shl) {
        "checked_shl"
    } else {
        "checked_shr"
    };
    let carrier = crate::types::bits_carrier_rust(width);
    let fail = crate::runtime_spelling::runtime_helper(&TRAP_FAIL);
    // A bare block on the left of `|` can parse as a statement in tail position.
    // Keep every shift block an expression, independent of operator precedence.
    emitter.writer.write("({ let __bits: ");
    emitter.writer.write(carrier);
    emitter.writer.write(" = ");
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter.writer.write("; let __count = ((");
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(") as i128); if __count < 0 { ");
    emitter.writer.write(&fail);
    emitter
        .writer
        .write("(\"negative shift count\") } u32::try_from(__count).ok().and_then(|count| ");
    emitter.writer.write(carrier);
    emitter.writer.write("::");
    emitter.writer.write(method);
    emitter.writer.write("(__bits, count)).unwrap_or(0) })");
    Ok(())
}

fn generate_wrapping_number_shift_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    let width = number_result_width(result_ty, emitter.types)?;
    let method = match op {
        HirBinOp::Shl => "wrapping_shl",
        HirBinOp::Shr => "wrapping_shr",
        _ => {
            return Err(CodegenError {
                message: "wrapping numerus shift called for non-shift operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    let shift_mask = numeric_width_bits(width) - 1;

    if wrap {
        emitter.writer.write("(");
    }
    emitter.writer.write(width.rust_type());
    emitter.writer.write("::");
    emitter.writer.write(method);
    emitter.writer.write("(");
    write_narrowed_binary_operand(emitter, lhs)?;
    emitter.writer.write(", (");
    write_narrowed_binary_operand(emitter, rhs)?;
    emitter.writer.write(" & ");
    emitter.writer.write(&shift_mask.to_string());
    emitter.writer.write(") as u32)");
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// `÷` (d11-6 rulings 15, 19c, 23): integer operands divide as the
/// typechecked float (`f32` for 8- and 16-bit operands, else `f64`) and an
/// integer zero divisor traps. Float and decimal operands emit exactly like `/`.
fn generate_true_division_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    if !super::exact_int::true_division_is_integer(emitter, lhs, rhs) {
        return generate_binary_expr_with_emitter(
            emitter,
            HirBinOp::Div,
            lhs,
            rhs,
            result_ty,
            wrap,
            None,
        );
    }
    if wrap {
        emitter.writer.write("(");
    }
    super::exact_int::generate_integer_true_division(emitter, lhs, rhs, result_ty)?;
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Float `%` (F9 ruling 29): `fmod`, then the divisor once when the signs
/// disagree (Python's definition); an exact multiple is a zero carrying the
/// divisor's sign. Rust's `%` alone is `fmod`. The operands are bound at the
/// result's width so literals and `f32` stay typed.
fn generate_float_floor_rem_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let float = match result_ty.and_then(|ty| crate::float_cell::effective_width(emitter.types, ty))
    {
        Some(radix_types::numeric_width::NumericWidth::F32) => "f32",
        _ => "f64",
    };
    emitter.writer.write(&format!("{{ let __a: {float} = "));
    write_float_constant_operand(emitter, lhs, 0, false)?;
    emitter.writer.write(&format!("; let __b: {float} = "));
    write_float_constant_operand(emitter, rhs, 0, false)?;
    emitter.writer.write(
        "; let __r = __a % __b; if __r == 0.0 { if __b < 0.0 { -0.0 } else { 0.0 } } else if (__r < 0.0) != (__b < 0.0) { __r + __b } else { __r } }",
    );
    Ok(())
}

fn generate_float_operand_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    parent_rank: u8,
    is_rhs: bool,
) -> Result<(), CodegenError> {
    if expr_is_number_family(expr, emitter.types) {
        emitter.writer.write("(");
        write_narrowed_binary_operand(emitter, expr)?;
        emitter.writer.write(" as f64)");
        return Ok(());
    }

    write_numeric_operand_cast_to_width(
        emitter,
        expr,
        radix_types::numeric_width::NumericWidth::F64,
        parent_rank,
        is_rhs,
        // Arithmetic joins have no comparison sibling; the operand itself is
        // never a bare literal here (integer-family literals take the direct
        // `as f64` branch above).
        false,
    )
}

/// One `≈` operand at `join_width`. Ruling 22: a decimal operand is first
/// unscaled to its value (`scaled / 10^scale`, the runner's `fuzzy_operand`);
/// everything else takes the ordinary numeric join cast.
fn write_fuzzy_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    join_width: radix_types::numeric_width::NumericWidth,
    parent_rank: u8,
    is_rhs: bool,
    sibling_is_numeric_literal: bool,
) -> Result<(), CodegenError> {
    if decimal_ordering_width(expr, emitter.types).is_some() {
        emitter
            .writer
            .write(&format!("({}(", super::exact_int::helper(&DEC_F64)?));
        super::decimal::write_dec(emitter, expr)?;
        emitter.writer.write(") as ");
        emitter.writer.write(join_width.rust_type());
        emitter.writer.write(")");
        return Ok(());
    }
    write_numeric_operand_cast_to_width(
        emitter,
        expr,
        join_width,
        parent_rank,
        is_rhs,
        sibling_is_numeric_literal,
    )
}

fn generate_fuzzy_numeric_equality_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    use crate::float_cell::effective_width;
    use radix_types::numeric_width::NumericWidth;

    if super::exact_int::fuzzy_is_exact(emitter, lhs, rhs) {
        return super::exact_int::generate_fuzzy_integer(emitter, op, lhs, rhs, wrap);
    }
    let join_width =
        if expr_is_float_family(lhs, emitter.types) || expr_is_float_family(rhs, emitter.types) {
            let lhs_width = lhs
                .ty
                .and_then(|ty| effective_width(emitter.types, ty))
                .unwrap_or(NumericWidth::F64);
            let rhs_width = rhs
                .ty
                .and_then(|ty| effective_width(emitter.types, ty))
                .unwrap_or(NumericWidth::F64);
            if matches!(lhs_width, NumericWidth::F64) || matches!(rhs_width, NumericWidth::F64) {
                NumericWidth::F64
            } else {
                NumericWidth::F32
            }
        } else {
            NumericWidth::F64
        };
    let rust_width = join_width.rust_type();
    let parent_rank = RANK_ADDITIVE;
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    let lhs_is_numeric_literal = expr_is_numeric_literal(lhs);
    let rhs_is_numeric_literal = expr_is_numeric_literal(rhs);
    if negated {
        emitter.writer.write("!(");
    } else if wrap {
        emitter.writer.write("(");
    }
    // The difference may consist entirely of unsuffixed literals. An
    // associated function fixes its type before Rust resolves `abs`.
    emitter.writer.write("(");
    emitter.writer.write(rust_width);
    emitter.writer.write("::abs(");
    write_fuzzy_operand(
        emitter,
        lhs,
        join_width,
        parent_rank,
        false,
        rhs_is_numeric_literal,
    )?;
    emitter.writer.write(" - ");
    write_fuzzy_operand(
        emitter,
        rhs,
        join_width,
        parent_rank,
        true,
        lhs_is_numeric_literal,
    )?;
    emitter.writer.write(") ");
    emitter.writer.write("<=");
    emitter.writer.write(" (");
    emitter.writer.write("1e-9");
    emitter.writer.write(rust_width);
    emitter.writer.write(" * ");
    emitter.writer.write(rust_width);
    emitter.writer.write("::abs(");
    write_fuzzy_operand(
        emitter,
        lhs,
        join_width,
        parent_rank,
        false,
        rhs_is_numeric_literal,
    )?;
    emitter.writer.write(").max(");
    emitter.writer.write(rust_width);
    emitter.writer.write("::abs(");
    write_fuzzy_operand(
        emitter,
        rhs,
        join_width,
        parent_rank,
        true,
        lhs_is_numeric_literal,
    )?;
    emitter.writer.write("))");
    emitter.writer.write(")");
    if negated || wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

fn generate_numeric_value_equality_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if let Some(shape) = super::exact_int::cross_family(emitter, lhs, rhs) {
        return super::exact_int::generate_cross_family_comparison(
            emitter, op, lhs, rhs, &shape, wrap,
        );
    }
    if super::exact_int::comparison_is_exact(emitter, lhs, rhs) {
        return generate_exact_integer_comparison(emitter, op, lhs, rhs, wrap);
    }
    // f3b: a decimal carrier is a scaled integer, so equality beside an
    // integer (or another decimal width) rescales both sides to the common
    // i128 scale, exactly like ordering.
    if decimal_ordering_width(lhs, emitter.types).is_some()
        || decimal_ordering_width(rhs, emitter.types).is_some()
    {
        return generate_decimal_ordering_with_emitter(emitter, op, lhs, rhs, wrap);
    }
    let lossless_integer_join =
        numeric_value_equality_needs_lossless_integer_join(lhs, rhs, emitter.types);
    if lossless_integer_join
        && let Some(u128_is_lhs) = mixed_u128_signed_comparison(lhs, rhs, emitter.types)
    {
        return generate_mixed_u128_signed_comparison(emitter, op, lhs, rhs, u128_is_lhs, wrap);
    }
    let join_width = numeric_value_equality_join_width_for_equality(lhs, rhs, emitter.types);
    let parent_rank = RANK_COMPARISON;
    if wrap {
        emitter.writer.write("(");
    }
    if lossless_integer_join {
        // WHY: I64 is not a valid common carrier for mixed signed/unsigned
        // values: `-1 as i64` collides with `u64::MAX as i64`. I128 represents
        // every supported signed and unsigned integer without reinterpretation.
        write_numeric_operand_cast_to_i128(emitter, lhs, RANK_COMPARISON, false)?;
    } else {
        write_numeric_operand_cast_to_width(
            emitter,
            lhs,
            join_width,
            parent_rank,
            false,
            expr_is_numeric_literal(rhs),
        )?;
    }
    emitter.writer.write(" ");
    emitter.writer.write(binop_to_rust(op)?);
    emitter.writer.write(" ");
    if lossless_integer_join {
        write_numeric_operand_cast_to_i128(emitter, rhs, RANK_COMPARISON, true)?;
    } else {
        write_numeric_operand_cast_to_width(
            emitter,
            rhs,
            join_width,
            parent_rank,
            true,
            expr_is_numeric_literal(lhs),
        )?;
    }
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Bound integer and decimal equality needs an explicit common Rust carrier:
/// Rust otherwise infers an out-of-width constant as the neighbor's type
/// (`u8_value == 300`), which both rejects valid Faber and can reject negative
/// constants. Keep float-family equality on its existing path; its precision
/// rules are separate.
fn numeric_value_comparison_operands(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> bool {
    let is_numeric = |expr: &HirExpression| {
        expr.ty.is_some_and(|ty| {
            matches!(
                type_from_id(ty, types),
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, _)
                    | Type::ModularWord(_)
                    | Type::SaturatingWord(_)
                    | Type::RangedInt { .. }
                    | Type::WitnessRangedInt { .. }
            )
        })
    };
    is_numeric(lhs) && is_numeric(rhs)
}

/// Compare two integers by exact value when one is a computed expression.
fn generate_exact_integer_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if wrap {
        emitter.writer.write("(");
    }
    super::exact_int::write_exact(emitter, lhs, true)?;
    emitter.writer.write(" ");
    emitter.writer.write(binop_to_rust(op)?);
    emitter.writer.write(" ");
    super::exact_int::write_exact(emitter, rhs, true)?;
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

// Pick a primitive carrier containing every operand's full Rust carrier domain.
fn membership_integer_join(widths: &[radix_types::NumericWidth]) -> Option<&'static str> {
    let mut signed = 0;
    let mut unsigned = 0;
    for &width in widths {
        let bits = u32::from(width.native_carrier_bits()?);
        if width.is_signed_int() {
            signed = signed.max(bits);
        } else if width.is_unsigned_int() {
            unsigned = unsigned.max(bits);
        } else {
            return None;
        }
    }
    let bits = if signed > 0 {
        signed.max(unsigned + u32::from(unsigned > 0))
    } else {
        unsigned
    };
    let carrier = match (signed > 0, bits) {
        (true, 1..=8) => "i8",
        (true, 9..=16) => "i16",
        (true, 17..=32) => "i32",
        (true, 33..=64) => "i64",
        (true, 65..=128) => "i128",
        (false, 1..=8) => "u8",
        (false, 9..=16) => "u16",
        (false, 17..=32) => "u32",
        (false, 33..=64) => "u64",
        (false, 65..=128) => "u128",
        _ => return None,
    };
    if widths
        .iter()
        .all(|&width| crate::types::numeric_carrier_rust_type(width) == carrier)
    {
        return None;
    }
    Some(carrier)
}

fn ordering_operand_needs_join_cast(
    expr: &HirExpression,
    join_width: radix_types::numeric_width::NumericWidth,
    types: &TypeTable,
) -> bool {
    use crate::float_cell::effective_width;
    expr.ty
        .and_then(|ty| effective_width(types, ty))
        .is_some_and(|from| from != join_width)
}

fn numeric_value_equality_join_width(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> radix_types::numeric_width::NumericWidth {
    use crate::float_cell::effective_width;
    use radix_types::numeric_width::NumericWidth;
    if expr_is_float_family(lhs, types) || expr_is_float_family(rhs, types) {
        NumericWidth::F64
    } else if expr_is_modular_word(lhs, types) && expr_is_modular_word(rhs, types) {
        let lhs_width = lhs.ty.and_then(|ty| effective_width(types, ty));
        let rhs_width = rhs.ty.and_then(|ty| effective_width(types, ty));
        match (lhs_width, rhs_width) {
            (Some(lw), Some(rw))
                if rw.int_bit_width().is_some_and(|bits| bits > 64)
                    && numeric_width_bits(rw) > numeric_width_bits(lw) =>
            {
                rw
            }
            (Some(lw), _) => lw,
            (_, Some(rw)) => rw,
            (None, None) => NumericWidth::U32,
        }
    } else if [lhs, rhs].iter().all(|expr| {
        expr.ty
            .and_then(|ty| effective_width(types, ty))
            .is_some_and(NumericWidth::is_unsigned_int)
    }) {
        let max_bits = [lhs, rhs]
            .iter()
            .filter_map(|expr| {
                expr.ty
                    .and_then(|ty| effective_width(types, ty))
                    .and_then(NumericWidth::int_bit_width)
            })
            .max()
            .unwrap_or(64);
        if max_bits > 64 {
            // Every value in these unsigned domains fits u128. Falling back to
            // u64 or i64 would truncate the upper bits before comparing.
            NumericWidth::UnsignedBits(128)
        } else {
            // Every value in these unsigned domains fits u64. An i64 join would
            // reinterpret the high bit and reverse ordering across 2^63.
            NumericWidth::U64
        }
    } else if [lhs, rhs].iter().any(|expr| {
        expr.ty
            .and_then(|ty| effective_width(types, ty))
            .is_some_and(|width| width.int_bit_width().is_some_and(|bits| bits > 64))
    }) {
        // Signed 65..=128-bit values fit i128; falling back to i64 truncates
        // the upper bits before comparing.
        NumericWidth::SignedBits(128)
    } else {
        NumericWidth::I64
    }
}

/// When a signed integer is compared against an unsigned 128-bit integer,
/// neither `i128` nor `u128` holds both full domains. Returns `Some(true)` if
/// the `u128` operand is on the left, `Some(false)` if it is on the right.
fn mixed_u128_signed_comparison(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> Option<bool> {
    use crate::float_cell::effective_width;
    let lhs_width = lhs.ty.and_then(|ty| effective_width(types, ty))?;
    let rhs_width = rhs.ty.and_then(|ty| effective_width(types, ty))?;
    let is_u128 = |width: radix_types::numeric_width::NumericWidth| {
        width.is_unsigned_int() && width.int_bit_width() == Some(128)
    };
    if is_u128(lhs_width) && rhs_width.is_signed_int() {
        Some(true)
    } else if lhs_width.is_signed_int() && is_u128(rhs_width) {
        Some(false)
    } else {
        None
    }
}

fn generate_mixed_u128_signed_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    u128_is_lhs: bool,
    wrap: bool,
) -> Result<(), CodegenError> {
    // Normalize `op` to compare `(u, s)` in that order.
    let cmp_op = if u128_is_lhs {
        op
    } else {
        match op {
            HirBinOp::Lt => HirBinOp::Gt,
            HirBinOp::LtEq => HirBinOp::GtEq,
            HirBinOp::Gt => HirBinOp::Lt,
            HirBinOp::GtEq => HirBinOp::LtEq,
            other => other,
        }
    };
    let symbol = binop_to_rust(cmp_op)?;
    let (neg_branch, join) = match cmp_op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq | HirBinOp::Lt | HirBinOp::LtEq => {
            ("__s >= 0", "&&")
        }
        HirBinOp::NotEq
        | HirBinOp::StrictNotEq
        | HirBinOp::ApproxNotEq
        | HirBinOp::Gt
        | HirBinOp::GtEq => ("__s < 0", "||"),
        _ => {
            return Err(CodegenError {
                message: "mixed u128/signed comparison called with unsupported operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    if wrap {
        emitter.writer.write("(");
    }
    // Bind operands in source order so side effects and failures stay left-to-right.
    if u128_is_lhs {
        emitter.writer.write("{ let __u: u128 = ");
        write_narrowed_binary_operand(emitter, lhs)?;
        emitter.writer.write("; let __s: i128 = ");
        write_numeric_operand_cast_to_i128(emitter, rhs, RANK_COMPARISON, true)?;
    } else {
        emitter.writer.write("{ let __s: i128 = ");
        write_numeric_operand_cast_to_i128(emitter, lhs, RANK_COMPARISON, false)?;
        emitter.writer.write("; let __u: u128 = ");
        write_narrowed_binary_operand(emitter, rhs)?;
    }
    emitter.writer.write(&format!(
        "; {neg_branch} {join} __u {symbol} (__s as u128) }}"
    ));
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Equality-only join width for modular words.
///
/// WHY: The ordering emitter shares `numeric_value_equality_join_width`, and
/// its landed cast shape is a regression floor. Keep that path unchanged while
/// exact equality avoids truncating a wider modular operand to the lhs width.
fn numeric_value_equality_join_width_for_equality(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> radix_types::numeric_width::NumericWidth {
    use crate::float_cell::effective_width;
    if expr_is_integer_word(lhs, types) && expr_is_integer_word(rhs, types) {
        match (
            lhs.ty.and_then(|ty| effective_width(types, ty)),
            rhs.ty.and_then(|ty| effective_width(types, ty)),
        ) {
            (Some(lhs_width), Some(rhs_width))
                if numeric_width_bits(rhs_width) > numeric_width_bits(lhs_width) =>
            {
                rhs_width
            }
            (Some(lhs_width), _) => lhs_width,
            (_, Some(rhs_width)) => rhs_width,
            (None, None) => numeric_value_equality_join_width(lhs, rhs, types),
        }
    } else {
        numeric_value_equality_join_width(lhs, rhs, types)
    }
}

fn numeric_value_equality_needs_lossless_integer_join(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> bool {
    use crate::float_cell::effective_width;
    let Some(lhs_width) = lhs.ty.and_then(|ty| effective_width(types, ty)) else {
        return false;
    };
    let Some(rhs_width) = rhs.ty.and_then(|ty| effective_width(types, ty)) else {
        return false;
    };
    (lhs_width.is_signed_int() && rhs_width.is_unsigned_int())
        || (lhs_width.is_unsigned_int() && rhs_width.is_signed_int())
}

fn write_numeric_operand_cast_to_i128(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    _parent_rank: u8,
    _is_rhs: bool,
) -> Result<(), CodegenError> {
    // The i128 join always casts, so the cast parens carry any operand shape —
    // except a proven-native operator, whose `+ - *` outranks nothing: a bare
    // `a as u16 + b as u16 as i128` would cast only `b`.
    let parens = super::ops::rust_as_operand_needs_parens(expr, emitter.types, emitter.codegen);
    emitter.writer.write("(");
    if parens {
        emitter.writer.write("(");
    }
    write_narrowed_binary_operand(emitter, expr)?;
    if parens {
        emitter.writer.write(")");
    }
    emitter.writer.write(" as i128)");
    Ok(())
}

fn write_numeric_operand_cast_to_width(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    join_width: radix_types::numeric_width::NumericWidth,
    parent_rank: u8,
    is_rhs: bool,
    sibling_is_numeric_literal: bool,
) -> Result<(), CodegenError> {
    use crate::float_cell::effective_width;
    let expr_ty = expr.ty.ok_or_else(|| CodegenError {
        message: "numeric value equality lowering expected a typed operand".to_owned(),
        args: Vec::new(),
    })?;
    // SCR-09P-06: a decimal-width operand whose Rust carrier already matches
    // the join width needs no cast (`d64 as i64` is identity at the carrier
    // level). The semantic width (D64) differs from the join width even
    // when the carrier coincides.
    let decimal_carrier_matches =
        decimal_carrier_matches_join_width(emitter.types, expr_ty, join_width);
    let needs_cast = !decimal_carrier_matches
        && effective_width(emitter.types, expr_ty).is_some_and(|from| from != join_width);
    if needs_cast {
        // A numeric literal takes a type suffix (`8_f64`) instead of `as
        // f64`: the suffix pins the same type with no redundant cast, and a
        // bare literal would infer i32 when it is a method receiver
        // (`(8).abs()`), changing the join's type. A literal joining a
        // sibling literal keeps the `as` cast — the constant-vs-constant
        // comparison must not fold into `eq_op`.
        if !sibling_is_numeric_literal && let Some(token) = numeric_literal_suffix_token(&expr.kind)
        {
            emitter.writer.write("(");
            emitter.writer.write(&token);
            emitter.writer.write("_");
            emitter
                .writer
                .write(crate::types::numeric_carrier_rust_type(join_width));
            emitter.writer.write(")");
            return Ok(());
        }
        // A join casts the complete operand; Rust `as` otherwise binds to
        // only the last term of an unparenthesized arithmetic expression.
        let parens = rust_as_operand_needs_parens(expr, emitter.types, emitter.codegen);
        emitter.writer.write("(");
        if parens {
            emitter.writer.write("(");
        }
        write_narrowed_binary_operand(emitter, expr)?;
        if parens {
            emitter.writer.write(")");
        }
        emitter.writer.write(" as ");
        emitter
            .writer
            .write(crate::types::numeric_carrier_rust_type(join_width));
        emitter.writer.write(")");
        return Ok(());
    }
    emit_operator_operand(emitter, expr, parent_rank, is_rhs)
}

/// Whether an expression is a bare numeric literal (int or float).
fn expr_is_numeric_literal(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Literal(
            HirLiteral::Int(_) | HirLiteral::Float(_) | HirLiteral::FloatText { .. }
        )
    )
}

/// The bare token of a numeric literal, for suffix-typed emission
/// (`8` → `8_f64`, `1.5` → `1.5_f32`). `None` for non-numeric literals.
fn numeric_literal_suffix_token(kind: &HirExpressionKind) -> Option<String> {
    match kind {
        HirExpressionKind::Literal(HirLiteral::Int(n)) => Some(n.to_string()),
        HirExpressionKind::Literal(
            HirLiteral::Float(f) | HirLiteral::FloatText { value: f, .. },
        ) => {
            let rendered = f.to_string();
            Some(if rendered.contains(['.', 'e', 'E']) {
                rendered
            } else {
                format!("{rendered}.0")
            })
        }
        _ => None,
    }
}

/// Whether a decimal-width operand's Rust carrier is the join width's Rust
/// type (D64 carries `i64`, matching an I64 join).
fn decimal_carrier_matches_join_width(
    types: &TypeTable,
    ty: TypeId,
    join_width: radix_types::numeric_width::NumericWidth,
) -> bool {
    let Type::SizedNumeric(Primitive::Int, width) = types.get(ty) else {
        return false;
    };
    if !width.is_decimal() {
        return false;
    }
    radix_codegen_shared::decimal::decimal_carrier_rust_type(*width)
        .is_some_and(|carrier| carrier == join_width.rust_type())
}

fn expr_is_number_family(expr: &HirExpression, types: &TypeTable) -> bool {
    binary_result_is_number(expr.ty, types)
}

fn expr_is_integer_word(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
        )
    })
}

fn expr_is_modular_word(expr: &HirExpression, types: &TypeTable) -> bool {
    binary_result_is_modular_word(expr.ty, types)
}

fn expr_is_float_family(expr: &HirExpression, types: &TypeTable) -> bool {
    binary_result_is_float(expr.ty, types)
}

/// Any float result: bare `fractus` or a sized float width.
fn binary_result_is_float(result_ty: Option<TypeId>, types: &TypeTable) -> bool {
    result_ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    })
}

/// An integer literal (possibly negated) whose HIR type is not a float.
fn is_untyped_int_constant(expr: &HirExpression, types: &TypeTable) -> bool {
    let literal = match &expr.kind {
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => inner,
        _ => expr,
    };
    matches!(literal.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
        && !expr_is_float_family(expr, types)
}

/// An untyped integer constant as a float literal; anything else through the
/// ordinary operand path.
fn write_float_constant_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    parent_rank: u8,
    is_rhs: bool,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(n))
            if !expr_is_float_family(expr, emitter.types) =>
        {
            emitter.writer.write(&format!("{n}.0"));
            Ok(())
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner)
            if is_untyped_int_constant(expr, emitter.types) =>
        {
            emitter.writer.write("(-");
            write_float_constant_operand(emitter, inner, RANK_UNARY, false)?;
            emitter.writer.write(")");
            Ok(())
        }
        _ => emit_operator_operand(emitter, expr, parent_rank, is_rhs),
    }
}

fn binary_result_is_bare_float(result_ty: Option<TypeId>, types: &TypeTable) -> bool {
    result_ty.is_some_and(|ty| matches!(type_from_id(ty, types), Type::Primitive(Primitive::Float)))
}

fn binary_result_is_number(result_ty: Option<TypeId>, types: &TypeTable) -> bool {
    result_ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
        )
    })
}

fn binary_result_is_modular_word(result_ty: Option<TypeId>, types: &TypeTable) -> bool {
    result_ty.is_some_and(|ty| matches!(type_from_id(ty, types), Type::ModularWord(_)))
}

fn number_expr_width(
    expr: &HirExpression,
    types: &TypeTable,
) -> Result<radix_types::numeric_width::NumericWidth, CodegenError> {
    number_result_width(expr.ty, types)
}

/// Declared width of a modular word result (preferring the destination-keyed
/// result type when operands carry plain or saturating policies).
fn modular_word_result_width(
    result_ty: Option<TypeId>,
    lhs: &HirExpression,
    types: &TypeTable,
) -> Result<radix_types::numeric_width::NumericWidth, CodegenError> {
    if let Some(ty) = result_ty
        && let Type::ModularWord(width) = type_from_id(ty, types)
    {
        return Ok(width);
    }
    modular_word_expr_width(lhs, types)
}

/// Declared width of a modular word expression — the shared width authority
/// for all `modulus<W>` codegen (carriers, shift masks, wrapping methods).
pub(super) fn modular_word_expr_width(
    expr: &HirExpression,
    types: &TypeTable,
) -> Result<radix_types::numeric_width::NumericWidth, CodegenError> {
    let ty = expr.ty.ok_or_else(|| CodegenError {
        message: "modular word operator lowering expected a typed operand".to_owned(),
        args: Vec::new(),
    })?;
    match type_from_id(ty, types) {
        Type::ModularWord(width) => Ok(width),
        _ => Err(CodegenError {
            message: "modular word operator lowering expected a modulus operand".to_owned(),
            args: Vec::new(),
        }),
    }
}

fn number_result_width(
    result_ty: Option<TypeId>,
    types: &TypeTable,
) -> Result<radix_types::numeric_width::NumericWidth, CodegenError> {
    use crate::float_cell::effective_width;
    let ty = result_ty.ok_or_else(|| CodegenError {
        message: "numerus operator lowering expected a typed result".to_owned(),
        args: Vec::new(),
    })?;
    effective_width(types, ty).ok_or_else(|| CodegenError {
        message: "numerus operator lowering expected an integer numeric result".to_owned(),
        args: Vec::new(),
    })
}

pub(super) fn numeric_width_bits(width: radix_types::numeric_width::NumericWidth) -> u32 {
    use radix_types::numeric_width::NumericWidth;
    match width {
        NumericWidth::I8 | NumericWidth::U8 => 8,
        NumericWidth::I16 | NumericWidth::U16 => 16,
        NumericWidth::I32 | NumericWidth::U32 => 32,
        NumericWidth::I64 | NumericWidth::U64 => 64,
        NumericWidth::SignedBits(_) | NumericWidth::UnsignedBits(_) => {
            u32::from(width.native_carrier_bits().unwrap_or(64))
        }
        NumericWidth::F16 | NumericWidth::BF16 => 16,
        NumericWidth::F32 | NumericWidth::F64 | NumericWidth::FloatBits(_) => 64,
        // decimal-widths D1: carrier bit widths until D5 defines decimal emit.
        // `inf` has no bit width; the `reject_unbounded_integer` gate stops it
        // before any operator is emitted (the bignum carrier is inf track U6r).
        NumericWidth::D64 | NumericWidth::DecimalBits(_) | NumericWidth::Inf => 64,
    }
}

fn binary_has_instant_operand(lhs: &HirExpression, rhs: &HirExpression, types: &TypeTable) -> bool {
    is_instant_expr(lhs, types) && is_instant_expr(rhs, types)
}

/// Emit text ordering or value equality as `&str` comparison.
///
/// WHY: D1.6 — Rust `str` order is UTF-8 byte order, which equals Unicode
/// code-point order; equality likewise compares the character sequence.
fn generate_text_compare_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if wrap {
        emitter.writer.write("(");
    }
    write_text_compare_operand(emitter, lhs)?;
    emitter.writer.write(" ");
    emitter.writer.write(binop_to_rust(op)?);
    emitter.writer.write(" ");
    write_text_compare_operand(emitter, rhs)?;
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

fn write_text_compare_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("AsRef::<str>::as_ref(");
    write_text_operand_as_str(emitter, expr)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_text_operand_as_str(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    // WHY: `sponte` parameters are `Option<T>` in Rust; text compares need the inner value.
    let is_option_param = matches!(&expr.kind, HirExpressionKind::Path(def_id) if emitter.codegen.binding_stores_option(*def_id));
    let needs_conversion = expr.ty.is_some_and(|ty| {
        matches!(
            peeled_type_from_id(ty, emitter.types),
            Type::Primitive(Primitive::Ascii)
                | Type::BoundedAscii { .. }
                | Type::BoundedString { .. }
        )
    });
    if needs_conversion {
        emitter.writer.write("(&");
    }
    if is_option_param {
        if !super::narrow_shadow::write_shadowed_ref(
            emitter.codegen,
            emitter.types,
            expr,
            emitter.writer,
        ) {
            emitter.expr(expr)?;
            emitter.writer.write(".as_ref().unwrap()");
        }
    } else {
        if !needs_conversion {
            emitter.writer.write("&");
        }
        emitter.expr(expr)?;
    }
    if needs_conversion {
        // A bounded expression can be represented by `String` after an
        // intrinsic such as `slice`. Both carriers display the text payload.
        emitter.writer.write(".to_string())");
    }
    Ok(())
}

fn is_instant_expr(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
        )
    })
}

fn generate_instant_compare_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if wrap {
        emitter.writer.write("(");
    }
    generate_instant_partial_cmp(emitter, lhs, rhs)?;
    match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::Is | HirBinOp::ApproxEq => {
            emitter
                .writer
                .write(".is_some_and(|ord| ord == std::cmp::Ordering::Equal)");
        }
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::IsNot | HirBinOp::ApproxNotEq => {
            emitter.writer.write(" != Some(std::cmp::Ordering::Equal)");
        }
        HirBinOp::Lt => {
            emitter
                .writer
                .write(".is_some_and(|ord| ord == std::cmp::Ordering::Less)");
        }
        HirBinOp::Gt => {
            emitter
                .writer
                .write(".is_some_and(|ord| ord == std::cmp::Ordering::Greater)");
        }
        HirBinOp::LtEq => {
            emitter
                .writer
                .write(".is_some_and(|ord| matches!(ord, std::cmp::Ordering::Less | std::cmp::Ordering::Equal))");
        }
        HirBinOp::GtEq => {
            emitter
                .writer
                .write(".is_some_and(|ord| matches!(ord, std::cmp::Ordering::Greater | std::cmp::Ordering::Equal))");
        }
        _ => {
            return Err(CodegenError {
                message: "instans comparison called for non-ordering operator".to_owned(),
                args: Vec::new(),
            });
        }
    }
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

fn generate_instant_partial_cmp(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.expr(lhs)?;
    emitter.writer.write(".partial_cmp_at_coarser(");
    emitter.expr(rhs)?;
    emitter.writer.write(")");
    Ok(())
}

fn binary_has_dynamic_value_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> bool {
    lhs.ty.is_some_and(|ty| type_id_is_dynamic_value(ty, types))
        || rhs.ty.is_some_and(|ty| type_id_is_dynamic_value(ty, types))
}

fn generate_binary_dynamic_value_operand_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    parent_rank: u8,
    is_rhs: bool,
) -> Result<(), CodegenError> {
    if expr
        .ty
        .is_some_and(|ty| type_id_is_dynamic_value(ty, emitter.types))
    {
        return emit_operator_operand(emitter, expr, parent_rank, is_rhs);
    }

    // Non-value operands convert through a call-shaped `Valor` conversion;
    // no precedence parens are needed for the value position.
    generate_expr_as_dynamic_value_with_emitter(emitter, expr)
}

/// Element type of a tensor object, looking through `&`/`&mut` references.
pub(super) fn tensor_element_through_refs(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Option<TypeId> {
    let mut ty = type_from_id(object.ty?, emitter.types);
    while let Type::Ref(_, inner) = ty {
        ty = type_from_id(inner, emitter.types);
    }
    match ty {
        Type::Tensor(elem, _) => Some(elem),
        _ => None,
    }
}

/// Element type of a fixed-shape matrix object, looking through access markers,
/// references, and aliases.
pub(super) fn matrix_element_through_refs(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Option<TypeId> {
    let mut ty = type_from_id(
        emitter.types.peel_access_marker(object.ty?).1,
        emitter.types,
    );
    loop {
        match ty {
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                ty = type_from_id(inner, emitter.types);
            }
            Type::Matrix(elem, _) => return Some(elem),
            _ => return None,
        }
    }
}

/// Pre-evaluate place sub-expressions (container indices or non-place bases)
/// into temporaries so they run before coordinate/value evaluation without
/// holding a mutable borrow across those expressions.
pub(in crate::expr) fn pre_eval_matrix_place(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    temps: &mut Vec<(radix_hir::HirId, String)>,
) -> Result<(), CodegenError> {
    match &object.kind {
        HirExpressionKind::Path(_) => Ok(()),
        HirExpressionKind::Field(base, _) | HirExpressionKind::NonNull(base, _) => {
            pre_eval_matrix_place(emitter, base, temps)
        }
        HirExpressionKind::Index(base, index) => {
            pre_eval_matrix_place(emitter, base, temps)?;
            if !matches!(index.kind, HirExpressionKind::Literal(_)) {
                let idx_temp = emitter.codegen.temp_name('i', index.id.0);
                emitter.writer.write(&format!("let {idx_temp} = "));
                match peeled_index_object_type(emitter, base) {
                    Some(Type::Map(..)) => emitter.expr(index)?,
                    Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }) => {
                        if !super::access::try_write_wide_list_index(emitter, index)? {
                            emitter.expr_unwrapped(index)?;
                        }
                    }
                    _ => emitter.expr_unwrapped(index)?,
                }
                emitter.writer.write("; ");
                temps.push((index.id, idx_temp));
            }
            Ok(())
        }
        _ => {
            let base_temp = emitter.codegen.temp_name('m', object.id.0);
            emitter.writer.write(&format!("let mut {base_temp} = "));
            emitter.expr(object)?;
            emitter.writer.write("; ");
            temps.push((object.id, base_temp));
            Ok(())
        }
    }
}

/// Emit a checked coordinate store into a fixed-shape matrix (`[[T; C]; R]`).
/// Pre-evaluates any place sub-expressions first, then coordinates and value,
/// and only then borrows the matrix mutably so both `matrices[i][[0, 0]]`
/// selector ordering and self-mutating coordinate/value expressions compile.
fn emit_matrix_index_store<F>(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    value_id: radix_hir::HirId,
    emit_value: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
{
    let mut temps = Vec::new();
    let coordinates = emitter.codegen.temp_name('c', index.id.0);
    let stored = emitter.codegen.temp_name('v', value_id.0);
    let matrix = emitter.codegen.temp_name('m', object.id.0);
    emitter.writer.write("{ ");
    pre_eval_matrix_place(emitter, object, &mut temps)?;
    emitter.writer.write(&format!("let {coordinates} = "));
    super::call::intrinsics::write_tensor_or_matrix_coordinate_list(emitter, index)?;
    emitter.writer.write(&format!("; let {stored} = "));
    emit_value(emitter)?;
    emitter.writer.write(&format!("; let {matrix} = &mut ("));
    write_assignment_place_object_with_temps(emitter, object, &temps)?;
    emitter.writer.write("); *");
    emitter.writer.write(&trap_form::some_open());
    emitter.writer.write(&format!(
        "(if {coordinates}.len() == 2 {{ \
         {matrix}.get_mut({coordinates}[0] as usize).and_then(|row| \
         row.get_mut({coordinates}[1] as usize)) \
         }} else {{ None }})"
    ));
    emitter.writer.write(&trap_form::some_close(TrapKind::Other(
        crate::runtime_contract_tensor::ERR_INDEX_OUT_OF_BOUNDS,
    )));
    emitter.writer.write(&format!(" = {stored}; }}"));
    Ok(())
}

/// The element store's value half: inside a kernel the device numeric model
/// applies (an exact integer value lands as one checked store, never
/// narrowed to the cell by an ordinary cast); otherwise the value converts
/// to the element type.
fn write_tensor_store_value(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    elem: TypeId,
) -> Result<(), CodegenError> {
    if emitter.codegen.current_kernel()
        && !matches!(
            value.kind,
            HirExpressionKind::Conversion {
                implicit: Some(_),
                ..
            }
        )
        && super::exact_int::store_applies(emitter, value, elem)
    {
        let site = radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Element,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        super::exact_int::generate_implicit_store(emitter, value, elem, &site)
    } else {
        emitter.expr_as_type(value, elem)
    }
}

pub(super) fn generate_assign_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Index(object, index) = &target.kind {
        // The object's type may carry an access marker (`o` bound by `copy m`).
        let map_ty = object
            .ty
            .map(|ty| type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types));
        if let Some(Type::Map(key_ty, value_ty)) = map_ty {
            return generate_map_insert_with_value(
                emitter,
                target,
                object,
                index,
                key_ty,
                value.id,
                |emitter| super::call::write_collection_insert_arg(emitter, value, value_ty),
            );
        }
        // WHY: tensor bracket assignment (`grid[idx] ← v`) is the FATAL index
        // form (K11-c): the runtime `index_set` carrier stores or panics with
        // the runner's fault text, with no `Result` channel for an enclosing
        // `⇥` function to catch. The checked method `ponde` is separate. The
        // object may be a `&mut Tensor` (`in` parameter), so references are
        // looked through. The index follows the same scalar/list boundary as
        // bracket read (DEFER-063).
        if let Some(elem) = tensor_element_through_refs(emitter, object) {
            // The plain-slice kernel body (§5.1) stores a proven
            // own-coordinate element through the per-iteration linear
            // binding; everything else keeps the coordinate-array accessors.
            let plain_linear = emitter
                .codegen
                .tensor_loop_plain_linear()
                .filter(|_| emitter.codegen.tensor_loop_index_proof(index).is_some());
            match emitter.codegen.tensor_loop_access_binding(object) {
                Some((TensorLoopAccessRole::Destination, access)) => {
                    // The admitted rank-two range body stores its proven
                    // own-coordinate element through the destination row
                    // slice; the stored value keeps `write_tensor_store_value`
                    // so every store check and its trap text are unchanged.
                    if let Some(rows) = emitter.codegen.tensor_loop_rows()
                        && emitter.codegen.tensor_loop_index_proof(index).is_some()
                    {
                        emitter
                            .writer
                            .write(&format!("{}[{} as usize] = ", rows.out, rows.column));
                        write_tensor_store_value(emitter, value, elem)?;
                        return Ok(());
                    }
                    emitter.writer.write(&access);
                    if let Some(linear) = plain_linear {
                        emitter.writer.write(".set_lane_at(");
                        emitter.writer.write(&linear);
                        emitter.writer.write(", ");
                        write_tensor_store_value(emitter, value, elem)?;
                        emitter.writer.write(")");
                        return Ok(());
                    }
                    emitter.writer.write(
                        if emitter.codegen.tensor_loop_index_proof(index).is_some() {
                            ".destination_set_lane(&"
                        } else {
                            ".destination_set(&"
                        },
                    );
                }
                Some((TensorLoopAccessRole::Source, _)) => {
                    return Err(CodegenError {
                        message: "tensor loop access attempted to write its read-only source"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
                None => {
                    emitter.expr(object)?;
                    // A bit-packed tensor stores through the element's native
                    // carrier: the generic accessor pins it at the call.
                    match crate::types::packed_tensor_element_width(elem, emitter.types) {
                        Some((_, carrier)) => {
                            emitter.writer.write(&format!(".index_set::<{carrier}>(&"));
                        }
                        None => emitter.writer.write(".index_set(&"),
                    }
                }
            }
            super::access::write_tensor_bracket_index_list(emitter, index)?;
            emitter.writer.write(", ");
            write_tensor_store_value(emitter, value, elem)?;
            emitter.writer.write(")");
            return Ok(());
        }
        if let Some(elem) = matrix_element_through_refs(emitter, object) {
            return emit_matrix_index_store(emitter, object, index, value.id, |emitter| {
                emitter.expr_as_type(value, elem)
            });
        }
    }

    let target_ty = expr_resolved_type(emitter, target);

    if let HirExpressionKind::Path(def_id) = &target.kind
        && super::ref_cursor::is_optional_ref_local(emitter.codegen, emitter.types, *def_id)
    {
        super::narrow_shadow::note_violation(emitter.codegen, *def_id, target);
        emitter.writer.write(emitter.codegen.resolve_def(*def_id));
        emitter.writer.write(" = ");
        return super::ref_cursor::write_optional_ref_value(emitter, value);
    }

    // A conditional re-point selects a place or an existing borrow, not an owned payload.
    if let HirExpressionKind::Path(def_id) = &target.kind
        && is_reference_binding(emitter, *def_id, target_ty)
        && target_ty.is_some_and(|ty| emitter.types.is_bounded_buffer(ty))
        && matches!(value.kind, HirExpressionKind::If { .. })
        && crate::stmt::bounded_conditional_sources(emitter.codegen, value, emitter.types)
    {
        emitter.writer.write(emitter.codegen.resolve_def(*def_id));
        emitter.writer.write(" = ");
        return crate::stmt::write_bounded_conditional_borrow(
            emitter.codegen,
            value,
            emitter.types,
            emitter.writer,
            emitter.policy,
        );
    }

    if let HirExpressionKind::Path(def_id) = &target.kind
        && is_reference_binding(emitter, *def_id, target_ty)
        && target_ty.is_some_and(|ty| emitter.types.is_bounded_buffer(ty))
        && matches!(
            value.kind,
            HirExpressionKind::If { .. } | HirExpressionKind::Match { .. }
        )
    {
        return Err(CodegenError::not_yet(
            "Rust target cannot borrow mixed or unsupported bounded view alternatives",
            vec![],
        ));
    }

    // Projected bounded sources are places too. Re-point to the projection,
    // not to a cloned element or a value assigned through the old view.
    if let HirExpressionKind::Path(def_id) = &target.kind
        && is_reference_binding(emitter, *def_id, target_ty)
        && target_ty.is_some_and(|ty| emitter.types.is_explicit_value(ty))
        && !matches!(value.kind, HirExpressionKind::Path(_))
        && crate::stmt::bounded_borrow_place(value, emitter.types)
    {
        emitter.writer.write(emitter.codegen.resolve_def(*def_id));
        emitter.writer.write(" = ");
        return write_alias_place_borrow(emitter, value, false);
    }

    // A mutable iterator item is an emitter-created reference, not a Faber
    // ref binding. Repoint it without storing through the old element.
    if let HirExpressionKind::Path(def_id) = &target.kind
        && emitter
            .codegen
            .mutable_item_binders
            .borrow()
            .contains(def_id)
    {
        if let HirExpressionKind::Path(source) = &value.kind
            && emitter.codegen.shared_capture(*source).is_none()
            && !emitter.codegen.self_alias_matches(*source)
            && !emitter.codegen.binding_is_parameter(*source)
            && !emitter.codegen.loop_binder_is_borrowed(*source)
            && emitter.codegen.local_alias_bind_source(*source).is_none()
            && emitter
                .codegen
                .stable_closure_captures
                .borrow()
                .last()
                .is_some_and(|captures| captures.contains(source))
        {
            let scratch = format!("__faber_loop_rebind_{}", def_id.0);
            emitter.writer.write(&format!("{{ {scratch} = "));
            emitter.writer.write(emitter.codegen.resolve_def(*source));
            emitter.writer.write(&format!(
                ".clone(); {} = &mut {scratch}; }}",
                emitter.codegen.resolve_def(*def_id)
            ));
            return Ok(());
        }
        return Err(CodegenError::not_yet(
            "unsupported mutable loop binder rebind source",
            vec![DiagnosticArg::new(
                "issue",
                "mutable_loop_binder_rebind_source",
            )],
        ));
    }

    // Re-pointing a reference binding (a `ref` parameter or a `ref` local) rebinds
    // the name to another place; it never stores through the old one. The
    // source is borrowed as a place (`&x`), or passed on as is when it already
    // is a reference.
    if let HirExpressionKind::Path(def_id) = &target.kind
        && is_reference_binding(emitter, *def_id, target_ty)
        && matches!(value.kind, HirExpressionKind::Path(_))
    {
        let name = emitter.codegen.resolve_def(*def_id).to_owned();
        emitter.writer.write(&name);
        emitter.writer.write(" = ");
        if let HirExpressionKind::Path(source) = &value.kind
            && emitter.codegen.binding_param_mode(*source) == Some(HirParamMode::Ref)
        {
            emitter.writer.write(emitter.codegen.resolve_def(*source));
        } else {
            emitter.writer.write("&");
            write_assignment_place(emitter, value)?;
        }
        return Ok(());
    }

    if let HirExpressionKind::Path(def_id) = &target.kind
        && let Some(kind) = emitter.codegen.closure_private_cell(*def_id)
    {
        return write_closure_private_cell_store(emitter, *def_id, kind, target_ty, value);
    }

    if let HirExpressionKind::Path(def_id) = &target.kind
        && let Some(kind) = emitter.codegen.shared_capture(*def_id)
    {
        return write_shared_capture_store(emitter, *def_id, kind, target_ty, value);
    }

    // D9.2: a field write through a genus union stores into the live member.
    if let HirExpressionKind::Field(object, field) = &target.kind
        && super::union_dispatch::try_generate_union_field_assign(
            emitter, object, *field, target_ty, value,
        )?
    {
        return Ok(());
    }

    // Release any RHS borrow of shared state before the store's borrow_mut(),
    // and evaluate any non-literal list selectors before opening that guard.
    if let HirExpressionKind::Field(object, field) = &target.kind
        && (super::access::field_is_shared(emitter, object, *field)
            || field_root_is_shared_refcell(emitter, object))
        && super::access::boxed_field_of_object(emitter, object, *field).is_none()
    {
        let stored = emitter.codegen.scratch(Scratch::SharedStore);
        emitter.writer.write("{ ");
        let temps = super::list_place::emit_list_selector_temps(emitter, target)?;
        emitter.writer.write(&format!("let {stored} = "));
        write_assignment_value(emitter, target_ty, value)?;
        emitter.writer.write("; ");
        write_assignment_place_with_temps(emitter, target, &temps)?;
        emitter.writer.write(&format!(" = {stored}; }}"));
        return Ok(());
    }

    // Evaluate every non-literal list selector along a nested place projection
    // before borrowing any receiver mutably. In particular, an inner selector
    // may itself read from the same RefCell as the outer or inner receiver.
    if super::list_place::has_nonliteral_list_selector(emitter, target) {
        emitter.writer.write("{ ");
        let temps = super::list_place::emit_list_selector_temps(emitter, target)?;
        write_assignment_place_with_temps(emitter, target, &temps)?;
        emitter.writer.write(" = ");
        write_assign_rhs(emitter, target, target_ty, value)?;
        emitter.writer.write("; }");
        return Ok(());
    }

    // Place emit: field/index assignment must not clone the LHS (clone() is not
    // a place — E0070). Field *loads* still clone via generate_field_expr.
    write_assignment_place(emitter, target)?;
    emitter.writer.write(" = ");
    write_assign_rhs(emitter, target, target_ty, value)
}

fn write_assign_rhs(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    target_ty: Option<TypeId>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    // D12.2: a nullable recursive field stores `Option<Box<T>>` and has no
    // unboxed place, so the value is boxed on the way in. Direct recursive
    // fields assign through their `(*o.f)` place and need nothing here.
    if let HirExpressionKind::Field(object, field) = &target.kind
        && let Some(boxed @ crate::recursive_fields::BoxedField::Nullable) =
            super::access::boxed_field_of_object(emitter, object, *field)
    {
        return super::collection::write_boxed_field_value(
            emitter,
            boxed,
            value,
            |emitter, option_carrier| {
                let target = if option_carrier {
                    target_ty
                } else {
                    target_ty.map(|ty| crate::type_shape::option_inner_or_self(ty, emitter.types))
                };
                write_assignment_value(emitter, target, value)
            },
        );
    }
    write_assignment_value(emitter, target_ty, value)
}

/// Whether a field place is rooted in a shared captured `Rc<RefCell>` binding.
fn field_root_is_shared_refcell(emitter: &ExprEmitter<'_, '_>, object: &HirExpression) -> bool {
    let mut root = object;
    while let HirExpressionKind::Field(inner, _) = &root.kind {
        root = inner;
    }
    matches!(&root.kind, HirExpressionKind::Path(def_id)
        if emitter.codegen.shared_capture(*def_id) == Some(crate::module::SharedCellKind::RefCell))
}

/// Store into a closure-private loop-binder cell (`Cell`/`RefCell`, not `Rc`).
fn write_closure_private_cell_store(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: radix_hir::DefId,
    kind: crate::module::SharedCellKind,
    target_ty: Option<TypeId>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    let name = emitter.codegen.resolve_def(def_id).to_owned();
    match kind {
        crate::module::SharedCellKind::Cell => {
            emitter.writer.write(&name);
            emitter.writer.write(".set(");
            write_assignment_value(emitter, target_ty, value)?;
            emitter.writer.write(")");
        }
        crate::module::SharedCellKind::RefCell => {
            let stored = emitter.codegen.scratch(Scratch::SharedStore);
            emitter.writer.write(&format!("{{ let {stored} = "));
            write_assignment_value(emitter, target_ty, value)?;
            emitter.writer.write("; *");
            emitter.writer.write(&name);
            emitter
                .writer
                .write(&format!(".borrow_mut() = {stored}; }}"));
        }
    }
    Ok(())
}

/// Store into a shared captured binding (operator ruling 2026-09-24).
///
/// `Rc<Cell<T>>` stores with `set`. `Rc<RefCell<T>>` evaluates the value in
/// its own `let` first, so a read of the same cell on the right-hand side
/// releases its borrow before the store borrows mutably.
fn write_shared_capture_store(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: radix_hir::DefId,
    kind: crate::module::SharedCellKind,
    target_ty: Option<TypeId>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    let name = emitter.codegen.resolve_def(def_id).to_owned();
    match kind {
        crate::module::SharedCellKind::Cell => {
            emitter.writer.write(&name);
            emitter.writer.write(".set(");
            write_assignment_value(emitter, target_ty, value)?;
            emitter.writer.write(")");
        }
        crate::module::SharedCellKind::RefCell => {
            let stored = emitter.codegen.scratch(Scratch::SharedStore);
            emitter.writer.write(&format!("{{ let {stored} = "));
            write_assignment_value(emitter, target_ty, value)?;
            if emitter.codegen.is_rebound_alias_cell(def_id) {
                // A rebound alias cell re-points the carrier: the runner
                // leaves the aliased root untouched, so the value must not be
                // stored through `borrow_mut()` into the shared payload.
                emitter.writer.write("; ");
                emitter.writer.write(&name);
                emitter
                    .writer
                    .write(" = std::rc::Rc::new(std::cell::RefCell::new(");
                emitter.writer.write(&stored);
                emitter.writer.write(")); }");
                return Ok(());
            }
            emitter.writer.write("; *");
            emitter.writer.write(&name);
            emitter
                .writer
                .write(&format!(".borrow_mut() = {stored}; }}"));
        }
    }
    Ok(())
}

pub(super) fn write_assignment_value(
    emitter: &mut ExprEmitter<'_, '_>,
    target_ty: Option<TypeId>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    if let (HirExpressionKind::Path(def_id), Some(target_ty)) = (&value.kind, target_ty)
        && emitter.codegen.alias_bind_has_projected_source(*def_id)
        && emitter.codegen.local_alias_bind_source(*def_id).is_some()
        && emitter
            .codegen
            .binding_type(*def_id)
            .is_some_and(|alias_ty| {
                let (_, payload) = emitter.types.peel_access_marker(alias_ty);
                emitter.types.equals(payload, target_ty)
                    && matches!(type_from_id(payload, emitter.types), Type::Struct(_))
            })
    {
        // Projected genus aliases are Rust references. An assignment stores
        // the genus value, not its `&mut` carrier; clone the dereferenced value
        // so writes back to the source place type-check without moving from it.
        emitter.writer.write("(*");
        emitter.expr(value)?;
        emitter.writer.write(").clone()");
        return Ok(());
    }
    let shares_class = matches!(value.kind, HirExpressionKind::Path(_))
        && expr_resolved_type(emitter, value).is_some_and(|ty| {
            crate::class_state::shares_class_state(emitter.codegen, ty, emitter.types)
        });
    // ER-19 / K5: assigning a non-Copy Path (`tokens = encoded`, `t1 = x; t2 = x`)
    // moves the value in Rust, causing E0382 on any later read. Clone owned
    // non-Copy paths at the store — the assignment twin of call-arg and
    // local-init cloning. Shared-state classes (`Rc<RefCell<...>>`) clone the
    // handle, preserving Faber aliasing semantics.
    // SCR-07: a decided plan row is authoritative for duplicate-then-own at
    // this transfer site; the carrier-shape query remains only as the
    // unplanned fallback.
    let clones = match super::planned_clone_at(emitter.codegen, value.id)? {
        Some(planned) => planned,
        None => {
            shares_class
                || super::path_value_clones_on_transfer(emitter.codegen, value, emitter.types)
        }
    };
    if let Some(target_ty) = target_ty {
        let (_, target_ty) = emitter.types.peel_access_marker(target_ty);
        if crate::type_shape::type_id_is_option(target_ty, emitter.types) {
            // A nullable slot stores `Option<T>`: the value (the store policy
            // applies to its numeric member) is wrapped, `nihil` passes through.
            let inner = crate::type_shape::option_inner_or_self(target_ty, emitter.types);
            if clones
                && !super::expr_may_already_produce_option(emitter.codegen, value, emitter.types)
            {
                emitter.writer.write("Some(");
                emitter.expr_as_type(value, inner)?;
                emitter.writer.write(super::owned_clone_suffix(
                    emitter.codegen,
                    value,
                    emitter.types,
                ));
                emitter.writer.write(")");
                return Ok(());
            }
            emitter.expr_as_optional_target(value, inner)?;
        } else if clones && super::try_write_nominal_union_value_clone(emitter, value, target_ty)? {
            return Ok(());
        } else {
            emitter.expr_as_type(value, target_ty)?;
        }
    } else {
        emitter.expr_unwrapped(value)?;
    }
    if clones {
        emitter.writer.write(super::owned_clone_suffix(
            emitter.codegen,
            value,
            emitter.types,
        ));
    }
    Ok(())
}

/// Emit conversion-directed assignment (`target ↤ source`, U+21A4).
///
/// Semantically `target ↤ source` ≡ `target ← (source ↦ T ⊥ recovery)` with
/// `T` the destination type recorded on the assignment node by typecheck. The
/// store shapes mirror ordinary assignment (`generate_assign_expr_with_emitter`)
/// and the value rides the existing `↦` conversion emission, so no backend-
/// native cast or constructor syntax is introduced. Evaluation-order (once
/// each) and right-associated-chain proofs are owned by MIR lowering and
/// backend parity; this arm is the U5 semantic-gate emission.
pub(super) fn generate_conversion_assign_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    dest_ty: Option<TypeId>,
    target: &HirExpression,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    params: &[radix_lexer::Symbol],
) -> Result<(), CodegenError> {
    let target_ty = dest_ty.or_else(|| expr_resolved_type(emitter, target));
    let Some(target_ty) = target_ty else {
        return Err(CodegenError {
            message: "conversio-assign destination type unresolved".to_owned(),
            args: Vec::new(),
        });
    };
    let conversion_target = HirConversionTarget::Type(target_ty);
    let emit_conversion = |emitter: &mut ExprEmitter<'_, '_>| {
        super::convert::generate_conversion_expr_with_emitter(
            emitter,
            source,
            &conversion_target,
            params,
            recovery,
            Some(target_ty),
        )
    };

    if let HirExpressionKind::Index(object, index) = &target.kind {
        if let Some(Type::Map(key_ty, _value_ty)) =
            object.ty.map(|ty| type_from_id(ty, emitter.types))
        {
            return generate_map_insert_with_value(
                emitter,
                target,
                object,
                index,
                key_ty,
                source.id,
                emit_conversion,
            );
        }
        // A marked (`in`/`mut`) tensor parameter's type is wrapped in a
        // reference, so references are looked through like the `←` store.
        if let Some(elem) = tensor_element_through_refs(emitter, object) {
            let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
            emitter.expr(object)?;
            // A bit-packed tensor stores through the element's native carrier.
            match crate::types::packed_tensor_element_width(elem, emitter.types) {
                Some((_, carrier)) => emitter.writer.write(&format!(".ponde::<{carrier}>(&")),
                None => emitter.writer.write(".ponde(&"),
            }
            super::access::write_tensor_bracket_index_list(emitter, index)?;
            emitter.writer.write(", ");
            emit_conversion(emitter)?;
            emitter.writer.write(")");
            return super::conversion_outcome::write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "tensor set invalid index",
                super::conversion_outcome::ResultAbort::Ok,
            );
        }
        if matrix_element_through_refs(emitter, object).is_some()
            && !matches!(source.kind, HirExpressionKind::ConversionAssign { .. })
        {
            return emit_matrix_index_store(emitter, object, index, source.id, emit_conversion);
        }
    }

    // Right-associated chain: `a ↤ b ↤ src` lowers to `a ↤ (b ↤ src)`, so this
    // node's `source` is itself a ConversioAssign. Rust cannot nest
    // assignments (`b = …` evaluates to `()`), so the inner store must become
    // its own statement. Emit the chain as a block expression: the inner store
    // runs first (source converted exactly once into the inner place), the
    // inner place then feeds the outer store, and the block tail re-reads the
    // outer place so the chain still denotes the stored value in expression
    // position. In statement position the trailing `;` appended by the
    // statement wrapper makes the block a plain statement, so both positions
    // compile; the chain branch never appends a terminator itself.
    if let HirExpressionKind::ConversionAssign {
        target: inner_target,
        source: inner_source,
        recovery: inner_recovery,
        params: inner_params,
        ..
    } = &source.kind
    {
        emitter.writer.write("{ ");
        generate_conversion_assign_expr_with_emitter(
            emitter,
            source.ty,
            inner_target,
            inner_source,
            inner_recovery.as_deref(),
            inner_params,
        )?;
        emitter.writer.write("; ");
        write_assignment_place(emitter, target)?;
        emitter.writer.write(" = ");
        if source
            .ty
            .is_some_and(|inner_ty| emitter.types.equals(target_ty, inner_ty))
        {
            // Same destination type: the inner store already converted `src`
            // into the shared type, so the outer link is a plain place copy.
            write_assignment_place(emitter, inner_target)?;
        } else {
            // Differing link types: convert the stored inner value into the
            // outer destination type; the outer `⊥` default applies here.
            super::convert::generate_conversion_expr_with_emitter(
                emitter,
                inner_target,
                &conversion_target,
                params,
                recovery,
                Some(target_ty),
            )?;
        }
        emitter.writer.write("; ");
        write_assignment_place(emitter, target)?;
        emitter.writer.write(" }");
        return Ok(());
    }

    write_assignment_place(emitter, target)?;
    emitter.writer.write(" = ");
    emit_conversion(emitter)?;
    Ok(())
}

/// Emit an assignable Rust place for `target` (no value clones on the LHS).
pub(super) fn write_assignment_place(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
) -> Result<(), CodegenError> {
    write_assignment_place_with_temps(emitter, target, &[])
}

fn write_assignment_place_with_temps(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    temps: &[(radix_hir::HirId, String)],
) -> Result<(), CodegenError> {
    if let Some((_, temp)) = temps.iter().find(|(id, _)| *id == target.id) {
        emitter.writer.write(temp);
        return Ok(());
    }
    match &target.kind {
        // A null-check-narrowed binding stores the value in an `Option`; the
        // assignment must land on the reborrowed inner place, not the `Option`
        // itself (CG2-R06). Optional `in` storage (`Option<&mut T>`) reborrows
        // via `as_deref_mut` (no `Clone` bound); other option storage reborrows
        // via `as_mut`.
        HirExpressionKind::Path(def_id) => {
            if super::narrowed_use_requires_option_unwrap(emitter, target) {
                emitter.writer.write("(*");
                emitter.expr_unwrapped(target)?;
                if emitter.codegen.binding_param_mode(*def_id) == Some(HirParamMode::Mut)
                    && emitter.codegen.binding_stores_option(*def_id)
                {
                    emitter.writer.write(".as_deref_mut().unwrap()");
                } else {
                    emitter.writer.write(".as_mut().unwrap()");
                }
                emitter.writer.write(")");
            } else if let HirExpressionKind::Path(def_id) = &target.kind
                && super::write_rebound_alias_mutable_path(emitter, *def_id)
            {
                // The alias cell itself is the assignment place; value reads
                // use a shared borrow, but stores need its exclusive guard.
            } else if emitter.codegen.binding_is_borrowed_param(*def_id)
                && emitter.codegen.binding_stores_option(*def_id)
                && !emitter.codegen.is_option_param_def(*def_id)
            {
                emitter.writer.write("(*");
                emitter.expr_unwrapped(target)?;
                emitter.writer.write(")");
            } else {
                emitter.expr(target)?;
            }
            Ok(())
        }
        HirExpressionKind::Field(object, field) => {
            let shared = super::access::field_is_shared(emitter, object, *field);
            if shared {
                emitter.writer.write("(*");
                super::list_place::write_shared_receiver_with_temps(emitter, object, temps)?;
                emitter.writer.write(".");
                emitter
                    .writer
                    .write(&emitter.codegen.rust_field_ident(*field));
                emitter.writer.write(".borrow_mut())");
                return Ok(());
            }
            let direct_box = matches!(
                super::access::boxed_field_of_object(emitter, object, *field),
                Some(crate::recursive_fields::BoxedField::Direct)
            );
            if direct_box {
                emitter.writer.write("(*");
            }
            write_assignment_place_object_with_temps(emitter, object, temps)?;
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if direct_box {
                emitter.writer.write(")");
            }
            Ok(())
        }
        HirExpressionKind::NonNull(inner, _) => {
            write_assignment_place_with_temps(emitter, inner, temps)
        }
        HirExpressionKind::Index(object, index) => {
            // A borrowed mutable slice has no Vec carrier to index by place.
            // Use get_mut so writes preserve Faber's checked list-boundary
            // behavior rather than falling through to Rust's indexing panic.
            let inferred_mutable_slice = matches!(
                &object.kind,
                HirExpressionKind::Path(def_id)
                    if emitter.codegen.binding_param_mode(*def_id) == Some(HirParamMode::Mut)
                        && object.ty.is_some_and(|ty| {
                            emitter.codegen.param_is_inferred_slice_borrow(*def_id, ty)
                        })
            );
            if inferred_mutable_slice {
                emitter.writer.write("*");
                emitter.writer.write(&trap_form::some_open());
                write_assignment_place_object_with_temps(emitter, object, temps)?;
                emitter.writer.write(".get_mut(");
                write_list_place_index(emitter, index, temps)?;
                emitter
                    .writer
                    .write(&format!("){}", trap_form::some_close(TrapKind::ListIndex)));
                return Ok(());
            }
            // Non-map index assign place (map handled above). Plain, bounded,
            // and ranged lists use the same checked usize conversion as reads
            // while retaining a mutable place for assignment.
            let object_ty = peeled_index_object_type(emitter, object);
            // A run-time lane of a vector register (`[T; N]`) is the same
            // checked place as a list element; a literal lane stays native.
            let runtime_vector_lane = matches!(object_ty, Some(Type::Vector(..)))
                && !matches!(index.kind, HirExpressionKind::Literal(HirLiteral::Int(_)));
            if runtime_vector_lane
                || matches!(
                    object_ty,
                    Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. })
                )
            {
                emitter.writer.write("*");
                emitter.writer.write(&trap_form::some_open());
                write_assignment_place_object_with_temps(emitter, object, temps)?;
                emitter.writer.write(".get_mut(");
                write_list_place_index(emitter, index, temps)?;
                emitter
                    .writer
                    .write(&format!("){}", trap_form::some_close(TrapKind::ListIndex)));
                return Ok(());
            }
            if matrix_element_through_refs(emitter, object).is_some() {
                emitter.writer.write(
                    "(*{ trait __FaberMatrixCell<T> { \
                     fn __faber_cell(&mut self, c: &[i64]) -> &mut T; \
                     } \
                     impl<T, const R: usize, const C: usize> __FaberMatrixCell<T> for [[T; C]; R] { \
                     fn __faber_cell(&mut self, c: &[i64]) -> &mut T { ",
                );
                emitter.writer.write(&trap_form::some_open());
                emitter.writer.write(
                    "(if c.len() == 2 { \
                     self.get_mut(c[0] as usize).and_then(|row| \
                     row.get_mut(c[1] as usize)) \
                     } else { None })",
                );
                emitter.writer.write(&trap_form::some_close(TrapKind::Other(
                    crate::runtime_contract_tensor::ERR_INDEX_OUT_OF_BOUNDS,
                )));
                emitter.writer.write(" } } (");
                write_assignment_place_object_with_temps(emitter, object, temps)?;
                emitter.writer.write(").__faber_cell(&");
                super::call::intrinsics::write_tensor_or_matrix_coordinate_list(emitter, index)?;
                emitter.writer.write(") })");
                return Ok(());
            }
            // Remaining indexables (bytes, slices) mirror the read path's
            // `(…) as usize`: indices are i64, Rust indexing is usize.
            write_assignment_place_object_with_temps(emitter, object, temps)?;
            emitter.writer.write("[(");
            write_pre_eval_index(emitter, index, temps)?;
            emitter.writer.write(") as usize]");
            Ok(())
        }
        _ => {
            // Fallback: previous expr path (may still fail closed at rustc).
            emitter.expr(target)
        }
    }
}

pub(super) fn write_list_place_index(
    emitter: &mut ExprEmitter<'_, '_>,
    index: &HirExpression,
    temps: &[(radix_hir::HirId, String)],
) -> Result<(), CodegenError> {
    if !temps.iter().any(|(id, _)| *id == index.id)
        && super::access::try_write_wide_list_index(emitter, index)?
    {
        return Ok(());
    }
    emitter.writer.write("(");
    write_pre_eval_index(emitter, index, temps)?;
    emitter.writer.write(") as usize");
    Ok(())
}

pub(super) fn write_pre_eval_index(
    emitter: &mut ExprEmitter<'_, '_>,
    index: &HirExpression,
    temps: &[(radix_hir::HirId, String)],
) -> Result<(), CodegenError> {
    if let Some((_, temp)) = temps.iter().find(|(id, _)| *id == index.id) {
        emitter.writer.write(temp);
        Ok(())
    } else {
        write_index_value(emitter, index)
    }
}

/// Emit an index value for a list place. A null-check-narrowed optional
/// binding keeps its `.unwrap()` suffix (`generate_narrowed_use`); every
/// other selector uses the value-read path, so a cell-backed scalar index
/// derefs its borrow (`(*x.borrow()) as usize`, not `(x.borrow()) as usize`).
pub(super) fn write_index_value(
    emitter: &mut ExprEmitter<'_, '_>,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if super::narrowed_use_requires_option_unwrap(emitter, index) {
        emitter.generate_narrowed_use(index)
    } else {
        emitter.expr_unwrapped(index)
    }
}

/// Emit a Rust borrow of an alias-bind source place (operator ruling
/// 2026-09-24: unmarked binds alias). `mutable` borrows through the
/// assignment-place path (`&mut o.inner`, `&mut *m.get_mut(..)`); a shared
/// alias borrows through `get` so a never-mutated root needs no `mut`.
pub(crate) fn write_alias_place_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    mutable: bool,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = &source.kind {
        if emitter.codegen.self_alias_matches(*def_id) {
            // `ego` names the receiver, not a Rust binding: borrow the
            // receiver place. A borrowed receiver is reborrowed through `*`
            // (`&mut *self`, not `&mut &mut Self`); an owned receiver is
            // borrowed directly. Emitting the struct path here would put the
            // type name in value position. The shared instance carrier keeps
            // its own emission below.
            let receiver = emitter.codegen.current_self_receiver();
            if receiver != crate::module::SelfReceiverForm::None {
                emitter.writer.write(if mutable { "&mut " } else { "&" });
                if matches!(
                    receiver,
                    crate::module::SelfReceiverForm::Shared
                        | crate::module::SelfReceiverForm::Mutable
                ) {
                    emitter.writer.write("*");
                }
                emitter.writer.write("self");
                return Ok(());
            }
        }
        if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, source) {
            // Narrowing changes the HIR payload type, not its Option storage.
            // Alias the stored payload rather than borrowing the wrapper or
            // cloning the value. A shared guard shadow already is that borrow.
            if !mutable
                && super::narrow_shadow::write_shadowed_ref(
                    emitter.codegen,
                    emitter.types,
                    source,
                    emitter.writer,
                )
            {
                return Ok(());
            }
            super::narrow_shadow::note_violation(emitter.codegen, *def_id, source);
            emitter.writer.write(emitter.codegen.resolve_def(*def_id));
            emitter.writer.write(if mutable {
                ".as_mut().unwrap()"
            } else {
                ".as_ref().unwrap()"
            });
            return Ok(());
        }
        let emitted_source = emitter.codegen.emitted_binding_def(*def_id);
        emitter.writer.write(if mutable { "&mut " } else { "&" });
        // A `de`/`in` parameter or a preceding alias is already a Rust
        // reference. Reborrow through it so an alias chain remains `&mut T`,
        // rather than borrowing the reference carrier as `&mut &mut T`.
        if emitter.codegen.binding_is_borrowed_param(emitted_source)
            || (mutable
                && emitter
                    .codegen
                    .local_alias_bind_source(emitted_source)
                    .is_some())
        {
            emitter.writer.write("*");
        }
        emitter
            .writer
            .write(emitter.codegen.resolve_def(emitted_source));
        return Ok(());
    }
    if mutable {
        emitter.writer.write("&mut ");
        return write_assignment_place(emitter, source);
    }
    if !mutable
        && let HirExpressionKind::Index(object, index) = &source.kind
        && !emitter.expr_overrides.iter().any(|(id, _)| *id == index.id)
        && super::call::index_conflicts_with_receiver_root(
            emitter.codegen,
            emitter.types,
            object,
            index,
        )
    {
        let temp = format!(
            "{}_hoisted_idx",
            radix_codegen_shared::hygiene::temp(source.id.0)
        );
        emitter.writer.write("{ let ");
        emitter.writer.write(&temp);
        emitter.writer.write(" = ");
        emitter.expr(index)?;
        emitter.writer.write("; ");
        let prev = emitter.expr_overrides.len();
        emitter.expr_overrides.push((index.id, temp));
        emitter.writer.write("&");
        let res = write_shared_alias_place(emitter, source);
        emitter.expr_overrides.truncate(prev);
        res?;
        emitter.writer.write(" }");
        return Ok(());
    }
    emitter.writer.write("&");
    write_shared_alias_place(emitter, source)
}

pub(super) fn write_shared_alias_place(
    emitter: &mut ExprEmitter<'_, '_>,
    place: &HirExpression,
) -> Result<(), CodegenError> {
    match &place.kind {
        HirExpressionKind::Field(object, field) => {
            let narrowed = super::access::field_is_narrowed(emitter, object, *field, place.ty);
            if narrowed {
                emitter.writer.write("(*");
            }
            let shared = super::access::field_is_shared(emitter, object, *field);
            if shared {
                emitter.writer.write("(*");
            }
            write_shared_alias_place(emitter, object)?;
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if shared {
                emitter.writer.write(".borrow())");
            }
            if narrowed {
                emitter.writer.write(".as_ref().unwrap())");
            }
            Ok(())
        }
        HirExpressionKind::Index(object, index) => {
            emitter.writer.write("(*");
            emitter.writer.write(&trap_form::some_open());
            write_shared_alias_place(emitter, object)?;
            emitter.writer.write(".get(");
            write_list_place_index(emitter, index, &[])?;
            emitter
                .writer
                .write(&format!("){})", trap_form::some_close(TrapKind::ListIndex)));
            Ok(())
        }
        _ => {
            if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, place) {
                emitter.writer.write("(*");
                emitter.expr(place)?;
                if matches!(
                    &place.kind,
                    HirExpressionKind::Path(def_id)
                        if emitter.codegen.is_option_param_def(*def_id)
                ) {
                    emitter.writer.write(".as_deref().unwrap())");
                } else {
                    emitter.writer.write(".as_ref().unwrap())");
                }
                Ok(())
            } else {
                emitter.expr(place)
            }
        }
    }
}

pub(super) fn peeled_index_object_type(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Option<Type> {
    let mut ty = type_from_id(emitter.types.peel_access_marker(expr.ty?).1, emitter.types);
    loop {
        match ty {
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                ty = type_from_id(inner, emitter.types);
            }
            _ => return Some(ty),
        }
    }
}

/// True when `expr` is a place whose projection chain (fields, non-null
/// assertions) passes through a list or tabula element index — the shapes
/// whose value emission clones the element instead of borrowing it.
pub(super) fn place_projects_indexed_element(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> bool {
    match &expr.kind {
        // The base's type may carry an access marker (bound by `copy`).
        HirExpressionKind::Index(base, _) => matches!(
            peeled_index_object_type(emitter, base),
            Some(
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Map(_, _)
            )
        ),
        HirExpressionKind::Field(object, _) | HirExpressionKind::NonNull(object, _) => {
            place_projects_indexed_element(emitter, object)
        }
        _ => false,
    }
}

pub(super) fn write_assignment_place_object(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<(), CodegenError> {
    write_assignment_place_object_with_temps(emitter, object, &[])
}

pub(in crate::expr) fn write_assignment_place_object_with_temps(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    temps: &[(radix_hir::HirId, String)],
) -> Result<(), CodegenError> {
    if let Some((_, temp)) = temps.iter().find(|(id, _)| *id == object.id) {
        emitter.writer.write(temp);
        return Ok(());
    }
    match &object.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(_, _)
        | HirExpressionKind::NonNull(_, _) => {
            write_assignment_place_with_temps(emitter, object, temps)
        }
        HirExpressionKind::Index(base, index) => {
            write_index_projection_base(emitter, object, base, index, temps)
        }
        _ => {
            // Complex base: emit as value; caller may still need `&mut` later.
            emitter.expr(object)
        }
    }
}

/// Emit an indexed element as the base of a further place projection
/// (`ps[i].x`, `m[k].x`, `grid[i][j]`). WHY: the read path clones the element
/// (`.get(i).cloned()`), so projecting a store through it compiles but writes a
/// temporary. list and tabula bases borrow the element mutably instead, with
/// the same trap messages as reads; field access auto-derefs the `&mut`.
fn write_index_projection_base(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    base: &HirExpression,
    index: &HirExpression,
    temps: &[(radix_hir::HirId, String)],
) -> Result<(), CodegenError> {
    // The base's type may carry an access marker (`n2` bound by `copy m2`).
    match peeled_index_object_type(emitter, base) {
        Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }) => {
            emitter.writer.write(&trap_form::some_open());
            write_assignment_place_object_with_temps(emitter, base, temps)?;
            emitter.writer.write(".get_mut(");
            write_list_place_index(emitter, index, temps)?;
            emitter
                .writer
                .write(&format!("){}", trap_form::some_close(TrapKind::ListIndex)));
            Ok(())
        }
        Some(Type::Map(key_ty, _)) => {
            emitter.writer.write(&trap_form::some_open());
            write_assignment_place_object_with_temps(emitter, base, temps)?;
            if emitter.codegen.uses_shared_collection_handles() {
                emitter.writer.write(".borrow_mut()");
            }
            emitter.writer.write(".get_mut(");
            // Mirror the read path's key borrow: a string-literal key already
            // emits as `&str`; every other key needs `&`.
            let text_key = matches!(
                type_from_id(key_ty, emitter.types),
                Type::Primitive(Primitive::String)
            );
            let literal_key = matches!(
                index.kind,
                HirExpressionKind::Literal(HirLiteral::String(_))
            );
            if !text_key || !literal_key {
                emitter.writer.write("&");
            }
            if let Some((_, temp)) = temps.iter().find(|(id, _)| *id == index.id) {
                emitter.writer.write(temp);
            } else {
                emitter.expr(index)?;
            }
            emitter
                .writer
                .write(&format!("){}", trap_form::some_close(TrapKind::LedgerKey)));
            Ok(())
        }
        _ => emitter.expr(object),
    }
}

/// Emit a modular increment/decrement through one mutable assignment place.
///
/// The mutable reference is important for indexed lvalues: emitting the place
/// twice would either duplicate side effects in the index expression or leave
/// a value expression on the left side of the Rust assignment.
pub(super) fn write_modular_inc_dec(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    op: HirIncDecOp,
) -> Result<(), CodegenError> {
    write_modular_mutation(
        emitter,
        target,
        |_| Ok(()),
        |emitter, value| {
            emitter.writer.write("(*");
            emitter.writer.write(value);
            emitter.writer.write(")");
            emitter.writer.write(match op {
                HirIncDecOp::Inc => ".wrapping_add(1)",
                HirIncDecOp::Dec => ".wrapping_sub(1)",
            });
            Ok(())
        },
    )
}

/// Emit a modular mutation after all value inputs have been evaluated.
///
/// Map indexing is not a Rust assignment place: `HashMap` has no mutable
/// `Index` implementation. Lower it through `get_mut`, and materialize the key
/// before borrowing the map so both the key and receiver are evaluated once.
pub(super) fn write_modular_mutation(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    prepare: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
    rhs: impl FnOnce(&mut ExprEmitter<'_, '_>, &str) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let temp = emitter.codegen.temp_name('t', target.id.0);
    emitter.writer.write("{ ");
    prepare(emitter)?;

    if let HirExpressionKind::Index(object, index) = &target.kind
        && let Some(Type::Map(key_ty, _)) = object
            .ty
            .map(|ty| type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types))
    {
        let key_temp = emitter.codegen.temp_name('t', index.id.0);
        emitter.writer.write("let ");
        emitter.writer.write(&key_temp);
        emitter.writer.write(" = ");
        emitter.expr_as_type(index, key_ty)?;
        emitter.writer.write("; let ");
        emitter.writer.write(&temp);
        emitter.writer.write(" = &mut *");
        emitter.writer.write(&trap_form::some_open());
        write_assignment_place_object(emitter, object)?;
        if emitter.codegen.uses_shared_collection_handles() {
            emitter.writer.write(".borrow_mut()");
        }
        emitter.writer.write(".get_mut(&");
        emitter.writer.write(&key_temp);
        emitter.writer.write(&format!(
            "){}; ",
            trap_form::some_close(TrapKind::LedgerKey)
        ));
    } else {
        emitter.writer.write("let ");
        emitter.writer.write(&temp);
        emitter.writer.write(" = &mut ");
        write_assignment_place(emitter, target)?;
        emitter.writer.write("; ");
    }

    emitter.writer.write("*");
    emitter.writer.write(&temp);
    emitter.writer.write(" = ");
    rhs(emitter, &temp)?;
    emitter.writer.write("; }");
    Ok(())
}

/// Emit a store into a shared map carrier without holding its mutable borrow
/// while evaluating the key or value. The map handle, key, and value are each
/// evaluated once in source order before `borrow_mut()` begins.
fn generate_map_insert_with_value(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
    key_ty: TypeId,
    value_id: radix_hir::HirId,
    write_value: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if !emitter.codegen.uses_shared_collection_handles() {
        emitter.generate_narrowed_use_mut(object)?;
        emitter.writer.write(".insert(");
        emitter.expr_as_type(index, key_ty)?;
        if super::call::tabula_insert_clones_owned_path(emitter, index) {
            emitter.writer.write(".clone()");
        }
        emitter.writer.write(", ");
        write_value(emitter)?;
        emitter.writer.write(")");
        return Ok(());
    }
    let map = emitter.codegen.temp_name('t', target.id.0);
    let key = emitter.codegen.temp_name('t', index.id.0);
    let value = emitter.codegen.temp_name('t', value_id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&map);
    emitter.writer.write(" = ");
    if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, object) {
        emitter.generate_narrowed_use(object)?;
    } else {
        emitter.expr(object)?;
    }
    emitter.writer.write(".clone(); let ");
    emitter.writer.write(&key);
    emitter.writer.write(" = ");
    emitter.expr_as_type(index, key_ty)?;
    // `m[k] ← v` takes the key by value; an owned path key used again later
    // clones (rustc E0382), like `m.put(k, v)`.
    if super::call::tabula_insert_clones_owned_path(emitter, index) {
        emitter.writer.write(".clone()");
    }
    emitter.writer.write("; let ");
    emitter.writer.write(&value);
    emitter.writer.write(" = ");
    write_value(emitter)?;
    emitter.writer.write("; ");
    emitter.writer.write(&map);
    emitter.writer.write(".borrow_mut().insert(");
    emitter.writer.write(&key);
    emitter.writer.write(", ");
    emitter.writer.write(&value);
    emitter.writer.write("); }");
    Ok(())
}

pub(super) fn expr_resolved_type(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Option<TypeId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => emitter
            .codegen
            .binding_type(*def_id)
            .or_else(|| emitter.codegen.binding_type_by_generated_name(*def_id))
            .or(expr.ty),
        _ => expr.ty,
    }
}

fn is_cord_text_expr(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            peeled_type_from_id(ty, types),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    })
}

fn is_unbounded_text_concat(
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    types: &TypeTable,
) -> bool {
    is_cord_text_expr(lhs, types)
        && is_cord_text_expr(rhs, types)
        && !result_ty
            .is_some_and(|ty| matches!(peeled_type_from_id(ty, types), Type::BoundedString { .. }))
}

/// Bound the search so checking every short subtree remains inexpensive.
fn text_concat_is_long(lhs: &HirExpression, rhs: &HirExpression, types: &TypeTable) -> bool {
    let mut pending = vec![lhs, rhs];
    let mut count = 0;
    while let Some(expr) = pending.pop() {
        if let HirExpressionKind::Binary(HirBinOp::Add, left, right) = &expr.kind
            && is_unbounded_text_concat(left, right, expr.ty, types)
        {
            count += 1;
            if count >= 15 {
                return true;
            }
            pending.push(right);
            pending.push(left);
        }
    }
    false
}

/// Emit concatenation in source order without nesting Rust formatting macros.
/// Long left-associated strings otherwise exhaust rustc's macro recursion limit.
fn generate_text_concat(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let mut pending = vec![rhs, lhs];
    let buffer = emitter.codegen.scratch(Scratch::TextConcat);
    emitter.writer.write(&format!(
        "{{ let mut {buffer} = ::std::string::String::new(); "
    ));
    while let Some(expr) = pending.pop() {
        if let HirExpressionKind::Binary(HirBinOp::Add, left, right) = &expr.kind
            && is_unbounded_text_concat(left, right, expr.ty, emitter.types)
        {
            pending.push(right);
            pending.push(left);
            continue;
        }
        // Format each value before evaluating the next one, as with the
        // original binary concatenation. Narrowed Option storage must still
        // be unwrapped at the value-use site.
        emitter
            .writer
            .write(&format!("{buffer}.push_str(&format!(\"{{}}\", "));
        emitter.generate_narrowed_owned(expr)?;
        emitter.writer.write(")); ");
    }
    emitter.writer.write(&format!("{buffer} }}"));
    Ok(())
}

fn generate_const_text_concat(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let Some(folded) = fold_const_text_concat(emitter.codegen, lhs, rhs) else {
        return Err(CodegenError {
            message: "const text concatenation requires literal operands for Rust const &'static str emission"
                .to_owned(),
            args: Vec::new(),
        });
    };
    super::literal::write_rust_string_literal(&folded, emitter.writer);
    Ok(())
}

fn fold_const_text_concat(
    codegen: &RustCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<String> {
    let mut folded = String::new();
    fold_const_text_into(codegen, lhs, &mut folded)?;
    fold_const_text_into(codegen, rhs, &mut folded)?;
    Some(folded)
}

fn fold_const_text_into(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    folded: &mut String,
) -> Option<()> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::String(s)) => {
            folded.push_str(&super::literal::decoded_text_payload(codegen, *s));
            Some(())
        }
        HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
            fold_const_text_into(codegen, lhs, folded)?;
            fold_const_text_into(codegen, rhs, folded)
        }
        _ => None,
    }
}

pub(super) fn generate_expr_as_dynamic_value_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        emitter.writer.write("faber::Valor::Nihil");
        return Ok(());
    }

    emitter.writer.write("faber::Valor::from(");
    if super::value_conversion::write_bounded_text_for_value(emitter, expr)? {
        emitter.writer.write(")");
        return Ok(());
    }

    emitter.expr_unwrapped(expr)?;
    emitter.writer.write(")");
    Ok(())
}

pub(super) fn generate_expr_as_value_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        emitter.writer.write("faber::Valor::Nihil");
        return Ok(());
    }

    // Validate the planned use even when text widening only borrows the source.
    let planned = super::planned_clone_at(emitter.codegen, expr.id)?;
    if super::value_conversion::is_bounded_text_for_value(emitter, expr) {
        emitter.writer.write("faber::Valor::from(");
        super::value_conversion::write_bounded_text_for_value(emitter, expr)?;
        emitter.writer.write(")");
        return Ok(());
    }

    // SCR-07: a decided plan row is authoritative for duplicate-then-own at
    // this boxing site; the value-shape query remains only as the unplanned
    // fallback.
    let array_binding = matches!(expr.kind, HirExpressionKind::Path(_))
        && expr_resolved_type(emitter, expr)
            .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Array(_)));
    let clones = planned.unwrap_or_else(|| value_binding_should_clone(emitter, expr));
    if clones && !array_binding {
        // WHY: `valor` is not `Copy`; repeated navigation calls must clone the
        // binding instead of moving it into `faber::Valor::from`.
        emitter.expr_unwrapped(expr)?;
        emitter.writer.write(".clone()");
        return Ok(());
    }

    if expr_is_value_conversion(emitter, expr) {
        emitter.expr_unwrapped(expr)?;
        return Ok(());
    }

    emitter.writer.write("faber::Valor::from(");
    // Negating an `int` has an i128 range (including -i64::MIN).
    // Apply the same checked integer-to-value conversion as explicit `↦ value`.
    if super::source_expr_ty(emitter, expr).is_some_and(|ty| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::SignedBits(65..=128)
            ) | Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::UnsignedBits(65..=128)
            )
        )
    }) {
        let mark = super::trap_wrap::ReceiverMark::here(emitter.writer);
        emitter.writer.write("i64::try_from(");
        emitter.expr_unwrapped(expr)?;
        emitter.writer.write(")");
        super::trap_wrap::wrap_ok(emitter.writer, mark, "integer to value conversion failed");
        emitter.writer.write(")");
        return Ok(());
    }

    if let HirExpressionKind::Array(elements) = &expr.kind {
        // WHY: a bare Rust `vec!["a".into()]` inside `Valor::from` has no
        // concrete element type to infer. Force array-literal elements through
        // `valor` so list boxing emits a stable `Vec<Valor>`.
        generate_array_expr(
            emitter,
            expr.id,
            expr.ty,
            elements,
            Some(emitter.types.primitive(Primitive::Value)),
        )?;
    } else if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::String(_)))
        && !expr.ty.is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Primitive(Primitive::String)
            )
        })
    {
        // WHY: `faber::Valor::from` selects `From<&str>`; avoid `.into()` here
        // because the target type is not fixed at this emission site.
        emitter.expr_unwrapped(expr)?;
    } else if ascii_widens_to_text_for_value(emitter, expr) {
        emitter.expr_unwrapped(expr)?;
        emitter.writer.write(".to_textus()");
    } else if array_binding && planned.unwrap_or(true) {
        // Clone the source before boxing, rather than cloning the resulting Valor.
        emitter.expr_unwrapped(expr)?;
        emitter.writer.write(super::owned_clone_suffix(
            emitter.codegen,
            expr,
            emitter.types,
        ));
    } else if text_binding_should_borrow(emitter, expr) {
        // WHY: a `fixum textus` binding used in multiple `forma` params must not
        // move into the first `faber::Valor::from`. Borrow via `.as_str()` so the
        // unambiguous `From<&str>` impl is selected and the binding can be
        // captured more than once.
        emitter.expr_unwrapped(expr)?;
        emitter.writer.write(".as_str()");
    } else {
        emitter.expr_unwrapped(expr)?;
    }
    emitter.writer.write(")");
    Ok(())
}

/// Return whether `expr` is a `textus` binding reference that should be borrowed
/// rather than moved when captured into a `valor`/`forma` param.
fn text_binding_should_borrow(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Path(_))
        && expr_resolved_type(emitter, expr).is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Primitive(Primitive::String)
            )
        })
}

fn value_binding_should_clone(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Path(_))
        && expr_resolved_type(emitter, expr).is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Primitive(Primitive::Value)
            )
        })
}

fn expr_is_value_conversion(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Conversion { target: HirConversionTarget::Type(target), .. }
            if type_id_is_value(*target, emitter.types)
    )
}

fn ascii_widens_to_text_for_value(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    expr_resolved_type(emitter, expr).is_some_and(|ty| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::Primitive(Primitive::Ascii)
        )
    }) && !expr.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::Primitive(Primitive::String)
        )
    })
}

/// Whether `def_id` names a Rust reference binding: a `ref` parameter, or a
/// local whose declared type carries the `ref` access marker.
fn is_reference_binding(
    emitter: &ExprEmitter<'_, '_>,
    def_id: radix_hir::DefId,
    ty: Option<TypeId>,
) -> bool {
    emitter.codegen.binding_param_mode(def_id) == Some(HirParamMode::Ref)
        || ty.is_some_and(|ty| {
            matches!(
                emitter.types.peel_access_marker(ty).0,
                Some(radix_types::AccessMarker::Ref)
            )
        })
}

#[cfg(test)]
#[path = "ops_wrapping_checked_test.rs"]
mod wrapping_checked_fallback_test;

#[cfg(test)]
#[path = "ops_value_equality_test.rs"]
mod ops_value_equality_test;

#[cfg(test)]
#[path = "conversion_assign_test.rs"]
mod conversion_assign_test;

#[cfg(test)]
#[path = "inf_interval_membership_test.rs"]
mod inf_interval_membership_test;

#[cfg(test)]
#[path = "ops_membership_test.rs"]
mod ops_membership_test;

#[cfg(test)]
#[path = "ops_coalesce_test.rs"]
mod ops_coalesce_test;
