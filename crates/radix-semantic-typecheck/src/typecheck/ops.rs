//! Operator admission, result typing, and assignment checking for resolved HIR.
//!
//! `expr.rs` delegates unary, binary, membership, and assignment expressions here;
//! `stmt.rs` delegates postfix updates. This module coordinates unary/binary/coalesce
//! dispatch and hosts the shared diagnostic issue constants; child modules own scalar
//! numeric joins (`numeric`), literal/operand shaping (`operands`), comparisons (`compare`),
//! product glyphs and equal-shape aggregate `+`/`-` (`glyphs`), assignments (`assign`),
//! membership (`membership`), list lifting (`list_lift`), queue/stack lifting
//! (`queue_stack_lift`), tensor/register lifting (`tensor_lift`), and whole-value aggregate
//! comparisons (`aggregate_compare`).
//!
//! General inference lives in `infer.rs`, place validation in `access.rs`, store policy
//! in `store.rs`, integer range arithmetic in `integer_range.rs`, and conversion routing
//! in `convert.rs`. Admitting an operator here does not establish backend support.
//!
//! Inputs are mutable HIR operands plus optional expected types from the enclosing
//! expression. All `TypeId`s and `IndexId`s must belong to the checker's type and index
//! arenas; HIR/definition IDs, symbols, resolver entries, and binding facts must belong
//! to the same analysis. Arena references must be valid and alias/substitution chains
//! acyclic. Most helpers resolve substitutions before dispatch, but the numeric shape
//! classifiers require callers to do so; outer resolution does not solve nested holes.
//!
//! Invalid source accumulates structured diagnostics without aborting traversal or
//! rolling back mutations. Some paths return `error_type`; others retain a boolean or
//! destination type to limit cascades. Callers must inspect diagnostics rather than
//! treating a non-error type as acceptance. Unsupported glyph shapes are rejected, not
//! treated as scalar arithmetic. Binary dispatch assumes membership has been intercepted
//! by `check_membership` and panics if that internal ordering is violated. These routines
//! perform no filesystem I/O, launch no processes, and execute no program.

use super::{TypeChecker, integer_range};
#[cfg(test)]
use crate::NumericWidth;
use crate::{Primitive, SemanticErrorKind, Type, TypeId};
use radix_hir::{HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp};
use radix_lexer::Span;
use radix_types::IndexExpr;

/// Whole-value aggregate equality, lifted register comparisons, and mask admission.
mod aggregate_compare;
/// Assignment (`←`), conversion assignment (`↤`), and postfix updates (`↑`/`↓`).
mod assign;
/// Equality, approximate/fuzzy equality, ordering, and enum-order comparisons.
#[doc(hidden)]
pub mod compare;
/// Product glyphs (`⋅`, `×`, `⊗`, `⊙`, `⊘`) and equal-shape aggregate `+`/`-`.
#[doc(hidden)]
pub mod glyphs;
/// Set inclusion (`⊂`, `⊆`, `⊃`, `⊇`) admission and canonical method rewrite.
mod inclusion;
/// List lifting and contextual element adoption for freshly computed aggregate results.
mod list_lift;
/// Range and collection membership (`∈`/`∉`) resolution and admission.
mod membership;
/// Scalar numeric shape classification, arithmetic/bitwise/boolean joins, and `common_type`.
#[doc(hidden)]
pub mod numeric;
/// Operand literal shaping and peer-context propagation.
#[doc(hidden)]
pub mod operands;
/// Queue/stack arithmetic, Hadamard admission, and shared result-container construction.
mod queue_stack_lift;
/// Fused whole-aggregate ordered comparisons (`⊏`, `⊑`, `⊐`, `⊒` and `below`/`beloweq`/`above`/`aboveeq`).
#[doc(hidden)]
pub mod shaped_compare;
/// Tensor/register lifting, shape-preserving scalar broadcasts, and mask selects.
mod tensor_lift;

#[doc(hidden)]
pub use inclusion::InclusionOp;
#[doc(hidden)]
pub use numeric::{IntFamily, NumericShape};
pub(super) use operands::{is_numeric_literal, numeric_literal_family};

// Scalar and lifted paths share these issue keys to report the same failed contract.
/// Diagnostic issue for scalar arithmetic peers that cannot share the required representation.
///
/// Shared by operand inference and arithmetic admission; the spelling is a catalog
/// key, not rendered prose. More specific family diagnostics can take precedence.
#[doc(hidden)]
pub const NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL: &str = "numeric_arithmetic_operands_identical";
/// Diagnostic issue for incompatible policy-float widths, families, or value origins.
///
/// Policy-float involvement takes precedence over general family mismatch issues.
#[doc(hidden)]
pub const POLICY_FLOAT_FAMILY_MISMATCH: &str = "policy_float_family_mismatch";

impl TypeChecker<'_> {
    /// Check a unary expression's operand and return its result type.
    ///
    /// `expected == None` supplies no contextual hint. Negation and bit complement
    /// filter and propagate numeric expectations, while logical `Not` does not.
    /// Integer range, bit-word, list, and tensor/register rules run before the scalar
    /// fallback where applicable. The minimum signed-64 literal is checked by its
    /// full negated value rather than rejecting its positive magnitude.
    ///
    /// Annotates/rewrites the operand through expression checking and may bind inference.
    /// The caller records this result on the enclosing unary node; this helper does
    /// not turn contextual guidance into a store to `expected`.
    ///
    /// # Errors
    ///
    /// Appends operand diagnostics. Invalid scalar logical operands retain a boolean
    /// type; erroneous numeric operands usually yield `error_type`, but the scalar
    /// negation fallback can retain the operand type after diagnosing it. No arithmetic
    /// is executed here, and a returned type alone is not acceptance.
    pub fn check_unary(
        &mut self,
        expr_id: radix_hir::HirId,
        op: HirUnOp,
        operand: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        match op {
            HirUnOp::Neg => self.check_unary_neg(operand, expected),
            HirUnOp::Not => self.check_unary_not(expr_id, operand),
            HirUnOp::BitNot => self.check_unary_bit_not(operand, expected),
        }
    }

    fn check_unary_neg(&mut self, operand: &mut HirExpression, expected: Option<TypeId>) -> TypeId {
        if let Some(slot) = expected {
            if let Some(resolved) = self.rational_slot(slot)
                && matches!(
                    &operand.kind,
                    HirExpressionKind::Literal(
                        HirLiteral::Int(_)
                            | HirLiteral::IntText { .. }
                            | HirLiteral::BigInt(_)
                            | HirLiteral::FloatText { atom: None, .. }
                    )
                )
            {
                return self.check_expr_with_expected(operand, Some(resolved));
            }
        }
        // `-9223372036854775808` is an exact constant that fits `int`;
        // its magnitude alone does not, so the literal is read wide.
        if matches!(
            operand.kind,
            HirExpressionKind::Literal(HirLiteral::Int(magnitude)) if magnitude == 1 << 63
        ) && self.expected_float_slot_type(expected).is_none()
        {
            self.check_const_operand(operand);
            return self.number_type();
        }
        if let HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) = operand.kind
            && let Some(dec_ty) =
                self.expected_decimal_literal_type_signed(expected, text, true, operand.span)
        {
            operand.ty = Some(dec_ty);
            return dec_ty;
        }
        // Similarly, `-2^(W-1)` for a wide signed slot (e.g. `i128::MIN`, `i256::MIN`)
        // fits the slot even though its positive magnitude `2^(W-1)` does not.
        if let HirExpressionKind::Literal(HirLiteral::BigInt(digits)) = &operand.kind
            && let Some(slot) = self.expected_number_literal_type(expected)
            && let Some(width) = match self.types.get(self.resolve_inferred_type(slot)) {
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w)
                    if w.is_wide_int() && w.is_signed_int() =>
                {
                    Some(*w)
                }
                _ => None,
            }
            && let Some(value) = radix_types::big_literal::parse_big_literal(digits)
            && width.contains_magnus(&(-value))
        {
            let inf = self.inf_type();
            self.check_expr_with_expected(operand, Some(inf));
            return slot;
        }
        if let Some(result) = self.bits_negation(operand, None, expected) {
            self.check_expr(operand);
            return result;
        }
        let expected = self.unary_operand_expected(operand, expected);
        let expected = self.unary_float_cell_expected(operand, expected);
        let operand_ty = self.check_expr_with_expected(operand, expected);
        if self.is_error(operand_ty) {
            return self.error_type;
        }
        if let Some(result) = self.bottom_operand(operand_ty) {
            return result;
        }
        if let Some(result) = self.check_special_scalar_negation(operand, operand_ty) {
            return result;
        }
        if self.is_infer(self.resolve_inferred_type(operand_ty)) {
            let number = self.number_type();
            return self.unify_assign_issue(
                operand_ty,
                number,
                operand.span,
                radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired,
            );
        }
        if let Some(result) = self
            .check_list_neg(operand, operand_ty)
            .or_else(|| self.check_tensor_lift_neg(operand, operand_ty))
        {
            return result;
        }
        if self.is_rational_type(operand_ty) {
            return operand_ty;
        }
        if !self.is_numeric(operand_ty) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired011,
                operand.span,
            );
        }
        if self.is_unsigned_param_type(operand_ty) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::UnsignedParamNegationRefused,
                operand.span,
            );
            return self.error_type;
        }
        if let Some((_, width, ..)) = self.types.ranged_float_parts(operand_ty) {
            return self.bare_float_type(width);
        }
        self.unary_range_type(HirUnOp::Neg, operand, operand_ty)
            .unwrap_or(operand_ty)
    }

    fn check_special_scalar_negation(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        self.bits_negation(operand, Some(operand_ty), None)
            .or_else(|| self.pages_negation(operand_ty, operand.span))
            .or_else(|| self.complex_negation(operand_ty, operand.span))
    }

    fn check_unary_not(
        &mut self,
        expr_id: radix_hir::HirId,
        operand: &mut HirExpression,
    ) -> TypeId {
        let operand_ty = self.check_expr(operand);
        if self.is_error(operand_ty) {
            return self.bool_type();
        }
        if let Some(result) = self.bottom_operand(operand_ty) {
            return result;
        }
        if let Some(result) = self
            .check_tensor_lift_not(operand, operand_ty)
            .or_else(|| self.check_list_not(operand, operand_ty))
        {
            return result;
        }
        let operand_resolved = self.resolve_inferred_type(operand_ty);
        if self.is_infer(operand_resolved) {
            let bivalens = self.bool_type();
            self.unify_assign_issue(
                operand_ty,
                bivalens,
                operand.span,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired,
            );
            return self.bool_type();
        }
        if !self.is_bool(operand_ty) {
            let is_bitwise_operand = self.is_raw_bit_carrier(operand_resolved)
                || self.integer_shape(operand_resolved).is_some();
            let diagnostic = if self.glyph_ids.contains(&expr_id) && is_bitwise_operand {
                radix_diagnostics::DiagnosticId::LogicalNotOnBitwiseOperand
            } else {
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired011
            };
            self.invalid_operand_types(diagnostic, operand.span);
        }
        self.bool_type()
    }

    fn check_unary_bit_not(
        &mut self,
        operand: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let expected = self.unary_operand_expected(operand, expected);
        let operand_ty = self.check_expr_with_expected(operand, expected);
        if self.is_error(operand_ty) {
            return self.error_type;
        }
        if let Some(result) = self.bottom_operand(operand_ty) {
            return result;
        }
        let operand_resolved = self.resolve_inferred_type(operand_ty);
        if self.is_infer(operand_resolved) {
            let number = self.number_type();
            self.unify_assign_issue(
                operand_ty,
                number,
                operand.span,
                radix_diagnostics::DiagnosticId::SemanticIntegerOperandRequired,
            );
            return self.number_type();
        }
        if self.is_raw_bit_carrier(operand_resolved) {
            // `∼` flips every bit in `bN`/`B`, `wN`/`W`, or `pN`/`P` and keeps the carrier.
            return self.numeric_expected_type(operand_resolved);
        }
        if self.is_rational_type(operand_resolved) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::RationalOperatorRefused,
                operand.span,
            );
            return self.error_type;
        }
        if self.integer_shape(operand_resolved).is_none() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticIntegerOperandRequired011,
                operand.span,
            );
            return self.error_type;
        }
        self.unary_range_type(HirUnOp::BitNot, operand, operand_resolved)
            .unwrap_or(operand_resolved)
    }

    fn is_raw_bit_carrier(&self, ty: TypeId) -> bool {
        self.bits_key_of(ty).is_some() || self.pages_key_of(ty).is_some()
    }

    /// Check binary operands, select an operator result, and adopt a lifted element hint.
    ///
    /// All IDs and any expected type belong to this analysis. `expected == None`
    /// supplies no context; `Some` guides literal checking and final lifted-element
    /// adoption, not a blanket assignment check. Specialized bit, collection, tensor,
    /// and text paths precede scalar fallback. Operand checking may rewrite HIR and
    /// update inference, shape, and comparison facts; the caller records this result
    /// on the enclosing expression. Final element adoption can retag a computed list,
    /// tensor, vector, or matrix with a fitting expected numeric element while retaining
    /// its capacity/shape. It neither converts the operand nodes nor proves that the
    /// whole result is assignable to an arbitrary expected type.
    ///
    /// # Errors
    ///
    /// Appends diagnostics and returns a recovery type on invalid input. Comparisons
    /// and logical operations can return booleans despite errors, while lifted forms
    /// can return aggregate result types rather than scalar booleans. Ordering with
    /// an `ignotum` carrier preserves `ignotum`.
    ///
    /// # Panics
    ///
    /// Panics for membership operators: the expression dispatcher must send them
    /// to `check_membership` before this function.
    pub fn check_binary(
        &mut self,
        expr_id: HirId,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        self.types.absence_aware_predicates.remove(&expr_id.0);
        let result = self.check_binary_unadopted(expr_id, op, lhs, rhs, expected);
        self.adopt_expected_lift_element(result, expected)
    }

    /// Dispatch a binary operator before applying the enclosing lifted-element hint.
    ///
    /// Specialized aggregate handlers return `None` only when they do not own the
    /// pair. A handled error must stop fallback, otherwise an unsupported aggregate
    /// operation could be silently accepted as scalar arithmetic. Operand expectations
    /// are chosen before result admission; they are not implicit stores.
    fn check_binary_unadopted(
        &mut self,
        expr_id: HirId,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        match op {
            HirBinOp::Add => self.check_binary_add(lhs, rhs, expected),
            HirBinOp::Sub => self.check_binary_sub(lhs, rhs, expected),
            HirBinOp::Mul | HirBinOp::Div => self.check_binary_mul_div(op, lhs, rhs, expected),
            HirBinOp::Mod => self.check_binary_mod(lhs, rhs, expected),
            HirBinOp::TrueDiv => self.check_binary_true_div(lhs, rhs, expected),
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq => self.check_approximate_equality_binary(op, lhs, rhs),
            HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Is
            | HirBinOp::IsNot => self.check_equality_binary(expr_id, op, lhs, rhs),
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                self.check_ordering_binary(expr_id, op, lhs, rhs)
            }
            HirBinOp::InRange | HirBinOp::NotInRange | HirBinOp::Between | HirBinOp::NotBetween => {
                unreachable!("membership is resolved by check_membership before check_binary")
            }
            HirBinOp::Contains | HirBinOp::NotContains => {
                self.check_reverse_membership(expr_id, op, lhs, rhs, lhs.span.merge(rhs.span))
            }
            HirBinOp::Coalesce => self.check_coalesce(lhs, rhs),
            HirBinOp::And => self.check_binary_and(lhs, rhs),
            HirBinOp::Or => self.check_binary_or(lhs, rhs),
            HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr => self.check_binary_bitwise(op, lhs, rhs, expected),
            // Product glyphs have their own rank/element contracts. They must not
            // fall through to scalar arithmetic when a carrier or shape is unsupported;
            // each product checker owns its admitted symbolic-shape exceptions.
            HirBinOp::Dot => self.check_glyph_dot(op, lhs, rhs),
            HirBinOp::Cross => self.check_glyph_cross(op, lhs, rhs),
            HirBinOp::TensorProduct => self.check_glyph_tensor_product(op, lhs, rhs),
            HirBinOp::Hadamard | HirBinOp::HadamardDiv => self.check_glyph_hadamard(op, lhs, rhs),
        }
    }

    /// Run specialized word, page, complex, and bit-word binary admission in precedence order.
    fn check_special_scalar_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        self.pages_binary(op, lhs_ty, rhs_ty, span)
            .or_else(|| self.complex_binary(op, lhs_ty, rhs_ty, span))
            .or_else(|| self.rational_binary(op, lhs_ty, rhs_ty, span))
            .or_else(|| self.bits_binary(op, lhs_ty, rhs_ty, span))
    }

    fn check_binary_add(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) =
            self.check_special_scalar_binary(HirBinOp::Add, lhs_ty, rhs_ty, lhs.span)
        {
            return result;
        }
        if let Some(result) = self.check_text_concat_add(lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        self.check_queue_stack_arithmetic_bin(HirBinOp::Add, lhs_ty, rhs_ty, lhs.span)
            .or_else(|| self.check_list_arithmetic_bin(HirBinOp::Add, lhs, rhs, lhs_ty, rhs_ty))
            // Equal-shape aggregate addition must precede scalar lifting so
            // it constrains both complete operand shapes.
            .or_else(|| self.check_addita_plus(HirBinOp::Add, lhs_ty, rhs_ty, lhs.span))
            .or_else(|| self.check_tensor_lift_arith(HirBinOp::Add, lhs, rhs, lhs_ty, rhs_ty))
            .unwrap_or_else(|| {
                self.scalar_arithmetic(HirBinOp::Add, lhs, rhs, lhs_ty, rhs_ty, expected)
            })
    }

    fn check_text_concat_add(
        &mut self,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        lhs_span: Span,
    ) -> Option<TypeId> {
        let lhs_text = self.is_cord_text(lhs_ty);
        let rhs_text = self.is_cord_text(rhs_ty);
        if self.is_infer(self.resolve_inferred_type(lhs_ty)) && rhs_text {
            let text = self.text_type();
            self.unify_assign_issue(
                lhs_ty,
                text,
                lhs_span,
                radix_diagnostics::DiagnosticId::SemanticStringOperandsRequired,
            );
        }
        if self.is_infer(self.resolve_inferred_type(rhs_ty)) && lhs_text {
            let text = self.text_type();
            self.unify_assign_issue(
                rhs_ty,
                text,
                lhs_span,
                radix_diagnostics::DiagnosticId::SemanticStringOperandsRequired,
            );
        }
        if !lhs_text && !rhs_text {
            return None;
        }
        if !lhs_text || !rhs_text {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticStringOperandsRequired011,
                lhs_span,
            );
            return Some(self.error_type);
        }
        Some(self.text_type())
    }

    fn check_binary_sub(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) =
            self.check_special_scalar_binary(HirBinOp::Sub, lhs_ty, rhs_ty, lhs.span)
        {
            return result;
        }
        self.check_queue_stack_arithmetic_bin(HirBinOp::Sub, lhs_ty, rhs_ty, lhs.span)
            .or_else(|| self.check_list_arithmetic_bin(HirBinOp::Sub, lhs, rhs, lhs_ty, rhs_ty))
            // Paired aggregates use the same equal-shape gate as addition;
            // scalar broadcasting is considered only by the next handler.
            .or_else(|| self.check_addita_plus(HirBinOp::Sub, lhs_ty, rhs_ty, lhs.span))
            .or_else(|| self.check_tensor_lift_arith(HirBinOp::Sub, lhs, rhs, lhs_ty, rhs_ty))
            .unwrap_or_else(|| {
                self.scalar_arithmetic(HirBinOp::Sub, lhs, rhs, lhs_ty, rhs_ty, expected)
            })
    }

    fn check_binary_mul_div(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) = self.check_special_scalar_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        self.check_queue_stack_arithmetic_bin(op, lhs_ty, rhs_ty, lhs.span)
            .or_else(|| self.check_list_arithmetic_bin(op, lhs, rhs, lhs_ty, rhs_ty))
            .or_else(|| self.check_tensor_lift_arith(op, lhs, rhs, lhs_ty, rhs_ty))
            .unwrap_or_else(|| self.scalar_arithmetic(op, lhs, rhs, lhs_ty, rhs_ty, expected))
    }

    fn check_binary_mod(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) =
            self.check_special_scalar_binary(HirBinOp::Mod, lhs_ty, rhs_ty, lhs.span)
        {
            return result;
        }
        self.check_list_arithmetic_bin(HirBinOp::Mod, lhs, rhs, lhs_ty, rhs_ty)
            .or_else(|| self.check_tensor_lift_arith(HirBinOp::Mod, lhs, rhs, lhs_ty, rhs_ty))
            .unwrap_or_else(|| {
                self.scalar_arithmetic(HirBinOp::Mod, lhs, rhs, lhs_ty, rhs_ty, expected)
            })
    }

    fn check_binary_true_div(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) = self.rational_arithmetic(lhs, rhs, lhs_ty, rhs_ty, expected) {
            return result;
        }
        if self.is_integer_param_type(lhs_ty) || self.is_integer_param_type(rhs_ty) {
            // WHY: integer `÷` yields `f32` for 8/16-bit and `f64` for 32/64-bit
            // operands, so a width-generic body has no single result type.
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::IntegerParamTrueDivisionRefused,
                lhs.span,
            );
            return self.error_type;
        }
        if let Some(result) =
            self.check_special_scalar_binary(HirBinOp::TrueDiv, lhs_ty, rhs_ty, lhs.span)
        {
            return result;
        }
        if let Some(result) = self
            .check_list_arithmetic_bin(HirBinOp::TrueDiv, lhs, rhs, lhs_ty, rhs_ty)
            .or_else(|| self.check_tensor_lift_arith(HirBinOp::TrueDiv, lhs, rhs, lhs_ty, rhs_ty))
        {
            return result;
        }
        if !self.trapping_float_operands_agree(lhs, rhs, lhs.span) {
            return self.error_type;
        }
        if let Some(result) = self.trapping_float_join(lhs, rhs) {
            return result;
        }
        self.true_division_type(lhs, rhs, lhs_ty, rhs_ty, lhs.span)
    }

    fn check_binary_and(&mut self, lhs: &mut HirExpression, rhs: &mut HirExpression) -> TypeId {
        let lhs_ty = self.check_expr(lhs);
        if let Some(bottom) = self.bottom_operand(lhs_ty) {
            self.check_expr(rhs);
            return bottom;
        }
        // `et` short-circuits on scalar truth values: the right conjunct is
        // evaluated only when the left holds, so it is checked under the left
        // conjunct's then-facts. Elementwise masks evaluate both operands.
        let is_mask = self.is_aggregate_mask_type(lhs_ty) || self.is_bool_list_mask(lhs_ty);
        let rhs_ty = if is_mask {
            self.check_expr(rhs)
        } else {
            self.check_short_circuit_rhs_narrowed(&*lhs, rhs, true)
        };
        // A bottom right operand is checked but never read as a value for
        // scalar short-circuit; elementwise masks evaluate both operands and
        // therefore diverge.
        if let Some(bottom) = self.bottom_operand(rhs_ty) {
            return if is_mask { bottom } else { self.bool_type() };
        }
        self.check_binary_logic_result(HirBinOp::And, lhs, lhs_ty, rhs_ty)
    }

    fn check_binary_or(&mut self, lhs: &mut HirExpression, rhs: &mut HirExpression) -> TypeId {
        let lhs_ty = self.check_expr(lhs);
        if let Some(bottom) = self.bottom_operand(lhs_ty) {
            self.check_expr(rhs);
            return bottom;
        }
        // `aut` short-circuits on scalar truth values: the right disjunct is
        // evaluated only when the left is false, so it is checked under the
        // left disjunct's negated (else) facts. Elementwise masks evaluate
        // both operands.
        let is_mask = self.is_aggregate_mask_type(lhs_ty) || self.is_bool_list_mask(lhs_ty);
        let rhs_ty = if is_mask {
            self.check_expr(rhs)
        } else {
            self.check_short_circuit_rhs_narrowed(&*lhs, rhs, false)
        };
        // A bottom right operand is checked but never read as a value for
        // scalar short-circuit; elementwise masks evaluate both operands and
        // therefore diverge.
        if let Some(bottom) = self.bottom_operand(rhs_ty) {
            return if is_mask { bottom } else { self.bool_type() };
        }
        self.check_binary_logic_result(HirBinOp::Or, lhs, lhs_ty, rhs_ty)
    }

    fn check_binary_logic_result(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> TypeId {
        self.check_tensor_lift_logic(lhs, lhs_ty, rhs_ty)
            .or_else(|| self.check_list_logic(op, lhs, lhs_ty, rhs_ty))
            .unwrap_or_else(|| self.bool_bin(lhs_ty, rhs_ty, lhs.span))
    }

    fn check_binary_bitwise(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_integer_operands(op, lhs, rhs, expected);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) = self.rational_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if self.reject_negative_shift_count(op, rhs) {
            return self.error_type;
        }
        if let Some(result) = self.check_special_scalar_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        self.word_ring_shift(op, lhs, lhs_ty, rhs_ty)
            .or_else(|| self.bitwise_range_type(op, lhs, rhs, lhs_ty, rhs_ty, expected, lhs.span))
            .unwrap_or_else(|| self.integer_bin(lhs_ty, rhs_ty, lhs.span))
    }

    /// Check optional defaulting without confusing absence with call failure.
    ///
    /// A direct failable call with non-optional, non-`nihil` success is diagnosed
    /// before tensor or scalar defaulting; coalescing does not handle its alternate-exit channel.
    /// Tensor coalescing delegates to the lifting rules. For `Option<T>`, an optional
    /// fallback keeps `Option<T>`, `nihil` keeps it optional, and a concrete fallback
    /// checked against `T` produces `T`. A `nihil` left side takes the fallback type;
    /// other pairs use `common_type_with_consts`, and a plain left operand, which is
    /// never none, is refused with `expression_type_mismatch` first.
    ///
    /// Diagnostics can accompany a retained result type, including a fallback mismatch.
    /// The right side is checked for types even though runtime defaulting is conditional.
    fn check_coalesce(&mut self, lhs: &mut HirExpression, rhs: &mut HirExpression) -> TypeId {
        let failable_before = self.failable_calls.checked;
        let mut lhs_ty = self.check_expr(lhs);
        // A flow-refined optional binding that was narrowed to a non-optional
        // type still has an optional storage slot, so coalescing remains valid
        // on a non-null fallthrough. Keep an already-optional narrowed type
        // (such as `int ∪ none` narrowed from `int ∪ string ∪ none`).
        if !matches!(
            self.types.get(self.resolve_inferred_type(lhs_ty)),
            Type::Option(_)
        ) && let HirExpressionKind::Path(def_id) = lhs.kind
            && let Some(base) = self.flow.flow_bases.get(&def_id)
            && matches!(
                self.types.get(self.resolve_inferred_type(base.ty)),
                Type::Option(_)
            )
        {
            lhs_ty = base.ty;
            lhs.ty = Some(lhs_ty);
        }
        self.reject_coalesce_on_failable_call(lhs, lhs_ty, failable_before);
        if self.is_bottom(lhs_ty) {
            self.check_expr(rhs);
            return lhs_ty;
        }
        if let Some(result) = self.refuse_plain_tensor_coalesce(lhs_ty, lhs.span, rhs) {
            return result;
        }
        match self.types.get(self.resolve_inferred_type(lhs_ty)).clone() {
            Type::Option(inner) => self.check_coalesce_option_rhs(inner, rhs),
            Type::Primitive(Primitive::None) => self.check_expr(rhs),
            _ => {
                let rhs_ty = self.check_expr(rhs);
                self.refuse_coalesce_on_plain_operand(lhs, lhs_ty);
                self.common_type_with_consts(
                    (lhs_ty, None),
                    (rhs_ty, Self::const_join_range(rhs)),
                    lhs.span,
                )
            }
        }
    }

    /// Refuse `coalesce` on a plain left operand, which is never none.
    ///
    /// Error types, unresolved inference variables, and generic parameters are
    /// skipped: their optionality is not known here. When the left operand is a
    /// bracket index on a map, ledger, list, or text carrier (whose `.get(k)`
    /// returns an optional), emit the targeted `CoalesceOnBracketIndex` guidance;
    /// other plain operands retain `ExpressionTypeMismatch`.
    fn refuse_coalesce_on_plain_operand(&mut self, lhs: &HirExpression, lhs_ty: TypeId) {
        let resolved = self.resolve_inferred_type(lhs_ty);
        if resolved == self.error_type
            || self.is_infer(resolved)
            || matches!(self.types.get(resolved), Type::Param(_))
        {
            return;
        }
        let is_optional_get_index = match &lhs.kind {
            HirExpressionKind::Index(object, _) => object.ty.is_some_and(|obj_ty| {
                matches!(
                    self.types.get(self.resolve_inferred_type(obj_ty)),
                    Type::Map(..)
                        | Type::Ledger(..)
                        | Type::Array(..)
                        | Type::BoundedArray { .. }
                        | Type::RangedArray { .. }
                        | Type::Primitive(Primitive::String | Primitive::Ascii)
                        | Type::BoundedString { .. }
                        | Type::BoundedAscii { .. }
                )
            }),
            _ => false,
        };
        let diagnostic_id = if is_optional_get_index {
            radix_diagnostics::DiagnosticId::CoalesceOnBracketIndex
        } else {
            radix_diagnostics::DiagnosticId::ExpressionTypeMismatch
        };
        self.error_id(SemanticErrorKind::TypeMismatch, diagnostic_id, lhs.span);
    }

    fn reject_coalesce_on_failable_call(
        &mut self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        failable_before: u32,
    ) {
        // `vel`/`coalesce` supplies a value for an absent (`T ∪ none`) operand.
        // A failable call whose success type is not optional fails through its
        // `⇥` channel, which the optional default never handles: `⊥` does.
        let lhs_resolved = self.resolve_inferred_type(lhs_ty);
        if self.failable_calls.checked > failable_before
            && matches!(
                lhs.kind,
                HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            )
            && !matches!(
                self.types.get(lhs_resolved),
                Type::Option(_) | Type::Primitive(Primitive::None)
            )
            && lhs_resolved != self.error_type
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::CoalesceOnFailableCall,
                lhs.span,
            );
        }
    }

    fn check_coalesce_option_rhs(&mut self, inner: TypeId, rhs: &mut HirExpression) -> TypeId {
        let rhs_ty = if self.is_uncommitted_whole_number(rhs) {
            self.check_expr_with_expected(rhs, Some(inner))
        } else {
            self.check_expr(rhs)
        };
        match self.types.get(self.resolve_inferred_type(rhs_ty)).clone() {
            Type::Option(rhs_inner) => {
                if let Some(joined) = self.join_same_family_text(inner, rhs_inner, rhs.span) {
                    return self.types.option(joined);
                }
                self.unify_assign_issue(
                    rhs_inner,
                    inner,
                    rhs.span,
                    radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
                );
                self.types.option(inner)
            }
            Type::Primitive(Primitive::None) => self.types.option(inner),
            _ => {
                if let Some(joined) = self.join_same_family_text(inner, rhs_ty, rhs.span) {
                    return joined;
                }
                self.unify_assign_issue(
                    rhs_ty,
                    inner,
                    rhs.span,
                    radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
                );
                self.widen_into_rational(rhs, rhs_ty, inner);
                inner
            }
        }
    }

    fn join_same_family_text(&mut self, left: TypeId, right: TypeId, span: Span) -> Option<TypeId> {
        let resolved_left = self.resolve_inferred_type(left);
        let resolved_right = self.resolve_inferred_type(right);
        let same_family = matches!(
            (
                self.types.get(resolved_left),
                self.types.get(resolved_right),
            ),
            (Type::BoundedString { .. }, Type::BoundedString { .. })
                | (
                    Type::BoundedString { .. },
                    Type::Primitive(Primitive::String)
                )
                | (
                    Type::Primitive(Primitive::String),
                    Type::BoundedString { .. }
                )
                | (Type::BoundedAscii { .. }, Type::BoundedAscii { .. })
                | (Type::BoundedAscii { .. }, Type::Primitive(Primitive::Ascii))
                | (Type::Primitive(Primitive::Ascii), Type::BoundedAscii { .. })
        );
        if !same_family {
            return None;
        }
        Some(self.unify_join(
            left,
            right,
            span,
            radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
        ))
    }
}

/// Return the operator label used by collection-law diagnostics.
///
/// # Panics
///
/// Panics unless `op` is collection arithmetic (`+ - * / % ÷ ⊙ ⊘`), ordering,
/// promoted-exact equality (`≅`/`≇`), or binary boolean logic. Callers must select
/// this helper only for those dispatch paths; fuzzy and exact equality are absent.
#[doc(hidden)]
pub fn list_operator_spelling(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Mod => "%",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        HirBinOp::Lt => "≺",
        HirBinOp::Gt => "≻",
        HirBinOp::LtEq => "≼",
        HirBinOp::GtEq => "≽",
        HirBinOp::ApproxEq => "≅",
        HirBinOp::ApproxNotEq => "≇",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        _ => unreachable!("non-list operator"),
    }
}

#[cfg(test)]
#[path = "ops_integer_policy_shape_test.rs"]
mod integer_policy_shape_test;
