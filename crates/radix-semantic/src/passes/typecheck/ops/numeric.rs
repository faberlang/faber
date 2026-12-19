//! Scalar numeric shape classification, arithmetic/bitwise/boolean joins, and `common_type`.
//!
//! `ops.rs` dispatches binary scalar arithmetic, bitwise, and logic operations here after
//! aggregate and specialized bit/word/page/complex handlers decline. `operands.rs` owns
//! literal shaping; `compare.rs` owns equality and ordering; `integer_range.rs` owns exact
//! interval arithmetic.
//!
//! Inputs are table-local `TypeId`s and HIR expressions from the checker's current analysis.
//! Callers of `numeric_shape` and `integer_shape` must resolve substitutions first; other
//! helpers resolve substitutions before dispatch. Invalid pairs append structured diagnostics
//! without aborting traversal and return `error_type` (or `bivalens` for boolean recovery).

use super::{NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL, POLICY_FLOAT_FAMILY_MISMATCH};
use crate::passes::typecheck::{TypeChecker, integer_range};
use crate::{NumericWidth, Primitive, SemanticErrorKind, Type, TypeId};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind};
use radix_lexer::{Span, Symbol};

/// Scalar numeric representation used by operator admission, not a value interval.
///
/// Produced by `numeric_shape` from a table-local type. Alias identity, access
/// posture, and ranged-cell bounds are deliberately absent; callers needing those
/// facts must retain the original type. Equal shapes need not be identical types.
#[derive(Clone, Copy)]
pub(in crate::passes::typecheck) struct NumericShape {
    /// Numeric primitive category; decimals use `Number` and floats use `Float`.
    pub(in crate::passes::typecheck) prim: Primitive,
    /// Concrete representation width, including signedness or decimal scale.
    /// `None` for `float`-constrained generic type parameters (`IntFamily::FloatParam`).
    pub(in crate::passes::typecheck) width: Option<NumericWidth>,
    /// Integer overflow family, explicit floating-point cell policy, or generic float param.
    pub(in crate::passes::typecheck) family: IntFamily,
}

impl NumericShape {
    /// Strip integer storage policy while retaining its primitive and width.
    /// Other numeric and generic families keep their operator semantics.
    pub(in crate::passes::typecheck) fn without_integer_policy(mut self) -> Self {
        if self.prim == Primitive::Int
            && !self.is_decimal()
            && matches!(self.family, IntFamily::Modular | IntFamily::Saturating)
        {
            self.family = IntFamily::Plain;
        }
        self
    }

    /// Whether this shape represents a decimal-scaled numeric carrier.
    pub(in crate::passes::typecheck) fn is_decimal(self) -> bool {
        self.width.is_some_and(NumericWidth::is_decimal)
            || matches!(self.family, IntFamily::DecimalParam(_))
    }
}

/// Arithmetic-family discriminator for numeric carriers, including floating-point cells.
///
/// This groups operator-compatible representations; it does not itself apply a
/// store policy. Explicit float cells never classify as `Plain`, keeping integer
/// range rules and ordinary float widening from absorbing their cell semantics.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::passes::typecheck) enum IntFamily {
    /// Ordinary numerics, including bare floats, decimals, and trapping integer cells.
    Plain,
    /// Wrapping integer words or ranged integers with wrapping policy.
    Modular,
    /// Saturating integer words or ranged integers with saturating policy.
    Saturating,
    /// An explicit policy-float cell; the payload distinguishes its store policy.
    Policy(radix_types::FloatPolicy),
    /// A `float`-constrained generic type parameter; unifies only with itself.
    FloatParam(Symbol),
    /// A `signed I` / `unsigned U` generic type parameter; unifies only with itself.
    /// The payload records the parameter and whether it is signed.
    IntegerParam(Symbol, bool),
    /// A `decimal D` generic type parameter; unifies only with itself.
    DecimalParam(Symbol),
}

impl TypeChecker<'_> {
    /// Test the checker error sentinel after following substitutions and aliases.
    pub(super) fn is_error(&self, ty: TypeId) -> bool {
        self.resolve_inferred_type(ty) == self.error_type
    }

    /// Recognize a resolved numeric scalar without inferring an unknown operand.
    pub(super) fn is_numeric_scalar(&mut self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        !self.is_infer(resolved) && self.numeric_shape(resolved).is_some()
    }

    /// Compare primitive, width, and overflow policy, ignoring alias identity and ranges.
    ///
    /// Callers must resolve substitutions first; unrecognized numeric shapes return
    /// `false` rather than binding inference variables.
    pub(super) fn numeric_shapes_match(&self, lhs: TypeId, rhs: TypeId) -> bool {
        let Some(lhs) = self.numeric_shape(lhs) else {
            return false;
        };
        let Some(rhs) = self.numeric_shape(rhs) else {
            return false;
        };
        lhs.prim == rhs.prim && lhs.width == rhs.width && lhs.family == rhs.family
    }

    /// Validate a comparison-style numeric pair and return its broad primitive category.
    ///
    /// Both IDs must belong to this checker. Unresolved monomorphic operands are
    /// constrained to `numerus`. Compatible numeric families return `fractus` if
    /// one operand is floating-point, otherwise `numerus`; explicit widths and
    /// decimal scales are not preserved in this result. This is an admission
    /// helper, not a lossless representation-selection algorithm for lowering.
    /// Scalar arithmetic uses `numeric_arithmetic_bin` instead. In particular, a
    /// hole beside a sized numeric peer still defaults to `numerus`, not that peer.
    /// `span` anchors admission diagnostics for the pair; no operand HIR is supplied.
    ///
    /// # Errors
    ///
    /// Existing error types propagate silently. Non-numeric operands, mixed overflow
    /// families, or unequal policy-float widths append an invalid-operand diagnostic
    /// and return `error_type`. Binding inference can also append diagnostics.
    pub fn numeric_bin(&mut self, lhs: TypeId, rhs: TypeId, span: Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }
        self.bind_numeric_bin_holes(lhs, lhs_resolved, rhs, rhs_resolved, span);
        if !self.is_numeric(lhs) || !self.is_numeric(rhs) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                span,
            );
            return self.error_type;
        }

        let lhs_shape = self.numeric_shape(self.resolve_inferred_type(lhs));
        let rhs_shape = self.numeric_shape(self.resolve_inferred_type(rhs));
        if numeric_bin_shapes_conflict(lhs_shape, rhs_shape) {
            let issue = family_mismatch_diagnostic(lhs_shape, rhs_shape);
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }

        if self.is_float(lhs) || self.is_float(rhs) {
            self.float_type()
        } else {
            self.number_type()
        }
    }

    /// Constrain any unresolved monomorphic holes in `numeric_bin` to `numerus`.
    fn bind_numeric_bin_holes(
        &mut self,
        lhs: TypeId,
        lhs_resolved: TypeId,
        rhs: TypeId,
        rhs_resolved: TypeId,
        span: Span,
    ) {
        if !self.is_infer(lhs_resolved) && !self.is_infer(rhs_resolved) {
            return;
        }
        let number = self.number_type();
        if self.is_infer(lhs_resolved) {
            self.unify_assign_issue(
                lhs,
                number,
                span,
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired,
            );
        }
        if self.is_infer(rhs_resolved) {
            self.unify_assign_issue(
                rhs,
                number,
                span,
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired,
            );
        }
    }

    /// Choose the scalar result of already-checked `+ - * / %` operands.
    ///
    /// Trapping-float origin agreement is checked before range arithmetic so a bare
    /// intermediate value cannot bypass its originating cell's family restriction.
    /// A float-origin join or integer range result takes precedence over the
    /// numeric-family fallback. `expected` is contextual guidance, not an assignment
    /// check; failures append diagnostics and normally yield `error_type`.
    pub(super) fn scalar_arithmetic(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        expected: Option<TypeId>,
    ) -> TypeId {
        if op != HirBinOp::Mod
            && let Some(result) = self.rational_arithmetic(lhs, rhs, lhs_ty, rhs_ty, expected)
        {
            return result;
        }
        if !self.trapping_float_operands_agree(lhs, rhs, lhs.span) {
            return self.error_type;
        }
        if let Some(result) = self.trapping_float_join(lhs, rhs) {
            return result;
        }
        if let Some(result) = self.dimension_peer_type(lhs, rhs, lhs_ty, rhs_ty) {
            return result;
        }
        if matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul)
            && let Some(word) = self.dynamic_arithmetic_word(lhs, rhs, lhs_ty, rhs_ty)
        {
            let site = super::super::store::StoreSite::new(radix_hir::HirStoreKind::Declaration);
            if !self.types.equals(self.resolve_inferred_type(lhs_ty), word) {
                self.wrap_implicit_store(lhs, lhs_ty, word, site);
            }
            if !self.types.equals(self.resolve_inferred_type(rhs_ty), word) {
                self.wrap_implicit_store(rhs, rhs_ty, word, site);
            }
            return word;
        }
        if let Some(result) =
            self.arithmetic_range_type(op, lhs, rhs, lhs_ty, rhs_ty, expected, lhs.span)
        {
            return result;
        }
        // Compute in a word carrier only when it is exactly the destination ring.
        // Otherwise the source width or policy could reduce before the store.
        if self.in_word_ring(lhs, &[lhs_ty, rhs_ty])
            && let Some(&word) = self.store_state.word_ring.get(&lhs.id)
            && self.types.equals(self.resolve_inferred_type(lhs_ty), word)
            && self.types.equals(self.resolve_inferred_type(rhs_ty), word)
        {
            return word;
        }
        self.numeric_arithmetic_bin(lhs_ty, rhs_ty, lhs.span)
    }

    pub(super) fn rational_arithmetic(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let rational = if self.is_rational_type(lhs_ty) {
            Some(lhs_ty)
        } else if self.is_rational_type(rhs_ty) {
            Some(rhs_ty)
        } else if let Some(target) = expected.and_then(|ty| self.rational_slot(ty)) {
            Some(target)
        } else {
            None
        };
        if let Some(target) = rational {
            let left_ok = self.is_rational_type(lhs_ty) || self.rational_widening(lhs_ty, target);
            let right_ok = self.is_rational_type(rhs_ty) || self.rational_widening(rhs_ty, target);
            if left_ok && right_ok {
                self.widen_into_rational(lhs, lhs_ty, target);
                self.widen_into_rational(rhs, rhs_ty, target);
                return Some(target);
            }
        }
        None
    }

    /// Whether `expr` reads a widthless dimension: an `apud` coordinate binder (`at [j]`)
    /// or a `size N` parameter used as a value.
    pub(in crate::passes::typecheck) fn is_dimension_read(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Path(def_id) = expr.kind else {
            return false;
        };
        self.loop_facts.dimension_binders.contains(&def_id)
            || self.fn_scope.size_params.defs().contains(&def_id)
    }

    /// Whether `expr` is integer arithmetic over dimension reads and constants only, with at
    /// least one dimension read (`j - 1`, `N * 2 + j`).
    pub(in crate::passes::typecheck) fn is_dimension_expr(&self, expr: &HirExpression) -> bool {
        self.dimension_expr_parts(expr) == Some(true)
    }

    /// `Some(has_dimension)` when `expr` is built only from dimension reads, integer
    /// constants and integer arithmetic; `None` once any other leaf appears.
    fn dimension_expr_parts(&self, expr: &HirExpression) -> Option<bool> {
        if self.is_dimension_read(expr) {
            return Some(true);
        }
        if integer_range::is_const_int(expr) {
            return Some(false);
        }
        match &expr.kind {
            HirExpressionKind::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod,
                lhs,
                rhs,
            ) => Some(self.dimension_expr_parts(lhs)? | self.dimension_expr_parts(rhs)?),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                self.dimension_expr_parts(inner)
            }
            _ => None,
        }
    }

    /// The typed integer peer a dimension expression adopts in arithmetic, when one applies.
    ///
    /// WHY (prior work, prior work): `j` and `N` (and arithmetic over them and constants) carry an
    /// exact interval `0 ‥ E`, not a source width. Beside a `signed I` / `unsigned U` value
    /// (host or kernel), a concrete fixed-width integer on host, or `u32`/`u64` in a kernel,
    /// the expression is exact integer math: `I`/`U` keeps its parameter (specialized to the
    /// 64-bit envelope), `u64` keeps `u64`, and narrower fixed-width peers compute in the
    /// 64-bit signed envelope (`int`) so intermediate arithmetic like `j - h` never traps
    /// before the destination store narrows and checks it (Ruling 51).
    fn dimension_peer_type(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let (peer, peer_ty) = if self.is_dimension_expr(lhs) && !self.is_dimension_expr(rhs) {
            (rhs, rhs_ty)
        } else if self.is_dimension_expr(rhs) && !self.is_dimension_expr(lhs) {
            (lhs, lhs_ty)
        } else {
            return None;
        };
        // An untyped constant beside a dimension expression (`j + 1`) is not a typed
        // peer; it stays on the ordinary range/carrier rules.
        if integer_range::is_const_int(peer) {
            return None;
        }
        let peer_ty = self.resolve_inferred_type(peer_ty);
        let shape = self.integer_shape(peer_ty)?;
        match (shape.family, shape.width) {
            (IntFamily::IntegerParam(..), _) => Some(self.types.peel_access_marker(peer_ty).1),
            (IntFamily::Plain, Some(NumericWidth::U64)) => {
                Some(self.types.peel_access_marker(peer_ty).1)
            }
            (IntFamily::Plain, Some(NumericWidth::U32)) => Some(self.number_type()),
            (IntFamily::Plain, Some(width))
                if width.int_bit_width().is_some() && !self.body.posture.is_device_function() =>
            {
                Some(self.number_type())
            }
            _ => None,
        }
    }

    /// Select a numeric arithmetic result when no expression-range rule applies.
    ///
    /// Resolve both table-local operands, bind one monomorphic hole to its numeric
    /// peer, or default two such holes to `numerus`. Host and device arithmetic
    /// forbid implicit integer/decimal/float crossings and permit lossless width
    /// widening for plain peers. A device body additionally refuses implicit
    /// widening into `f64` and the `u64`/signed pair that host typing refuses
    /// through the range path, which device typing skips. Integer store policies
    /// do not classify operands (ruling 51): every integer shape joins at its
    /// plain width and yield the plain integer of the joined width, except when
    /// equal word operands are proven to match the destination wrapping ring.
    /// Float cells keep their family, and result selection preserves an explicit
    /// representation or returns the value type underlying a ranged/trapping cell.
    ///
    /// May bind inference and intern types; operand HIR is neither checked nor converted.
    ///
    /// # Errors
    ///
    /// Propagates existing error types; appends an operand or family diagnostic at
    /// `span` and returns `error_type` on incompatibility. Inference-binding failures
    /// use the assignment unifier's diagnostic and recovery behavior.
    pub(in crate::passes::typecheck) fn numeric_arithmetic_bin(
        &mut self,
        lhs: TypeId,
        rhs: TypeId,
        span: Span,
    ) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }
        if let Some(bound) =
            self.bind_numeric_arithmetic_infer(lhs, lhs_resolved, rhs, rhs_resolved, span)
        {
            return bound;
        }

        // Ruling 51: a read is a value — an integer cell's store policy does not
        // govern its operands, so every integer shape joins at its plain width.
        let Some(lhs_shape) = self
            .numeric_shape(lhs_resolved)
            .map(NumericShape::without_integer_policy)
        else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                span,
            );
            return self.error_type;
        };
        let Some(rhs_shape) = self
            .numeric_shape(rhs_resolved)
            .map(NumericShape::without_integer_policy)
        else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                span,
            );
            return self.error_type;
        };

        if let Some(rejected) = self.reject_arithmetic_family_crossing(lhs_shape, rhs_shape, span) {
            return rejected;
        }
        if let Some(widened) = self.join_plain_widening_arithmetic(
            (lhs_resolved, lhs_shape),
            (rhs_resolved, rhs_shape),
            span,
        ) {
            return widened;
        }
        if lhs_shape.prim != rhs_shape.prim || lhs_shape.width != rhs_shape.width {
            // Prefer the policy-cell diagnostic when a width mismatch involves a float cell;
            // callers must not mistake that case for ordinary plain-float widening.
            let issue = if lhs_shape.prim == rhs_shape.prim && either_policy(lhs_shape, rhs_shape) {
                radix_diagnostics::DiagnosticId::PolicyFloatFamilyMismatch
            } else {
                radix_diagnostics::DiagnosticId::SemanticNumericArithmeticOperandsIdentical011
            };
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }
        // Generic float parameters unify only with themselves, and an explicit
        // policy-float cell never mixes with a bare float at its own width.
        if lhs_shape.family != rhs_shape.family {
            let issue = family_mismatch_diagnostic(Some(lhs_shape), Some(rhs_shape));
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }

        // A destination may have a different policy or width from both operands.
        // Integer arithmetic therefore produces a plain value even for equal carriers.
        self.plain_joined_integer_ty(lhs_shape).unwrap_or_else(|| {
            self.preferred_numeric_result_ty(lhs_resolved, rhs_resolved, lhs_shape)
        })
    }

    /// The plain integer value type at a classified integer shape's width: a
    /// policy word or ranged cell participates in arithmetic as this value
    /// (ruling 51). `None` keeps operator-specific result selection.
    fn plain_joined_integer_ty(&mut self, shape: NumericShape) -> Option<TypeId> {
        let width =
            (shape.prim == Primitive::Int && !shape.is_decimal()).then_some(shape.width?)?;
        Some(self.types.intern(Type::SizedNumeric(Primitive::Int, width)))
    }

    /// Whether either resolved operand is a policy word carrier (`wrapping<W>`
    /// or `saturating<W>` cell, or a ranged integer with such a policy): its
    /// joins yield plain values, never the carrier.
    fn int_word_carrier_joins(&self, lhs: TypeId, rhs: TypeId) -> bool {
        self.is_int_word_carrier(lhs) || self.is_int_word_carrier(rhs)
    }

    fn is_int_word_carrier(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::ModularWord(_) | Type::SaturatingWord(_)
        ) || self.is_ranged_int_carrier(ty)
    }

    /// Bind monomorphic inference holes in `numeric_arithmetic_bin`.
    fn bind_numeric_arithmetic_infer(
        &mut self,
        lhs: TypeId,
        lhs_resolved: TypeId,
        rhs: TypeId,
        rhs_resolved: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        match (self.is_infer(lhs_resolved), self.is_infer(rhs_resolved)) {
            (true, true) => {
                let number = self.number_type();
                self.unify_assign_issue(
                    lhs,
                    number,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticNumericArithmeticOperandsIdentical,
                );
                self.unify_assign_issue(
                    rhs,
                    number,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticNumericArithmeticOperandsIdentical,
                );
                Some(number)
            }
            (true, false) => Some(self.bind_single_numeric_hole(lhs, rhs_resolved, span)),
            (false, true) => Some(self.bind_single_numeric_hole(rhs, lhs_resolved, span)),
            (false, false) => None,
        }
    }

    /// Bind one inference variable to its concrete numeric peer, or diagnose if non-numeric.
    fn bind_single_numeric_hole(&mut self, hole: TypeId, peer: TypeId, span: Span) -> TypeId {
        if self.numeric_shape(peer).is_some() {
            self.unify_assign_issue(
                hole,
                peer,
                span,
                radix_diagnostics::DiagnosticId::SemanticNumericArithmeticOperandsIdentical,
            )
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
                span,
            );
            self.error_type
        }
    }

    /// Reject integer/decimal/float crossings and device float widening to `f64`.
    fn reject_arithmetic_family_crossing(
        &mut self,
        lhs_shape: NumericShape,
        rhs_shape: NumericShape,
        span: Span,
    ) -> Option<TypeId> {
        // A shared storage primitive does not authorize mixing integer, decimal,
        // and float values. A device body also refuses implicit widening into
        // `f64`: a kernel computes floats at their written width, so `f64` input
        // must be a written conversion.
        if lhs_shape.prim != rhs_shape.prim || lhs_shape.is_decimal() != rhs_shape.is_decimal() {
            let issue = if self.body.posture.is_device_function()
                && float_f64_shape(lhs_shape, rhs_shape)
            {
                radix_diagnostics::DiagnosticId::KernelFloatWideningRequiresConversion
            } else {
                radix_diagnostics::DiagnosticId::NumericFamilyCrossingRequiresConversion
            };
            self.invalid_operand_types(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// Widen distinct plain numeric widths when the width lattice preserves values.
    fn join_plain_widening_arithmetic(
        &mut self,
        lhs: (TypeId, NumericShape),
        rhs: (TypeId, NumericShape),
        span: Span,
    ) -> Option<TypeId> {
        let (lhs_resolved, lhs_shape) = lhs;
        let (rhs_resolved, rhs_shape) = rhs;
        if lhs_shape.family != IntFamily::Plain || rhs_shape.family != IntFamily::Plain {
            return None;
        }
        let (Some(lw), Some(rw)) = (lhs_shape.width, rhs_shape.width) else {
            return None;
        };
        if lw == rw {
            return None;
        }
        let (joined_ty, joined_shape) = if NumericWidth::is_widening_assignable(lw, rw) {
            (rhs_resolved, rhs_shape)
        } else if NumericWidth::is_widening_assignable(rw, lw) {
            (lhs_resolved, lhs_shape)
        } else {
            return None;
        };
        if !self.body.posture.is_device_function() {
            // A policy word joins as the plain value at the wider width (ruling 51).
            if self.int_word_carrier_joins(lhs_resolved, rhs_resolved) {
                return self
                    .plain_joined_integer_ty(joined_shape)
                    .map_or(Some(joined_ty), Some);
            }
            return Some(joined_ty);
        }
        // A kernel rounds floats at their written width, so joining
        // a narrower float into `f64` must be a written conversion.
        if lhs_shape.prim == Primitive::Float
            && rhs_shape.prim == Primitive::Float
            && joined_shape.width == Some(NumericWidth::F64)
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::KernelFloatWideningRequiresConversion,
                span,
            );
            return Some(self.error_type);
        }
        // An unbounded join stays on the identical-width refusal:
        // a kernel never silently computes in `inf`.
        if joined_shape.width == Some(NumericWidth::Inf) {
            return None;
        }
        // A policy word joins as the plain value at the wider width (ruling 51).
        if self.int_word_carrier_joins(lhs_resolved, rhs_resolved) {
            return Some(
                self.plain_joined_integer_ty(joined_shape)
                    .unwrap_or(joined_ty),
            );
        }
        Some(joined_ty)
    }

    /// Classify scalar representation and overflow family without inferring a type.
    ///
    /// Accepts table-local types, peels aliases and one access-marker layer, and treats
    /// bare `numerus`/`fractus` as `i64`/`f64`. Ranged integers contribute their width and
    /// policy, not their interval. Decimal widths retain the `Number` primitive.
    /// `None` means no recognized numeric carrier, including an unresolved inference
    /// variable. Callers must resolve substitutions before asking for its shape.
    pub(in crate::passes::typecheck) fn numeric_shape(&self, ty: TypeId) -> Option<NumericShape> {
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericShape {
                prim: Primitive::Int,
                width: Some(NumericWidth::I64),
                family: IntFamily::Plain,
            }),
            Type::Primitive(Primitive::Unsigned) => Some(NumericShape {
                prim: Primitive::Int,
                width: Some(NumericWidth::U64),
                family: IntFamily::Plain,
            }),
            Type::Primitive(Primitive::Float) => Some(NumericShape {
                prim: Primitive::Float,
                width: Some(NumericWidth::F64),
                family: IntFamily::Plain,
            }),
            Type::Primitive(Primitive::Decimal) => Some(NumericShape {
                prim: Primitive::Int,
                width: Some(NumericWidth::D64),
                family: IntFamily::Plain,
            }),
            Type::SizedNumeric(prim @ (Primitive::Int | Primitive::Float), width) => {
                Some(NumericShape {
                    prim: *prim,
                    width: Some(*width),
                    family: IntFamily::Plain,
                })
            }
            Type::ModularWord(width) => Some(NumericShape {
                prim: Primitive::Int,
                width: Some(*width),
                family: IntFamily::Modular,
            }),
            Type::SaturatingWord(width) => Some(NumericShape {
                prim: Primitive::Int,
                width: Some(*width),
                family: IntFamily::Saturating,
            }),
            // A ranged cell is a value of its width in its policy's family:
            // reads compute as the width, and only a store applies the range.
            Type::RangedInt { policy, width, .. }
            | Type::WitnessRangedInt { policy, width, .. } => Some(NumericShape {
                prim: Primitive::Int,
                width: Some(*width),
                family: match policy {
                    radix_types::IntPolicy::Trapping => IntFamily::Plain,
                    radix_types::IntPolicy::Wrapping => IntFamily::Modular,
                    radix_types::IntPolicy::Saturating => IntFamily::Saturating,
                },
            }),
            Type::PolicyFloat(policy, width) | Type::RangedFloat { policy, width, .. } => {
                Some(NumericShape {
                    prim: Primitive::Float,
                    width: Some(*width),
                    family: IntFamily::Policy(*policy),
                })
            }
            Type::Param(sym) if self.is_float_param_symbol(*sym) => Some(NumericShape {
                prim: Primitive::Float,
                width: None,
                family: IntFamily::FloatParam(*sym),
            }),
            Type::Param(sym) => match self.numeric_param_family(*sym)? {
                radix_syntax::NumericParamKind::Signed => Some(NumericShape {
                    prim: Primitive::Int,
                    width: None,
                    family: IntFamily::IntegerParam(*sym, true),
                }),
                radix_syntax::NumericParamKind::Unsigned => Some(NumericShape {
                    prim: Primitive::Int,
                    width: None,
                    family: IntFamily::IntegerParam(*sym, false),
                }),
                radix_syntax::NumericParamKind::Decimal => Some(NumericShape {
                    prim: Primitive::Int,
                    width: None,
                    family: IntFamily::DecimalParam(*sym),
                }),
                // Raw bits, words, and pages are not numbers; `bits B` / `word W` / `page P` have no numeric shape.
                radix_syntax::NumericParamKind::Float
                | radix_syntax::NumericParamKind::Bits
                | radix_syntax::NumericParamKind::Word
                | radix_syntax::NumericParamKind::Page => None,
            },
            Type::Alias(_, target) => self.numeric_shape(*target),
            _ => None,
        }
    }

    /// Select a value representation after callers establish numeric compatibility.
    ///
    /// Prefer a directly represented trapping float's bare width, then an explicit
    /// sized/policy operand (left before right), then a ranged integer's base type.
    /// Otherwise use the primitive default described by `shape`. This does not
    /// validate the operands or reapply a destination cell's range.
    fn preferred_numeric_result_ty(
        &mut self,
        lhs: TypeId,
        rhs: TypeId,
        shape: NumericShape,
    ) -> TypeId {
        // Arithmetic yields a value, not a destination slot: keep the bare float width.
        // `trapping_float_origin` tracks its cell provenance for later store checks.
        if let Some(width) = self
            .trapping_float_width(lhs)
            .or_else(|| self.trapping_float_width(rhs))
        {
            return self.bare_float_type(width);
        }
        if self.types.ranged_float_parts(lhs).is_some() {
            return self.types.ranged_float_base(lhs);
        }
        if self.types.ranged_float_parts(rhs).is_some() {
            return self.types.ranged_float_base(rhs);
        }
        if self.is_explicit_numeric_carrier(lhs) {
            return lhs;
        }
        if self.is_explicit_numeric_carrier(rhs) {
            return rhs;
        }
        // A ranged cell computes as the plain form it refines.
        if self.is_ranged_int_carrier(lhs) {
            return self.types.ranged_int_base(lhs);
        }
        if self.is_ranged_int_carrier(rhs) {
            return self.types.ranged_int_base(rhs);
        }
        if matches!(
            shape.family,
            IntFamily::FloatParam(_) | IntFamily::IntegerParam(..) | IntFamily::DecimalParam(_)
        ) {
            return self.types.peel_access_marker(lhs).1;
        }
        if shape.is_decimal() {
            return self.types.peel_access_marker(lhs).1;
        }
        match shape.prim {
            Primitive::Int => self.number_type(),
            Primitive::Float => self.float_type(),
            _ => self.error_type,
        }
    }

    fn trapping_float_width(&self, ty: TypeId) -> Option<NumericWidth> {
        match self.types.get(ty) {
            Type::PolicyFloat(radix_types::FloatPolicy::Trapping, width)
            | Type::RangedFloat {
                policy: radix_types::FloatPolicy::Trapping,
                width,
                ..
            } => Some(*width),
            _ => None,
        }
    }

    fn is_explicit_numeric_carrier(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(ty),
            Type::SizedNumeric(_, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::PolicyFloat(_, _)
        )
    }

    fn is_ranged_int_carrier(&self, ty: TypeId) -> bool {
        self.types.ranged_int_parts(ty).is_some() || self.types.witness_ranged_parts(ty).is_some()
    }

    /// Constrain scalar logical operands to `bivalens` and always return that type.
    ///
    /// Existing error operands suppress secondary diagnostics. Other non-boolean
    /// operands are diagnosed, but the boolean result is retained for recovery.
    pub(super) fn bool_bin(&mut self, lhs: TypeId, rhs: TypeId, span: Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.bool_type();
        }

        let bivalens = self.bool_type();
        if self.is_infer(lhs_resolved) {
            self.unify_assign_issue(
                lhs,
                bivalens,
                span,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired,
            );
        }
        if self.is_infer(rhs_resolved) {
            self.unify_assign_issue(
                rhs,
                bivalens,
                span,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired,
            );
        }
        if !self.is_bool(lhs) || !self.is_bool(rhs) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired011,
                span,
            );
        }
        self.bool_type()
    }

    /// Validate same-width, same-policy integer operands after specialized bit rules.
    ///
    /// Two monomorphic holes default to `numerus`; a single hole takes its integer
    /// peer. Existing errors propagate. Non-integers, width mismatches, or family
    /// mismatches append diagnostics and return `error_type`. This classifier also
    /// includes decimal `Number` shapes; operator-specific filtering is elsewhere.
    pub(super) fn integer_bin(&mut self, lhs: TypeId, rhs: TypeId, span: Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }
        if let Some(bound) = self.bind_integer_bin_infer(lhs, lhs_resolved, rhs, rhs_resolved, span)
        {
            return bound;
        }

        // Ruling 51: a read is a value — an integer cell's store policy does not
        // govern its operands, so every integer shape compares at its plain width.
        let Some(lhs_shape) = self
            .integer_shape(lhs_resolved)
            .map(NumericShape::without_integer_policy)
        else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired011,
                span,
            );
            return self.error_type;
        };
        let Some(rhs_shape) = self
            .integer_shape(rhs_resolved)
            .map(NumericShape::without_integer_policy)
        else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired011,
                span,
            );
            return self.error_type;
        };

        if lhs_shape.width != rhs_shape.width {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SameWidthIntegerOperandsRequired,
                span,
            );
            return self.error_type;
        }
        if lhs_shape.family != rhs_shape.family {
            let issue = family_mismatch_diagnostic(Some(lhs_shape), Some(rhs_shape));
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }

        // A destination may have a different policy or width from both operands.
        // Integer arithmetic therefore produces a plain value even for equal carriers.
        self.plain_joined_integer_ty(lhs_shape).unwrap_or_else(|| {
            self.preferred_numeric_result_ty(lhs_resolved, rhs_resolved, lhs_shape)
        })
    }

    /// Bind monomorphic inference holes in `integer_bin`.
    fn bind_integer_bin_infer(
        &mut self,
        lhs: TypeId,
        lhs_resolved: TypeId,
        rhs: TypeId,
        rhs_resolved: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        match (self.is_infer(lhs_resolved), self.is_infer(rhs_resolved)) {
            (true, true) => {
                let number = self.number_type();
                self.unify_assign_issue(
                    lhs,
                    number,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired,
                );
                self.unify_assign_issue(
                    rhs,
                    number,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired,
                );
                Some(number)
            }
            (true, false) => Some(self.bind_single_integer_hole(lhs, rhs_resolved, span)),
            (false, true) => Some(self.bind_single_integer_hole(rhs, lhs_resolved, span)),
            (false, false) => None,
        }
    }

    /// Bind one inference variable to its concrete integer peer, or diagnose if non-integer.
    fn bind_single_integer_hole(&mut self, hole: TypeId, peer: TypeId, span: Span) -> TypeId {
        if self.integer_shape(peer).is_some() {
            self.unify_assign_issue(
                hole,
                peer,
                span,
                radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired,
            )
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired011,
                span,
            );
            self.error_type
        }
    }

    /// Return `numeric_shape` only for the `Number` primitive, including decimals.
    ///
    /// `None` means a float or an unrecognized carrier. Like `numeric_shape`, this
    /// requires callers to resolve inference first and does not bind unknowns.
    pub(in crate::passes::typecheck) fn integer_shape(&self, ty: TypeId) -> Option<NumericShape> {
        let shape = self.numeric_shape(ty)?;
        (shape.prim == Primitive::Int).then_some(shape)
    }

    /// Choose a shared type for control-flow and aggregate joins, not a store.
    ///
    /// Both IDs belong to this checker. Open union holes accumulate members through
    /// `unify_join` and stay open until finalization. Otherwise preserve an optional
    /// operand that accepts its peer, then prefer the right assignable destination
    /// before trying the left. Two tensors may unify shapes structurally even when
    /// their shape IDs differ. Host integer peers next try an interval hull; other
    /// numeric peers use `numeric_bin`, not the arithmetic result rule.
    ///
    /// May bind inference, constrain shapes, and intern a result. On the ordinary
    /// assignment fast paths, the right operand wins when both directions work;
    /// optional and union-hole rules take precedence. This is not a symmetric
    /// canonical-type query.
    ///
    /// # Errors
    ///
    /// Incompatible joins append a mismatch at `span` and return `error_type`;
    /// existing error/escape behavior in assignability can instead preserve an
    /// operand type, so diagnostics remain the authority for success.
    pub fn common_type(&mut self, a: TypeId, b: TypeId, span: Span) -> TypeId {
        let left = self.resolve_inferred_type(a);
        let right = self.resolve_inferred_type(b);
        if let Some(ty) = self.bottom_join(left, right) {
            return ty;
        }
        if self.rational_widening(left, right) {
            return right;
        }
        if self.rational_widening(right, left) {
            return left;
        }

        // Open union holes accumulate peers instead of binding to the first branch.
        // Preserve the hole so finalization can solve it after all contributions.
        if self.infer_union_var_of(left).is_some() || self.infer_union_var_of(right).is_some() {
            return self.unify_join(
                a,
                b,
                span,
                radix_diagnostics::DiagnosticId::CommonTypeMismatch,
            );
        }

        // Test optional lifting before general assignment direction, otherwise a
        // branch join could lose the absence admitted by one of its operands.
        if let Some(joined) = self.common_type_assignable_fast_path(left, right) {
            return joined;
        }
        // Distinct exact-length text/ASCII carriers join to their unbounded family
        // carrier (or solve capacity inference holes via unify_join).
        if matches!(
            (self.types.get(left), self.types.get(right)),
            (Type::BoundedString { .. }, Type::BoundedString { .. })
                | (Type::BoundedAscii { .. }, Type::BoundedAscii { .. })
        ) {
            return self.unify_join(
                a,
                b,
                span,
                radix_diagnostics::DiagnosticId::CommonTypeMismatch,
            );
        }
        // Two tensors whose shapes are equal but interned apart (each branch
        // of `c ✓ a.transpose() ✗ a.transpose()` carries its own derived
        // shape index) are not assignable by id; they join by the same
        // structural shape unification an annotated destination applies.
        if matches!(
            (self.types.get(left), self.types.get(right)),
            (Type::Tensor(..), Type::Tensor(..))
        ) {
            return self.unify_join(
                a,
                b,
                span,
                radix_diagnostics::DiagnosticId::CommonTypeMismatch,
            );
        }
        if !self.body.posture.is_device_function()
            && let Some(joined) = self.integer_hull_type(left, right, span)
        {
            // A branch join must hold either interval, rather than the arithmetic result range.
            return joined;
        }
        let left_base = self.types.ranged_int_base_existing(left);
        let right_base = self.types.ranged_int_base_existing(right);
        if (left_base != left || right_base != right) && self.types.equals(left_base, right_base) {
            return left_base;
        }
        if self.is_numeric(left) && self.is_numeric(right) {
            return self.numeric_bin(left, right, span);
        }
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::CommonTypeMismatch,
            span,
        );
        self.error_type
    }

    fn common_type_assignable_fast_path(&self, left: TypeId, right: TypeId) -> Option<TypeId> {
        if let Type::Option(_) = self.types.get(left)
            && self.types.is_assignable(right, left)
        {
            return Some(left);
        }
        if let Type::Option(_) = self.types.get(right)
            && self.types.is_assignable(left, right)
        {
            return Some(right);
        }
        if self.types.is_assignable(left, right) {
            return Some(right);
        }
        if self.types.is_assignable(right, left) {
            return Some(left);
        }
        None
    }
}

/// Whether two resolved `numeric_bin` shapes conflict in family or policy-float width.
pub(super) fn numeric_bin_shapes_conflict(
    lhs_shape: Option<NumericShape>,
    rhs_shape: Option<NumericShape>,
) -> bool {
    lhs_shape.zip(rhs_shape).is_some_and(|(lhs, rhs)| {
        lhs.without_integer_policy().family != rhs.without_integer_policy().family
            || (either_policy(lhs, rhs) && lhs.width != rhs.width)
    })
}

/// Test whether either already-classified operand is a bare `f64` float value.
pub(super) fn float_f64_shape(lhs: NumericShape, rhs: NumericShape) -> bool {
    [lhs, rhs]
        .iter()
        .any(|shape| shape.prim == Primitive::Float && shape.width == Some(NumericWidth::F64))
}

/// Test whether either already-classified operand is a policy-float cell.
pub(super) fn either_policy(lhs: NumericShape, rhs: NumericShape) -> bool {
    [lhs, rhs]
        .iter()
        .any(|shape| matches!(shape.family, IntFamily::Policy(_)))
}

/// Choose the remaining family-mismatch key, preserving float-parameter precedence.
pub(super) fn family_mismatch_issue(
    lhs: Option<NumericShape>,
    rhs: Option<NumericShape>,
) -> &'static str {
    if [lhs, rhs]
        .into_iter()
        .flatten()
        .any(|shape| matches!(shape.family, IntFamily::FloatParam(_)))
    {
        return NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL;
    }
    if [lhs, rhs]
        .into_iter()
        .flatten()
        .any(|shape| matches!(shape.family, IntFamily::Policy(_)))
    {
        return POLICY_FLOAT_FAMILY_MISMATCH;
    }
    NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL
}

fn family_mismatch_diagnostic(
    lhs: Option<NumericShape>,
    rhs: Option<NumericShape>,
) -> radix_diagnostics::DiagnosticId {
    match family_mismatch_issue(lhs, rhs) {
        POLICY_FLOAT_FAMILY_MISMATCH => radix_diagnostics::DiagnosticId::PolicyFloatFamilyMismatch,
        _ => radix_diagnostics::DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
    }
}

#[cfg(test)]
#[path = "numeric_test.rs"]
mod numeric_test;
