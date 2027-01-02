//! Equality, approximate/fuzzy equality, ordering, and enum-order comparison admission.
//!
//! `ops.rs` routes `==`/`!=`/`===`/`!==`/`is`/`is not`, `≅`/`≇`/`≈`/`≉`, and `<`/`>`/`<=`/`>=`
//! here. Whole-value aggregate equality lives in `aggregate_compare.rs`, list comparisons in
//! `list_lift.rs`, and tensor/register lifted comparisons in `tensor_lift.rs`.
//!
//! Scalar comparisons normally return `bivalens` even after emitting operand diagnostics,
//! while delegated aggregate handlers may return boolean aggregates or `error_type`, and
//! ordering with an `ignotum` carrier preserves `ignotum`. Enum ordering records declared
//! discriminants in `tensor_edge_policies.ordo_order` under the left operand's `HirId`.

use super::numeric::{IntFamily, NumericShape};
use crate::passes::typecheck::{TypeChecker, integer_range};
use crate::{Primitive, SemanticErrorKind, Type, TypeId};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirId};
use radix_lexer::Span;
use radix_types::AbsenceAwarePredicate;

impl TypeChecker<'_> {
    /// Validate scalar numeric ordering and select its broad comparison category.
    ///
    /// Delegates family admission to `numeric_bin`. If that succeeds with an integer
    /// result and either original operand is decimal, return `d64` instead. A float
    /// peer keeps the `fractus` result. This helper neither rewrites operands nor
    /// establishes a lossless runtime conversion; callers discard the returned type
    /// and retain its diagnostics. Existing errors propagate as `error_type`.
    pub(super) fn numeric_ordering_bin(&mut self, lhs: TypeId, rhs: TypeId, span: Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        let lhs_shape = self.numeric_shape(lhs_resolved);
        let rhs_shape = self.numeric_shape(rhs_resolved);
        let decimal_lhs = lhs_shape.is_some_and(NumericShape::is_decimal);
        let decimal_rhs = rhs_shape.is_some_and(NumericShape::is_decimal);

        // Ordering is not a store: integer cell policies do not affect admission;
        // comparison category and policy-float behavior remain in the shared helper.
        let joined = self.numeric_bin(lhs, rhs, span);
        if joined == self.error_type || joined == self.float_type() {
            return joined;
        }
        if decimal_lhs {
            return lhs_resolved;
        }
        if decimal_rhs {
            return rhs_resolved;
        }
        joined
    }

    /// Admit two `instans` operands without requiring identical precision markers.
    ///
    /// Monomorphic holes are constrained to bare `instans`. Existing errors propagate;
    /// other types are diagnosed and return `error_type`. On success the pre-binding,
    /// resolved right-hand type is returned, not a precision join. Current callers
    /// ignore that value and produce a boolean comparison result.
    pub(super) fn instans_join(&mut self, lhs: TypeId, rhs: TypeId, span: Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }
        if self.is_infer(lhs_resolved) || self.is_infer(rhs_resolved) {
            let bare = self.types.primitive(Primitive::Instant);
            if self.is_infer(lhs_resolved) {
                self.unify_assign_issue(
                    lhs,
                    bare,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticInstansOrderingOperandsRequired,
                );
            }
            if self.is_infer(rhs_resolved) {
                self.unify_assign_issue(
                    rhs,
                    bare,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticInstansOrderingOperandsRequired,
                );
            }
        }
        if !self.is_instans(lhs) || !self.is_instans(rhs) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticInstansOrderingOperandsRequired011,
                span,
            );
            return self.error_type;
        }
        rhs_resolved
    }

    /// Recognize host comparisons of a modular/saturating integer value with a
    /// plain integer or integer constant, bypassing the same-family numeric join.
    ///
    /// The word side must not itself be an untyped constant. This predicate only
    /// classifies already-checked operands; it does not convert or store values.
    /// Device functions never take this exemption.
    fn word_value_comparison(
        &self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs: &HirExpression,
        rhs_ty: TypeId,
    ) -> bool {
        if self.body.posture.is_device_function() {
            return false;
        }
        let (Some((lf, lc)), Some((rf, rc))) = (
            self.word_or_plain_int_side(lhs, lhs_ty),
            self.word_or_plain_int_side(rhs, rhs_ty),
        ) else {
            return false;
        };
        let is_word = |family: IntFamily| family != IntFamily::Plain;
        let other_ok = |family: IntFamily, is_const: bool| family == IntFamily::Plain || is_const;
        (is_word(lf) && !lc && other_ok(rf, rc)) || (is_word(rf) && !rc && other_ok(lf, lc))
    }

    // Integer values compare independently of their store policy or range.
    fn integer_value_pair(&self, lhs: TypeId, rhs: TypeId) -> bool {
        [lhs, rhs].into_iter().all(|ty| {
            let (marker, ty) = self
                .types
                .peel_access_marker(self.resolve_inferred_type(ty));
            marker.is_none()
                && self
                    .numeric_shape(ty)
                    .is_some_and(|shape| shape.prim == Primitive::Int && !shape.is_decimal())
        })
    }

    fn word_or_plain_int_side(
        &self,
        expr: &HirExpression,
        ty: TypeId,
    ) -> Option<(IntFamily, bool)> {
        let shape = self.numeric_shape(self.resolve_inferred_type(ty))?;
        if shape.prim != Primitive::Int || shape.is_decimal() {
            return None;
        }
        Some((shape.family, integer_range::is_const_int(expr)))
    }

    /// Recognize a policy-float operand beside a written numeric literal on the host.
    ///
    /// Value comparisons store nothing, so the literal may be compared without
    /// requiring a typed peer from the same policy family. This does not admit two
    /// arbitrary typed float families, and device functions never take this exemption.
    fn policy_float_constant_comparison(
        &self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs: &HirExpression,
        rhs_ty: TypeId,
    ) -> bool {
        if self.body.posture.is_device_function() {
            return false;
        }
        (self.is_policy_float_type(lhs_ty) && self.is_uncommitted_whole_number(rhs))
            || (self.is_policy_float_type(rhs_ty) && self.is_uncommitted_whole_number(lhs))
    }

    fn is_policy_float_type(&self, ty: TypeId) -> bool {
        self.numeric_shape(self.resolve_inferred_type(ty))
            .is_some_and(|shape| matches!(shape.family, IntFamily::Policy(_)))
    }

    /// Validate the scalar value-equality type pair used by `≅`/`≇` and `≈`/`≉`.
    ///
    /// Existing errors and structurally equal types return without further checks;
    /// that equal-type case also admits non-numeric pairs. Callers checking fuzzy
    /// operators must separately reject non-numeric operands before using this helper.
    /// Unequal types must both be numeric and pass `numeric_bin`'s overflow-family
    /// checks. Width differences and integer/decimal/float crossings alone are not
    /// rejected here.
    ///
    /// `lhs` and `rhs` must belong to this checker; `span` anchors pair diagnostics.
    /// Returns no joined type and does not convert operands or specify a runtime
    /// tolerance: comparison execution belongs to lowering and its consumer.
    ///
    /// # Errors
    ///
    /// Appends operand/family diagnostics on rejection; unequal unresolved operands
    /// are not inferred from their peer. A return without a new diagnostic says only
    /// that this type-level gate passed, not that a particular glyph supports the pair.
    pub fn numeric_value_equality_types(&mut self, lhs: TypeId, rhs: TypeId, span: Span) {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return;
        }

        if self.types.equals(lhs_resolved, rhs_resolved) {
            return;
        }
        if !self.is_numeric(lhs) || !self.is_numeric(rhs) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::NumericValueEqualityOperandsRequired,
                span,
            );
            return;
        }
        // Unequal numeric types use comparison admission rather than exact-type binding.
        self.numeric_bin(lhs, rhs, span);
    }

    /// Require structural type equality, not widening assignability, for an exact pair.
    ///
    /// Both IDs must belong to this checker. A monomorphic inference variable on
    /// either side is bound using the exact-bind path, not the assignment path.
    /// This returns no success flag: callers inspect diagnostics.
    ///
    /// Operand-sensitive exceptions such as `nihil`, numeric constants, field reads,
    /// and value-side access markers belong to the expression-level caller. Without
    /// those exceptions, preserving annotations avoids silently widening `ascii`,
    /// sized numerics, or precision-tagged `instans` before comparison.
    ///
    /// # Errors
    ///
    /// Existing error types suppress a new mismatch. Otherwise structural inequality
    /// appends `TypeMismatch` with `equality_exact_types_required` at `span`; exact
    /// inference binding can also diagnose a conflicting or recursive constraint.
    pub fn exact_equality_types(&mut self, lhs: TypeId, rhs: TypeId, span: Span) {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return;
        }

        if let Some(var) = self.infer_var_of(lhs_resolved) {
            self.bind_infer_exact_issue(
                var,
                rhs_resolved,
                span,
                radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
            );
            return;
        }
        if let Some(var) = self.infer_var_of(rhs_resolved) {
            self.bind_infer_exact_issue(
                var,
                lhs_resolved,
                span,
                radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
            );
            return;
        }

        if !self.types.equals(lhs_resolved, rhs_resolved) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
                span,
            );
        }
    }

    /// Exact equality compares the carrier of a `ref` field read, not its
    /// access-discipline view. Direct `ref` values still retain their wrapper
    /// so equality does not generally erase the view contract.
    fn exact_equality_types_for_operands(
        &mut self,
        lhs_expr: &HirExpression,
        lhs: TypeId,
        rhs_expr: &HirExpression,
        rhs: TypeId,
        span: Span,
    ) {
        let lhs = self.equality_operand_carrier(lhs_expr, lhs);
        let rhs = self.equality_operand_carrier(rhs_expr, rhs);
        self.exact_equality_types(lhs, rhs, span);
    }

    fn equality_operand_carrier(&mut self, expr: &HirExpression, ty: TypeId) -> TypeId {
        let ty = self.equality_field_read_carrier(expr, ty);
        let ty = self.equality_value_marker_carrier(ty);
        let ty = self.types.ranged_int_base_existing(ty);
        self.types.ranged_float_base_existing(ty)
    }

    /// A binding's `copy` / `own` value-side marker records how the value was
    /// produced, not what it is: equality compares the carrier. `ref` and
    /// `mut` views keep their wrapper (the view contract).
    fn equality_value_marker_carrier(&mut self, ty: TypeId) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.peel_access_marker(resolved) {
            (Some(crate::AccessMarker::Copy | crate::AccessMarker::Own), carrier) => carrier,
            _ => resolved,
        }
    }

    /// Peel a `ref` view only for field-read equality; direct reference values keep it.
    fn equality_field_read_carrier(&mut self, expr: &HirExpression, ty: TypeId) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Field(_, _)) {
            return ty;
        }
        let resolved = self.resolve_inferred_type(ty);
        if self.types.is_ref_view(resolved) {
            self.types.peel_access_marker(resolved).1
        } else {
            resolved
        }
    }

    /// Check operands and admission for promoted-exact `≅`/`≇` or fuzzy `≈`/`≉`.
    ///
    /// Decimal constants receive peer context before aggregate and scalar checks.
    /// List/tensor results and supported aggregate fuzzy comparisons take precedence.
    /// Only promoted-exact forms accept cross-precision `instans` here. Fuzzy scalar
    /// forms must reject concrete non-numeric peers explicitly because the shared
    /// equality helper otherwise admits any structurally equal pair.
    ///
    /// A scalar result is `bivalens` even when admission emits diagnostics; delegated
    /// lifting can instead return an aggregate boolean type or `error_type`.
    pub(super) fn check_approximate_equality_binary(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_approximate_equality_operands(lhs, rhs);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        let before_errors = self.errors.len();
        let result = self.check_approximate_equality_result(op, lhs, rhs, lhs_ty, rhs_ty);
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
            && self.errors.len() == before_errors
            && self.is_redundant_concrete_value_eq(lhs_ty, rhs_ty)
        {
            self.errors.push(crate::SemanticError::from_id(
                radix_diagnostics::DiagnosticId::RedundantValueEquality,
                crate::SemanticErrorKind::Warning(crate::WarningKind::RedundantValueEquality),
                lhs.span,
            ));
        }
        result
    }

    fn check_approximate_equality_result(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> TypeId {
        if let Some(result) = self.check_list_compare(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.rational_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.check_tensor_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty) {
            return result;
        }
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq)
            && let Some(result) = self.check_approx_aggregate(op, lhs_ty, rhs_ty, lhs.span)
        {
            return result;
        }
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
            && self.is_instans(lhs_ty)
            && self.is_instans(rhs_ty)
        {
            self.instans_join(lhs_ty, rhs_ty, lhs.span);
            return self.bool_type();
        }
        // Cross-carrier text: `≅`/`≇` compare the character sequence across
        // `string`, `string<size N>`, `ascii` and `ascii<size N>`; lowering
        // widens both sides to `string` before the exact comparison.
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
            && self.is_cord_text(lhs_ty)
            && self.is_cord_text(rhs_ty)
        {
            return self.bool_type();
        }
        self.check_approximate_scalar_equality(op, lhs, rhs, lhs_ty, rhs_ty);
        self.bool_type()
    }

    fn is_redundant_concrete_value_eq(&self, lhs_ty: TypeId, rhs_ty: TypeId) -> bool {
        let l = self
            .types
            .peel_access_marker(self.resolve_inferred_type(lhs_ty))
            .1;
        let r = self
            .types
            .peel_access_marker(self.resolve_inferred_type(rhs_ty))
            .1;
        !self.type_contains_non_concrete(l)
            && !self.type_contains_non_concrete(r)
            && self.types.equals(l, r)
    }

    fn type_contains_non_concrete(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Infer(_) | Type::Param(_) | Type::Error => true,
            Type::Alias(_, target) => self.type_contains_non_concrete(*target),
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. }
            | Type::Tensor(elem, _)
            | Type::Vector(elem, _)
            | Type::Matrix(elem, _)
            | Type::Option(elem) => self.type_contains_non_concrete(*elem),
            Type::Tuple(elems) => elems.iter().any(|e| self.type_contains_non_concrete(*e)),
            _ => false,
        }
    }

    /// Check operands for `≅`/`≇`/`≈`/`≉` and apply decimal/aggregate/param peer context.
    fn check_approximate_equality_operands(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> (TypeId, TypeId) {
        let lhs_ty = self.check_expr(lhs);
        let rhs_ty = self
            .check_constant_beside_decimal(rhs, lhs_ty)
            .unwrap_or_else(|| self.check_expr(rhs));
        let lhs_ty = self
            .check_constant_beside_decimal(lhs, rhs_ty)
            .unwrap_or(lhs_ty);
        let rhs_ty = self
            .check_literal_beside_aggregate(rhs, lhs_ty)
            .unwrap_or(rhs_ty);
        let lhs_ty = self
            .check_literal_beside_aggregate(lhs, rhs_ty)
            .unwrap_or(lhs_ty);
        let rhs_ty = self
            .check_literal_beside_numeric_param(rhs, lhs_ty)
            .unwrap_or(rhs_ty);
        let lhs_ty = self
            .check_literal_beside_numeric_param(lhs, rhs_ty)
            .unwrap_or(lhs_ty);
        (lhs_ty, rhs_ty)
    }

    /// Enforce scalar admission for `≅`/`≇` and fuzzy `≈`/`≉` after aggregate checks decline.
    fn check_approximate_scalar_equality(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) {
        if self.word_value_comparison(lhs, lhs_ty, rhs, rhs_ty)
            || self.policy_float_constant_comparison(lhs, lhs_ty, rhs, rhs_ty)
        {
            return;
        }
        // The numeric requirement is the operator's admission law for the
        // fuzzy glyphs only, not a fallback for mixed types: `≈`/`≉` have
        // no MIR primitive (`mir_bin_op` returns None), so a same-typed
        // non-numeric pair (text, bivalens, enum, tuple) must be rejected
        // here rather than fall through to `numeric_value_equality_types`,
        // whose equal-type early return would admit it and defer the
        // failure to MIR validation. `≅`/`≇` lower to `Eq`/`NotEq` and keep
        // whole-value equality on same-typed non-numeric operands.
        let lhs_resolved = self.resolve_inferred_type(lhs_ty);
        let rhs_resolved = self.resolve_inferred_type(rhs_ty);
        let unresolved = self.is_infer(lhs_resolved) || self.is_infer(rhs_resolved);
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq)
            && lhs_resolved != self.error_type
            && rhs_resolved != self.error_type
            && !unresolved
            && (!self.is_numeric(lhs_ty) || !self.is_numeric(rhs_ty))
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::NumericValueEqualityOperandsRequired,
                lhs.span,
            );
        } else {
            self.numeric_value_equality_types(lhs_ty, rhs_ty, lhs.span);
        }
    }

    /// Check exact equality and identity operands with expression-sensitive exceptions.
    ///
    /// Bit-word and eligible tensor comparisons run first. Scalar `nihil`, numeric
    /// constant, integer-value, policy-float literal, and supported word-pair exceptions bypass the
    /// exact-type gate; remaining pairs compare their adjusted field/value carriers.
    /// Returns `bivalens` after scalar diagnostics rather than poisoning the enclosing
    /// condition. Delegated aggregate handlers may return their own recovery type.
    pub(super) fn check_equality_binary(
        &mut self,
        expr_id: HirId,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        if let Some(relation) = match op {
            HirBinOp::Eq => Some(radix_types::space::SpaceRelation::Equal),
            HirBinOp::NotEq => Some(radix_types::space::SpaceRelation::NotEqual),
            _ => None,
        } && self.check_space_relation_operands(lhs, rhs, relation)
        {
            return self.bool_type();
        }
        let (lhs_ty, rhs_ty) = self.check_littera_operands(lhs, rhs, false);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        if let Some(result) = self.check_special_scalar_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if !matches!(op, HirBinOp::Is | HirBinOp::IsNot)
            && let Some(result) = self.check_tensor_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty)
        {
            return result;
        }
        // Equal unit types still have no values to compare. In particular, two
        // failable in-place word methods must not pass the exact-type gate.
        if (self.is_primitive_carrier(lhs_ty, Primitive::Void)
            || self.is_primitive_carrier(rhs_ty, Primitive::Void))
            && lhs_ty != self.error_type
            && rhs_ty != self.error_type
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
                lhs.span,
            );
            return self.bool_type();
        }
        let either_nil = self.is_none_carrier(lhs_ty) || self.is_none_carrier(rhs_ty);
        let (lhs_ty, rhs_ty) = if either_nil || matches!(op, HirBinOp::Is | HirBinOp::IsNot) {
            (lhs_ty, rhs_ty)
        } else {
            self.record_absence_aware_field_predicate_pair(expr_id, lhs, lhs_ty, rhs, rhs_ty)
        };
        if !(either_nil
            || self.equality_constant_exempt(lhs, lhs_ty, rhs, rhs_ty)
            || self.policy_float_constant_comparison(lhs, lhs_ty, rhs, rhs_ty)
            || self.word_pair(lhs, rhs)
            || (!matches!(op, HirBinOp::Is | HirBinOp::IsNot)
                && self.integer_value_pair(lhs_ty, rhs_ty)))
        {
            self.exact_equality_types_for_operands(lhs, lhs_ty, rhs, rhs_ty, lhs.span);
            if !matches!(op, HirBinOp::Is | HirBinOp::IsNot) {
                let left = self.equality_operand_carrier(lhs, lhs_ty);
                let right = self.equality_operand_carrier(rhs, rhs_ty);
                if self.types.equals(left, right) && self.is_heap_equality_carrier(left) {
                    // No target carrier compares heaps: equal removal order
                    // does not imply an equal internal layout.
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::HeapEqualityUnsupported,
                        lhs.span,
                    );
                }
                if self.types.equals(left, right) && self.is_nominal_equality_carrier(left) {
                    let (bad, field) = self.equality_non_comparable_field(left);
                    if bad {
                        // An exhausted comparability walk is undecided and
                        // fails closed before a field name is reached; the
                        // unnamed fallback keeps that refusal visible.
                        let field = field
                            .and_then(|field| self.interned_literal_payload(field))
                            .unwrap_or("?")
                            .to_owned();
                        let owner = self.format_type_for_diagnostic(left);
                        self.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::EqualityFieldNotComparable,
                            lhs.span,
                            &[("field", field), ("owner", owner)],
                        );
                    }
                }
            }
        }
        self.bool_type()
    }

    fn is_nominal_equality_carrier(&self, ty: TypeId) -> bool {
        let mut ty = self.resolve_inferred_type(ty);
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Struct(_) | Type::Enum(_) => return true,
                _ => return false,
            }
        }
    }

    fn is_heap_equality_carrier(&self, ty: TypeId) -> bool {
        let mut ty = self.resolve_inferred_type(ty);
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Heap { .. } => return true,
                _ => return false,
            }
        }
    }

    fn is_primitive_carrier(&self, ty: TypeId, prim: Primitive) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(found) if *found == prim
        )
    }

    fn is_none_carrier(&self, ty: TypeId) -> bool {
        let mut cursor = self.resolve_inferred_type(ty);
        for _ in 0..64 {
            let next = self.types.peel_access_marker(cursor).1;
            let resolved = self.resolve_inferred_type(next);
            match self.types.get(resolved) {
                Type::Alias(_, inner) if *inner != resolved => cursor = *inner,
                Type::Primitive(Primitive::None) => return true,
                _ => return false,
            }
        }
        false
    }

    /// If `expr` is a direct index read on a typed `field<D, T ∪ none>` inside an
    /// active query predicate context (`for ... if ...` or `reduce ... if ...`),
    /// return the present payload type `T` (#4962).
    ///
    /// Returns `None` outside query predicates, for non-field sources (such as
    /// ordinary nullable locals or map lookups), or when the field read itself
    /// failed domain/key checking.
    pub(in crate::typecheck) fn absence_aware_field_predicate_inner(
        &self,
        expr: &HirExpression,
        ty: TypeId,
    ) -> Option<TypeId> {
        if !self.expr_handoff.in_query_predicate {
            return None;
        }
        let inner = self.types.nullable_inner(
            self.types
                .peel_access_marker(self.resolve_inferred_type(ty))
                .1,
        )?;
        let peeled = peel_query_predicate_wrappers(expr);
        let HirExpressionKind::Index(object, _) = &peeled.kind else {
            return None;
        };
        let obj_ty = object.ty?;
        let obj_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(obj_ty));
        let (_, obj_payload) = self.types.peel_access_marker(obj_resolved);
        let obj_payload = self.peel_nominal_aliases(self.resolve_inferred_type(obj_payload));
        match self.types.get(obj_payload) {
            Type::Field { element, .. } => {
                let elem_resolved = self.resolve_inferred_type(*element);
                let elem_inner = self.types.nullable_inner(elem_resolved)?;
                if self.types.equals(elem_inner, inner) {
                    Some(inner)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn record_absence_aware_field_predicate_pair(
        &mut self,
        expr_id: HirId,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs: &HirExpression,
        rhs_ty: TypeId,
    ) -> (TypeId, TypeId) {
        let lhs_inner = self.absence_aware_field_predicate_inner(lhs, lhs_ty);
        let rhs_inner = self.absence_aware_field_predicate_inner(rhs, rhs_ty);
        if lhs_inner.is_some() || rhs_inner.is_some() {
            self.types.absence_aware_predicates.insert(
                expr_id.0,
                AbsenceAwarePredicate {
                    lhs: lhs_inner.is_some(),
                    rhs: rhs_inner.is_some(),
                },
            );
        }
        (lhs_inner.unwrap_or(lhs_ty), rhs_inner.unwrap_or(rhs_ty))
    }

    /// Check ordering operands through collection, contract, text, and numeric rules.
    ///
    /// An outer `ignotum` carrier returns `ignotum` before specialized admission.
    /// Bit/list/tensor handlers may return their own result; contract ordering can
    /// rewrite operands, and enum ordering records discriminants by left operand ID.
    /// Scalar `instans`, text, word, and literal exemptions precede `numeric_ordering_bin`.
    /// The final scalar result is boolean even after diagnostics.
    pub(super) fn check_ordering_binary(
        &mut self,
        expr_id: HirId,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_littera_operands(lhs, rhs, true);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        let either_nil = self.is_none_carrier(lhs_ty) || self.is_none_carrier(rhs_ty);
        let (lhs_ty, rhs_ty) = if either_nil {
            (lhs_ty, rhs_ty)
        } else {
            self.record_absence_aware_field_predicate_pair(expr_id, lhs, lhs_ty, rhs, rhs_ty)
        };
        if self.is_ignotum_ordering_carrier(lhs_ty) || self.is_ignotum_ordering_carrier(rhs_ty) {
            return self.types.primitive(Primitive::Unknown);
        }
        if let Some(result) = self.check_specialized_ordering(op, lhs, rhs, lhs_ty, rhs_ty) {
            return result;
        }
        self.check_scalar_ordering(lhs, rhs, lhs_ty, rhs_ty);
        self.bool_type()
    }

    fn is_ignotum_ordering_carrier(&self, ty: TypeId) -> bool {
        let carrier = self.peel_nominal_aliases(ty);
        let carrier = self.types.peel_access_marker(carrier).1;
        let carrier = self.peel_nominal_aliases(carrier);
        matches!(self.types.get(carrier), Type::Primitive(Primitive::Unknown))
    }

    fn check_specialized_ordering(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        if let Some(result) = self.check_special_scalar_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return Some(result);
        }
        if let Some(result) = self.check_list_compare(op, lhs_ty, rhs_ty, lhs.span) {
            return Some(result);
        }
        if let Some(result) = self.check_tensor_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty) {
            return Some(result);
        }
        if let Some(result) = self.check_contract_ordering(op, lhs, rhs, lhs_ty, rhs_ty) {
            // Contract and tuple ordering need their own operand adaptation before
            // scalar numeric admission can run.
            return Some(result);
        }
        // Enum order uses declared discriminants rather than declaration positions.
        self.check_ordo_order_compare(lhs, lhs_ty, rhs_ty)
    }

    fn check_scalar_ordering(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) {
        if self.is_instans(lhs_ty) && self.is_instans(rhs_ty) {
            self.instans_join(lhs_ty, rhs_ty, lhs.span);
            return;
        }
        if self.is_ordered_text_pair(lhs_ty, rhs_ty) {
            // Bounded text keeps its carrier's ordering law; no numeric join is needed.
            return;
        }
        if self.scalar_ordered_text_bin(lhs, rhs, lhs_ty, rhs_ty, lhs.span) {
            // Scalar Unicode ordering is distinct from lexicographic whole-text ordering.
            return;
        }
        // Both sides of a saturating word pair, a host word-value comparison, or a float
        // cell beside a written constant compare by exact value without storing back.
        if self.word_pair(lhs, rhs)
            || self.word_value_comparison(lhs, lhs_ty, rhs, rhs_ty)
            || self.policy_float_constant_comparison(lhs, lhs_ty, rhs, rhs_ty)
        {
            return;
        }
        self.numeric_ordering_bin(lhs_ty, rhs_ty, lhs.span);
    }

    fn is_ordered_text_pair(&self, lhs_ty: TypeId, rhs_ty: TypeId) -> bool {
        let both_text = (self.is_text(lhs_ty) || self.is_bounded_text(lhs_ty))
            && (self.is_text(rhs_ty) || self.is_bounded_text(rhs_ty));
        let both_ascii = (self.is_ascii(lhs_ty) || self.is_bounded_ascii(lhs_ty))
            && (self.is_ascii(rhs_ty) || self.is_bounded_ascii(rhs_ty));
        both_text || both_ascii
    }

    /// Record integer discriminants for ordering two values of the same `ordo` enum.
    ///
    /// `None` leaves ordinary ordering admission in charge when definitions differ,
    /// metadata is absent, or a member is string-valued. Missing explicit values use
    /// the preceding value plus one with wrapping `i64` arithmetic, starting at zero.
    /// On success, records variant/value rows in `tensor_edge_policies.ordo_order`
    /// under the left operand's analysis-local `HirId` and returns `Some(bivalens)`.
    /// Lowering uses these rows rather than declaration positions. An empty metadata
    /// list records empty rows; this helper does not reject it.
    fn check_ordo_order_compare(
        &mut self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let ordo = self.ordo_def(lhs_ty)?;
        if self.ordo_def(rhs_ty) != Some(ordo) {
            return None;
        }
        let facts = self.variants.ordo_members.get(&ordo)?;
        let mut next = 0i64;
        let mut rows = Vec::with_capacity(facts.len());
        for fact in facts {
            let value = match &fact.value {
                Some(radix_hir::HirEnumValuePresentation::Integer(value)) => *value,
                Some(radix_hir::HirEnumValuePresentation::String(_)) => return None,
                None => next,
            };
            next = value.wrapping_add(1);
            rows.push((fact.variant, value));
        }
        self.tensor_policy
            .tensor_edge_policies
            .ordo_order
            .comparisons
            .insert(lhs.id, rows);
        Some(self.bool_type())
    }
}

fn peel_query_predicate_wrappers(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Ascribe { source: inner, .. }
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner) => expr = inner,
            _ => return expr,
        }
    }
}
