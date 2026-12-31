//! Explicit conversion checks for compact domain-indexed scalar fields (`#4442`).
//!
//! Admits `tensor<T, [N]> ↦ field<D, T>` and `tensor<T, [N]> ↦ field<D, T, via compact>`
//! for concrete non-mapping domains whose exact cardinality fits in host index width
//! without byte-count overflow, and for native dense scalar elements matching `T`
//! exactly. Masked field bridging (`#4443`) and bounded mapping elements (`#4444`)
//! remain explicitly refused.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_diagnostics::DiagnosticId;
use radix_types::{
    CompactScalarFieldKind, FieldLayout, SpaceCardinality, compact_scalar_field_kind,
};

impl TypeChecker<'_> {
    /// Validate an explicit `source ↦ field<domain, element, via layout>` conversion.
    ///
    /// Returns `None` when the target is not a `Type::Field`.
    pub(super) fn check_compact_field_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Field {
            domain,
            element,
            layout,
        } = self.types.get(target_carrier).clone()
        else {
            return None;
        };
        if !params.is_empty() {
            return Some(self.reject_conversion_via_hint_unsupported(params, span));
        }
        if recovery.is_some() {
            self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        }
        if layout != FieldLayout::Compact {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldOperationNotImplemented,
                span,
            );
            return Some(self.error_type);
        }
        let Some(kind) = compact_scalar_field_kind(self.types, element) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return Some(self.error_type);
        };
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (_, source_peeled) = self.types.peel_access_marker(source_resolved);
        let source_carrier = self.value_carrier_type(source_peeled);
        let Type::Tensor(src_elem, src_shape) = self.types.get(source_carrier).clone() else {
            self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        };
        let src_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(src_elem));
        let dst_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(element));
        if compact_scalar_field_kind(self.types, src_elem_resolved) != Some(kind)
            || !self.types.equals(src_elem_resolved, dst_elem_resolved)
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return Some(self.error_type);
        }
        let Some(expected_len) = self.check_compact_field_domain_length(&domain, kind, span) else {
            return Some(self.error_type);
        };
        let rank_one_extent = match self.types.get_index(src_shape) {
            radix_types::IndexExpr::Tuple(dims) if dims.len() == 1 => dims[0],
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::FieldLayoutInvalid,
                    span,
                );
                return Some(self.error_type);
            }
        };
        let resolved_extent = self.resolve_index(rank_one_extent);
        if let radix_types::IndexExpr::Literal(actual_len) = self.types.get_index(resolved_extent)
            && *actual_len != expected_len
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return Some(self.error_type);
        }
        // Runtime checks (dynamic extent, live handle, dense kind, stride/offset,
        // byte-count overflow, alignment, and bool 0/1 validity) use the conversion
        // failure channel (`⇥` / `do { ... } catch`).
        self.check_conversion_failure_channel(source_ty, target_resolved, span);
        Some(target_resolved)
    }

    fn check_compact_field_domain_length(
        &mut self,
        domain: &radix_types::SpaceRef,
        kind: CompactScalarFieldKind,
        span: radix_lexer::Span,
    ) -> Option<u64> {
        if radix_types::space_mapping::is_mapping_ref(domain, self.types) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldOperationNotImplemented,
                span,
            );
            return None;
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(domain) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldDomainInvalid,
                span,
            );
            return None;
        };
        let Ok(metrics) = spec.metrics_with_budget(self.types, radix_types::EXACT_COUNT_BUDGET)
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return None;
        };
        let SpaceCardinality::Exact(count) = metrics.cardinality else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return None;
        };
        let Some(len_u128) = count.to_u128() else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return None;
        };
        let Ok(len_i64) = i64::try_from(len_u128) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return None;
        };
        let Ok(len_u64) = u64::try_from(len_i64) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return None;
        };
        let byte_ok = usize::try_from(len_u64)
            .ok()
            .and_then(|n| n.checked_mul(usize::try_from(kind.elem_bytes()).ok()?))
            .is_some_and(|bytes| isize::try_from(bytes).is_ok());
        if !byte_ok {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return None;
        }
        Some(len_u64)
    }
}
