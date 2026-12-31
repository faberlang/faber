//! Explicit conversion checks for compact and rectangular masked domain-indexed
//! fields (`#4442`, `#4443`, `#4444`).
//!
//! Admits:
//! - `tensor<T, [N]> ↦ field<D, T>` and `tensor<T, [N]> ↦ field<D, T, via compact>`
//!   for native dense scalar elements matching `T` exactly (`#4442`), or bounded
//!   finite mapping points `point<M>` backed by an exact fixed-width unsigned
//!   integer carrier (`u8`, `u32`, or `u64`, `#4444`),
//! - `record<values: tensor<T, S>, valid: tensor<bool, S>> ↦ field<D, T, via masked>`
//!   and `field<D, T, via masked> ↦ record<values: tensor<T, S>, valid: tensor<bool, S>>`
//!   for native dense scalar elements (`#4443`).
//!
//! Plain-tensor-to-masked-field conversions, masked mapping-point fields, and
//! device/KIR mapping-point field lowering (`#4460`) remain explicitly refused.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_diagnostics::DiagnosticId;
use radix_types::{
    CompactFieldElementKind, CompactScalarFieldKind, FieldLayout, MaskedFieldDomainError,
    SpaceCardinality, compact_field_element_kind, compact_scalar_field_kind,
    masked_field_domain_shape,
};

impl TypeChecker<'_> {
    /// Validate an explicit field view conversion:
    /// - `tensor<T, [N]> ↦ field<D, T[, via compact]>`
    /// - `record<values: tensor<T, S>, valid: tensor<bool, S>> ↦ field<D, T, via masked>`
    /// - `field<D, T, via masked> ↦ record<values: tensor<T, S>, valid: tensor<bool, S>>`
    ///
    /// Returns `None` when neither endpoint triggers field conversion handling.
    pub(super) fn check_compact_field_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (_, source_peeled) = self.types.peel_access_marker(source_resolved);
        let source_carrier = self.value_carrier_type(source_peeled);
        if let Type::Field {
            domain,
            element,
            layout,
        } = self.types.get(target_carrier).clone()
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if recovery.is_some() {
                self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
                return Some(self.error_type);
            }
            return Some(match layout {
                FieldLayout::Compact => self.check_tensor_to_compact_field(
                    source_ty,
                    source_carrier,
                    target_resolved,
                    &domain,
                    element,
                    span,
                ),
                FieldLayout::Masked => self.check_observation_to_masked_field(
                    source_ty,
                    source_carrier,
                    target_resolved,
                    &domain,
                    element,
                    span,
                ),
            });
        }
        if let Type::Field {
            domain,
            element,
            layout: FieldLayout::Masked,
        } = self.types.get(source_carrier).clone()
            && matches!(self.types.get(target_carrier), Type::Record(_))
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if recovery.is_some() {
                self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
                return Some(self.error_type);
            }
            return Some(self.check_masked_field_to_observation(
                target_resolved,
                target_carrier,
                &domain,
                element,
                span,
            ));
        }
        None
    }

    fn check_tensor_to_compact_field(
        &mut self,
        source_ty: TypeId,
        source_carrier: TypeId,
        target_resolved: TypeId,
        domain: &radix_types::SpaceRef,
        element: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let Some(kind) = compact_field_element_kind(self.types, element) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return self.error_type;
        };
        let Type::Tensor(src_elem, src_shape) = self.types.get(source_carrier).clone() else {
            self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
            return self.error_type;
        };
        let src_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(src_elem));
        let dst_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(element));
        if !kind.matches_backing_element(self.types, src_elem_resolved, dst_elem_resolved) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return self.error_type;
        }
        let Some(expected_len) = self.check_compact_field_domain_length(domain, kind, span) else {
            return self.error_type;
        };
        let rank_one_extent = match self.types.get_index(src_shape) {
            radix_types::IndexExpr::Tuple(dims) if dims.len() == 1 => dims[0],
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::FieldLayoutInvalid,
                    span,
                );
                return self.error_type;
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
            return self.error_type;
        }
        // Ensure carrier/host helper types exist in the type table for MIR lowering
        // of bounded mapping-point element packing/unpacking (`#4444`).
        if let CompactFieldElementKind::MappingPoint(mapping) = kind {
            let _ = self
                .types
                .sized_numeric(Primitive::Int, mapping.carrier.numeric_width());
            let _ = self.types.sized_numeric(Primitive::Int, NumericWidth::Inf);
            let _ = self.types.primitive(Primitive::Bool);
        }
        // Runtime checks (dynamic extent, live handle, dense kind, stride/offset,
        // byte-count overflow, alignment, bool 0/1 validity, and canonical mapping
        // ordinal bounds) use the conversion failure channel (`⇥` / `do { ... } catch`).
        self.check_conversion_failure_channel(source_ty, target_resolved, span);
        target_resolved
    }

    fn check_observation_to_masked_field(
        &mut self,
        source_ty: TypeId,
        source_carrier: TypeId,
        target_resolved: TypeId,
        domain: &radix_types::SpaceRef,
        element: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        if !matches!(self.types.get(source_carrier), Type::Record(_)) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldOperationNotImplemented,
                span,
            );
            return self.error_type;
        }
        let Some(kind) = compact_scalar_field_kind(self.types, element) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return self.error_type;
        };
        let Some(expected_shape) = self.check_masked_field_domain_shape(domain, kind, span) else {
            return self.error_type;
        };
        if !self.check_observation_record_shape(
            source_carrier,
            element,
            kind,
            &expected_shape,
            span,
        ) {
            return self.error_type;
        }
        // Ensure the coordinate-list wrapper type exists for MIR masked field access.
        let int_ty = self.number_type();
        let _ = self.types.array(int_ty);
        self.check_conversion_failure_channel(source_ty, target_resolved, span);
        target_resolved
    }

    fn check_masked_field_to_observation(
        &mut self,
        target_resolved: TypeId,
        target_carrier: TypeId,
        domain: &radix_types::SpaceRef,
        element: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let Some(kind) = compact_scalar_field_kind(self.types, element) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return self.error_type;
        };
        let Some(expected_shape) = self.check_masked_field_domain_shape(domain, kind, span) else {
            return self.error_type;
        };
        if !self.check_observation_record_shape(
            target_carrier,
            element,
            kind,
            &expected_shape,
            span,
        ) {
            return self.error_type;
        }
        target_resolved
    }

    fn check_observation_record_shape(
        &mut self,
        record_ty: TypeId,
        field_elem: TypeId,
        kind: CompactScalarFieldKind,
        expected_shape: &[u64],
        span: radix_lexer::Span,
    ) -> bool {
        let Type::Record(fields) = self.types.get(record_ty).clone() else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return false;
        };
        let Some((values_name, valid_name)) = self
            .interner
            .and_then(|i| Some((i.lookup("values")?, i.lookup("valid")?)))
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return false;
        };
        if fields.len() != 2
            || !fields.contains_key(&values_name)
            || !fields.contains_key(&valid_name)
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return false;
        }
        let values_ty = self.value_carrier_type(self.resolve_inferred_type(fields[&values_name]));
        let valid_ty = self.value_carrier_type(self.resolve_inferred_type(fields[&valid_name]));
        let (Type::Tensor(val_elem, val_shape), Type::Tensor(valid_elem, valid_shape)) = (
            self.types.get(values_ty).clone(),
            self.types.get(valid_ty).clone(),
        ) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return false;
        };
        let val_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(val_elem));
        let dst_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(field_elem));
        if compact_scalar_field_kind(self.types, val_elem_resolved) != Some(kind)
            || !self.types.equals(val_elem_resolved, dst_elem_resolved)
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldElementUnsupported,
                span,
            );
            return false;
        }
        let valid_elem_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(valid_elem));
        if !matches!(
            self.types.get(valid_elem_resolved),
            Type::Primitive(Primitive::Bool)
        ) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FieldLayoutInvalid,
                span,
            );
            return false;
        }
        for shape in [val_shape, valid_shape] {
            let dims = match self.types.get_index(shape) {
                radix_types::IndexExpr::Tuple(dims) => dims.clone(),
                _ => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::FieldLayoutInvalid,
                        span,
                    );
                    return false;
                }
            };
            if dims.len() != expected_shape.len() {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::FieldLayoutInvalid,
                    span,
                );
                return false;
            }
            for (dim, &expected_dim) in dims.into_iter().zip(expected_shape) {
                let resolved_dim = self.resolve_index(dim);
                if let radix_types::IndexExpr::Literal(actual_dim) =
                    self.types.get_index(resolved_dim)
                    && *actual_dim != expected_dim
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::FieldLayoutInvalid,
                        span,
                    );
                    return false;
                }
            }
        }
        true
    }

    fn check_masked_field_domain_shape(
        &mut self,
        domain: &radix_types::SpaceRef,
        kind: CompactScalarFieldKind,
        span: radix_lexer::Span,
    ) -> Option<Vec<u64>> {
        match masked_field_domain_shape(self.types, domain, kind) {
            Ok(shape) => Some(shape),
            Err(MaskedFieldDomainError::MappingDomain) => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::FieldOperationNotImplemented,
                    span,
                );
                None
            }
            Err(MaskedFieldDomainError::NotPositional) => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::FieldDomainInvalid,
                    span,
                );
                None
            }
            Err(MaskedFieldDomainError::LayoutInvalid) => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::FieldLayoutInvalid,
                    span,
                );
                None
            }
        }
    }

    fn check_compact_field_domain_length(
        &mut self,
        domain: &radix_types::SpaceRef,
        kind: CompactFieldElementKind,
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
