//! Compact domain-indexed scalar field lowering (`#4442`).
//!
//! Lowers checked zero-copy compact scalar field views (`tensor<T, [N]> ↦ field<D, T>`)
//! and keyed reads/writes (`f[p]`, `f[p] ← v`) directly against the backing tensor
//! handle with no implicit copy per access. Keys are always interpreted in the
//! field's receiving domain `D` (never a narrower subset `Sub`).
//!
//! Out-of-scope field surfaces remain explicitly refused:
//! - masked/rectangular fields (`#4443`),
//! - bounded mapping-point elements (`#4444`),
//! - device/KIR field lowering (`#4458`–`#4460`).

use super::expr::HirExpressionLoweringVisitor;
use super::space::SpaceLoweringDescriptor;
use super::{
    FunctionBuilder, HirExpression, HirExpressionKind, MirAggregateFields, MirAggregateItem, MirAggregateKind,
    MirCollectionOp, MirConstant, MirError, MirIntrinsic, MirLocalDecl, MirOperand, MirPlace, MirRuntimeCall,
    MirStatement, MirStatementKind, MirType, Primitive, Span, Type, TypeId,
};
use radix_types::{
    CompactScalarFieldKind, EXACT_COUNT_BUDGET, FieldAddress, FieldLayout, SpaceCardinality, SpaceRef,
    compact_scalar_field_kind,
};

impl FunctionBuilder<'_> {
    /// Validate a compact field view conversion before falling through to
    /// `MirIntrinsic::Convert`.
    ///
    /// Returns `Some(true)` if the conversion is a validated compact scalar field
    /// view ready for standard `MirIntrinsic::Convert` lowering, `Some(false)` if
    /// an error was recorded, and `None` if `target` is not a `Type::Field`.
    pub(super) fn validate_compact_field_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        span: Span,
    ) -> Option<bool> {
        let Type::Field { domain, element, layout } = self
            .normalized_type(self.types.peel_access_marker(target).1)
            .clone()
        else {
            return None;
        };
        if self.is_device_lowering() {
            self.errors.push(MirError::unsupported(
                span,
                "device domain-indexed field view lowering is not implemented yet",
            ));
            return Some(false);
        }
        let Some((kind, _)) = self.require_supported_compact_field(&domain, element, layout, span) else {
            return Some(false);
        };
        let Type::Tensor(src_elem, src_shape) = self
            .normalized_type(self.types.peel_access_marker(source_ty).1)
            .clone()
        else {
            self.errors.push(MirError::unsupported(
                span,
                "compact field view source must be a rank-1 scalar tensor",
            ));
            return Some(false);
        };
        if compact_scalar_field_kind(self.types, src_elem) != Some(kind) || !self.types.equals(src_elem, element) {
            self.errors
                .push(MirError::unsupported(span, "compact field view element type mismatch"));
            return Some(false);
        }
        if !matches!(
            self.types.get_index(src_shape),
            radix_types::IndexExpr::Tuple(dims) if dims.len() == 1
        ) {
            self.errors
                .push(MirError::unsupported(span, "compact field view source tensor must be rank 1"));
            return Some(false);
        }
        Some(true)
    }

    /// Lower a keyed read `f[p]` on a compact scalar field without copying.
    pub(super) fn lower_field_index_read(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let obj_ty = object.ty?;
        let Type::Field { domain, element, layout } = self
            .normalized_type(self.types.peel_access_marker(obj_ty).1)
            .clone()
        else {
            return None;
        };
        if self.is_device_lowering() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "device domain-indexed field access lowering is not implemented yet",
            ));
            return None;
        }
        let (_, descriptor) = self.require_supported_compact_field(&domain, element, layout, expr.span)?;
        let elem_ty = self
            .expr_ty(expr)
            .unwrap_or_else(|| MirType::semantic(element));
        let Some(ordinal) = self.lower_field_ordinal(&descriptor, index, expr.id, expr.span) else {
            return None;
        };
        let receiver = self.lower_expr_value(object)?;
        let coord = self.lower_single_coord_array(ordinal, expr.span)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![receiver, coord],
            elem_ty,
            expr.span,
        ))
    }

    /// Lower a keyed write `lhs[p] ← rhs` on a compact scalar field in place.
    ///
    /// Returns `None` if `lhs` is not indexing a `Type::Field`.
    pub(super) fn lower_field_index_set(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        span: Span,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Index(object, index) = &lhs.kind else {
            return None;
        };
        let obj_ty = object.ty?;
        let Type::Field { domain, element, layout } = self
            .normalized_type(self.types.peel_access_marker(obj_ty).1)
            .clone()
        else {
            return None;
        };
        if self.is_device_lowering() {
            self.errors.push(MirError::unsupported(
                span,
                "device domain-indexed field access lowering is not implemented yet",
            ));
            return None;
        }
        let (_, descriptor) = self.require_supported_compact_field(&domain, element, layout, span)?;
        let ordinal = self.lower_field_ordinal(&descriptor, index, lhs.id, span)?;
        let receiver = self.lower_expr_value(object)?;
        let coord = self.lower_single_coord_array(ordinal, span)?;
        let value = self.lower_expr_value(rhs)?;
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![receiver, coord, value],
            vacuum,
            span,
        ))
    }

    /// Validate that a field is a host-supported compact scalar field with an exact,
    /// non-overflowing host cardinality.
    fn require_supported_compact_field(
        &mut self,
        domain: &SpaceRef,
        element: TypeId,
        layout: FieldLayout,
        span: Span,
    ) -> Option<(CompactScalarFieldKind, SpaceLoweringDescriptor)> {
        if layout != FieldLayout::Compact {
            self.errors.push(MirError::unsupported(
                span,
                "masked domain-indexed field access lowering is not implemented yet",
            ));
            return None;
        }
        let Some(kind) = compact_scalar_field_kind(self.types, element) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field element lowering is not implemented yet",
            ));
            return None;
        };
        if radix_types::space_mapping::is_mapping_ref(domain, self.types) {
            self.errors.push(MirError::unsupported(
                span,
                "mapping domain-indexed field lowering is not implemented yet",
            ));
            return None;
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(domain) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field requires a concrete space domain",
            ));
            return None;
        };
        let Ok(metrics) = spec.metrics_with_budget(self.types, EXACT_COUNT_BUDGET) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field cardinality exceeds budget or overflows",
            ));
            return None;
        };
        let SpaceCardinality::Exact(count) = metrics.cardinality else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field requires an exact cardinality",
            ));
            return None;
        };
        let Some(len_u128) = count.to_u128() else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field cardinality overflows host index range",
            ));
            return None;
        };
        let Ok(len_i64) = i64::try_from(len_u128) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field cardinality overflows host index range",
            ));
            return None;
        };
        let byte_ok = usize::try_from(len_i64)
            .ok()
            .and_then(|n| n.checked_mul(usize::try_from(kind.elem_bytes()).ok()?))
            .is_some_and(|bytes| isize::try_from(bytes).is_ok());
        if !byte_ok {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field byte count overflows host address range",
            ));
            return None;
        }
        let Ok(descriptor) = SpaceLoweringDescriptor::from_spec(&spec, self.types) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field requires a concrete dense layout",
            ));
            return None;
        };
        Some((kind, descriptor))
    }

    /// Translate a typed point key into the compact ordinal inside the field's
    /// receiving domain `descriptor` (never a narrower subset's local ordinal).
    fn lower_field_ordinal(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        index: &HirExpression,
        access_expr_id: radix_hir::HirId,
        span: Span,
    ) -> Option<MirOperand> {
        if descriptor.is_empty() {
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![MirOperand::Constant(MirConstant::String(
                            self.context.diagnostics.point_membership_failed,
                        ))],
                        return_ty: never,
                    },
                },
                span,
            });
            let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
            let local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: int_ty, mutable: false, span });
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        if let Some(fact) = self.context.shapes.field_accesses.get(&access_expr_id)
            && let Some(FieldAddress::CompactOrdinal(ordinal)) = &fact.translated_address
            && let Ok(ord_i64) = i64::try_from(ordinal.0)
        {
            return Some(MirOperand::Constant(MirConstant::Int(ord_i64)));
        }
        let key_ty = self.expr_ty(index)?;
        let key_val = self.lower_expr_value(index)?;
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        self.lower_space_point_query_operand(descriptor, key_val, key_ty, int_ty, span, false)
    }

    /// Wrap a single compact ordinal in a temporary 1-element array so CLIF lowers
    /// the access to stack-allocated `TENSOR_GET_COORDS` / `TENSOR_SET_COORDS`
    /// without heap allocation.
    fn lower_single_coord_array(&mut self, ordinal: MirOperand, span: Span) -> Option<MirOperand> {
        let Some(list_ty_id) = radix_semantic_core::lista_tensor_conversio::lista_numerus_type(self.types) else {
            self.errors
                .push(MirError::missing_type(span, "compact field coordinate list wrapper"));
            return None;
        };
        let list_ty = MirType::semantic(list_ty_id);
        Some(self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(ordinal)]),
            list_ty,
            span,
        ))
    }
}
