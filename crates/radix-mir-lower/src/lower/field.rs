//! Compact and rectangular masked domain-indexed field lowering (`#4442`, `#4443`, `#4444`).
//!
//! Lowers checked zero-copy:
//! - compact scalar field views (`tensor<T, [N]> ↦ field<D, T>`)
//! - compact bounded finite mapping-point field views (`tensor<u8|u32|u64, [N]> ↦ field<D, point<M>>`, `#4444`)
//! - rectangular masked scalar field views bridging space-map observation records
//!   (`record<values: tensor<T, S>, valid: tensor<bool, S>> ↦ field<D, T, via masked>`
//!    and `field<D, T, via masked> ↦ record<values: tensor<T, S>, valid: tensor<bool, S>>`)
//! and keyed reads/writes (`f[p]`, `f[p] ← v`) directly against the backing storage
//! with no implicit copy per access. Keys are always interpreted in the field's
//! receiving domain `D` (never a narrower subset `Sub`).
//!
//! Bounded finite mapping point elements (`field<D, point<M>>`, `#4444`) pack
//! canonical mapping ordinals into an existing fixed-width dense unsigned tensor
//! carrier (`u8`, `u32`, or `u64`), preserve nominal `point<M>` identity, reject
//! noncanonical unused bit patterns on formation/read/write, and invert bounded
//! closure points (or fail explicitly on unsupported inversion) so closure
//! handles never enter tensor buffers.
//!
//! Out-of-scope field surfaces remain explicitly refused:
//! - masked mapping-point fields,
//! - device/KIR field lowering (`#4458`–`#4460`).

use super::expr::HirExpressionLoweringVisitor;
use super::space::SpaceLoweringDescriptor;
use super::{
    FunctionBuilder, HirExpression, HirExpressionKind, MirAggregateFields, MirAggregateItem, MirAggregateKind,
    MirBinOp, MirCollectionOp, MirConstant, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace,
    MirRuntimeCall, MirStatement, MirStatementKind, MirSwitchCase, MirTempId, MirTerminatorKind, MirType, MirValueKind,
    Primitive, Span, Type, TypeId, inf_literal_constant,
};
use radix_types::{
    CompactFieldElementKind, CompactScalarFieldKind, EXACT_COUNT_BUDGET, FieldAddress, FieldLayout,
    MaskedFieldDomainError, NumericWidth, ObservedGroupKeyError, SpaceCardinality, SpaceRef,
    classify_observed_group_key_type, compact_field_carrier_type, compact_field_element_kind,
    compact_scalar_field_kind, masked_field_domain_shape,
};

/// Observation-local MIR storage for one compact observed-group slot (`#5052`, `#4944`).
///
/// Mirrors `ReductionBucket` while keeping the exact semantic `key` attached to the
/// slot and tracking presence via `seen` independently of `accumulator` content.
#[allow(dead_code)] // First non-test consumers are #4947 and #4948.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lower) struct ObservedGroupSlot {
    /// Exact semantic integer key assigned to this compact slot.
    pub key: MirTempId,
    /// Slot accumulator payload (valid only while `seen` is `true`).
    pub accumulator: MirTempId,
    /// Independent presence flag (`false` until an observation populates this slot).
    pub seen: MirTempId,
}

/// Bounded, observation-local MIR state for an inferred observed-key grouped reduction
/// (`#5052`, `#4944`, `#4961`).
///
/// Sized strictly by `input_bound`, never by the numeric key span.
#[allow(dead_code)] // First non-test consumers are #4947 and #4948.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::lower) struct ObservedGroupFoldState {
    /// Resolved semantic key type.
    pub key_ty: MirType,
    /// Validated fixed integer key width fitting in `i128`.
    pub key_width: NumericWidth,
    /// Accumulator element type stored per observed key.
    pub accumulator_ty: MirType,
    /// Hard upper bound on distinct observed keys (the input bound).
    pub input_bound: usize,
    /// Function-local count of distinct observed keys currently occupying `slots[0..count]`.
    pub count: MirLocalId,
    /// Compact slots allocated strictly to `input_bound`.
    pub slots: Vec<ObservedGroupSlot>,
}

impl FunctionBuilder<'_> {
    /// Validate a compact or masked field view conversion before falling through to
    /// `MirIntrinsic::Convert`.
    ///
    /// Returns `Some(true)` if the conversion is a validated field view ready for
    /// standard `MirIntrinsic::Convert` lowering, `Some(false)` if an error was
    /// recorded, and `None` if neither endpoint is a `Type::Field`.
    pub(super) fn validate_compact_field_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        span: Span,
    ) -> Option<bool> {
        let source_norm = self
            .normalized_type(self.types.peel_access_marker(source_ty).1)
            .clone();
        let target_norm = self
            .normalized_type(self.types.peel_access_marker(target).1)
            .clone();
        if let Type::Field { domain, element, layout } = target_norm {
            if self.is_device_lowering() {
                self.errors.push(MirError::unsupported(
                    span,
                    "device domain-indexed field view lowering is not implemented yet",
                ));
                return Some(false);
            }
            return Some(match layout {
                FieldLayout::Compact => self.validate_tensor_to_compact_field(&source_norm, &domain, element, span),
                FieldLayout::Masked => {
                    self.validate_observation_record_for_masked_field(&source_norm, &domain, element, span)
                }
            });
        }
        if let Type::Field { domain, element, layout: FieldLayout::Masked } = source_norm
            && matches!(target_norm, Type::Record(_))
        {
            if self.is_device_lowering() {
                self.errors.push(MirError::unsupported(
                    span,
                    "device domain-indexed field view lowering is not implemented yet",
                ));
                return Some(false);
            }
            return Some(self.validate_observation_record_for_masked_field(&target_norm, &domain, element, span));
        }
        None
    }

    fn validate_tensor_to_compact_field(
        &mut self,
        source_norm: &Type,
        domain: &SpaceRef,
        element: TypeId,
        span: Span,
    ) -> bool {
        let Some((kind, _)) = self.require_supported_compact_field(domain, element, span) else {
            return false;
        };
        let Type::Tensor(src_elem, src_shape) = source_norm else {
            self.errors
                .push(MirError::unsupported(span, "compact field view source must be a rank-1 tensor"));
            return false;
        };
        if !kind.matches_backing_element(self.types, *src_elem, element) {
            self.errors
                .push(MirError::unsupported(span, "compact field view element type mismatch"));
            return false;
        }
        if !matches!(
            self.types.get_index(*src_shape),
            radix_types::IndexExpr::Tuple(dims) if dims.len() == 1
        ) {
            self.errors
                .push(MirError::unsupported(span, "compact field view source tensor must be rank 1"));
            return false;
        }
        true
    }

    fn validate_observation_record_for_masked_field(
        &mut self,
        record_norm: &Type,
        domain: &SpaceRef,
        element: TypeId,
        span: Span,
    ) -> bool {
        let Some((kind, shape, _)) = self.require_supported_masked_field(domain, element, span) else {
            return false;
        };
        let Type::Record(fields) = record_norm else {
            self.errors.push(MirError::unsupported(
                span,
                "masked field view requires an observation record with values and valid tensors",
            ));
            return false;
        };
        let Some((values_name, valid_name)) = self
            .context
            .interner
            .and_then(|i| Some((i.lookup("values")?, i.lookup("valid")?)))
        else {
            self.errors.push(MirError::unsupported(
                span,
                "masked field observation record field names unavailable",
            ));
            return false;
        };
        if fields.len() != 2 || !fields.contains_key(&values_name) || !fields.contains_key(&valid_name) {
            self.errors.push(MirError::unsupported(
                span,
                "masked field observation record must have exactly values and valid fields",
            ));
            return false;
        }
        let values_ty = self
            .normalized_type(self.types.peel_access_marker(fields[&values_name]).1)
            .clone();
        let valid_ty = self
            .normalized_type(self.types.peel_access_marker(fields[&valid_name]).1)
            .clone();
        let (Type::Tensor(val_elem, val_shape), Type::Tensor(valid_elem, valid_shape)) = (values_ty, valid_ty) else {
            self.errors.push(MirError::unsupported(
                span,
                "masked field observation record fields must be tensors",
            ));
            return false;
        };
        if compact_scalar_field_kind(self.types, val_elem) != Some(kind) || !self.types.equals(val_elem, element) {
            self.errors
                .push(MirError::unsupported(span, "masked field view element type mismatch"));
            return false;
        }
        if !matches!(self.normalized_type(valid_elem), Type::Primitive(Primitive::Bool)) {
            self.errors
                .push(MirError::unsupported(span, "masked field valid mask must be bool tensor"));
            return false;
        }
        for tensor_shape in [val_shape, valid_shape] {
            if !matches!(
                self.types.get_index(tensor_shape),
                radix_types::IndexExpr::Tuple(dims) if dims.len() == shape.len()
            ) {
                self.errors
                    .push(MirError::unsupported(span, "masked field observation tensor rank mismatch"));
                return false;
            }
        }
        true
    }

    /// Lower a keyed read `f[p]` on a compact or masked field without copying.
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
            let message = if self
                .context
                .shapes
                .field_lane_proofs
                .get(&expr.id)
                .is_some_and(|proof| !proof.is_write)
            {
                "proven disjoint field-lane read awaits device session ABI binding (#4459)"
            } else {
                "device domain-indexed field access lowering is not implemented yet"
            };
            self.errors.push(MirError::unsupported(expr.span, message));
            return None;
        }
        if self
            .types
            .nullable_inner(self.types.peel_access_marker(element).1)
            .is_some()
        {
            self.errors.push(MirError::unsupported(
                expr.span,
                "nullable domain-indexed field read lowering is not implemented yet",
            ));
            return None;
        }
        let (kind, descriptor) = match layout {
            FieldLayout::Compact => {
                let (kind, descriptor) = self.require_supported_compact_field(&domain, element, expr.span)?;
                (kind, descriptor)
            }
            FieldLayout::Masked => {
                let (kind, _, descriptor) = self.require_supported_masked_field(&domain, element, expr.span)?;
                (CompactFieldElementKind::Scalar(kind), descriptor)
            }
        };
        let elem_ty = self
            .expr_ty(expr)
            .unwrap_or_else(|| MirType::semantic(element));
        let receiver = self.lower_expr_value(object)?;
        let coord = match layout {
            FieldLayout::Compact => {
                let ordinal = self.lower_field_ordinal(&descriptor, index, expr.id, expr.span)?;
                self.lower_single_coord_array(ordinal, expr.span)?
            }
            FieldLayout::Masked => self.lower_field_indices(&descriptor, index, expr.id, expr.span)?,
        };
        match kind {
            CompactFieldElementKind::Scalar(_) => Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![receiver, coord],
                elem_ty,
                expr.span,
            )),
            CompactFieldElementKind::MappingPoint(mapping) => {
                let Some(carrier_id) = compact_field_carrier_type(self.types, element) else {
                    self.errors
                        .push(MirError::missing_type(expr.span, "mapping field carrier integer type"));
                    return None;
                };
                let Some(inf_ty) = self.mapping_inf() else {
                    self.errors
                        .push(MirError::missing_type(expr.span, "mapping field ordinal inf type"));
                    return None;
                };
                let carrier_ty = MirType::semantic(carrier_id);
                let raw = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![receiver, coord],
                    carrier_ty,
                    expr.span,
                );
                let ord_inf = self.convert_space_operand(raw, carrier_id, inf_ty, expr.span)?;
                if mapping.has_unused_bit_patterns() {
                    self.check_mapping_ordinal_canonical(ord_inf.clone(), mapping.cardinality, expr.span);
                }
                Some(self.mapping_construct(ord_inf, elem_ty, expr.span))
            }
        }
    }

    /// Lower a keyed write `lhs[p] ← rhs` on a compact or masked field in place.
    ///
    /// Preserves receiver-before-key-before-RHS evaluation order. For compact bounded
    /// mapping-point elements, extracts the canonical ordinal (inverting bounded
    /// closures or refusing unsupported inversion) before storing into the dense
    /// unsigned carrier tensor.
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
            let message = if self
                .context
                .shapes
                .field_lane_proofs
                .get(&lhs.id)
                .is_some_and(|proof| proof.is_write)
            {
                "proven disjoint field-lane write awaits device session ABI binding (#4459)"
            } else {
                "device domain-indexed field access lowering is not implemented yet"
            };
            self.errors.push(MirError::unsupported(span, message));
            return None;
        }
        if self
            .types
            .nullable_inner(self.types.peel_access_marker(element).1)
            .is_some()
        {
            self.errors.push(MirError::unsupported(
                span,
                "nullable domain-indexed field write lowering is not implemented yet",
            ));
            return None;
        }
        let (kind, descriptor) = match layout {
            FieldLayout::Compact => self.require_supported_compact_field(&domain, element, span)?,
            FieldLayout::Masked => {
                let (kind, _, descriptor) = self.require_supported_masked_field(&domain, element, span)?;
                (CompactFieldElementKind::Scalar(kind), descriptor)
            }
        };
        let receiver = self.lower_expr_value(object)?;
        let (coord, value) = match layout {
            FieldLayout::Compact => {
                let ordinal = self.lower_field_ordinal(&descriptor, index, lhs.id, span)?;
                let value = match kind {
                    CompactFieldElementKind::Scalar(_) => self.lower_expr_value(rhs)?,
                    CompactFieldElementKind::MappingPoint(mapping) => {
                        let Some(carrier_id) = compact_field_carrier_type(self.types, element) else {
                            self.errors
                                .push(MirError::missing_type(span, "mapping field carrier integer type"));
                            return None;
                        };
                        let Some(inf_ty) = self.mapping_inf() else {
                            self.errors
                                .push(MirError::missing_type(span, "mapping field ordinal inf type"));
                            return None;
                        };
                        let rhs_ty = self.expr_ty(rhs)?;
                        let rhs_val = self.lower_expr_value(rhs)?;
                        let ord_inf = self.lower_mapping_ordinal_operand(rhs_val, rhs_ty, span)?;
                        if mapping.has_unused_bit_patterns() {
                            self.check_mapping_ordinal_canonical(ord_inf.clone(), mapping.cardinality, span);
                        }
                        self.convert_space_operand(ord_inf, inf_ty.semantic_id(), MirType::semantic(carrier_id), span)?
                    }
                };
                // Construct the 1-element coordinate wrapper immediately before TensorSet so
                // CLIF lowers it to the stack-allocated TENSOR_SET_COORDS fast path even when
                // mapping-point extraction introduces control-flow blocks above.
                (self.lower_single_coord_array(ordinal, span)?, value)
            }
            FieldLayout::Masked => {
                let coord = self.lower_field_indices(&descriptor, index, lhs.id, span)?;
                let value = self.lower_expr_value(rhs)?;
                (coord, value)
            }
        };
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![receiver, coord, value],
            vacuum,
            span,
        ))
    }

    /// Reject a noncanonical mapping-point ordinal (`< 0` or `>= cardinality`) before
    /// constructing a typed `point<M>` or writing into a fixed-width carrier buffer.
    fn check_mapping_ordinal_canonical(&mut self, ord_inf: MirOperand, cardinality: u128, span: Span) {
        let Some(inf_ty) = self.mapping_inf() else {
            self.errors
                .push(MirError::missing_type(span, "mapping field ordinal inf type"));
            return;
        };
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(inf_literal_constant("0"))),
            inf_ty,
            span,
        );
        let limit = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(inf_literal_constant(&cardinality.to_string()))),
            inf_ty,
            span,
        );
        let nonneg_block = self.fresh_block(span);
        let ok_block = self.fresh_block(span);
        let trap_block = self.fresh_block(span);
        let nonneg = self.binary_temp(MirBinOp::GtEq, ord_inf.clone(), zero, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonneg, then_block: nonneg_block, else_block: trap_block },
            span,
        );
        self.switch_to(nonneg_block);
        let in_bounds = self.binary_temp(MirBinOp::Lt, ord_inf, limit, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_bounds, then_block: ok_block, else_block: trap_block },
            span,
        );
        self.switch_to(trap_block);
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
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(ok_block);
    }

    /// Validate that a field is a host-supported compact field with an exact,
    /// non-overflowing host cardinality.
    fn require_supported_compact_field(
        &mut self,
        domain: &SpaceRef,
        element: TypeId,
        span: Span,
    ) -> Option<(CompactFieldElementKind, SpaceLoweringDescriptor)> {
        let Some(kind) = compact_field_element_kind(self.types, element) else {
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

    /// Validate that a field is a host-supported rectangular masked scalar field
    /// with a positional, non-ragged, non-overflowing base shape.
    fn require_supported_masked_field(
        &mut self,
        domain: &SpaceRef,
        element: TypeId,
        span: Span,
    ) -> Option<(CompactScalarFieldKind, Vec<u64>, SpaceLoweringDescriptor)> {
        let Some(kind) = compact_scalar_field_kind(self.types, element) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field element lowering is not implemented yet",
            ));
            return None;
        };
        let shape = match masked_field_domain_shape(self.types, domain, kind) {
            Ok(shape) => shape,
            Err(MaskedFieldDomainError::MappingDomain) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "mapping domain-indexed field lowering is not implemented yet",
                ));
                return None;
            }
            Err(MaskedFieldDomainError::NotPositional) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "masked domain-indexed field requires a positional non-ragged space domain",
                ));
                return None;
            }
            Err(MaskedFieldDomainError::LayoutInvalid) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "masked domain-indexed field shape or byte count exceeds host budget",
                ));
                return None;
            }
        };
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(domain) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field requires a concrete space domain",
            ));
            return None;
        };
        let Ok(descriptor) = SpaceLoweringDescriptor::from_spec(&spec, self.types) else {
            self.errors.push(MirError::unsupported(
                span,
                "domain-indexed field requires a concrete dense layout",
            ));
            return None;
        };
        Some((kind, shape, descriptor))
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

    /// Translate a typed point key into the source positional coordinates inside the
    /// masked field's receiving domain `descriptor` (never a subset's local ordinal).
    fn lower_field_indices(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        index: &HirExpression,
        access_expr_id: radix_hir::HirId,
        span: Span,
    ) -> Option<MirOperand> {
        let Some(list_ty_id) = radix_semantic_core::lista_tensor_conversio::lista_numerus_type(self.types) else {
            self.errors
                .push(MirError::missing_type(span, "masked field coordinate list wrapper"));
            return None;
        };
        let list_ty = MirType::semantic(list_ty_id);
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
            let local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: list_ty, mutable: false, span });
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        if let Some(fact) = self.context.shapes.field_accesses.get(&access_expr_id)
            && let Some(FieldAddress::MaskedPosition { axis_indices, .. }) = &fact.translated_address
        {
            let items: Option<Vec<_>> = axis_indices
                .iter()
                .map(|&idx| {
                    i64::try_from(idx)
                        .ok()
                        .map(|v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(v))))
                })
                .collect();
            if let Some(items) = items {
                return Some(self.construct_temp(
                    MirAggregateKind::Array,
                    MirAggregateFields::Ordered(items),
                    list_ty,
                    span,
                ));
            }
        }
        let key_ty = self.expr_ty(index)?;
        let key_val = self.lower_expr_value(index)?;
        self.lower_space_point_query_operand(descriptor, key_val, key_ty, list_ty, span, true)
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

    /// Initialize observation-local bounded slots for an inferred observed-key grouped
    /// reduction (`#5052`, `#4944`, `#4961`).
    ///
    /// Validates `key_ty` with [`classify_observed_group_key_type`] before emitting any IR,
    /// refusing unsupported key types with [`MirError::unsupported`]. Allocates exactly
    /// `input_bound` slots (never sized by numeric key span) with independent `seen`
    /// flags initialized to `false` and `count` initialized to `0`.
    #[allow(dead_code)] // First non-test consumers are #4947 and #4948.
    pub(in crate::lower) fn initialize_observed_group_state(
        &mut self,
        key_ty: TypeId,
        accumulator_ty: TypeId,
        input_bound: usize,
        initial: &MirConstant,
        span: Span,
    ) -> Option<ObservedGroupFoldState> {
        let key_width = match classify_observed_group_key_type(self.types, key_ty) {
            Ok(width) => width,
            Err(ObservedGroupKeyError::NullableKey) => {
                self.errors
                    .push(MirError::unsupported(span, "observed-group reduction key cannot be nullable"));
                return None;
            }
            Err(ObservedGroupKeyError::UnionKey) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "observed-group reduction key cannot be a union type",
                ));
                return None;
            }
            Err(ObservedGroupKeyError::UnboundedInteger) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "observed-group reduction key must be a bounded integer",
                ));
                return None;
            }
            Err(ObservedGroupKeyError::WidthExceedsI128(_)) => {
                self.errors
                    .push(MirError::unsupported(span, "observed-group reduction key width exceeds i128"));
                return None;
            }
            Err(ObservedGroupKeyError::NotSupportedInteger | ObservedGroupKeyError::AliasCycle) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "observed-group reduction key must be a bounded non-null integer",
                ));
                return None;
            }
        };
        if i64::try_from(input_bound).is_err() {
            self.errors.push(MirError::unsupported(
                span,
                "observed-group reduction input bound overflows host index range",
            ));
            return None;
        }
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let key_mir_ty = MirType::semantic(key_ty);
        let acc_mir_ty = MirType::semantic(accumulator_ty);
        let count = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: count, name: None, ty: int_ty, mutable: true, span });
        self.assign(MirPlace::local(count), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
        let mut slots = Vec::with_capacity(input_bound);
        for _ in 0..input_bound {
            let key = self.push_temp(key_mir_ty, span);
            self.assign(MirPlace::temp(key), MirOperand::Constant(MirConstant::Int(0)), key_mir_ty, span);
            let accumulator = self.push_temp(acc_mir_ty, span);
            self.assign(
                MirPlace::temp(accumulator),
                MirOperand::Constant(initial.clone()),
                acc_mir_ty,
                span,
            );
            let seen = self.push_temp(bool_ty, span);
            self.assign(
                MirPlace::temp(seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                bool_ty,
                span,
            );
            slots.push(ObservedGroupSlot { key, accumulator, seen });
        }
        Some(ObservedGroupFoldState {
            key_ty: key_mir_ty,
            key_width,
            accumulator_ty: acc_mir_ty,
            input_bound,
            count,
            slots,
        })
    }

    /// Emit an observation-local additive update into `state` keyed by exact semantic
    /// `key`.
    ///
    /// Reuses an existing slot when `seen && slot.key == key`; otherwise claims the next
    /// compact slot at `state.count`, records `key`, stores `delta`, marks `seen = true`
    /// independently of whether `delta` is zero, and increments `state.count`. Traps if
    /// inserting a new distinct key would exceed `state.input_bound`.
    #[allow(dead_code)] // First non-test consumers are #4947 and #4948.
    pub(in crate::lower) fn observed_group_observe_sum(
        &mut self,
        state: &ObservedGroupFoldState,
        key: MirOperand,
        delta: MirOperand,
        span: Span,
    ) {
        if state.slots.is_empty() {
            self.emit_observed_group_panic(self.context.diagnostics.bounded_push_past_capacity, span);
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            return;
        }
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let join = self.fresh_block(span);

        for slot in &state.slots {
            let hit = self.fresh_block(span);
            let miss = self.fresh_block(span);
            let key_eq = self.binary_temp(MirBinOp::Eq, MirOperand::Temp(slot.key), key.clone(), bool_ty, span);
            let matches = self.binary_temp(MirBinOp::And, MirOperand::Temp(slot.seen), key_eq, bool_ty, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: matches, then_block: hit, else_block: miss },
                span,
            );
            self.switch_to(hit);
            let updated = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Temp(slot.accumulator),
                delta.clone(),
                state.accumulator_ty,
                span,
            );
            self.assign(MirPlace::temp(slot.accumulator), updated, state.accumulator_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(miss);
        }

        let trap = self.fresh_block(span);
        let mut cases = Vec::with_capacity(state.slots.len());
        let mut claim_blocks = Vec::with_capacity(state.slots.len());
        for index in 0..state.slots.len() {
            let Ok(case_idx) = i64::try_from(index) else {
                self.errors
                    .push(MirError::unsupported(span, "observed-group reduction slot index overflows i64"));
                return;
            };
            let claim = self.fresh_block(span);
            cases.push(MirSwitchCase { value: MirConstant::Int(case_idx), target: claim });
            claim_blocks.push(claim);
        }
        self.terminate_current(
            MirTerminatorKind::Switch { value: MirOperand::Place(MirPlace::local(state.count)), cases, default: trap },
            span,
        );
        for (slot, claim) in state.slots.iter().zip(claim_blocks) {
            self.switch_to(claim);
            self.assign(MirPlace::temp(slot.key), key.clone(), state.key_ty, span);
            self.assign(MirPlace::temp(slot.accumulator), delta.clone(), state.accumulator_ty, span);
            self.assign(
                MirPlace::temp(slot.seen),
                MirOperand::Constant(MirConstant::Bool(true)),
                bool_ty,
                span,
            );
            let next_count = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(state.count)),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(MirPlace::local(state.count), next_count, int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
        }
        self.switch_to(trap);
        self.emit_observed_group_panic(self.context.diagnostics.bounded_push_past_capacity, span);
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(join);
    }

    /// Emit a checked read from compact slot `slot` in `state`.
    ///
    /// Traps when `slot` is out of bounds or when the slot's independent `seen` flag is
    /// `false`, ensuring absent groups are never conflated with an observed zero total.
    #[allow(dead_code)] // First non-test consumers are #4947 and #4948.
    pub(in crate::lower) fn observed_group_checked_read_slot(
        &mut self,
        state: &ObservedGroupFoldState,
        slot: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        let out = self.push_temp(state.accumulator_ty, span);
        let trap = self.fresh_block(span);
        let join = self.fresh_block(span);
        let mut cases = Vec::with_capacity(state.slots.len());
        let mut read_blocks = Vec::with_capacity(state.slots.len());
        for index in 0..state.slots.len() {
            let Ok(case_idx) = i64::try_from(index) else {
                self.errors
                    .push(MirError::unsupported(span, "observed-group reduction slot index overflows i64"));
                return None;
            };
            let read_block = self.fresh_block(span);
            cases.push(MirSwitchCase { value: MirConstant::Int(case_idx), target: read_block });
            read_blocks.push(read_block);
        }
        self.terminate_current(MirTerminatorKind::Switch { value: slot, cases, default: trap }, span);
        for (entry, read_block) in state.slots.iter().zip(read_blocks) {
            let present = self.fresh_block(span);
            self.switch_to(read_block);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(entry.seen),
                    then_block: present,
                    else_block: trap,
                },
                span,
            );
            self.switch_to(present);
            self.assign(
                MirPlace::temp(out),
                MirOperand::Temp(entry.accumulator),
                state.accumulator_ty,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(join), span);
        }
        self.switch_to(trap);
        self.emit_observed_group_panic(self.context.diagnostics.point_membership_failed, span);
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(join);
        Some(MirOperand::Temp(out))
    }

    #[allow(dead_code)] // First non-test consumers are #4947 and #4948.
    fn emit_observed_group_panic(&mut self, message: radix_lexer::Symbol, span: Span) {
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(message))],
                    return_ty: never,
                },
            },
            span,
        });
    }
}

#[cfg(test)]
#[path = "observed_group_test.rs"]
mod observed_group_test;
