//! Compact host representation of finite mappings.
use super::*;
use radix_hir::HirCallArg;

use radix_types::space_count::SpaceCount;
use radix_types::space_mapping::{
    SpaceMappingOperands, SpaceRelationOperands, count_at_least, is_direct_relation_ref, mapping_operands,
    numeric_count, relation_operands,
};
use radix_types::space_mapping_device::{
    BoundedMappingLayout, MappingDeviceClass, MappingDigitStrategy, MappingSource, classify_mapping,
};

// Indexed ordinals below this bound have only one possibly nonzero digit
// whenever the exact output radix is known to be at least this large.
const SMALL_ORDINAL_BOUND: u128 = 1_u128 << 64;

/// Maximum admitted pair-grid positions (and constrained endpoint dense positions)
/// scanned when materializing `r.pairs()` on the host. Covers `Worker ↔ Worker`
/// (`32 × 32 = 1024`) while refusing unaffordable dense scans before execution.
pub(in crate::lower) const RELATION_PAIRS_SCAN_LIMIT: u128 = 4_096;

pub(super) enum MappingOutputs {
    Exact(SpaceCount),
    AtLeastSmallBound,
}

impl FunctionBuilder<'_> {
    fn refuse_device_mapping(
        &mut self,
        space: &radix_types::SpaceRef,
        source: MappingSource,
        span: Span,
        operation: &'static str,
    ) {
        let class = classify_mapping(space, source, self.types);
        let mut error = MirError::not_yet(span, operation);
        error.message = format!("unsupported MIR lowering: {operation} ({})", class.label());
        self.errors.push(error);
    }

    pub(in crate::lower) fn refuse_device_mapping_with_issue(
        &mut self,
        space: &radix_types::SpaceRef,
        source: MappingSource,
        span: Span,
        operation: &'static str,
        issue: &'static str,
    ) {
        let class = classify_mapping(space, source, self.types);
        self.errors.push(MirError {
            message: format!("unsupported MIR lowering: {operation} ({})", class.label()),
            issue: issue.to_owned(),
            span,
            definition_span: None,
        });
    }

    pub(in crate::lower) fn refuse_device_mapping_return(&mut self, space: &radix_types::SpaceRef, span: Span) {
        self.refuse_device_mapping_with_issue(
            space,
            MappingSource::OrdinalTable,
            span,
            "device mapping point return",
            "function_space_device_value_not_yet",
        );
    }

    /// Return the fixed-width unsigned carrier type (`u64`) for an admitted in-kernel
    /// bounded ordinal-table mapping point when lowering a lane-form device kernel.
    pub(in crate::lower) fn device_mapping_carrier_ty(&self, ty: TypeId) -> Option<TypeId> {
        if !self.is_device_lowering() || self.device.lane.is_none() {
            return None;
        }
        let Type::Point(space) = self.normalized_type(ty) else {
            return None;
        };
        let class = classify_mapping(space, MappingSource::OrdinalTable, self.types);
        (class.is_admitted_device_ordinal_table() || matches!(class, MappingDeviceClass::Empty { .. }))
            .then(|| self.types.primitive(Primitive::Unsigned))
    }

    fn device_mapping_u64(&self) -> MirType {
        MirType::semantic(self.types.primitive(Primitive::Unsigned))
    }

    fn device_mapping_operand_is_param(&self, operand: &MirOperand) -> bool {
        matches!(
            operand,
            MirOperand::Place(place)
                if place.projections.is_empty()
                    && matches!(
                        place.base,
                        MirPlaceBase::Local(local)
                            if self.storage.params.iter().any(|param| param.local == local)
                    )
        )
    }

    fn device_mapping_operand_ty(&self, operand: &MirOperand) -> Option<MirType> {
        match operand {
            MirOperand::Temp(temp) => self
                .temps
                .iter()
                .rev()
                .find(|candidate| candidate.id == *temp)
                .map(|temp| temp.ty),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Temp(temp) => self
                    .temps
                    .iter()
                    .rev()
                    .find(|candidate| candidate.id == temp)
                    .map(|temp| temp.ty),
                MirPlaceBase::Local(local) => self
                    .storage
                    .locals
                    .iter()
                    .find(|decl| decl.id == local)
                    .map(|decl| decl.ty)
                    .or_else(|| {
                        self.storage
                            .params
                            .iter()
                            .find(|param| param.local == local)
                            .map(|param| param.ty)
                    }),
            },
            MirOperand::Constant(MirConstant::UInt(_)) => Some(self.device_mapping_u64()),
            MirOperand::Constant(MirConstant::Int(_)) => Some(MirType::semantic(self.types.primitive(Primitive::Int))),
            _ => None,
        }
    }

    /// Convert an index or coordinate operand to a checked unsigned 64-bit carrier.
    /// Negative signed values trap explicitly before widening/converting.
    fn device_mapping_check_and_to_u64(
        &mut self,
        value: MirOperand,
        source_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let u64_ty = self.device_mapping_u64();
        let norm = self.normalized_type(source_ty.semantic_id()).clone();
        match norm {
            Type::Primitive(Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U64)
            | Type::RangedInt { width: radix_types::NumericWidth::U64, .. }
            | Type::WitnessRangedInt { width: radix_types::NumericWidth::U64, .. } => {
                Some(self.assign_temp(MirValueKind::Operand(value), u64_ty, span))
            }
            Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::U8 | radix_types::NumericWidth::U16 | radix_types::NumericWidth::U32,
            ) => {
                let converted = self.convert_space_operand(value, source_ty.semantic_id(), u64_ty, span)?;
                Some(self.assign_temp(MirValueKind::Operand(converted), u64_ty, span))
            }
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::I8
                | radix_types::NumericWidth::I16
                | radix_types::NumericWidth::I32
                | radix_types::NumericWidth::I64,
            ) => {
                let value = self.assign_temp(MirValueKind::Operand(value), source_ty, span);
                let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
                let ok_block = self.fresh_block(span);
                let trap_block = self.fresh_block(span);
                let zero = MirOperand::Constant(MirConstant::Int(0));
                let nonneg = self.binary_temp(MirBinOp::GtEq, value.clone(), zero, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: nonneg, then_block: ok_block, else_block: trap_block },
                    span,
                );
                self.switch_to(trap_block);
                self.mapping_trap(span);
                self.switch_to(ok_block);
                let converted = self.convert_space_operand(value, source_ty.semantic_id(), u64_ty, span)?;
                Some(self.assign_temp(MirValueKind::Operand(converted), u64_ty, span))
            }
            _ => {
                self.errors.push(MirError::not_yet(
                    span,
                    "device mapping ordinal requires fixed-width integer index",
                ));
                None
            }
        }
    }

    fn device_mapping_check_ordinal(&mut self, ord_u64: MirOperand, class: &MappingDeviceClass, span: Span) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        match class {
            MappingDeviceClass::BoundedOrdinalTable(layout) => {
                let Some(limit) = layout.cardinality_limit_u64() else {
                    // Cardinality is exactly 2^64; every u64 ordinal is in bounds.
                    return;
                };
                let ok_block = self.fresh_block(span);
                let trap_block = self.fresh_block(span);
                let in_bounds = self.binary_temp(
                    MirBinOp::Lt,
                    ord_u64,
                    MirOperand::Constant(MirConstant::UInt(limit)),
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: in_bounds, then_block: ok_block, else_block: trap_block },
                    span,
                );
                self.switch_to(trap_block);
                self.mapping_trap(span);
                self.switch_to(ok_block);
            }
            MappingDeviceClass::Singleton { .. } => {
                let ok_block = self.fresh_block(span);
                let trap_block = self.fresh_block(span);
                let is_zero =
                    self.binary_temp(MirBinOp::Eq, ord_u64, MirOperand::Constant(MirConstant::UInt(0)), bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_zero, then_block: ok_block, else_block: trap_block },
                    span,
                );
                self.switch_to(trap_block);
                self.mapping_trap(span);
                self.switch_to(ok_block);
            }
            MappingDeviceClass::Empty { .. } => {
                self.mapping_trap(span);
            }
            MappingDeviceClass::OversizedCarrier { .. }
            | MappingDeviceClass::UnknownExtent
            | MappingDeviceClass::ClosureBacked
            | MappingDeviceClass::UnresolvedOperands => {
                self.mapping_trap(span);
            }
        }
    }

    fn device_mapping_check_input(&mut self, key_u64: MirOperand, input_count: u64, span: Span) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let ok_block = self.fresh_block(span);
        let trap_block = self.fresh_block(span);
        let in_bounds = self.binary_temp(
            MirBinOp::Lt,
            key_u64,
            MirOperand::Constant(MirConstant::UInt(input_count)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_bounds, then_block: ok_block, else_block: trap_block },
            span,
        );
        self.switch_to(trap_block);
        self.mapping_trap(span);
        self.switch_to(ok_block);
    }

    /// Extract the output digit at `key_u64` from a validated bounded `ord_u64`
    /// using fixed-width `u64` arithmetic only (no `inf`, no shift overflow).
    fn device_mapping_digit(
        &mut self,
        ord_u64: MirOperand,
        key_u64: MirOperand,
        layout: &BoundedMappingLayout,
        span: Span,
    ) -> MirOperand {
        let u64_ty = self.device_mapping_u64();
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        self.device_mapping_check_input(key_u64.clone(), layout.input_count, span);
        match layout.digit_strategy() {
            MappingDigitStrategy::Direct => ord_u64,
            MappingDigitStrategy::PowerOfTwo { bits_per_digit, mask } => {
                let last = MirOperand::Constant(MirConstant::UInt(layout.input_count - 1));
                let exponent = self.binary_temp(MirBinOp::Sub, last, key_u64, u64_ty, span);
                let shift = if bits_per_digit == 1 {
                    exponent
                } else {
                    self.binary_temp(
                        MirBinOp::Mul,
                        exponent,
                        MirOperand::Constant(MirConstant::UInt(u64::from(bits_per_digit))),
                        u64_ty,
                        span,
                    )
                };
                // Guarded by key_u64 < input_count and b * input_count <= 64, so shift <= 63.
                let shifted = self.binary_temp(MirBinOp::Shr, ord_u64, shift, u64_ty, span);
                self.binary_temp(
                    MirBinOp::BitAnd,
                    shifted,
                    MirOperand::Constant(MirConstant::UInt(mask)),
                    u64_ty,
                    span,
                )
            }
            MappingDigitStrategy::RadixDivMod { radix } => {
                let last = MirOperand::Constant(MirConstant::UInt(layout.input_count - 1));
                let exponent = self.binary_temp(MirBinOp::Sub, last, key_u64, u64_ty, span);
                let remaining = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: remaining, name: None, ty: u64_ty, mutable: true, span });
                self.assign(MirPlace::local(remaining), exponent, u64_ty, span);
                let quotient = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: quotient, name: None, ty: u64_ty, mutable: true, span });
                self.assign(MirPlace::local(quotient), ord_u64, u64_ty, span);
                let zero = MirOperand::Constant(MirConstant::UInt(0));
                let one = MirOperand::Constant(MirConstant::UInt(1));
                let base = MirOperand::Constant(MirConstant::UInt(radix));
                let condition = self.fresh_block(span);
                let check_zero = self.fresh_block(span);
                let step = self.fresh_block(span);
                let done = self.fresh_block(span);
                self.terminate_current(MirTerminatorKind::Goto(condition), span);
                self.switch_to(condition);
                let rem_done = self.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(MirPlace::local(remaining)),
                    zero.clone(),
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: rem_done, then_block: done, else_block: check_zero },
                    span,
                );
                self.switch_to(check_zero);
                let q_done =
                    self.binary_temp(MirBinOp::Eq, MirOperand::Place(MirPlace::local(quotient)), zero, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: q_done, then_block: done, else_block: step },
                    span,
                );
                self.switch_to(step);
                let next_q = self.binary_temp(
                    MirBinOp::Div,
                    MirOperand::Place(MirPlace::local(quotient)),
                    base.clone(),
                    u64_ty,
                    span,
                );
                self.assign(MirPlace::local(quotient), next_q, u64_ty, span);
                let next_rem =
                    self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(remaining)), one, u64_ty, span);
                self.assign(MirPlace::local(remaining), next_rem, u64_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(condition), span);
                self.switch_to(done);
                self.binary_temp(MirBinOp::Mod, MirOperand::Place(MirPlace::local(quotient)), base, u64_ty, span)
            }
        }
    }

    fn lower_device_mapping_lookup(
        &mut self,
        class: &MappingDeviceClass,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let u64_ty = self.device_mapping_u64();
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let ord_u64 = self.device_mapping_check_and_to_u64(value, source_ty, index.span)?;
        if matches!(class, MappingDeviceClass::Empty { .. }) {
            let cont = self.fresh_block(expr.span);
            let trap = self.fresh_block(expr.span);
            // Keep `cont` syntactically reachable for MIR CFG validation while always trapping.
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Constant(MirConstant::Bool(true)),
                    then_block: trap,
                    else_block: cont,
                },
                expr.span,
            );
            self.switch_to(trap);
            self.mapping_trap(expr.span);
            self.switch_to(cont);
            return Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                u64_ty,
                expr.span,
            ));
        }
        self.device_mapping_check_ordinal(ord_u64.clone(), class, expr.span);
        if matches!(class, MappingDeviceClass::Singleton { .. }) {
            return Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                u64_ty,
                expr.span,
            ));
        }
        Some(ord_u64)
    }

    fn lower_device_mapping_inverse(
        &mut self,
        space: &radix_types::SpaceRef,
        class: &MappingDeviceClass,
        point: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(point)?;
        if self.device_mapping_operand_is_param(&value) {
            self.refuse_device_mapping_with_issue(
                space,
                MappingSource::OrdinalTable,
                expr.span,
                "device mapping point ordinal",
                "function_space_device_value_not_yet",
            );
            return None;
        }
        let u64_ty = self.device_mapping_u64();
        if self.device_mapping_operand_ty(&value) != Some(u64_ty) {
            self.refuse_device_mapping(space, MappingSource::OrdinalTable, expr.span, "device mapping point ordinal");
            return None;
        }
        let ord_u64 = if matches!(class, MappingDeviceClass::Singleton { .. }) {
            self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                u64_ty,
                expr.span,
            )
        } else {
            self.assign_temp(MirValueKind::Operand(value), u64_ty, expr.span)
        };
        let result_ty = self.expr_ty(expr)?;
        self.convert_space_operand(ord_u64, u64_ty.semantic_id(), result_ty, expr.span)
    }

    fn lower_device_mapping_key_u64(
        &mut self,
        domain: &radix_types::SpaceRef,
        key: &HirExpression,
        span: Span,
    ) -> Option<MirOperand> {
        let mut scratch = self.types.clone();
        let key_mapping = match mapping_operands(domain, &mut scratch) {
            Ok(value) => value.is_some(),
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(span, "device mapping key requires resolved operands"));
                return None;
            }
        };
        // Direct `Dom[idx]` key on an unconstrained concrete domain avoids
        // constructing and immediately projecting a temporary `point<Dom>`.
        if !key_mapping
            && let HirExpressionKind::Index(object, index) = &key.kind
            && let Some(obj_ty) = object.ty
            && let Type::Space(obj_id) = self.normalized_type(obj_ty).clone()
            && self
                .types
                .space_refs_equal(&radix_types::SpaceRef::Named(obj_id), domain)
            && let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(domain)
            && spec.predicate.constant_bool(Some(self.types)) == Some(true)
        {
            let idx_ty = self.expr_ty(index)?;
            let idx_val = self.lower_expr_value(index)?;
            return self.device_mapping_check_and_to_u64(idx_val, idx_ty, index.span);
        }
        let key_ty = self.expr_ty(key)?;
        let key_value = self.lower_expr_value(key)?;
        if key_mapping {
            let key_class = classify_mapping(domain, MappingSource::OrdinalTable, self.types);
            if !key_class.is_admitted_device_ordinal_table() || self.device_mapping_operand_is_param(&key_value) {
                self.refuse_device_mapping(domain, MappingSource::OrdinalTable, span, "device mapping application key");
                return None;
            }
            let u64_ty = self.device_mapping_u64();
            if self.device_mapping_operand_ty(&key_value) != Some(u64_ty) {
                self.refuse_device_mapping(domain, MappingSource::OrdinalTable, span, "device mapping application key");
                return None;
            }
            if matches!(key_class, MappingDeviceClass::Singleton { .. }) {
                return Some(self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                    u64_ty,
                    span,
                ));
            }
            return Some(self.assign_temp(MirValueKind::Operand(key_value), u64_ty, span));
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(domain) else {
            self.errors
                .push(MirError::not_yet(span, "device mapping key requires a resolved space domain"));
            return None;
        };
        let Ok(descriptor) = super::space::SpaceLoweringDescriptor::from_spec(&spec, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "device mapping key requires a concrete dense layout"));
            return None;
        };
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let key_ord = self.lower_device_mapping_key_point_ordinal(&descriptor, key_value, key_ty, int_ty, key.span)?;
        self.device_mapping_check_and_to_u64(key_ord, int_ty, key.span)
    }

    fn lower_device_mapping_output(
        &mut self,
        codomain: &radix_types::SpaceRef,
        digit_u64: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let mut scratch = self.types.clone();
        let output_mapping = match mapping_operands(codomain, &mut scratch) {
            Ok(value) => value.is_some(),
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    span,
                    "device mapping application requires resolved output domain",
                ));
                return None;
            }
        };
        let u64_ty = self.device_mapping_u64();
        if output_mapping {
            let class = classify_mapping(codomain, MappingSource::OrdinalTable, self.types);
            if !class.is_admitted_device_ordinal_table() {
                self.refuse_device_mapping(
                    codomain,
                    MappingSource::OrdinalTable,
                    span,
                    "device mapping application output",
                );
                return None;
            }
            return Some(digit_u64);
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(codomain) else {
            self.errors.push(MirError::not_yet(
                span,
                "device mapping application requires a concrete output domain",
            ));
            return None;
        };
        // Avoid `lower_wide_space_lookup` (which uses `inf`) for a single-axis
        // unconstrained 0-based unit-step unsigned range such as `0 .. 2^64`.
        if let [axis] = spec.axes.as_slice()
            && spec.predicate.constant_bool(Some(self.types)) == Some(true)
            && matches!(
                axis.domain,
                radix_types::SpaceAxisDomain::IntRange { start: radix_types::SpaceAxisValue::Int(0), step: 1, .. }
            )
            && matches!(
                self.normalized_type(axis.ty),
                Type::Primitive(Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U64)
            )
        {
            let axis_ty = MirType::semantic(axis.ty);
            let coord = self.assign_temp(MirValueKind::Operand(digit_u64), axis_ty, span);
            return Some(self.construct_temp(
                MirAggregateKind::Point,
                MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(coord)]),
                result_ty,
                span,
            ));
        }
        self.lower_space_lookup_operand(&spec, digit_u64, u64_ty, result_ty, span)
    }

    fn lower_device_mapping_application_operand(
        &mut self,
        space: &radix_types::SpaceRef,
        class: &MappingDeviceClass,
        function: MirOperand,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let [key] = args else {
            self.errors
                .push(MirError::validation(expr.span, "mapping application arity mismatch"));
            return None;
        };
        if self.device_mapping_operand_is_param(&function) {
            self.refuse_device_mapping_with_issue(
                space,
                MappingSource::OrdinalTable,
                expr.span,
                "device mapping application",
                "function_space_device_value_not_yet",
            );
            return None;
        }
        let u64_ty = self.device_mapping_u64();
        if self.device_mapping_operand_ty(&function) != Some(u64_ty) {
            self.refuse_device_mapping(space, MappingSource::OrdinalTable, expr.span, "device mapping application");
            return None;
        }
        let mut scratch = self.types.clone();
        let Ok(Some(info)) = mapping_operands(space, &mut scratch) else {
            self.refuse_device_mapping(space, MappingSource::OrdinalTable, expr.span, "device mapping application");
            return None;
        };
        let result_ty = self.expr_ty(expr)?;
        match class {
            MappingDeviceClass::BoundedOrdinalTable(layout) => {
                let ord_u64 = self.assign_temp(MirValueKind::Operand(function), u64_ty, expr.span);
                self.device_mapping_check_ordinal(ord_u64.clone(), class, expr.span);
                let key_u64 = self.lower_device_mapping_key_u64(&info.domain, &key.expr, expr.span)?;
                let digit_u64 = self.device_mapping_digit(ord_u64, key_u64, layout, expr.span);
                self.lower_device_mapping_output(&info.codomain, digit_u64, result_ty, expr.span)
            }
            MappingDeviceClass::Singleton { input_count, output_radix, .. } => {
                if input_count.as_ref() == Some(&SpaceCount::ZERO) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
                    return None;
                }
                if output_radix.as_ref() != Some(&SpaceCount::ONE) {
                    self.refuse_device_mapping(
                        space,
                        MappingSource::OrdinalTable,
                        expr.span,
                        "device mapping application",
                    );
                    return None;
                }
                let ord_u64 = self.assign_temp(MirValueKind::Operand(function), u64_ty, expr.span);
                self.device_mapping_check_ordinal(ord_u64, class, expr.span);
                let key_u64 = self.lower_device_mapping_key_u64(&info.domain, &key.expr, expr.span)?;
                if let Some(limit) = input_count
                    .as_ref()
                    .and_then(SpaceCount::to_u128)
                    .and_then(|v| u64::try_from(v).ok())
                {
                    self.device_mapping_check_input(key_u64, limit, expr.span);
                }
                let zero = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                    u64_ty,
                    expr.span,
                );
                self.lower_device_mapping_output(&info.codomain, zero, result_ty, expr.span)
            }
            MappingDeviceClass::Empty { .. } => {
                self.errors
                    .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
                None
            }
            _ => {
                self.refuse_device_mapping(space, MappingSource::OrdinalTable, expr.span, "device mapping application");
                None
            }
        }
    }

    fn mapping_info(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<(SpaceMappingOperands, SpaceCount, MappingOutputs)> {
        let mut types = self.types.clone();
        let Ok(Some(info)) = mapping_operands(space, &mut types) else {
            self.errors
                .push(MirError::not_yet(span, "mapping operation requires resolved operands"));
            return None;
        };
        if !info.refinements.is_empty() {
            self.errors
                .push(MirError::not_yet(span, "specialized mapping refinements"));
            return None;
        }
        let types_len = self.types.type_count();
        let indices_len = self.types.index_count();
        if !info.domain.refs_in_bounds(types_len, indices_len) || !info.codomain.refs_in_bounds(types_len, indices_len)
        {
            self.errors.push(MirError::not_yet(
                span,
                "mapping operation requires retained specialized operand types",
            ));
            return None;
        }
        let Ok(inputs) = numeric_count(&info.domain, &mut types) else {
            self.errors.push(MirError::not_yet(
                span,
                "mapping operation requires a materializable input count",
            ));
            return None;
        };
        // The empty domain has exactly one mapping even when the codomain is
        // too large to materialize; it has no observable output digits.
        if inputs == SpaceCount::ZERO {
            return Some((info, inputs, MappingOutputs::Exact(SpaceCount::ZERO)));
        }
        let outputs = match numeric_count(&info.codomain, &mut types) {
            Ok(outputs) => MappingOutputs::Exact(outputs),
            Err(radix_types::space_mapping::MappingNumericError::BudgetExceeded)
                if count_at_least(&info.codomain, &mut types, SMALL_ORDINAL_BOUND) =>
            {
                MappingOutputs::AtLeastSmallBound
            }
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    span,
                    "mapping operation requires a materializable or bounded output count",
                ));
                return None;
            }
        };
        Some((info, inputs, outputs))
    }

    pub(in crate::lower) fn mapping_inf(&self) -> Option<MirType> {
        self.types
            .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf)
            .map(MirType::semantic)
    }

    pub(super) fn mapping_constant(&mut self, n: &SpaceCount, ty: MirType, span: Span) -> MirOperand {
        self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(inf_literal_constant(&n.to_string()))),
            ty,
            span,
        )
    }

    pub(in crate::lower) fn mapping_construct(
        &mut self,
        ordinal: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> MirOperand {
        self.mapping_construct_tagged(0, ordinal, point_ty, span)
    }

    pub(super) fn mapping_construct_tagged(
        &mut self,
        tag: i64,
        payload: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> MirOperand {
        self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(tag))),
                MirAggregateItem::Operand(payload),
            ]),
            point_ty,
            span,
        )
    }

    pub(super) fn lower_mapping_closure(
        &mut self,
        params: &[radix_hir::HirParam],
        ret: Option<&TypeId>,
        err: Option<&TypeId>,
        body: &HirExpression,
        expr: &HirExpression,
        space: &radix_types::SpaceRef,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.refuse_device_mapping(space, MappingSource::Closure, expr.span, "device closure-backed mapping");
            return None;
        }
        let Some((domain, codomain)) = radix_hir::mapping_closure::mapping_operands(space, self.types) else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping closure operands"));
            return None;
        };
        let return_ok = ret.is_none_or(|ret| matches!(self.normalized_type(*ret), Type::Point(actual) if self.types.space_refs_equal(actual, &codomain)));
        if !return_ok
            || err.is_some()
            || !radix_hir::mapping_closure::admits(params, body, &domain, &codomain, self.types)
        {
            self.errors
                .push(MirError::validation(expr.span, "mapping closure admission proof failed"));
            return None;
        }
        let Some(plan) = closure_plan(body, params[0].def_id, &domain, &codomain, self.types) else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping closure expression shape"));
            return None;
        };
        let (tag, payload) = match plan {
            ClosurePlan::Leaf(ClosureLeaf::Identity) => (1, SpaceCount::ZERO),
            ClosurePlan::Leaf(ClosureLeaf::Constant(n)) => (2, SpaceCount::from(u128::from(n))),
            ClosurePlan::Branch { axis, yes, no } => {
                let tag = i64::try_from(axis).ok()?.checked_add(3)?;
                let base = SpaceCount::from(1_u128 << 65);
                let high = &base * &SpaceCount::from(leaf_code(yes));
                (tag, &high + &SpaceCount::from(leaf_code(no)))
            }
        };
        let inf = self.mapping_inf()?;
        let payload = self.mapping_constant(&payload, inf, expr.span);
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct_tagged(tag, payload, point_ty, expr.span))
    }

    pub(super) fn mapping_trap(&mut self, span: Span) {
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
    }

    // Repeated division stops when the ordinal becomes zero, independent of the
    // domain size; this avoids expanding a potentially astronomical count.
    fn mapping_check_ordinal(
        &mut self,
        ordinal: MirOperand,
        inputs: &SpaceCount,
        outputs: &SpaceCount,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let check = self.fresh_block(span);
        let trap = self.fresh_block(span);
        let done = self.fresh_block(span);
        let nonnegative = self.binary_temp(MirBinOp::GtEq, ordinal.clone(), zero.clone(), bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonnegative, then_block: check, else_block: trap },
            span,
        );
        self.switch_to(check);
        if inputs == &SpaceCount::ZERO || outputs == &SpaceCount::ONE {
            let valid = self.binary_temp(MirBinOp::Eq, ordinal, zero, bool_ty, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: valid, then_block: done, else_block: trap },
                span,
            );
        } else if outputs == &SpaceCount::ZERO {
            self.terminate_current(MirTerminatorKind::Goto(trap), span);
        } else {
            let quotient = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: quotient, name: None, ty: inf, mutable: true, span });
            self.assign(MirPlace::local(quotient), ordinal, inf, span);
            let remaining = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: remaining, name: None, ty: inf, mutable: true, span });
            let count = self.mapping_constant(inputs, inf, span);
            self.assign(MirPlace::local(remaining), count, inf, span);
            let base = self.mapping_constant(outputs, inf, span);
            let loop_block = self.fresh_block(span);
            let test_count = self.fresh_block(span);
            let step = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(loop_block), span);
            self.switch_to(loop_block);
            let finished = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(quotient)),
                zero.clone(),
                bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: finished, then_block: done, else_block: test_count },
                span,
            );
            self.switch_to(test_count);
            let available =
                self.binary_temp(MirBinOp::Gt, MirOperand::Place(MirPlace::local(remaining)), zero, bool_ty, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: available, then_block: step, else_block: trap },
                span,
            );
            self.switch_to(step);
            let next = self.binary_temp(MirBinOp::Div, MirOperand::Place(MirPlace::local(quotient)), base, inf, span);
            self.assign(MirPlace::local(quotient), next, inf, span);
            let next = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(remaining)), one, inf, span);
            self.assign(MirPlace::local(remaining), next, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(loop_block), span);
        }
        self.switch_to(trap);
        self.mapping_trap(span);
        self.switch_to(done);
        Some(())
    }

    // Nonnegative ordinals below 2^64 are valid when the input is nonempty
    // and the output count is proven at least 2^64. Larger values may be valid,
    // but need the full radix and therefore receive an explicit budget refusal.
    pub(super) fn mapping_check_small_ordinal(&mut self, ordinal: MirOperand, span: Span) -> Option<()> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let cap = self.mapping_constant(&SpaceCount::from(SMALL_ORDINAL_BOUND), inf, span);
        let check_bound = self.fresh_block(span);
        let invalid = self.fresh_block(span);
        let too_large = self.fresh_block(span);
        let done = self.fresh_block(span);
        let nonnegative = self.binary_temp(MirBinOp::GtEq, ordinal.clone(), zero, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonnegative, then_block: check_bound, else_block: invalid },
            span,
        );
        self.switch_to(invalid);
        self.mapping_trap(span);
        self.switch_to(check_bound);
        let within = self.binary_temp(MirBinOp::Lt, ordinal, cap, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: within, then_block: done, else_block: too_large },
            span,
        );
        self.switch_to(too_large);
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(
                        self.context.diagnostics.mapping_small_ordinal_budget,
                    ))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(done);
        Some(())
    }

    pub(super) fn mapping_small_digit(
        &mut self,
        ordinal: MirOperand,
        key: MirOperand,
        inputs: &SpaceCount,
        span: Span,
    ) -> Option<MirOperand> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let last = self.mapping_constant(&inputs.checked_sub(&SpaceCount::ONE)?, inf, span);
        let is_last = self.binary_temp(MirBinOp::Eq, key, last, boolean, span);
        let last_block = self.fresh_block(span);
        let earlier = self.fresh_block(span);
        let done = self.fresh_block(span);
        let result = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result, name: None, ty: inf, mutable: true, span });
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_last, then_block: last_block, else_block: earlier },
            span,
        );
        self.switch_to(last_block);
        self.assign(MirPlace::local(result), ordinal, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(earlier);
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        self.assign(MirPlace::local(result), zero, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    pub(in crate::lower) fn lower_mapping_lookup_verified(
        &mut self,
        space: &radix_types::SpaceRef,
        ordinal_inf: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(span, "device mapping point lookup"));
            return None;
        }
        let (_, inputs, outputs) = self.mapping_info(space, span)?;
        let inf = self.mapping_inf()?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal_inf), inf, span);
        if matches!(outputs, MappingOutputs::AtLeastSmallBound) && inputs != SpaceCount::ZERO {
            self.mapping_check_small_ordinal(ordinal.clone(), span)?;
        }
        Some(self.mapping_construct(ordinal, point_ty, span))
    }

    pub(super) fn lower_mapping_lookup(
        &mut self,
        space: &radix_types::SpaceRef,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            let class = classify_mapping(space, MappingSource::OrdinalTable, self.types);
            return match class {
                MappingDeviceClass::BoundedOrdinalTable(_)
                | MappingDeviceClass::Singleton { .. }
                | MappingDeviceClass::Empty { .. } => {
                    if self.device.lane.is_none() {
                        self.refuse_device_mapping_with_issue(
                            space,
                            MappingSource::OrdinalTable,
                            expr.span,
                            "device mapping point lookup outside a lane-form kernel",
                            "function_space_device_lookup_not_yet",
                        );
                        return None;
                    }
                    self.lower_device_mapping_lookup(&class, index, expr)
                }
                _ => {
                    self.refuse_device_mapping_with_issue(
                        space,
                        MappingSource::OrdinalTable,
                        expr.span,
                        "device mapping point lookup",
                        "function_space_device_lookup_not_yet",
                    );
                    None
                }
            };
        }
        let (_, inputs, outputs) = self.mapping_info(space, expr.span)?;
        let inf = self.mapping_inf()?;
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let value = self.assign_temp(MirValueKind::Operand(value), source_ty, index.span);
        let ordinal = self.convert_space_operand(value, source_ty.semantic_id(), inf, index.span)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), inf, expr.span);
        match &outputs {
            MappingOutputs::Exact(outputs) => {
                self.mapping_check_ordinal(ordinal.clone(), &inputs, outputs, expr.span)?
            }
            MappingOutputs::AtLeastSmallBound => self.mapping_check_small_ordinal(ordinal.clone(), expr.span)?,
        }
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct(ordinal, point_ty, expr.span))
    }

    pub(super) fn lower_mapping_inverse(&mut self, point: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Some(ty) = point.ty
                && let Type::Point(space) = self.normalized_type(ty).clone()
            {
                if is_direct_relation_ref(&space, self.types) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "device relation point ordinal"));
                    return None;
                }
                let class = classify_mapping(&space, MappingSource::OrdinalTable, self.types);
                if class.is_admitted_device_ordinal_table() {
                    if self.device.lane.is_some() {
                        return self.lower_device_mapping_inverse(&space, &class, point, expr);
                    }
                    self.refuse_device_mapping(
                        &space,
                        MappingSource::OrdinalTable,
                        expr.span,
                        "device mapping point ordinal outside a lane-form kernel",
                    );
                    return None;
                }
                self.refuse_device_mapping(
                    &space,
                    MappingSource::OrdinalTable,
                    expr.span,
                    "device mapping point ordinal",
                );
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "device mapping point ordinal"));
            }
            return None;
        }
        let point_ty = self.expr_ty(point)?;
        let value = self.lower_expr_value(point)?;
        let ordinal = self.lower_mapping_ordinal_operand(value, point_ty, expr.span)?;
        let inf = self.mapping_inf()?;
        let result_ty = self.expr_ty(expr)?;
        self.convert_space_operand(ordinal, inf.semantic_id(), result_ty, expr.span)
    }

    /// Recover the canonical `inf` ordinal of an already evaluated mapping point.
    /// Shared by explicit inverse queries, mapping-valued keys, and mixed-radix coordinates.
    pub(in crate::lower) fn lower_mapping_ordinal_operand(
        &mut self,
        value: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Type::Point(space) = self.normalized_type(point_ty.semantic_id()).clone() else {
            return None;
        };
        let preflight = self.mapping_ordinal_preflight(&space);
        let place = self.assign_temp_place(MirValueKind::Operand(value), point_ty, span);
        let mut tag = place.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = place;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let inf = self.mapping_inf()?;
        let result = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result, name: None, ty: inf, mutable: true, span });
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let indexed = self.fresh_block(span);
        let closure = self.fresh_block(span);
        let done = self.fresh_block(span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: closure },
            span,
        );
        self.switch_to(indexed);
        self.assign(MirPlace::local(result), MirOperand::Place(payload.clone()), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(closure);
        if let Some((info, inputs, outputs)) = preflight {
            self.mapping_inverse_closure(&info, &inputs, &outputs, tag, payload, result, done, span)?;
        } else {
            self.mapping_inverse_refusal(span);
        }
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    /// Resolve and bound closure inverse work without leaking scratch-only
    /// handles or scoped refinement witnesses into the original type table.
    fn mapping_ordinal_preflight(
        &self,
        space: &radix_types::SpaceRef,
    ) -> Option<(SpaceMappingOperands, SpaceCount, SpaceCount)> {
        let mut scratch = self.types.clone();
        let info = match mapping_operands(space, &mut scratch) {
            Ok(Some(info)) => info,
            Ok(None) | Err(_) => return None,
        };
        let types_len = self.types.type_count();
        let indices_len = self.types.index_count();
        if !info.refinements.is_empty()
            || !info.domain.refs_in_bounds(types_len, indices_len)
            || !info.codomain.refs_in_bounds(types_len, indices_len)
        {
            return None;
        }
        // Check the dense extent before asking for a member count: a constrained
        // count itself can visit every dense position. Indexed points must remain
        // available even when this preflight cannot resolve or afford the domain.
        let descriptor = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()
            .flatten()
            .and_then(|spec| super::space::SpaceLoweringDescriptor::from_spec(&spec, self.types).ok());
        let inputs = descriptor.and_then(|descriptor| {
            if descriptor.is_constantly_false || descriptor.capacity() == 0 {
                Some(SpaceCount::ZERO)
            } else if descriptor.capacity() <= 256 {
                numeric_count(&info.domain, &mut scratch).ok()
            } else {
                None
            }
        });
        let (inputs, outputs) = inputs.and_then(|inputs| {
            let outputs = if inputs == SpaceCount::ZERO {
                Some(SpaceCount::ONE)
            } else {
                let affordable = self
                    .types
                    .resolve_space_ref_domain_readonly(&info.codomain)
                    .ok()
                    .flatten()
                    .and_then(|spec| super::space::SpaceLoweringDescriptor::from_spec(&spec, self.types).ok())
                    .is_some_and(|d| d.is_unconstrained || d.is_constantly_false || d.capacity() <= 256);
                if affordable {
                    numeric_count(&info.codomain, &mut scratch).ok()
                } else {
                    None
                }
            }?;
            Some((inputs, outputs))
        })?;
        Some((info, inputs, outputs))
    }

    pub(super) fn mapping_inverse_refusal(&mut self, span: Span) {
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(
                        self.context.diagnostics.mapping_inverse_budget,
                    ))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    // Bound both the number of closure evaluations and the maximum accumulated
    // ordinal width. Constrained lookup can scan the dense capacity, so it is
    // bounded separately by the same 256-position limit.
    fn mapping_inverse_closure(
        &mut self,
        info: &SpaceMappingOperands,
        inputs: &SpaceCount,
        outputs: &SpaceCount,
        tag: MirPlace,
        payload: MirPlace,
        result: MirLocalId,
        done: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let count = inputs.to_u128();
        let spec = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()
            .flatten();
        let descriptor = spec
            .as_ref()
            .and_then(|s| super::space::SpaceLoweringDescriptor::from_spec(s, self.types).ok());
        let affordable = count.is_some_and(|n| n <= 256 && n.saturating_mul(u128::from(outputs.bit_len())) <= 4096)
            && (inputs == &SpaceCount::ZERO || descriptor.as_ref().is_some_and(|d| d.capacity() <= 256));
        if !affordable {
            self.mapping_inverse_refusal(span);
            return Some(());
        }
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        self.assign(MirPlace::local(result), zero, inf, span);
        if inputs == &SpaceCount::ZERO {
            self.terminate_current(MirTerminatorKind::Goto(done), span);
            return Some(());
        }
        let spec = spec?;
        let Some(point_id) = self
            .types
            .types()
            .iter()
            .position(|ty| matches!(ty, Type::Point(space) if self.types.space_refs_equal(space, &info.domain)))
        else {
            self.mapping_inverse_refusal(span);
            return Some(());
        };
        let point_ty = MirType::semantic(TypeId(u32::try_from(point_id).ok()?));
        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: inf, mutable: true, span });
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        self.assign(MirPlace::local(index), zero, inf, span);
        let condition = self.fresh_block(span);
        let body = self.fresh_block(span);
        let step = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let limit = self.mapping_constant(inputs, inf, span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let more = self.binary_temp(MirBinOp::Lt, MirOperand::Place(MirPlace::local(index)), limit, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: body, else_block: done },
            span,
        );
        self.switch_to(body);
        let key =
            self.lower_space_lookup_operand(&spec, MirOperand::Place(MirPlace::local(index)), inf, point_ty, span)?;
        let key = self.assign_temp_place(MirValueKind::Operand(key), point_ty, span);
        let digit = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: digit, name: None, ty: inf, mutable: true, span });
        let identity = self.fresh_block(span);
        let next = self.fresh_block(span);
        let is_identity = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: next },
            span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_inverse_identity_digit(info, &key, index, span) {
            self.assign(MirPlace::local(digit), value, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(step), span);
        } else {
            self.mapping_inverse_refusal(span);
        }
        self.switch_to(next);
        let constant = self.fresh_block(span);
        let mut next = self.fresh_block(span);
        let is_constant = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_constant, then_block: constant, else_block: next },
            span,
        );
        self.switch_to(constant);
        self.assign(MirPlace::local(digit), MirOperand::Place(payload.clone()), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(step), span);
        for (axis_index, axis) in spec.axes.iter().enumerate() {
            if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                continue;
            }
            self.switch_to(next);
            let branch = self.fresh_block(span);
            next = self.fresh_block(span);
            let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
            let matches = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(tag.clone()),
                MirOperand::Constant(MirConstant::Int(axis_tag)),
                boolean,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: matches, then_block: branch, else_block: next },
                span,
            );
            self.switch_to(branch);
            let mut field = key.clone();
            field.projections.push(MirProjection::Field(axis.name));
            let yes = self.fresh_block(span);
            let no = self.fresh_block(span);
            let selected = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: selected, name: None, ty: inf, mutable: true, span });
            let decode = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                span,
            );
            self.switch_to(yes);
            let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, span);
            let code = self.binary_temp(MirBinOp::Div, MirOperand::Place(payload.clone()), base, inf, span);
            self.assign(MirPlace::local(selected), code, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(decode), span);
            self.switch_to(no);
            let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, span);
            let code = self.binary_temp(MirBinOp::Mod, MirOperand::Place(payload.clone()), base, inf, span);
            self.assign(MirPlace::local(selected), code, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(decode), span);
            self.switch_to(decode);
            let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
            let is_identity =
                self.binary_temp(MirBinOp::Eq, MirOperand::Place(MirPlace::local(selected)), zero, boolean, span);
            let identity = self.fresh_block(span);
            let constant = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: constant },
                span,
            );
            self.switch_to(identity);
            if let Some(value) = self.mapping_inverse_identity_digit(info, &key, index, span) {
                self.assign(MirPlace::local(digit), value, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(step), span);
            } else {
                self.mapping_inverse_refusal(span);
            }
            self.switch_to(constant);
            let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
            let value = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(selected)), one, inf, span);
            self.assign(MirPlace::local(digit), value, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(step), span);
        }
        let powered = self.fresh_block(span);
        let powered_check = next;
        self.switch_to(powered_check);
        next = self.fresh_block(span);
        let is_powered = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_powered, then_block: powered, else_block: next },
            span,
        );
        self.switch_to(powered);
        let exact_outputs = MappingOutputs::Exact(outputs.clone());
        self.lower_mapping_power_inverse_digit(
            MirOperand::Place(tag),
            MirOperand::Place(payload),
            info,
            Some(&spec),
            point_ty,
            inputs,
            &exact_outputs,
            &key,
            index,
            digit,
            step,
            span,
        )?;
        self.switch_to(next);
        self.mapping_trap(span);
        self.switch_to(step);
        let base = self.mapping_constant(outputs, inf, span);
        let shifted = self.binary_temp(MirBinOp::Mul, MirOperand::Place(MirPlace::local(result)), base, inf, span);
        let value = self.binary_temp(MirBinOp::Add, shifted, MirOperand::Place(MirPlace::local(digit)), inf, span);
        self.assign(MirPlace::local(result), value, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let value = self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(index)), one, inf, span);
        self.assign(MirPlace::local(index), value, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        Some(())
    }

    pub(super) fn mapping_inverse_identity_digit(
        &mut self,
        info: &SpaceMappingOperands,
        key: &MirPlace,
        index: MirLocalId,
        span: Span,
    ) -> Option<MirOperand> {
        if self.types.space_refs_equal(&info.domain, &info.codomain) {
            return Some(MirOperand::Place(MirPlace::local(index)));
        }
        if self.types.space_ref_subset(&info.domain, &info.codomain) != Some(true) {
            return None;
        }
        let source = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()??;
        let target = self
            .types
            .resolve_space_ref_domain_readonly(&info.codomain)
            .ok()??;
        let descriptor = super::space::SpaceLoweringDescriptor::from_spec(&target, self.types).ok()?;
        if descriptor.capacity() > 256 || source.axes.len() != target.axes.len() {
            return None;
        }
        let point_id =
            self.types.types().iter().position(
                |ty| matches!(ty, Type::Point(space) if self.types.space_refs_equal(space, &info.codomain)),
            )?;
        let point_ty = MirType::semantic(TypeId(u32::try_from(point_id).ok()?));
        let mut fields = Vec::with_capacity(target.axes.len());
        for (input, output) in source.axes.iter().zip(&target.axes) {
            if input.name != output.name || !self.types.equals(input.ty, output.ty) {
                return None;
            }
            let mut coordinate = key.clone();
            coordinate
                .projections
                .push(MirProjection::Field(input.name));
            fields.push(MirAggregateItem::Operand(MirOperand::Place(coordinate)));
        }
        let point = self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), point_ty, span);
        self.lower_space_member_ordinal_operand(&target, point, point_ty, span)
    }

    pub(super) fn lower_mapping_application(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Some(ty) = callee.ty
                && let Type::Point(space) = self.normalized_type(ty).clone()
            {
                let class = classify_mapping(&space, MappingSource::OrdinalTable, self.types);
                if class.is_admitted_device_ordinal_table() {
                    if self.device.lane.is_some() {
                        let function = self.lower_expr_value(callee)?;
                        return self.lower_device_mapping_application_operand(&space, &class, function, args, expr);
                    }
                    self.refuse_device_mapping(
                        &space,
                        MappingSource::OrdinalTable,
                        expr.span,
                        "device mapping application outside a lane-form kernel",
                    );
                    return None;
                }
                if matches!(class, MappingDeviceClass::Empty { .. }) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
                    return None;
                }
                self.refuse_device_mapping(
                    &space,
                    MappingSource::OrdinalTable,
                    expr.span,
                    "device mapping application",
                );
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "device mapping application"));
            }
            return None;
        }
        let callee_ty = self.expr_ty(callee)?;
        let function = self.lower_expr_value(callee)?;
        self.lower_mapping_application_operand(function, callee_ty, args, expr)
    }

    pub(super) fn lower_mapping_application_operand(
        &mut self,
        function: MirOperand,
        callee_ty: MirType,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() {
                let class = classify_mapping(&space, MappingSource::OrdinalTable, self.types);
                if class.is_admitted_device_ordinal_table() {
                    if self.device.lane.is_some() {
                        return self.lower_device_mapping_application_operand(&space, &class, function, args, expr);
                    }
                    self.refuse_device_mapping(
                        &space,
                        MappingSource::OrdinalTable,
                        expr.span,
                        "device mapping application outside a lane-form kernel",
                    );
                    return None;
                }
                if matches!(class, MappingDeviceClass::Empty { .. }) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
                    return None;
                }
                self.refuse_device_mapping(
                    &space,
                    MappingSource::OrdinalTable,
                    expr.span,
                    "device mapping application",
                );
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "device mapping application"));
            }
            return None;
        }
        let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() else {
            return None;
        };
        let (info, inputs, outputs) = self.mapping_info(&space, expr.span)?;
        let [key] = args else {
            self.errors
                .push(MirError::validation(expr.span, "mapping application arity mismatch"));
            return None;
        };
        let function = self.assign_temp_place(MirValueKind::Operand(function), callee_ty, expr.span);
        let mut tag = function.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = function;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let tag = MirOperand::Place(tag);
        let payload = MirOperand::Place(payload);
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping application requires inf type"));
            return None;
        };
        let key_ty = self.expr_ty(&key.expr)?;
        let key_value = self.lower_expr_value(&key.expr)?;
        let key_place = self.assign_temp_place(MirValueKind::Operand(key_value), key_ty, key.expr.span);
        let result_ty = self.expr_ty(expr)?;
        let result = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: result,
            name: None,
            ty: result_ty,
            mutable: true,
            span: expr.span,
        });
        let done = self.fresh_block(expr.span);
        let indexed = self.fresh_block(expr.span);
        let other = self.fresh_block(expr.span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: other },
            expr.span,
        );
        self.switch_to(indexed);
        let mut scratch = self.types.clone();
        let key_mapping = match mapping_operands(&info.domain, &mut scratch) {
            Ok(value) => value.is_some(),
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(expr.span, "mapping key requires resolved operands"));
                return None;
            }
        };
        let key_ordinal = if key_mapping {
            self.lower_mapping_ordinal_operand(MirOperand::Place(key_place.clone()), key_ty, expr.span)?
        } else {
            let spec = match self.types.resolve_space_ref_domain_readonly(&info.domain) {
                Ok(Some(spec)) => spec,
                _ => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "mapping key requires a resolved space domain"));
                    return None;
                }
            };
            self.lower_space_member_ordinal_operand(&spec, MirOperand::Place(key_place.clone()), key_ty, key.expr.span)?
        };
        if inputs == SpaceCount::ZERO || matches!(&outputs, MappingOutputs::Exact(n) if n == &SpaceCount::ZERO) {
            self.errors
                .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
            return None;
        }
        let digit = match &outputs {
            MappingOutputs::Exact(outputs) if outputs == &SpaceCount::ONE => {
                self.mapping_constant(&SpaceCount::ZERO, inf, expr.span)
            }
            MappingOutputs::Exact(outputs) => {
                self.mapping_digit(payload.clone(), key_ordinal, &inputs, outputs, expr.span)?
            }
            MappingOutputs::AtLeastSmallBound => {
                // Points can also arrive through arguments or traversal, so verify
                // the shortcut's bound here as well as at indexed construction.
                self.mapping_check_small_ordinal(payload.clone(), expr.span)?;
                self.mapping_small_digit(payload.clone(), key_ordinal, &inputs, expr.span)?
            }
        };
        let indexed_result = self.mapping_result(&info.codomain, digit, result_ty, expr.span)?;
        self.assign(MirPlace::local(result), indexed_result, result_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(other);
        let identity = self.fresh_block(expr.span);
        let next = self.fresh_block(expr.span);
        let is_identity = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: next },
            expr.span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_identity(&info.domain, &info.codomain, &key_place, result_ty, expr.span) {
            self.assign(MirPlace::local(result), value, result_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(done), expr.span);
        } else {
            self.mapping_trap(expr.span);
        }

        self.switch_to(next);
        let constant = self.fresh_block(expr.span);
        let mut next = self.fresh_block(expr.span);
        let is_constant = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(2)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_constant, then_block: constant, else_block: next },
            expr.span,
        );
        self.switch_to(constant);
        let value = self.mapping_result(&info.codomain, payload.clone(), result_ty, expr.span)?;
        self.assign(MirPlace::local(result), value, result_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        if let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(&info.domain) {
            for (axis_index, axis) in spec.axes.iter().enumerate() {
                if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                    continue;
                }
                self.switch_to(next);
                let branch = self.fresh_block(expr.span);
                next = self.fresh_block(expr.span);
                let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
                let matches = self.binary_temp(
                    MirBinOp::Eq,
                    tag.clone(),
                    MirOperand::Constant(MirConstant::Int(axis_tag)),
                    boolean,
                    expr.span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: matches, then_block: branch, else_block: next },
                    expr.span,
                );
                self.switch_to(branch);
                let mut field = key_place.clone();
                field.projections.push(MirProjection::Field(axis.name));
                let yes = self.fresh_block(expr.span);
                let no = self.fresh_block(expr.span);
                let selected = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: selected,
                    name: None,
                    ty: inf,
                    mutable: true,
                    span: expr.span,
                });
                let select_done = self.fresh_block(expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                    expr.span,
                );
                self.switch_to(yes);
                let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, expr.span);
                let code = self.binary_temp(MirBinOp::Div, payload.clone(), base, inf, expr.span);
                self.assign(MirPlace::local(selected), code, inf, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(select_done), expr.span);
                self.switch_to(no);
                let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, expr.span);
                let code = self.binary_temp(MirBinOp::Mod, payload.clone(), base, inf, expr.span);
                self.assign(MirPlace::local(selected), code, inf, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(select_done), expr.span);
                self.switch_to(select_done);
                self.mapping_selected_leaf(
                    MirOperand::Place(MirPlace::local(selected)),
                    &info,
                    &key_place,
                    result,
                    result_ty,
                    done,
                    expr.span,
                )?;
            }
        }
        let powered = self.fresh_block(expr.span);
        let powered_check = next;
        self.switch_to(powered_check);
        next = self.fresh_block(expr.span);
        let is_powered = self.binary_temp(
            MirBinOp::Lt,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_powered, then_block: powered, else_block: next },
            expr.span,
        );
        self.switch_to(powered);
        self.lower_mapping_power_application(
            tag, payload, &info, &inputs, &outputs, &key_place, key_ty, result, result_ty, done, expr.span,
        )?;
        self.switch_to(next);
        self.mapping_trap(expr.span);
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    pub(super) fn mapping_result(
        &mut self,
        codomain: &radix_types::SpaceRef,
        ordinal: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let mut scratch = self.types.clone();
        let Ok(output_mapping) = mapping_operands(codomain, &mut scratch) else {
            self.errors
                .push(MirError::not_yet(span, "mapping application requires a resolved output domain"));
            return None;
        };
        if output_mapping.is_some() {
            Some(self.mapping_construct(ordinal, result_ty, span))
        } else {
            let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(codomain) else {
                self.errors
                    .push(MirError::not_yet(span, "mapping application requires a concrete output domain"));
                return None;
            };
            let inf = self.mapping_inf()?;
            self.lower_space_lookup_operand(&spec, ordinal, inf, result_ty, span)
        }
    }

    fn mapping_selected_leaf(
        &mut self,
        code: MirOperand,
        info: &SpaceMappingOperands,
        key: &MirPlace,
        result: MirLocalId,
        result_ty: MirType,
        done: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let is_identity = self.binary_temp(MirBinOp::Eq, code.clone(), zero, boolean, span);
        let identity = self.fresh_block(span);
        let constant = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: constant },
            span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_identity(&info.domain, &info.codomain, key, result_ty, span) {
            self.assign(MirPlace::local(result), value, result_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(done), span);
        } else {
            self.mapping_trap(span);
        }
        self.switch_to(constant);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let ordinal = self.binary_temp(MirBinOp::Sub, code, one, inf, span);
        let value = self.mapping_result(&info.codomain, ordinal, result_ty, span)?;
        self.assign(MirPlace::local(result), value, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        Some(())
    }

    pub(super) fn mapping_identity(
        &mut self,
        domain: &radix_types::SpaceRef,
        codomain: &radix_types::SpaceRef,
        key: &MirPlace,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if self.types.space_refs_equal(domain, codomain) {
            return Some(MirOperand::Place(key.clone()));
        }
        if self.types.space_ref_subset(domain, codomain) != Some(true) {
            return None;
        }
        let source = self
            .types
            .resolve_space_ref_domain_readonly(domain)
            .ok()??;
        let target = self
            .types
            .resolve_space_ref_domain_readonly(codomain)
            .ok()??;
        if source.axes.len() != target.axes.len() {
            return None;
        }
        let mut fields = Vec::with_capacity(target.axes.len());
        for (input, output) in source.axes.iter().zip(&target.axes) {
            if input.name != output.name || !self.types.equals(input.ty, output.ty) {
                return None;
            }
            let mut coordinate = key.clone();
            coordinate
                .projections
                .push(MirProjection::Field(input.name));
            fields.push(MirAggregateItem::Operand(MirOperand::Place(coordinate)));
        }
        Some(self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), result_ty, span))
    }

    pub(super) fn mapping_digit(
        &mut self,
        ordinal: MirOperand,
        key: MirOperand,
        inputs: &SpaceCount,
        outputs: &SpaceCount,
        span: Span,
    ) -> Option<MirOperand> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let last = self.mapping_constant(&inputs.checked_sub(&SpaceCount::ONE)?, inf, span);
        let exponent = self.binary_temp(MirBinOp::Sub, last, key, inf, span);
        let remaining = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: remaining, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(remaining), exponent, inf, span);
        let quotient = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: quotient, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(quotient), ordinal, inf, span);
        let base = self.mapping_constant(outputs, inf, span);
        let condition = self.fresh_block(span);
        let check_value = self.fresh_block(span);
        let step = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let finished = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(remaining)),
            zero.clone(),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: finished, then_block: done, else_block: check_value },
            span,
        );
        self.switch_to(check_value);
        let finished =
            self.binary_temp(MirBinOp::Eq, MirOperand::Place(MirPlace::local(quotient)), zero, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: finished, then_block: done, else_block: step },
            span,
        );
        self.switch_to(step);
        let next = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(quotient)),
            base.clone(),
            inf,
            span,
        );
        self.assign(MirPlace::local(quotient), next, inf, span);
        let next = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(remaining)), one, inf, span);
        self.assign(MirPlace::local(remaining), next, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(done);
        Some(self.binary_temp(MirBinOp::Mod, MirOperand::Place(MirPlace::local(quotient)), base, inf, span))
    }

    fn relation_info(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<(SpaceRelationOperands, SpaceCount, SpaceCount)> {
        let mut types = self.types.clone();
        let Ok(Some(info)) = relation_operands(space, &mut types) else {
            self.errors
                .push(MirError::not_yet(span, "relation operation requires resolved endpoints"));
            return None;
        };
        if !info.refinements.is_empty()
            || self.types.is_relation_ref(&info.left)
            || self.types.is_relation_ref(&info.right)
        {
            self.errors
                .push(MirError::not_yet(span, "nested or refined relation operation"));
            return None;
        }
        let types_len = self.types.type_count();
        let indices_len = self.types.index_count();
        if !info.left.refs_in_bounds(types_len, indices_len) || !info.right.refs_in_bounds(types_len, indices_len) {
            self.errors
                .push(MirError::not_yet(span, "relation operation requires retained endpoint types"));
            return None;
        }
        let left_count = numeric_count(&info.left, &mut types);
        let right_count = numeric_count(&info.right, &mut types);
        // An empty endpoint yields a unique empty relation (cardinality 1, ordinal 0)
        // even when the opposite endpoint count cannot be materialized.
        if matches!(&left_count, Ok(n) if *n == SpaceCount::ZERO)
            || matches!(&right_count, Ok(n) if *n == SpaceCount::ZERO)
        {
            return Some((info, SpaceCount::ZERO, SpaceCount::ZERO));
        }
        match (left_count, right_count) {
            (Ok(left), Ok(right)) => Some((info, left, right)),
            _ => {
                self.errors.push(MirError::not_yet(
                    span,
                    "relation operation requires materializable endpoint counts",
                ));
                None
            }
        }
    }

    pub(super) fn lower_relation_lookup(
        &mut self,
        space: &radix_types::SpaceRef,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation point lookup"));
            return None;
        }
        let (_, left_count, right_count) = self.relation_info(space, expr.span)?;
        let inf = self.mapping_inf()?;
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let value = self.assign_temp(MirValueKind::Operand(value), source_ty, index.span);
        let ordinal = self.convert_space_operand(value, source_ty.semantic_id(), inf, index.span)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), inf, expr.span);
        let pair_count = &left_count * &right_count;
        self.mapping_check_ordinal(ordinal.clone(), &pair_count, &SpaceCount::from(2), expr.span)?;
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct(ordinal, point_ty, expr.span))
    }

    fn lower_endpoint_ordinal(
        &mut self,
        endpoint: &radix_types::SpaceRef,
        value: MirOperand,
        key_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let mut scratch = self.types.clone();
        let is_mapping = match mapping_operands(endpoint, &mut scratch) {
            Ok(value) => value.is_some(),
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(span, "relation key requires resolved endpoint"));
                return None;
            }
        };
        if is_mapping {
            return self.lower_mapping_ordinal_operand(value, key_ty, span);
        }
        if is_direct_relation_ref(endpoint, self.types) {
            return self.lower_mapping_ordinal_operand(value, key_ty, span);
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(endpoint) else {
            self.errors
                .push(MirError::not_yet(span, "relation key requires a resolved space domain"));
            return None;
        };
        if spec.predicate.constant_bool(Some(self.types)) != Some(true) {
            let key_place = match &value {
                MirOperand::Place(place) => place.clone(),
                other => self.assign_temp_place(MirValueKind::Operand(other.clone()), key_ty, span),
            };
            self.emit_space_membership_check_with_trap(&spec, &key_place, span, 0)?;
            return self.lower_space_member_ordinal_operand(&spec, MirOperand::Place(key_place), key_ty, span);
        }
        self.lower_space_member_ordinal_operand(&spec, value, key_ty, span)
    }

    pub(super) fn lower_relation_application(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation application"));
            return None;
        }
        let callee_ty = self.expr_ty(callee)?;
        let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() else {
            return None;
        };
        let (info, left_count, right_count) = self.relation_info(&space, expr.span)?;
        let [left_arg, right_arg] = args else {
            self.errors
                .push(MirError::validation(expr.span, "relation application arity mismatch"));
            return None;
        };
        if left_count == SpaceCount::ZERO || right_count == SpaceCount::ZERO {
            self.errors
                .push(MirError::not_yet(expr.span, "application of empty relation domain"));
            return None;
        }
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "relation application requires inf type"));
            return None;
        };
        let relation = self.lower_expr_value(callee)?;
        let relation_place = self.assign_temp_place(MirValueKind::Operand(relation), callee_ty, expr.span);
        let mut tag = relation_place.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = relation_place;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let indexed = self.fresh_block(expr.span);
        let trap = self.fresh_block(expr.span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: trap },
            expr.span,
        );
        self.switch_to(trap);
        self.mapping_trap(expr.span);
        self.switch_to(indexed);
        let left_ty = self.expr_ty(&left_arg.expr)?;
        let left_value = self.lower_expr_value(&left_arg.expr)?;
        let left_ord = self.lower_endpoint_ordinal(&info.left, left_value, left_ty, left_arg.expr.span)?;
        let right_ty = self.expr_ty(&right_arg.expr)?;
        let right_value = self.lower_expr_value(&right_arg.expr)?;
        let right_ord = self.lower_endpoint_ordinal(&info.right, right_value, right_ty, right_arg.expr.span)?;
        // Right-fastest canonical pair ordinal: left_ord * |right| + right_ord.
        // Each endpoint is lowered independently so self-relations never collide axis names.
        let right_count_const = self.mapping_constant(&right_count, inf, expr.span);
        let row_offset = self.binary_temp(MirBinOp::Mul, left_ord, right_count_const, inf, expr.span);
        let pair_ordinal = self.binary_temp(MirBinOp::Add, row_offset, right_ord, inf, expr.span);
        let pair_count = &left_count * &right_count;
        let digit = self.mapping_digit(
            MirOperand::Place(payload),
            pair_ordinal,
            &pair_count,
            &SpaceCount::from(2),
            expr.span,
        )?;
        let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
        Some(self.binary_temp(MirBinOp::Eq, digit, one, boolean, expr.span))
    }

    fn relation_indexed_payload(&mut self, value: MirOperand, point_ty: MirType, span: Span) -> MirOperand {
        let relation_place = self.assign_temp_place(MirValueKind::Operand(value), point_ty, span);
        let mut tag = relation_place.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = relation_place;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let indexed = self.fresh_block(span);
        let trap = self.fresh_block(span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: trap },
            span,
        );
        self.switch_to(trap);
        self.mapping_trap(span);
        self.switch_to(indexed);
        MirOperand::Place(payload)
    }

    pub(super) fn lower_relation_converse(
        &mut self,
        receiver: &HirExpression,
        space: &radix_types::SpaceRef,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation converse"));
            return None;
        }
        let (_, left_count, right_count) = self.relation_info(space, expr.span)?;
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "relation converse requires inf type"));
            return None;
        };
        let receiver_ty = self.expr_ty(receiver)?;
        let receiver_val = self.lower_expr_value(receiver)?;
        let payload = self.relation_indexed_payload(receiver_val, receiver_ty, expr.span);
        let result_ty = self.expr_ty(expr)?;
        if left_count == SpaceCount::ZERO || right_count == SpaceCount::ZERO {
            let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
            return Some(self.mapping_construct(zero, result_ty, expr.span));
        }
        if left_count == SpaceCount::ONE || right_count == SpaceCount::ONE {
            return Some(self.mapping_construct(payload, result_ty, expr.span));
        }
        let pair_count = &left_count * &right_count;
        let last = pair_count.checked_sub(&SpaceCount::ONE)?;
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
        let last_const = self.mapping_constant(&last, inf, expr.span);
        let left_const = self.mapping_constant(&left_count, inf, expr.span);
        let right_const = self.mapping_constant(&right_count, inf, expr.span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let rem = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: rem, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(rem), payload, inf, expr.span);
        let in_shift = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: in_shift, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(in_shift), zero.clone(), inf, expr.span);
        let acc = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: acc, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(acc), zero.clone(), inf, expr.span);
        let cond_block = self.fresh_block(expr.span);
        let test_bit = self.fresh_block(expr.span);
        let set_bit = self.fresh_block(expr.span);
        let step_block = self.fresh_block(expr.span);
        let done_block = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_block), expr.span);
        self.switch_to(cond_block);
        let is_zero = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(rem)),
            zero.clone(),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_zero, then_block: done_block, else_block: test_bit },
            expr.span,
        );
        self.switch_to(test_bit);
        let lsb = self.binary_temp(
            MirBinOp::BitAnd,
            MirOperand::Place(MirPlace::local(rem)),
            one.clone(),
            inf,
            expr.span,
        );
        let is_set = self.binary_temp(MirBinOp::Eq, lsb, one.clone(), boolean, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_set, then_block: set_bit, else_block: step_block },
            expr.span,
        );
        self.switch_to(set_bit);
        let in_k = self.binary_temp(
            MirBinOp::Sub,
            last_const.clone(),
            MirOperand::Place(MirPlace::local(in_shift)),
            inf,
            expr.span,
        );
        let row = self.binary_temp(MirBinOp::Div, in_k.clone(), right_const.clone(), inf, expr.span);
        let col = self.binary_temp(MirBinOp::Mod, in_k, right_const, inf, expr.span);
        let out_row_offset = self.binary_temp(MirBinOp::Mul, col, left_const, inf, expr.span);
        let out_k = self.binary_temp(MirBinOp::Add, out_row_offset, row, inf, expr.span);
        let out_shift = self.binary_temp(MirBinOp::Sub, last_const, out_k, inf, expr.span);
        let mask = self.binary_temp(MirBinOp::Shl, one.clone(), out_shift, inf, expr.span);
        let next_acc = self.binary_temp(MirBinOp::BitOr, MirOperand::Place(MirPlace::local(acc)), mask, inf, expr.span);
        self.assign(MirPlace::local(acc), next_acc, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(step_block), expr.span);
        self.switch_to(step_block);
        let next_rem = self.binary_temp(
            MirBinOp::Shr,
            MirOperand::Place(MirPlace::local(rem)),
            one.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(rem), next_rem, inf, expr.span);
        let next_shift =
            self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(in_shift)), one, inf, expr.span);
        self.assign(MirPlace::local(in_shift), next_shift, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_block), expr.span);
        self.switch_to(done_block);
        Some(self.mapping_construct(MirOperand::Place(MirPlace::local(acc)), result_ty, expr.span))
    }

    pub(super) fn lower_relation_pointwise(
        &mut self,
        receiver: &HirExpression,
        other: &HirExpression,
        space: &radix_types::SpaceRef,
        op_name: &str,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation pointwise operation"));
            return None;
        }
        let (_, left_count, right_count) = self.relation_info(space, expr.span)?;
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "relation pointwise operation requires inf type"));
            return None;
        };
        let lhs_ty = self.expr_ty(receiver)?;
        let lhs_val = self.lower_expr_value(receiver)?;
        let lhs_ord = self.relation_indexed_payload(lhs_val, lhs_ty, expr.span);
        let rhs_ty = self.expr_ty(other)?;
        let rhs_val = self.lower_expr_value(other)?;
        let rhs_ord = self.relation_indexed_payload(rhs_val, rhs_ty, expr.span);
        let result_ty = self.expr_ty(expr)?;
        if left_count == SpaceCount::ZERO || right_count == SpaceCount::ZERO {
            let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
            return Some(self.mapping_construct(zero, result_ty, expr.span));
        }
        let result_ord = match op_name {
            "unio" => self.binary_temp(MirBinOp::BitOr, lhs_ord, rhs_ord, inf, expr.span),
            "intersectio" => self.binary_temp(MirBinOp::BitAnd, lhs_ord, rhs_ord, inf, expr.span),
            "differentia" => {
                // Keep arithmetic non-negative in `0 .. 2^(m*n)`: `(a ^ b) & a` is `a \ b`.
                let diff = self.binary_temp(MirBinOp::BitXor, lhs_ord.clone(), rhs_ord, inf, expr.span);
                self.binary_temp(MirBinOp::BitAnd, diff, lhs_ord, inf, expr.span)
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(expr.span, "unsupported relation pointwise operation"));
                return None;
            }
        };
        Some(self.mapping_construct(result_ord, result_ty, expr.span))
    }

    fn check_relation_pairs_budget(
        &mut self,
        info: &SpaceRelationOperands,
        left_count: &SpaceCount,
        right_count: &SpaceCount,
        span: Span,
    ) -> bool {
        let pair_count = left_count * right_count;
        if pair_count
            .to_u128()
            .is_none_or(|n| n > RELATION_PAIRS_SCAN_LIMIT)
        {
            self.errors.push(MirError {
                message: format!(
                    "relation pairs scan requires {pair_count} pair positions; host limit is {RELATION_PAIRS_SCAN_LIMIT}"
                ),
                issue: "relation_pairs_scan_budget".to_owned(),
                span,
                definition_span: None,
            });
            return false;
        }
        for (label, endpoint) in [("left", &info.left), ("right", &info.right)] {
            let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(endpoint) else {
                continue;
            };
            if spec.predicate.constant_bool(Some(self.types)) == Some(true) {
                continue;
            }
            if let Ok(wide) = radix_types::space::SpaceWideExtentLayout::from_spec(&spec, self.types)
                && wide.capacity > SpaceCount::from(RELATION_PAIRS_SCAN_LIMIT)
            {
                self.errors.push(MirError {
                    message: format!(
                        "relation pairs scan requires {label} endpoint dense capacity {}; host limit is {RELATION_PAIRS_SCAN_LIMIT}",
                        wide.capacity
                    ),
                    issue: "relation_pairs_scan_budget".to_owned(),
                    span,
                    definition_span: None,
                });
                return false;
            }
        }
        true
    }

    fn lower_endpoint_point(
        &mut self,
        endpoint: &radix_types::SpaceRef,
        ordinal: MirOperand,
        inf: MirType,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let mut scratch = self.types.clone();
        if mapping_operands(endpoint, &mut scratch)
            .ok()
            .flatten()
            .is_some()
            || is_direct_relation_ref(endpoint, self.types)
        {
            return Some(self.mapping_construct(ordinal, point_ty, span));
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(endpoint) else {
            self.errors.push(MirError::not_yet(
                span,
                "relation pairs endpoint requires a resolved space domain",
            ));
            return None;
        };
        self.lower_space_lookup_operand(&spec, ordinal, inf, point_ty, span)
    }

    /// Lower `r.pairs()` / `r.paria()` to an immutable snapshot list of
    /// `record<left: point<L>, right: point<R>>` in canonical right-fastest order.
    ///
    /// Walks the relation ordinal LSB-to-MSB with an early stop at `quotient == 0`
    /// (`O(min(|L|·|R|, bit_length(ord(r))))` divisions by 2, never `2^(|L|·|R|)`),
    /// decodes endpoint points only for true bits, and reverses once at the end.
    pub(super) fn lower_relation_pairs(
        &mut self,
        receiver: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation pairs"));
            return None;
        }
        let recv_ty = self.expr_ty(receiver)?;
        let recv_payload_id = self.method_receiver_payload_id(recv_ty.semantic_id());
        let Type::Point(space) = self.normalized_type(recv_payload_id).clone() else {
            return None;
        };
        let (info, left_count, right_count) = self.relation_info(&space, expr.span)?;
        let empty_endpoint = left_count == SpaceCount::ZERO || right_count == SpaceCount::ZERO;
        if !empty_endpoint && !self.check_relation_pairs_budget(&info, &left_count, &right_count, expr.span) {
            return None;
        }
        let result_ty = self.expr_ty(expr)?;
        let Type::Array(pair_ty_id) = self.normalized_type(result_ty.semantic_id()).clone() else {
            self.errors
                .push(MirError::validation(expr.span, "relation pairs result must be a list"));
            return None;
        };
        let pair_ty = MirType::semantic(pair_ty_id);
        let Type::Record(fields) = self.normalized_type(pair_ty_id).clone() else {
            self.errors
                .push(MirError::validation(expr.span, "relation pairs element must be a record"));
            return None;
        };
        let left_sym = self.context.interner?.lookup("left")?;
        let right_sym = self.context.interner?.lookup("right")?;
        let left_ty = MirType::semantic(*fields.get(&left_sym)?);
        let right_ty = MirType::semantic(*fields.get(&right_sym)?);
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "relation pairs require inf type"));
            return None;
        };
        let relation = self.lower_expr_value(receiver)?;
        let payload = self.relation_indexed_payload(relation, MirType::semantic(recv_payload_id), expr.span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let empty = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            result_ty,
            expr.span,
        );
        if empty_endpoint {
            return Some(empty);
        }
        let pair_count = &left_count * &right_count;
        let last_pair = pair_count.checked_sub(&SpaceCount::ONE)?;
        let pairs_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: pairs_local,
            name: None,
            ty: result_ty,
            mutable: true,
            span: expr.span,
        });
        self.assign(MirPlace::local(pairs_local), empty, result_ty, expr.span);
        let quotient = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: quotient, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(quotient), payload, inf, expr.span);
        let pair_idx = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: pair_idx, name: None, ty: inf, mutable: true, span: expr.span });
        let last_const = self.mapping_constant(&last_pair, inf, expr.span);
        self.assign(MirPlace::local(pair_idx), last_const, inf, expr.span);
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
        let two = self.mapping_constant(&SpaceCount::from(2), inf, expr.span);
        let right_count_const = self.mapping_constant(&right_count, inf, expr.span);
        let condition = self.fresh_block(expr.span);
        let step = self.fresh_block(expr.span);
        let emit_pair = self.fresh_block(expr.span);
        let advance = self.fresh_block(expr.span);
        let done = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
        self.switch_to(condition);
        let has_bits = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(quotient)),
            zero,
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_bits, then_block: step, else_block: done },
            expr.span,
        );
        self.switch_to(step);
        let bit = self.binary_temp(
            MirBinOp::Mod,
            MirOperand::Place(MirPlace::local(quotient)),
            two.clone(),
            inf,
            expr.span,
        );
        let next_q = self.binary_temp(MirBinOp::Div, MirOperand::Place(MirPlace::local(quotient)), two, inf, expr.span);
        self.assign(MirPlace::local(quotient), next_q, inf, expr.span);
        let is_set = self.binary_temp(MirBinOp::Eq, bit, one.clone(), boolean, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_set, then_block: emit_pair, else_block: advance },
            expr.span,
        );
        self.switch_to(emit_pair);
        let left_ord = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(pair_idx)),
            right_count_const.clone(),
            inf,
            expr.span,
        );
        let right_ord = self.binary_temp(
            MirBinOp::Mod,
            MirOperand::Place(MirPlace::local(pair_idx)),
            right_count_const,
            inf,
            expr.span,
        );
        let left_pt = self.lower_endpoint_point(&info.left, left_ord, inf, left_ty, expr.span)?;
        let right_pt = self.lower_endpoint_point(&info.right, right_ord, inf, right_ty, expr.span)?;
        let pair_val = self.construct_named_aggregate(
            super::aggregate::NamedAggregateKind::Record,
            vec![
                MirNamedOperand { name: left_sym, value: left_pt },
                MirNamedOperand { name: right_sym, value: right_pt },
            ],
            pair_ty,
            expr.span,
        );
        let void_ty = MirType::semantic(self.types.primitive(Primitive::Void));
        self.runtime_call_to_place(
            None,
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![MirOperand::Place(MirPlace::local(pairs_local)), pair_val],
            void_ty,
            expr.span,
        );
        self.terminate_current(MirTerminatorKind::Goto(advance), expr.span);
        self.switch_to(advance);
        let next_idx =
            self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(pair_idx)), one, inf, expr.span);
        self.assign(MirPlace::local(pair_idx), next_idx, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
        self.switch_to(done);
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Reverse),
            vec![MirOperand::Place(MirPlace::local(pairs_local))],
            result_ty,
            expr.span,
        ))
    }

    fn relation_operands_checked(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<SpaceRelationOperands> {
        let mut types = self.types.clone();
        let Ok(Some(info)) = relation_operands(space, &mut types) else {
            self.errors
                .push(MirError::not_yet(span, "relation operation requires resolved endpoints"));
            return None;
        };
        if !info.refinements.is_empty()
            || self.types.is_relation_ref(&info.left)
            || self.types.is_relation_ref(&info.right)
        {
            self.errors
                .push(MirError::not_yet(span, "nested or refined relation operation"));
            return None;
        }
        let types_len = self.types.type_count();
        let indices_len = self.types.index_count();
        if !info.left.refs_in_bounds(types_len, indices_len) || !info.right.refs_in_bounds(types_len, indices_len) {
            self.errors
                .push(MirError::not_yet(span, "relation operation requires retained endpoint types"));
            return None;
        }
        Some(info)
    }

    fn mapping_pow2_runtime(&mut self, exponent: MirOperand, inf: MirType, span: Span) -> MirOperand {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let two = self.mapping_constant(&SpaceCount::from(2), inf, span);
        let acc = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: acc, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(acc), one.clone(), inf, span);
        let rem = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: rem, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(rem), exponent, inf, span);
        let cond = self.fresh_block(span);
        let body = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(cond);
        let is_zero = self.binary_temp(MirBinOp::Eq, MirOperand::Place(MirPlace::local(rem)), zero, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_zero, then_block: done, else_block: body },
            span,
        );
        self.switch_to(body);
        let doubled = self.binary_temp(MirBinOp::Mul, MirOperand::Place(MirPlace::local(acc)), two, inf, span);
        self.assign(MirPlace::local(acc), doubled, inf, span);
        let dec = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(rem)), one, inf, span);
        self.assign(MirPlace::local(rem), dec, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(done);
        self.assign_temp(MirValueKind::Operand(MirOperand::Place(MirPlace::local(acc))), inf, span)
    }

    pub(super) fn lower_relation_composition(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation composition"));
            return None;
        }
        let [right_arg] = args else {
            self.errors
                .push(MirError::validation(expr.span, "relation composition arity mismatch"));
            return None;
        };
        let left_ty = self.expr_ty(receiver)?;
        let right_ty = self.expr_ty(&right_arg.expr)?;
        let Type::Point(left_space) = self.normalized_type(left_ty.semantic_id()).clone() else {
            return None;
        };
        let Type::Point(right_space) = self.normalized_type(right_ty.semantic_id()).clone() else {
            return None;
        };
        let left_info = self.relation_operands_checked(&left_space, expr.span)?;
        let right_info = self.relation_operands_checked(&right_space, right_arg.expr.span)?;
        if self
            .types
            .space_ref_relation(&left_info.right, &right_info.left, radix_types::space::SpaceRelation::Equal)
            != Some(true)
        {
            self.errors.push(MirError::validation(
                right_arg.expr.span,
                "relation composition requires equivalent middle domains",
            ));
            return None;
        }
        // Bind the shared middle domain once from the left relation's right endpoint.
        let mut scratch = self.types.clone();
        let middle_count = numeric_count(&left_info.right, &mut scratch);
        let left_count = numeric_count(&left_info.left, &mut scratch);
        let right_count = numeric_count(&right_info.right, &mut scratch);
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "relation composition requires inf type"));
            return None;
        };
        let result_ty = self.expr_ty(expr)?;
        let r_val = self.lower_expr_value(receiver)?;
        let s_val = self.lower_expr_value(&right_arg.expr)?;
        let r_payload = self.relation_indexed_payload(r_val, left_ty, expr.span);
        let r_payload = self.assign_temp(MirValueKind::Operand(r_payload), inf, expr.span);
        let s_payload = self.relation_indexed_payload(s_val, right_ty, right_arg.expr.span);
        let s_payload = self.assign_temp(MirValueKind::Operand(s_payload), inf, right_arg.expr.span);
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
        if matches!(&left_count, Ok(n) if *n == SpaceCount::ZERO)
            || matches!(&middle_count, Ok(n) if *n == SpaceCount::ZERO)
            || matches!(&right_count, Ok(n) if *n == SpaceCount::ZERO)
        {
            return Some(self.mapping_construct(zero, result_ty, expr.span));
        }
        let (Ok(m_count), Ok(k_count), Ok(n_count)) = (left_count, middle_count, right_count) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "relation composition requires materializable endpoint counts",
            ));
            return None;
        };
        let r_pair_count = &m_count * &k_count;
        let s_pair_count = &k_count * &n_count;
        let out_pair_count = &m_count * &n_count;
        let budget = SpaceCount::from(4096);
        if r_pair_count > budget || s_pair_count > budget || out_pair_count > budget {
            self.errors.push(MirError::not_yet(
                expr.span,
                "relation composition exceeds host traversal budget",
            ));
            return None;
        }
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
        let two = self.mapping_constant(&SpaceCount::from(2), inf, expr.span);
        let m_val = self.mapping_constant(&m_count, inf, expr.span);
        let k_val = self.mapping_constant(&k_count, inf, expr.span);
        let n_val = self.mapping_constant(&n_count, inf, expr.span);
        let m_minus_1_k = &m_count.checked_sub(&SpaceCount::ONE)? * &k_count;
        let k_minus_1 = k_count.checked_sub(&SpaceCount::ONE)?;
        let s_last = s_pair_count.checked_sub(&SpaceCount::ONE)?;
        let r_row_step = self.mapping_pow2_runtime(k_val.clone(), inf, expr.span);
        let s_col_step = self.mapping_pow2_runtime(n_val.clone(), inf, expr.span);
        let r_row_div_init_exp = self.mapping_constant(&m_minus_1_k, inf, expr.span);
        let r_row_div_init = self.mapping_pow2_runtime(r_row_div_init_exp, inf, expr.span);
        let r_bit_div_init_exp = self.mapping_constant(&k_minus_1, inf, expr.span);
        let r_bit_div_init = self.mapping_pow2_runtime(r_bit_div_init_exp, inf, expr.span);
        let s_col_div_init_exp = self.mapping_constant(&s_last, inf, expr.span);
        let s_col_div_init = self.mapping_pow2_runtime(s_col_div_init_exp, inf, expr.span);

        let out_ord = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: out_ord, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(out_ord), zero.clone(), inf, expr.span);
        let i_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: i_local, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(i_local), zero.clone(), inf, expr.span);
        let r_row_div = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: r_row_div, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(r_row_div), r_row_div_init, inf, expr.span);
        let l_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: l_local, name: None, ty: inf, mutable: true, span: expr.span });
        let s_col_div = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: s_col_div, name: None, ty: inf, mutable: true, span: expr.span });
        let j_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: j_local, name: None, ty: inf, mutable: true, span: expr.span });
        let r_bit_div = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: r_bit_div, name: None, ty: inf, mutable: true, span: expr.span });
        let s_cell_div = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: s_cell_div, name: None, ty: inf, mutable: true, span: expr.span });
        let r_row_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: r_row_local, name: None, ty: inf, mutable: true, span: expr.span });
        let witness = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: witness, name: None, ty: boolean, mutable: true, span: expr.span });

        let outer_cond = self.fresh_block(expr.span);
        let outer_body = self.fresh_block(expr.span);
        let outer_step = self.fresh_block(expr.span);
        let outer_done = self.fresh_block(expr.span);
        let mid_cond = self.fresh_block(expr.span);
        let mid_body = self.fresh_block(expr.span);
        let inner_cond = self.fresh_block(expr.span);
        let inner_body = self.fresh_block(expr.span);
        let check_s = self.fresh_block(expr.span);
        let set_witness = self.fresh_block(expr.span);
        let inner_step = self.fresh_block(expr.span);
        let witness_done = self.fresh_block(expr.span);
        let emit_one = self.fresh_block(expr.span);
        let mid_step = self.fresh_block(expr.span);

        self.terminate_current(MirTerminatorKind::Goto(outer_cond), expr.span);
        self.switch_to(outer_cond);
        let i_lt_m = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(i_local)),
            m_val,
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: i_lt_m, then_block: outer_body, else_block: outer_done },
            expr.span,
        );
        self.switch_to(outer_body);
        let r_shifted = self.binary_temp(
            MirBinOp::Div,
            r_payload,
            MirOperand::Place(MirPlace::local(r_row_div)),
            inf,
            expr.span,
        );
        let r_row = self.binary_temp(MirBinOp::Mod, r_shifted, r_row_step.clone(), inf, expr.span);
        self.assign(MirPlace::local(r_row_local), r_row, inf, expr.span);
        self.assign(MirPlace::local(l_local), zero.clone(), inf, expr.span);
        self.assign(MirPlace::local(s_col_div), s_col_div_init, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(mid_cond), expr.span);

        self.switch_to(mid_cond);
        let l_lt_n = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(l_local)),
            n_val,
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: l_lt_n, then_block: mid_body, else_block: outer_step },
            expr.span,
        );
        self.switch_to(mid_body);
        self.assign(
            MirPlace::local(witness),
            MirOperand::Constant(MirConstant::Bool(false)),
            boolean,
            expr.span,
        );
        self.assign(MirPlace::local(j_local), zero, inf, expr.span);
        self.assign(MirPlace::local(r_bit_div), r_bit_div_init.clone(), inf, expr.span);
        self.assign(
            MirPlace::local(s_cell_div),
            MirOperand::Place(MirPlace::local(s_col_div)),
            inf,
            expr.span,
        );
        self.terminate_current(MirTerminatorKind::Goto(inner_cond), expr.span);

        // Existential witness reduction: true iff ∃ b ∈ B with r(a, b) ∧ s(b, c).
        self.switch_to(inner_cond);
        let j_lt_k = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(j_local)),
            k_val,
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: j_lt_k, then_block: inner_body, else_block: witness_done },
            expr.span,
        );
        self.switch_to(inner_body);
        let r_bit_shifted = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(r_row_local)),
            MirOperand::Place(MirPlace::local(r_bit_div)),
            inf,
            expr.span,
        );
        let r_bit = self.binary_temp(MirBinOp::Mod, r_bit_shifted, two.clone(), inf, expr.span);
        let r_holds = self.binary_temp(MirBinOp::Eq, r_bit, one.clone(), boolean, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: r_holds, then_block: check_s, else_block: inner_step },
            expr.span,
        );
        self.switch_to(check_s);
        let s_bit_shifted = self.binary_temp(
            MirBinOp::Div,
            s_payload,
            MirOperand::Place(MirPlace::local(s_cell_div)),
            inf,
            expr.span,
        );
        let s_bit = self.binary_temp(MirBinOp::Mod, s_bit_shifted, two.clone(), inf, expr.span);
        let s_holds = self.binary_temp(MirBinOp::Eq, s_bit, one.clone(), boolean, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: s_holds, then_block: set_witness, else_block: inner_step },
            expr.span,
        );
        self.switch_to(set_witness);
        self.assign(
            MirPlace::local(witness),
            MirOperand::Constant(MirConstant::Bool(true)),
            boolean,
            expr.span,
        );
        self.terminate_current(MirTerminatorKind::Goto(witness_done), expr.span);
        self.switch_to(inner_step);
        let next_r_bit_div = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(r_bit_div)),
            two.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(r_bit_div), next_r_bit_div, inf, expr.span);
        let next_s_cell_div = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(s_cell_div)),
            s_col_step.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(s_cell_div), next_s_cell_div, inf, expr.span);
        let next_j = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(j_local)),
            one.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(j_local), next_j, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(inner_cond), expr.span);

        self.switch_to(witness_done);
        let shifted_out = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(MirPlace::local(out_ord)),
            two.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(out_ord), shifted_out, inf, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Place(MirPlace::local(witness)),
                then_block: emit_one,
                else_block: mid_step,
            },
            expr.span,
        );
        self.switch_to(emit_one);
        let inc_out = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(out_ord)),
            one.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(out_ord), inc_out, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(mid_step), expr.span);

        self.switch_to(mid_step);
        let next_s_col_div = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(s_col_div)),
            two,
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(s_col_div), next_s_col_div, inf, expr.span);
        let next_l = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(l_local)),
            one.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(l_local), next_l, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(mid_cond), expr.span);

        self.switch_to(outer_step);
        let next_r_row_div = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(r_row_div)),
            r_row_step,
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(r_row_div), next_r_row_div, inf, expr.span);
        let next_i = self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(i_local)), one, inf, expr.span);
        self.assign(MirPlace::local(i_local), next_i, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(outer_cond), expr.span);

        self.switch_to(outer_done);
        let final_ord = self.assign_temp(
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(out_ord))),
            inf,
            expr.span,
        );
        self.mapping_check_ordinal(final_ord.clone(), &out_pair_count, &SpaceCount::from(2), expr.span)?;
        Some(self.mapping_construct(final_ord, result_ty, expr.span))
    }

    fn check_endpoint_scan_budget(
        &mut self,
        label: &str,
        endpoint: &radix_types::SpaceRef,
        count: &SpaceCount,
        issue: &'static str,
        span: Span,
    ) -> bool {
        if count
            .to_u128()
            .is_none_or(|n| n > RELATION_PAIRS_SCAN_LIMIT)
        {
            self.errors.push(MirError {
                message: format!(
                    "{label} fiber scan requires {count} positions; host limit is {RELATION_PAIRS_SCAN_LIMIT}"
                ),
                issue: issue.to_owned(),
                span,
                definition_span: None,
            });
            return false;
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(endpoint) else {
            return true;
        };
        if spec.predicate.constant_bool(Some(self.types)) == Some(true) {
            return true;
        }
        if let Ok(wide) = radix_types::space::SpaceWideExtentLayout::from_spec(&spec, self.types)
            && wide.capacity > SpaceCount::from(RELATION_PAIRS_SCAN_LIMIT)
        {
            self.errors.push(MirError {
                message: format!(
                    "{label} fiber scan requires dense capacity {}; host limit is {RELATION_PAIRS_SCAN_LIMIT}",
                    wide.capacity
                ),
                issue: issue.to_owned(),
                span,
                definition_span: None,
            });
            return false;
        }
        true
    }

    fn init_fiber_list(&mut self, result_ty: MirType, span: Span) -> MirLocalId {
        let empty = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            result_ty,
            span,
        );
        let list_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: list_local, name: None, ty: result_ty, mutable: true, span });
        self.assign(MirPlace::local(list_local), empty, result_ty, span);
        list_local
    }

    fn append_endpoint_point_to_list(
        &mut self,
        list_local: MirLocalId,
        endpoint: &radix_types::SpaceRef,
        ordinal: MirOperand,
        inf: MirType,
        elem_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let elem = self.lower_endpoint_point(endpoint, ordinal, inf, elem_ty, span)?;
        let void_ty = MirType::semantic(self.types.primitive(Primitive::Void));
        self.runtime_call_to_place(
            None,
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![MirOperand::Place(MirPlace::local(list_local)), elem],
            void_ty,
            span,
        );
        Some(())
    }

    fn reverse_fiber_list(&mut self, list_local: MirLocalId, result_ty: MirType, span: Span) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Reverse),
            vec![MirOperand::Place(MirPlace::local(list_local))],
            result_ty,
            span,
        )
    }

    /// Emit an ascending loop appending every admitted member of `endpoint` in `[start, end)`.
    fn emit_append_endpoint_range(
        &mut self,
        list_local: MirLocalId,
        endpoint: &radix_types::SpaceRef,
        start: &SpaceCount,
        end: &SpaceCount,
        inf: MirType,
        elem_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let idx = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: idx, name: None, ty: inf, mutable: true, span });
        let start_val = self.mapping_constant(start, inf, span);
        self.assign(MirPlace::local(idx), start_val, inf, span);
        let limit_val = self.mapping_constant(end, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let cond = self.fresh_block(span);
        let body = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(cond);
        let more = self.binary_temp(MirBinOp::Lt, MirOperand::Place(MirPlace::local(idx)), limit_val, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: body, else_block: done },
            span,
        );
        self.switch_to(body);
        self.append_endpoint_point_to_list(
            list_local,
            endpoint,
            MirOperand::Place(MirPlace::local(idx)),
            inf,
            elem_ty,
            span,
        )?;
        let next = self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(idx)), one, inf, span);
        self.assign(MirPlace::local(idx), next, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(done);
        Some(())
    }

    /// Lower fixed-endpoint relation fibers `r.left_fiber(a)` (`fibra_sinistra`)
    /// and `r.right_fiber(b)` (`fibra_dextra`) to an immutable snapshot list of
    /// opposite-endpoint points in inherited compact order.
    ///
    /// Validates the relation tag and fixed-key membership before entering the
    /// scan loop so mismatched keys and holes trap even on empty opposites.
    pub(super) fn lower_relation_fiber(
        &mut self,
        receiver: &HirExpression,
        key_expr: &HirExpression,
        space: &radix_types::SpaceRef,
        is_right_fiber: bool,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device relation fiber"));
            return None;
        }
        let info = self.relation_operands_checked(space, expr.span)?;
        let mut scratch = self.types.clone();
        let left_count_res = numeric_count(&info.left, &mut scratch);
        let right_count_res = numeric_count(&info.right, &mut scratch);
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "relation fiber requires inf type"));
            return None;
        };
        let result_ty = self.expr_ty(expr)?;
        let Type::Array(elem_ty_id) = self.normalized_type(result_ty.semantic_id()).clone() else {
            self.errors
                .push(MirError::validation(expr.span, "relation fiber result must be a list"));
            return None;
        };
        let elem_ty = MirType::semantic(elem_ty_id);
        let recv_ty = self.expr_ty(receiver)?;
        let recv_val = self.lower_expr_value(receiver)?;
        let payload = self.relation_indexed_payload(recv_val, recv_ty, expr.span);
        let payload = self.assign_temp(MirValueKind::Operand(payload), inf, expr.span);
        let (fixed_ref, opposite_ref, opposite_count_res, opposite_label) = if is_right_fiber {
            (&info.right, &info.left, &left_count_res, "left")
        } else {
            (&info.left, &info.right, &right_count_res, "right")
        };
        let key_ty = self.expr_ty(key_expr)?;
        let key_val = self.lower_expr_value(key_expr)?;
        let key_ord = self.lower_endpoint_ordinal(fixed_ref, key_val, key_ty, key_expr.span)?;
        let key_ord = self.assign_temp(MirValueKind::Operand(key_ord), inf, key_expr.span);
        let list_local = self.init_fiber_list(result_ty, expr.span);
        if matches!(opposite_count_res, Ok(n) if *n == SpaceCount::ZERO) {
            return Some(MirOperand::Place(MirPlace::local(list_local)));
        }
        let (Ok(left_count), Ok(right_count)) = (left_count_res, right_count_res) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "relation fiber requires materializable endpoint counts",
            ));
            return None;
        };
        if left_count == SpaceCount::ZERO || right_count == SpaceCount::ZERO {
            return Some(MirOperand::Place(MirPlace::local(list_local)));
        }
        let pair_count = &left_count * &right_count;
        if pair_count
            .to_u128()
            .is_none_or(|n| n > RELATION_PAIRS_SCAN_LIMIT)
        {
            self.errors.push(MirError {
                message: format!(
                    "relation fiber scan requires {pair_count} pair positions; host limit is {RELATION_PAIRS_SCAN_LIMIT}"
                ),
                issue: "relation_fiber_scan_budget".to_owned(),
                span: expr.span,
                definition_span: None,
            });
            return None;
        }
        let opposite_count = if is_right_fiber { &left_count } else { &right_count };
        if !self.check_endpoint_scan_budget(
            opposite_label,
            opposite_ref,
            opposite_count,
            "relation_fiber_scan_budget",
            expr.span,
        ) {
            return None;
        }
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
        let two = self.mapping_constant(&SpaceCount::from(2), inf, expr.span);
        let (q_init, bit_step) = if is_right_fiber {
            let last_r = right_count.checked_sub(&SpaceCount::ONE)?;
            let last_r_const = self.mapping_constant(&last_r, inf, expr.span);
            let col_shift = self.binary_temp(MirBinOp::Sub, last_r_const, key_ord, inf, expr.span);
            let col_div = self.mapping_pow2_runtime(col_shift, inf, expr.span);
            let q = self.binary_temp(MirBinOp::Div, payload, col_div, inf, expr.span);
            let r_const = self.mapping_constant(&right_count, inf, expr.span);
            let row_step = self.mapping_pow2_runtime(r_const, inf, expr.span);
            (q, row_step)
        } else {
            let last_l = left_count.checked_sub(&SpaceCount::ONE)?;
            let last_l_const = self.mapping_constant(&last_l, inf, expr.span);
            let r_const = self.mapping_constant(&right_count, inf, expr.span);
            let row_dist = self.binary_temp(MirBinOp::Sub, last_l_const, key_ord, inf, expr.span);
            let row_shift = self.binary_temp(MirBinOp::Mul, row_dist, r_const, inf, expr.span);
            let row_div = self.mapping_pow2_runtime(row_shift, inf, expr.span);
            let q = self.binary_temp(MirBinOp::Div, payload, row_div, inf, expr.span);
            (q, two.clone())
        };
        let quotient = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: quotient, name: None, ty: inf, mutable: true, span: expr.span });
        self.assign(MirPlace::local(quotient), q_init, inf, expr.span);
        let remaining = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: remaining, name: None, ty: inf, mutable: true, span: expr.span });
        let rem_init = self.mapping_constant(opposite_count, inf, expr.span);
        self.assign(MirPlace::local(remaining), rem_init, inf, expr.span);
        let elem_idx = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: elem_idx, name: None, ty: inf, mutable: true, span: expr.span });
        let last_elem = opposite_count.checked_sub(&SpaceCount::ONE)?;
        let last_elem_const = self.mapping_constant(&last_elem, inf, expr.span);
        self.assign(MirPlace::local(elem_idx), last_elem_const, inf, expr.span);

        let cond = self.fresh_block(expr.span);
        let check_bits = self.fresh_block(expr.span);
        let step = self.fresh_block(expr.span);
        let emit = self.fresh_block(expr.span);
        let advance = self.fresh_block(expr.span);
        let done = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond), expr.span);
        self.switch_to(cond);
        let has_rem = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(remaining)),
            zero.clone(),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_rem, then_block: check_bits, else_block: done },
            expr.span,
        );
        self.switch_to(check_bits);
        let has_bits = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(quotient)),
            zero,
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_bits, then_block: step, else_block: done },
            expr.span,
        );
        self.switch_to(step);
        let bit = self.binary_temp(MirBinOp::Mod, MirOperand::Place(MirPlace::local(quotient)), two, inf, expr.span);
        let next_q = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(quotient)),
            bit_step,
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(quotient), next_q, inf, expr.span);
        let is_set = self.binary_temp(MirBinOp::Eq, bit, one.clone(), boolean, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_set, then_block: emit, else_block: advance },
            expr.span,
        );
        self.switch_to(emit);
        self.append_endpoint_point_to_list(
            list_local,
            opposite_ref,
            MirOperand::Place(MirPlace::local(elem_idx)),
            inf,
            elem_ty,
            expr.span,
        )?;
        self.terminate_current(MirTerminatorKind::Goto(advance), expr.span);
        self.switch_to(advance);
        let next_idx = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(elem_idx)),
            one.clone(),
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(elem_idx), next_idx, inf, expr.span);
        let next_rem = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(remaining)),
            one,
            inf,
            expr.span,
        );
        self.assign(MirPlace::local(remaining), next_rem, inf, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond), expr.span);
        self.switch_to(done);
        Some(self.reverse_fiber_list(list_local, result_ty, expr.span))
    }

    /// Lower `f.right_fiber(b)` (`f.fibra_dextra(b)`) on a bounded finite mapping
    /// `f: A → B`, returning an immutable snapshot list of all `a ∈ A` with `f(a) ≡ b`
    /// in `A`'s compact order. Supports both indexed ordinal-backed and closure-backed
    /// mappings without forcing closure ordinal inversion.
    pub(super) fn lower_mapping_right_fiber(
        &mut self,
        receiver: &HirExpression,
        key_expr: &HirExpression,
        space: &radix_types::SpaceRef,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device mapping inverse image"));
            return None;
        }
        let (info, inputs, outputs) = self.mapping_info(space, expr.span)?;
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping inverse image requires inf type"));
            return None;
        };
        let result_ty = self.expr_ty(expr)?;
        let Type::Array(elem_ty_id) = self.normalized_type(result_ty.semantic_id()).clone() else {
            self.errors
                .push(MirError::validation(expr.span, "mapping inverse image result must be a list"));
            return None;
        };
        let elem_ty = MirType::semantic(elem_ty_id);
        let recv_ty = self.expr_ty(receiver)?;
        let recv_val = self.lower_expr_value(receiver)?;
        let func_place = self.assign_temp_place(MirValueKind::Operand(recv_val), recv_ty, expr.span);
        let mut tag_place = func_place.clone();
        tag_place
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload_place = func_place;
        payload_place
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let key_ty = self.expr_ty(key_expr)?;
        let key_val = self.lower_expr_value(key_expr)?;
        let target_ord = self.lower_endpoint_ordinal(&info.codomain, key_val, key_ty, key_expr.span)?;
        let target_ord = self.assign_temp(MirValueKind::Operand(target_ord), inf, key_expr.span);
        let result_local = self.init_fiber_list(result_ty, expr.span);
        if inputs == SpaceCount::ZERO {
            return Some(MirOperand::Place(MirPlace::local(result_local)));
        }
        if matches!(&outputs, MappingOutputs::Exact(n) if *n == SpaceCount::ZERO) {
            self.errors
                .push(MirError::not_yet(expr.span, "inverse image of empty mapping codomain"));
            return None;
        }
        if !self.check_endpoint_scan_budget("mapping", &info.domain, &inputs, "relation_fiber_scan_budget", expr.span) {
            return None;
        }
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let indexed_block = self.fresh_block(expr.span);
        let closure_block = self.fresh_block(expr.span);
        let done_block = self.fresh_block(expr.span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag_place.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed_block, else_block: closure_block },
            expr.span,
        );

        // Indexed ordinal-backed mapping inverse image.
        self.switch_to(indexed_block);
        let payload = MirOperand::Place(payload_place.clone());
        match &outputs {
            MappingOutputs::Exact(out_count) if out_count == &SpaceCount::ONE => {
                self.emit_append_endpoint_range(
                    result_local,
                    &info.domain,
                    &SpaceCount::ZERO,
                    &inputs,
                    inf,
                    elem_ty,
                    expr.span,
                )?;
                self.terminate_current(MirTerminatorKind::Goto(done_block), expr.span);
            }
            MappingOutputs::AtLeastSmallBound => {
                self.mapping_check_small_ordinal(payload.clone(), expr.span)?;
                let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
                let last = inputs.checked_sub(&SpaceCount::ONE)?;
                let last_const = self.mapping_constant(&last, inf, expr.span);
                let prefix_block = self.fresh_block(expr.span);
                let check_last = self.fresh_block(expr.span);
                let emit_last = self.fresh_block(expr.span);
                let is_zero_target = self.binary_temp(MirBinOp::Eq, target_ord.clone(), zero, boolean, expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch {
                        condition: is_zero_target,
                        then_block: prefix_block,
                        else_block: check_last,
                    },
                    expr.span,
                );
                self.switch_to(prefix_block);
                self.emit_append_endpoint_range(
                    result_local,
                    &info.domain,
                    &SpaceCount::ZERO,
                    &last,
                    inf,
                    elem_ty,
                    expr.span,
                )?;
                self.terminate_current(MirTerminatorKind::Goto(check_last), expr.span);
                self.switch_to(check_last);
                let last_matches = self.binary_temp(MirBinOp::Eq, payload, target_ord.clone(), boolean, expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch {
                        condition: last_matches,
                        then_block: emit_last,
                        else_block: done_block,
                    },
                    expr.span,
                );
                self.switch_to(emit_last);
                self.append_endpoint_point_to_list(result_local, &info.domain, last_const, inf, elem_ty, expr.span)?;
                self.terminate_current(MirTerminatorKind::Goto(done_block), expr.span);
            }
            MappingOutputs::Exact(out_count) => {
                let scratch_list = self.init_fiber_list(result_ty, expr.span);
                let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
                let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
                let base = self.mapping_constant(out_count, inf, expr.span);
                let last = inputs.checked_sub(&SpaceCount::ONE)?;
                let last_const = self.mapping_constant(&last, inf, expr.span);
                let rem_init = self.mapping_constant(&inputs, inf, expr.span);
                let target_is_zero =
                    self.binary_temp(MirBinOp::Eq, target_ord.clone(), zero.clone(), boolean, expr.span);
                let quotient = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: quotient,
                    name: None,
                    ty: inf,
                    mutable: true,
                    span: expr.span,
                });
                self.assign(MirPlace::local(quotient), payload, inf, expr.span);
                let remaining = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: remaining,
                    name: None,
                    ty: inf,
                    mutable: true,
                    span: expr.span,
                });
                self.assign(MirPlace::local(remaining), rem_init, inf, expr.span);
                let elem_idx = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: elem_idx,
                    name: None,
                    ty: inf,
                    mutable: true,
                    span: expr.span,
                });
                self.assign(MirPlace::local(elem_idx), last_const, inf, expr.span);

                let cond = self.fresh_block(expr.span);
                let check_early = self.fresh_block(expr.span);
                let step = self.fresh_block(expr.span);
                let emit = self.fresh_block(expr.span);
                let advance = self.fresh_block(expr.span);
                let finish_rev = self.fresh_block(expr.span);
                self.terminate_current(MirTerminatorKind::Goto(cond), expr.span);
                self.switch_to(cond);
                let has_rem = self.binary_temp(
                    MirBinOp::Gt,
                    MirOperand::Place(MirPlace::local(remaining)),
                    zero.clone(),
                    boolean,
                    expr.span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: has_rem, then_block: check_early, else_block: finish_rev },
                    expr.span,
                );
                // Early stop at quotient == 0 is valid only when target_ord != 0;
                // leading zeros match target_ord == 0.
                self.switch_to(check_early);
                let has_q = self.binary_temp(
                    MirBinOp::Gt,
                    MirOperand::Place(MirPlace::local(quotient)),
                    zero,
                    boolean,
                    expr.span,
                );
                let keep_going = self.binary_temp(MirBinOp::Or, target_is_zero, has_q, boolean, expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: keep_going, then_block: step, else_block: finish_rev },
                    expr.span,
                );
                self.switch_to(step);
                let digit = self.binary_temp(
                    MirBinOp::Mod,
                    MirOperand::Place(MirPlace::local(quotient)),
                    base.clone(),
                    inf,
                    expr.span,
                );
                let next_q = self.binary_temp(
                    MirBinOp::Div,
                    MirOperand::Place(MirPlace::local(quotient)),
                    base,
                    inf,
                    expr.span,
                );
                self.assign(MirPlace::local(quotient), next_q, inf, expr.span);
                let matched = self.binary_temp(MirBinOp::Eq, digit, target_ord.clone(), boolean, expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: matched, then_block: emit, else_block: advance },
                    expr.span,
                );
                self.switch_to(emit);
                self.append_endpoint_point_to_list(
                    scratch_list,
                    &info.domain,
                    MirOperand::Place(MirPlace::local(elem_idx)),
                    inf,
                    elem_ty,
                    expr.span,
                )?;
                self.terminate_current(MirTerminatorKind::Goto(advance), expr.span);
                self.switch_to(advance);
                let next_idx = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(elem_idx)),
                    one.clone(),
                    inf,
                    expr.span,
                );
                self.assign(MirPlace::local(elem_idx), next_idx, inf, expr.span);
                let next_rem = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(remaining)),
                    one,
                    inf,
                    expr.span,
                );
                self.assign(MirPlace::local(remaining), next_rem, inf, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(cond), expr.span);
                self.switch_to(finish_rev);
                let reversed = self.reverse_fiber_list(scratch_list, result_ty, expr.span);
                self.assign(MirPlace::local(result_local), reversed, result_ty, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(done_block), expr.span);
            }
        }

        // Closure-backed mapping inverse image (ascending compact order, no ordinal inversion).
        self.switch_to(closure_block);
        self.emit_mapping_closure_fiber_loop(
            result_local,
            &info,
            &inputs,
            &outputs,
            tag_place,
            payload_place,
            target_ord,
            inf,
            elem_ty,
            expr.span,
        )?;
        self.terminate_current(MirTerminatorKind::Goto(done_block), expr.span);
        self.switch_to(done_block);
        Some(MirOperand::Place(MirPlace::local(result_local)))
    }

    fn emit_mapping_closure_fiber_loop(
        &mut self,
        result_local: MirLocalId,
        info: &SpaceMappingOperands,
        inputs: &SpaceCount,
        outputs: &MappingOutputs,
        tag: MirPlace,
        payload: MirPlace,
        target_ord: MirOperand,
        inf: MirType,
        elem_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let limit = self.mapping_constant(inputs, inf, span);
        let idx = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: idx, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(idx), zero.clone(), inf, span);
        let cond = self.fresh_block(span);
        let body = self.fresh_block(span);
        let compare = self.fresh_block(span);
        let emit = self.fresh_block(span);
        let advance = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(cond);
        let more = self.binary_temp(MirBinOp::Lt, MirOperand::Place(MirPlace::local(idx)), limit, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: body, else_block: done },
            span,
        );
        self.switch_to(body);
        let key =
            self.lower_endpoint_point(&info.domain, MirOperand::Place(MirPlace::local(idx)), inf, elem_ty, span)?;
        let key_place = self.assign_temp_place(MirValueKind::Operand(key), elem_ty, span);
        let digit = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: digit, name: None, ty: inf, mutable: true, span });
        let identity = self.fresh_block(span);
        let next = self.fresh_block(span);
        let is_identity = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: next },
            span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_inverse_identity_digit(info, &key_place, idx, span) {
            self.assign(MirPlace::local(digit), value, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(compare), span);
        } else {
            self.mapping_inverse_refusal(span);
        }
        self.switch_to(next);
        let constant = self.fresh_block(span);
        let mut next = self.fresh_block(span);
        let is_constant = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_constant, then_block: constant, else_block: next },
            span,
        );
        self.switch_to(constant);
        self.assign(MirPlace::local(digit), MirOperand::Place(payload.clone()), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(compare), span);
        let spec = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()
            .flatten();
        if let Some(spec) = &spec {
            for (axis_index, axis) in spec.axes.iter().enumerate() {
                if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                    continue;
                }
                self.switch_to(next);
                let branch = self.fresh_block(span);
                next = self.fresh_block(span);
                let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
                let matches = self.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(tag.clone()),
                    MirOperand::Constant(MirConstant::Int(axis_tag)),
                    boolean,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: matches, then_block: branch, else_block: next },
                    span,
                );
                self.switch_to(branch);
                let mut field = key_place.clone();
                field.projections.push(MirProjection::Field(axis.name));
                let yes = self.fresh_block(span);
                let no = self.fresh_block(span);
                let selected = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: selected, name: None, ty: inf, mutable: true, span });
                let decode = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                    span,
                );
                self.switch_to(yes);
                let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, span);
                let yes_code = self.binary_temp(MirBinOp::Div, MirOperand::Place(payload.clone()), base, inf, span);
                self.assign(MirPlace::local(selected), yes_code, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(decode), span);
                self.switch_to(no);
                let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, span);
                let no_code = self.binary_temp(MirBinOp::Mod, MirOperand::Place(payload.clone()), base, inf, span);
                self.assign(MirPlace::local(selected), no_code, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(decode), span);
                self.switch_to(decode);
                let is_id_leaf = self.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(MirPlace::local(selected)),
                    zero.clone(),
                    boolean,
                    span,
                );
                let id_leaf = self.fresh_block(span);
                let const_leaf = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_id_leaf, then_block: id_leaf, else_block: const_leaf },
                    span,
                );
                self.switch_to(id_leaf);
                if let Some(value) = self.mapping_inverse_identity_digit(info, &key_place, idx, span) {
                    self.assign(MirPlace::local(digit), value, inf, span);
                    self.terminate_current(MirTerminatorKind::Goto(compare), span);
                } else {
                    self.mapping_inverse_refusal(span);
                }
                self.switch_to(const_leaf);
                let leaf_ord = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(selected)),
                    one.clone(),
                    inf,
                    span,
                );
                self.assign(MirPlace::local(digit), leaf_ord, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(compare), span);
            }
        }
        let powered = self.fresh_block(span);
        let powered_check = next;
        self.switch_to(powered_check);
        next = self.fresh_block(span);
        let is_powered = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_powered, then_block: powered, else_block: next },
            span,
        );
        self.switch_to(powered);
        self.lower_mapping_power_inverse_digit(
            MirOperand::Place(tag),
            MirOperand::Place(payload),
            info,
            spec.as_ref(),
            elem_ty,
            inputs,
            outputs,
            &key_place,
            idx,
            digit,
            compare,
            span,
        )?;
        self.switch_to(next);
        self.mapping_trap(span);
        self.switch_to(compare);
        let matched = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(digit)),
            target_ord,
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: matched, then_block: emit, else_block: advance },
            span,
        );
        self.switch_to(emit);
        let void_ty = MirType::semantic(self.types.primitive(Primitive::Void));
        self.runtime_call_to_place(
            None,
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![
                MirOperand::Place(MirPlace::local(result_local)),
                MirOperand::Place(key_place),
            ],
            void_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(advance), span);
        self.switch_to(advance);
        let next_idx = self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(idx)), one, inf, span);
        self.assign(MirPlace::local(idx), next_idx, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(done);
        Some(())
    }

    pub(in crate::lower) fn section_layout_checked(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<radix_types::space_mapping::SectionLayout> {
        match radix_types::space_mapping::section_layout_readonly(space, self.types) {
            Ok(Some(layout)) => Some(layout),
            Err(radix_types::space_mapping::MappingCountError::BudgetExceeded) => {
                self.errors
                    .push(MirError::not_yet(span, "section fiber count exceeds host budget"));
                None
            }
            Ok(None) | Err(_) => {
                self.errors.push(MirError::not_yet(
                    span,
                    "section operation requires resolved finite fiber counts",
                ));
                None
            }
        }
    }

    fn section_host_layout_u64(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<(radix_types::space_mapping::SectionLayout, u64)> {
        let layout = self.section_layout_checked(space, span)?;
        let Some(total) = layout.total_count_u64() else {
            self.errors
                .push(MirError::not_yet(span, "section cardinality exceeds host u64 limit"));
            return None;
        };
        Some((layout, total))
    }

    fn section_check_ordinal(&mut self, ordinal: MirOperand, total: u64, span: Span) -> Option<()> {
        let inf = self.mapping_inf()?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let limit = self.mapping_constant(&SpaceCount::from(u128::from(total)), inf, span);
        let check_upper = self.fresh_block(span);
        let trap = self.fresh_block(span);
        let done = self.fresh_block(span);
        let nonneg = self.binary_temp(MirBinOp::GtEq, ordinal.clone(), zero, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonneg, then_block: check_upper, else_block: trap },
            span,
        );
        self.switch_to(check_upper);
        let in_bounds = self.binary_temp(MirBinOp::Lt, ordinal, limit, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_bounds, then_block: done, else_block: trap },
            span,
        );
        self.switch_to(trap);
        self.mapping_trap(span);
        self.switch_to(done);
        Some(())
    }

    /// Lower `P[k]` for a bounded dependent product / section binder (`∏`).
    pub(super) fn lower_section_lookup(
        &mut self,
        space: &radix_types::SpaceRef,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device section point lookup"));
            return None;
        }
        let (_, total) = self.section_host_layout_u64(space, expr.span)?;
        let inf = self.mapping_inf()?;
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let value = self.assign_temp(MirValueKind::Operand(value), source_ty, index.span);
        let ordinal = self.convert_space_operand(value, source_ty.semantic_id(), inf, index.span)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), inf, expr.span);
        self.section_check_ordinal(ordinal.clone(), total, expr.span)?;
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct(ordinal, point_ty, expr.span))
    }

    /// Extract the mixed-radix fiber digit at `key_ord` using last-base-member-fastest order.
    fn lower_section_digit(
        &mut self,
        payload: MirOperand,
        key_ord: MirOperand,
        radices: &[SpaceCount],
        suffixes: &[u64],
        span: Span,
    ) -> Option<MirOperand> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let k_const = self.mapping_constant(&SpaceCount::from(radices.len() as u128), inf, span);
        let check_upper = self.fresh_block(span);
        let trap = self.fresh_block(span);
        let dispatch = self.fresh_block(span);
        let nonneg = self.binary_temp(MirBinOp::GtEq, key_ord.clone(), zero.clone(), boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonneg, then_block: check_upper, else_block: trap },
            span,
        );
        self.switch_to(check_upper);
        let in_range = self.binary_temp(MirBinOp::Lt, key_ord.clone(), k_const, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_range, then_block: dispatch, else_block: trap },
            span,
        );
        self.switch_to(trap);
        self.mapping_trap(span);
        self.switch_to(dispatch);
        // Singleton fibers (`radix == 1`) always yield digit 0; with total <= u64::MAX,
        // at most 64 fibers have `radix > 1`.
        let digit_local = self.alloc_point_coord_local(inf, zero, span);
        let done = self.fresh_block(span);
        for (idx, (radix, &suffix)) in radices.iter().zip(suffixes).enumerate() {
            if *radix <= SpaceCount::ONE {
                continue;
            }
            let hit = self.fresh_block(span);
            let miss = self.fresh_block(span);
            let idx_const = self.mapping_constant(&SpaceCount::from(idx as u128), inf, span);
            let matches = self.binary_temp(MirBinOp::Eq, key_ord.clone(), idx_const, boolean, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: matches, then_block: hit, else_block: miss },
                span,
            );
            self.switch_to(hit);
            let shifted = if suffix == 1 {
                payload.clone()
            } else {
                let suffix_const = self.mapping_constant(&SpaceCount::from(u128::from(suffix)), inf, span);
                self.binary_temp(MirBinOp::Div, payload.clone(), suffix_const, inf, span)
            };
            let radix_const = self.mapping_constant(radix, inf, span);
            let digit = self.binary_temp(MirBinOp::Mod, shifted, radix_const, inf, span);
            self.assign(MirPlace::local(digit_local), digit, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(done), span);
            self.switch_to(miss);
        }
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(digit_local)))
    }

    fn lower_section_base_key_ordinal(
        &mut self,
        base_domain: &radix_types::SpaceRef,
        value: MirOperand,
        key_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if radix_types::space_mapping::is_mapping_ref(base_domain, self.types)
            || is_direct_relation_ref(base_domain, self.types)
        {
            return self.lower_mapping_ordinal_operand(value, key_ty, span);
        }
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(base_domain) else {
            self.errors
                .push(MirError::not_yet(span, "section key requires a resolved base space domain"));
            return None;
        };
        self.lower_space_member_ordinal_operand(&spec, value, key_ty, span)
    }

    fn lower_section_fiber_point(
        &mut self,
        body_fiber: &radix_types::SpaceBinderFiber,
        key_local: MirLocalId,
        key_ty: MirType,
        digit: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let inf = self.mapping_inf()?;
        match body_fiber {
            radix_types::SpaceBinderFiber::Constant(fiber_ref) => {
                if radix_types::space_mapping::is_mapping_ref(fiber_ref, self.types)
                    || is_direct_relation_ref(fiber_ref, self.types)
                {
                    return Some(self.mapping_construct(digit, result_ty, span));
                }
                let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(fiber_ref) else {
                    self.errors.push(MirError::not_yet(
                        span,
                        "section application requires a resolved constant fiber domain",
                    ));
                    return None;
                };
                self.lower_space_lookup_operand(&spec, digit, inf, result_ty, span)
            }
            radix_types::SpaceBinderFiber::ConstantDomain { domain, .. } => {
                self.lower_space_lookup_operand(domain, digit, inf, result_ty, span)
            }
            radix_types::SpaceBinderFiber::Family {
                dependent_domain: Some(dep_spec),
                binder_param_def_id: Some(param_def_id),
                ..
            } => {
                let mut env = FxHashMap::default();
                env.insert(*param_def_id, (key_local, key_ty.semantic_id()));
                self.lower_dependent_spec_lookup(dep_spec, env, digit, inf, result_ty, span)
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "unsupported section fiber"));
                None
            }
        }
    }

    /// Lower `s(b)` for a bounded dependent product section (`∏`) using the mixed-radix host codec.
    pub(super) fn lower_section_application(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device section application"));
            return None;
        }
        let callee_ty = self.expr_ty(callee)?;
        let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() else {
            return None;
        };
        let (layout, total) = self.section_host_layout_u64(&space, expr.span)?;
        let [key_arg] = args else {
            self.errors
                .push(MirError::validation(expr.span, "section application arity mismatch"));
            return None;
        };
        if layout.radices.is_empty() {
            self.errors
                .push(MirError::not_yet(expr.span, "application of empty section base"));
            return None;
        }
        if total == 0 {
            self.errors
                .push(MirError::not_yet(expr.span, "application of empty section product"));
            return None;
        }
        let Some(suffixes) = layout.suffix_products_u64() else {
            self.errors
                .push(MirError::not_yet(expr.span, "section cardinality exceeds host u64 limit"));
            return None;
        };
        let section_val = self.lower_expr_value(callee)?;
        let payload = self.relation_indexed_payload(section_val, callee_ty, expr.span);
        self.section_check_ordinal(payload.clone(), total, expr.span)?;
        let key_ty = self.expr_ty(&key_arg.expr)?;
        let key_val = self.lower_expr_value(&key_arg.expr)?;
        let key_local = self.alloc_point_coord_local(key_ty, key_val, key_arg.expr.span);
        let key_ord = self.lower_section_base_key_ordinal(
            &layout.base_domain,
            MirOperand::Place(MirPlace::local(key_local)),
            key_ty,
            key_arg.expr.span,
        )?;
        let digit = self.lower_section_digit(payload, key_ord, &layout.radices, &suffixes, expr.span)?;
        let result_ty = self.expr_ty(expr)?;
        self.lower_section_fiber_point(&layout.body_fiber, key_local, key_ty, digit, result_ty, expr.span)
    }
}

#[cfg(test)]
#[path = "relation_fiber_test.rs"]
mod relation_fiber_test;

#[cfg(test)]
#[path = "relation_pairs_test.rs"]
mod relation_pairs_test;

#[cfg(test)]
#[path = "space_section_test.rs"]
mod space_section_test;

#[derive(Clone, Copy)]
enum ClosureLeaf {
    Identity,
    Constant(u64),
}

enum ClosurePlan {
    Leaf(ClosureLeaf),
    Branch {
        axis: usize,
        yes: ClosureLeaf,
        no: ClosureLeaf,
    },
}

fn leaf_code(leaf: ClosureLeaf) -> u128 {
    match leaf {
        ClosureLeaf::Identity => 0,
        ClosureLeaf::Constant(n) => u128::from(n) + 1,
    }
}

fn closure_value(expr: &HirExpression) -> Option<&HirExpression> {
    match &expr.kind {
        radix_hir::HirExpressionKind::Block(block) => match (block.statements.as_slice(), &block.expr) {
            ([], Some(value)) => closure_value(value),
            ([stmt], None) => match &stmt.kind {
                radix_hir::HirStatementKind::Return(Some(value)) => closure_value(value),
                _ => None,
            },
            _ => None,
        },
        _ => Some(expr),
    }
}

fn block_value(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
    match (block.statements.as_slice(), &block.expr) {
        ([], Some(value)) => closure_value(value),
        ([stmt], None) => match &stmt.kind {
            radix_hir::HirStatementKind::Return(Some(value)) => closure_value(value),
            _ => None,
        },
        _ => None,
    }
}

fn closure_leaf(
    expr: &HirExpression,
    param: DefId,
    domain: &radix_types::SpaceRef,
    codomain: &radix_types::SpaceRef,
    types: &TypeTable,
) -> Option<ClosureLeaf> {
    use radix_hir::{HirExpressionKind as E, HirLiteral};
    match &closure_value(expr)?.kind {
        E::Path(id) if *id == param && types.space_ref_subset(domain, codomain) == Some(true) => {
            Some(ClosureLeaf::Identity)
        }
        E::Index(object, index) => {
            let Type::Space(id) = types.get(object.ty?) else {
                return None;
            };
            if !types.space_refs_equal(&radix_types::SpaceRef::Named(*id), codomain) {
                return None;
            }
            match index.kind {
                E::Literal(HirLiteral::Int(n)) | E::Literal(HirLiteral::IntText { value: n, .. }) => {
                    Some(ClosureLeaf::Constant(n))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn closure_plan(
    expr: &HirExpression,
    param: DefId,
    domain: &radix_types::SpaceRef,
    codomain: &radix_types::SpaceRef,
    types: &TypeTable,
) -> Option<ClosurePlan> {
    use radix_hir::{HirExpressionKind as E, HirLiteral, HirUnOp};
    let value = closure_value(expr)?;
    if let Some(leaf) = closure_leaf(value, param, domain, codomain, types) {
        return Some(ClosurePlan::Leaf(leaf));
    }
    let E::If { cond, then_block, then_catch: None, else_block: Some(other) } = &value.kind else {
        return None;
    };
    let mut yes = closure_leaf(block_value(then_block)?, param, domain, codomain, types)?;
    let mut no = closure_leaf(block_value(other)?, param, domain, codomain, types)?;
    let mut condition = cond.as_ref();
    while let E::Unary(HirUnOp::Not, inner) = &condition.kind {
        std::mem::swap(&mut yes, &mut no);
        condition = inner;
    }
    if let E::Literal(HirLiteral::Bool(b)) = condition.kind {
        return Some(ClosurePlan::Leaf(if b { yes } else { no }));
    }
    let E::Field(base, name) = &condition.kind else {
        return None;
    };
    if !matches!(base.kind, E::Path(id) if id == param) {
        return None;
    }
    let spec = types.resolve_space_ref_domain_readonly(domain).ok()??;
    let axis = spec
        .axes
        .iter()
        .position(|axis| axis.name == *name && matches!(types.get(axis.ty), Type::Primitive(Primitive::Bool)))?;
    Some(ClosurePlan::Branch { axis, yes, no })
}
