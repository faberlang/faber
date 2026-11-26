//! Assignment and store lowering: assignment expressions and places, conversion
//! assignments, tensor bracket sets, increments, element write-back, transfer, and return.

use super::{
    ElementWriteback, FunctionBuilder, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, MirBinOp,
    MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirError, MirIntrinsic, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirType, MirValueKind, Primitive, Span, Symbol, Type,
};

impl FunctionBuilder<'_> {
    /// Lower assignment, or delegate a non-assignment expression to ordinary expression lowering.
    ///
    /// Requires typed operands and an open frontier. Ordinary stores return the destination place;
    /// host tensor bracket stores return their runtime-call result. Target projection precedes RHS
    /// lowering; decoded tensor-record elements are written back after the store.
    ///
    /// # Errors
    /// `None` means no usable operand, including failure or RHS divergence; inspect `errors` and
    /// frontier state. Partial work is not rolled back.
    ///
    /// # Panics
    /// Can panic on out-of-bounds type/index IDs or symbols in the expression and context.
    pub fn lower_assignment_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::Assign(lhs, rhs) = &expr.kind else {
            return self.lower_expr_value(expr);
        };

        if let Some(result) = self.lower_tensor_bracket_set(lhs, rhs, expr.span) {
            return Some(result);
        }
        if let Some(result) = self.lower_union_field_assign(lhs, rhs, expr.span) {
            return result.ok();
        }

        let fallback_ty = self.expr_ty(rhs)?;
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(lhs, fallback_ty)?;
        self.lower_expr_to_destination(rhs, place.clone(), ty)?;
        self.flush_element_writebacks(writebacks, expr.span);
        Some(MirOperand::Place(place))
    }

    /// Lower `target ↤ source` through the ordinary conversion owner, not a parallel
    /// implementation. Evaluate target projections once, then source/conversion, store once, and
    /// flush element writebacks. Returns the stored place; conversion-check tests in `radix-module`
    /// pin equivalence with explicit `↦`.
    pub(super) fn lower_conversio_assign_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::ConversioAssign { target, source, recovery, .. } = &expr.kind else {
            return self.lower_expr_value(expr);
        };
        let fallback_ty = self.expr_ty(source)?;
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(target, fallback_ty)?;
        self.lower_conversio_assign_to_destination(source, recovery.as_deref(), place.clone(), ty, expr.span, expr)?;
        self.flush_element_writebacks(writebacks, expr.span);
        Some(MirOperand::Place(place))
    }

    /// Convert directly into a newly declared binding: its HIR target is a declaration, not a
    /// readable self-reference. Preserve conversion hints and failure-only recovery through
    /// `lower_conversio`.
    pub(super) fn lower_conversio_assign_to_destination(
        &mut self,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
        destination: MirPlace,
        ty: MirType,
        span: Span,
        expr: &HirExpression,
    ) -> Option<()> {
        // `a ↤ x via R`: `expr` is the `↤` node, so the `via` hint travels exactly as the explicit
        // `x ↦ T via R` conversion's params.
        let params: &[Symbol] = match &expr.kind {
            HirExpressionKind::ConversioAssign { params, .. } => params,
            _ => &[],
        };
        let converted = self.lower_conversio(source, ty.semantic_id(), params, recovery, None, expr)?;
        self.assign(destination, converted, ty, span);
        Some(())
    }

    /// Host coordinate tensor stores use `TensorSet`; `None` also means this special path did not
    /// apply.
    pub(super) fn lower_tensor_bracket_set(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        span: Span,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            return None;
        }
        let HirExpressionKind::Index(object, index) = &lhs.kind else {
            return None;
        };
        if !object
            .ty
            .is_some_and(|ty| radix_semantic::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty))
        {
            return None;
        }

        let receiver = self.lower_expr_value(object)?;
        let index = self.lower_tensor_index_list_operand(index)?;
        let value = self.lower_expr_value(rhs)?;
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![receiver, index, value],
            vacuum,
            span,
        ))
    }

    /// Resolve the target once, apply the integer slot's store policy, then flush decoded-element
    /// writebacks.
    pub(super) fn lower_inc_dec_stmt(&mut self, span: Span, inc_dec: &radix_hir::HirIncDec) {
        let Some(fallback_ty) = self.expr_ty(&inc_dec.target) else {
            return;
        };
        let Some((place, ty, writebacks)) = self.lower_assignment_place_writeback(&inc_dec.target, fallback_ty) else {
            return;
        };
        let bin_op = match inc_dec.op {
            radix_hir::HirIncDecOp::Inc => MirBinOp::Add,
            radix_hir::HirIncDecOp::Dec => MirBinOp::Sub,
        };
        let lhs = MirOperand::Place(place.clone());
        let rhs = MirOperand::Constant(MirConstant::Int(1));
        let value = self.assign_temp(MirValueKind::Binary { op: bin_op, lhs, rhs }, ty, span);
        // `place ↑` is a store: the exact successor lands in the slot under the slot's policy, and
        // a failure has the store identity.
        let value = if !self.is_device_lowering() && self.is_integer_store_slot(ty) {
            let site = self.assignment_store_site(&inc_dec.target, &place);
            self.integer_store_convert(value, ty, ty, site, span)
        } else {
            value
        };
        self.assign(place, value, ty, span);
        self.flush_element_writebacks(writebacks, span);
    }

    /// Whether `ty` is an integer slot whose policy a store applies: a trapping `numerus`, a
    /// `wrapping` or a `saturating` word.
    pub(crate) fn is_integer_store_slot(&self, ty: MirType) -> bool {
        match self.normalized_type(self.types.peel_access_marker(ty.semantic_id()).1) {
            // Every integer slot takes the node: at the cap the exact successor (`i64::MAX + 1`) is
            // a value the carrier holds, so only the store check keeps it out of an `i64` slot.
            Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Primitive(Primitive::Numerus) => true,
            // Deliberate: a store into `inf` is total (nothing to fit), so it takes no store node;
            // `integer_range()` is `None` for `inf`.
            Type::SizedNumeric(Primitive::Numerus, width) => width.integer_range().is_some(),
            _ => false,
        }
    }

    /// Store site metadata for an assignment into `place` targeting `target`.
    pub(super) fn assignment_store_site(&self, target: &HirExpression, place: &MirPlace) -> radix_hir::HirStoreSite {
        let slot = match &target.kind {
            HirExpressionKind::Path(_) | HirExpressionKind::Field(..) => place
                .projections
                .iter()
                .rev()
                .find_map(|projection| match projection {
                    MirProjection::Field(name) => Some(*name),
                    _ => None,
                })
                .or_else(|| match place.base {
                    MirPlaceBase::Local(id) => self
                        .locals
                        .iter()
                        .find(|local| local.id == id)
                        .and_then(|local| local.name),
                    MirPlaceBase::Temp(_) => None,
                }),
            _ => None,
        };
        radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Assignment,
            slot,
            inferred_from: None,
            inferred_text: None,
        }
    }

    /// A checked `Convert` of an integer value into its own slot type: the store node for a
    /// position whose HIR carries no `Conversio` (`x ↑`, `x.sinistra(n)`).
    pub(super) fn integer_store_convert(
        &mut self,
        value: MirOperand,
        source_ty: MirType,
        slot_ty: MirType,
        site: radix_hir::HirStoreSite,
        span: Span,
    ) -> MirOperand {
        let bounds = self
            .lower_witness_store_bounds(slot_ty.semantic_id(), span)
            .unwrap_or_default();
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: Some(site),
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty: slot_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            std::iter::once(value).chain(bounds).collect(),
            slot_ty,
            span,
        )
    }

    /// Reject decoded tensor-record targets when the caller cannot flush writebacks; otherwise
    /// stores would mutate only a copy.
    pub(super) fn lower_assignment_place_with_fallback(
        &mut self,
        expr: &HirExpression,
        fallback_ty: MirType,
    ) -> Option<(MirPlace, MirType)> {
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(expr, fallback_ty)?;
        if !writebacks.is_empty() {
            self.errors.push(MirError::not_yet(
                expr.span,
                "in-place mutation through a record tensor element is not lowered; assign the field or the whole element",
            ));
            return None;
        }
        Some((place, ty))
    }

    /// The place an assignment to `expr` writes, with the record tensor elements it reaches
    /// through: the caller stores the written place and then calls `flush_element_writebacks`.
    pub(super) fn lower_assignment_place_writeback(
        &mut self,
        expr: &HirExpression,
        fallback_ty: MirType,
    ) -> Option<(MirPlace, MirType, Vec<ElementWriteback>)> {
        let outer = self.element_writebacks.replace(Vec::new());
        let result = self.lower_assignment_place_inner(expr, fallback_ty);
        let writebacks = std::mem::replace(&mut self.element_writebacks, outer).unwrap_or_default();
        result.map(|(place, ty)| (place, ty, writebacks))
    }

    /// Store decoded elements back after field mutation, innermost first so nested updates reach
    /// their containing element before it is written back.
    pub(super) fn flush_element_writebacks(&mut self, writebacks: Vec<ElementWriteback>, span: Span) {
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        for writeback in writebacks.into_iter().rev() {
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    writeback.receiver,
                    writeback.index,
                    MirOperand::Place(writeback.element),
                ],
                vacuum,
                span,
            );
        }
    }

    /// Resolve local/captured storage or projections; only field/index results may use the fallback
    /// type.
    pub(super) fn lower_assignment_place_inner(
        &mut self,
        expr: &HirExpression,
        fallback_ty: MirType,
    ) -> Option<(MirPlace, MirType)> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if let Some(place) = self.captured_bindings.get(def_id).cloned() {
                    let Some((_, ty)) = self.captured_binding_metadata.get(def_id).copied() else {
                        self.errors.push(MirError::unsupported(
                            expr.span,
                            "assignment target capture is missing metadata",
                        ));
                        return None;
                    };
                    return Some((place, ty));
                }
                let Some(binding) = self.bindings.get(def_id).copied() else {
                    self.errors.push(MirError::not_yet(
                        expr.span,
                        "assignment target that does not resolve to a local",
                    ));
                    return None;
                };

                Some((MirPlace::local(binding.local), binding.ty))
            }
            HirExpressionKind::Field(object, name) => {
                // Use projectable-place lowering so narrowed optional bases unwrap before field
                // projection.
                let mut place = self.lower_projectable_place(object)?;
                place.projections.push(MirProjection::Field(*name));
                let ty = expr.ty.map_or(fallback_ty, MirType::semantic);
                Some((place, ty))
            }
            HirExpressionKind::Index(object, index) => {
                // A device kernel slice target composes into its base, so use the shared
                // projectable path rather than projecting the slice expression again.
                if self.is_device_kernel_entry_lowering() && self.device_range_bracket_receiver(object).is_some() {
                    let place = self.lower_projectable_place(expr)?;
                    let ty = expr.ty.map_or(fallback_ty, MirType::semantic);
                    return Some((place, ty));
                }
                let mut place = self.lower_projectable_place(object)?;
                let projection = self.lower_index_projection(&place, object.ty, index, expr.id)?;
                place.projections.push(projection);
                let ty = expr.ty.map_or(fallback_ty, MirType::semantic);
                Some((place, ty))
            }
            _ => {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "assignment target that is not an addressable place",
                ));
                None
            }
        }
    }

    /// Give constants/block-local value IDs typed storage before transferring them across a return
    /// edge.
    pub(super) fn lower_transfer_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let operand = self.lower_expr_value(expr)?;
        match operand {
            MirOperand::Constant(_) | MirOperand::Value(_) => {
                let ty = self.expr_ty(expr)?;
                Some(self.assign_temp(MirValueKind::Operand(operand), ty, expr.span))
            }
            MirOperand::Place(_) | MirOperand::Temp(_) => Some(operand),
        }
    }

    /// Use the common typed-storage transfer path for normal returns.
    pub(super) fn lower_return_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_transfer_expr(expr)
    }
}
