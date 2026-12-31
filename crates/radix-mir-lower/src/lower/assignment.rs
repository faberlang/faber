//! Assignment and store lowering: assignment expressions and places, conversion
//! assignments, tensor bracket sets, increments, element write-back, transfer, and return.

use super::{
    AppliedArg, ElementWriteback, FunctionBuilder, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor,
    MirBinOp, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirError, MirIntrinsic, MirOperand,
    MirPlace, MirPlaceBase, MirProjection, MirType, MirValueKind, Primitive, Span, Symbol, Type, TypeId,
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

        if !self.is_device_lowering() && self.is_tensor_window(lhs) {
            self.refuse_tensor_window(lhs.span, false);
            return None;
        }
        if let Some(result) = self.lower_tensor_bracket_set(lhs, rhs, expr.span) {
            return Some(result);
        }
        if let Some(result) = self.lower_field_index_set(lhs, rhs, expr.span) {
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
        let HirExpressionKind::ConversionAssign { target, source, recovery, .. } = &expr.kind else {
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
            HirExpressionKind::ConversionAssign { params, .. }
            | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign { params, .. }) => params,
            _ => &[],
        };
        if recovery.is_none()
            && params.is_empty()
            && let Some((base, offset_expr, extent)) = self.direct_kernel_slice_vector_parts(source)
            && let Type::Vector(vec_elem, vec_width) = self
                .normalized_type(self.types.peel_access_marker(ty.semantic_id()).1)
                .clone()
            && radix_semantic_core::literal_vector_width(vec_width, self.types) == Some(extent)
            && let Some(source_ty) = source.ty
            && let Type::Tensor(base_elem, _) = self
                .normalized_type(self.types.peel_access_marker(source_ty).1)
                .clone()
            && self.types.equals(base_elem, vec_elem)
        {
            let base_operand = self.lower_expr_value(base)?;
            let offset_operand = self.lower_expr_value(offset_expr)?;
            let loaded = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSliceVectorLoad),
                vec![
                    base_operand,
                    offset_operand,
                    MirOperand::Constant(MirConstant::Int(i64::from(extent))),
                ],
                ty,
                expr.span,
            );
            self.assign(destination, loaded, ty, span);
            return Some(());
        }
        let converted = self.lower_conversio(source, ty.semantic_id(), params, recovery, None, expr)?;
        self.assign(destination, converted, ty, span);
        Some(())
    }

    /// `place ↞ src via … ⊥ d`: resolve the place once, convert the source into the place's
    /// own element type, and store. The `via` hint and fallback travel exactly as `↤`'s do.
    pub(super) fn lower_shaped_conversion_assign(
        &mut self,
        assignment: &radix_hir::HirShapedConversionAssign,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let fallback_ty = self.expr_ty(&assignment.source)?;
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(&assignment.target, fallback_ty)?;
        let converted = self.lower_conversio(
            &assignment.source,
            ty.semantic_id(),
            &assignment.params,
            assignment.recovery.as_deref(),
            None,
            expr,
        )?;
        self.assign(place.clone(), converted, ty, expr.span);
        self.flush_element_writebacks(writebacks, expr.span);
        Some(MirOperand::Place(place))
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
            .is_some_and(|ty| radix_semantic_core::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty))
        {
            return None;
        }

        let receiver = self.lower_expr_value(object)?;
        let index = self.lower_tensor_index_list_operand(index)?;
        let value = self.lower_expr_value(rhs)?;
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![receiver, index, value],
            vacuum,
            span,
        ))
    }

    /// Resolve the target once, apply the integer slot's store policy, then flush decoded-element
    /// writebacks.
    pub(super) fn lower_inc_dec_stmt(&mut self, id: radix_hir::HirId, span: Span, inc_dec: &radix_hir::HirIncDec) {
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
        let value = self.assign_carried_temp(id, MirValueKind::Binary { op: bin_op, lhs, rhs }, ty, span);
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
            | Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
            // Deliberate: a store into `inf` is total (nothing to fit), so it takes no store node;
            // `integer_range()` is `None` for `inf`.
            Type::SizedNumeric(Primitive::Int, width) => width.integer_range().is_some(),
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
                        .storage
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
        let (result, writebacks) =
            self.with_element_writebacks(|builder| builder.lower_assignment_place_inner(expr, fallback_ty));
        result.map(|(place, ty)| (place, ty, writebacks))
    }

    /// Store decoded elements back after field mutation, innermost first so nested updates reach
    /// their containing element before it is written back.
    pub(super) fn flush_element_writebacks(&mut self, writebacks: Vec<ElementWriteback>, span: Span) {
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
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
                if let Some(place) = self.closures.captured_bindings.get(def_id).cloned() {
                    let Some((_, ty)) = self.closures.captured_binding_metadata.get(def_id).copied() else {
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
                place
                    .projections
                    .push(self.lower_field_projection(object.ty, *name));
                let ty = expr.ty.map_or(fallback_ty, |ty| {
                    MirType::semantic(super::async_surface::carrier_storage_type(self.types, ty))
                });
                Some((place, ty))
            }
            HirExpressionKind::Index(object, index) => {
                if object.ty.is_some_and(|ty| {
                    matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Field { .. })
                }) {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "domain-indexed field assignment place lowering requires direct assignment",
                    ));
                    return None;
                }
                // A device kernel slice target composes into its base, so use the shared
                // projectable path rather than projecting the slice expression again.
                if self.is_device_kernel_entry_lowering() && self.device_range_bracket_receiver(object).is_some() {
                    let place = self.lower_projectable_place(expr)?;
                    let ty = expr.ty.map_or(fallback_ty, |ty| {
                        MirType::semantic(super::async_surface::carrier_storage_type(self.types, ty))
                    });
                    return Some((place, ty));
                }
                if self.is_tensor_window(expr) {
                    self.refuse_tensor_window(expr.span, false);
                    return None;
                }
                let mut place = self.lower_projectable_place(object)?;
                let mut projection = self.lower_index_projection(&place, object.ty, index, expr.id)?;
                // List stores use a machine-word index in MIR. Exact integer arithmetic can
                // produce a wide index; narrow the completed expression with a checked conversion.
                if object.ty.is_some_and(|ty| {
                    matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Array(_))
                }) && let Some(source) = index.ty
                    && matches!(self.normalized_type(source), Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int())
                {
                    if let MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) = &mut projection {
                        *operand = self.convert_operand_to(
                            operand.clone(),
                            MirType::semantic(source),
                            self.types.primitive(Primitive::Int),
                            index.span,
                        );
                    }
                }
                place.projections.push(projection);
                let ty = expr.ty.map_or(fallback_ty, |ty| {
                    MirType::semantic(super::async_surface::carrier_storage_type(self.types, ty))
                });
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
    ///
    /// A returned value whose analyzed spelling differs from the declared return type only
    /// transparently — an applied alias versus its substituted body, a bare nominal versus its
    /// checked application, or an async call's payload versus the promise the signature names —
    /// is re-typed into a temp at the declared type, so the return boundary validates against
    /// the declaration. Storage and runtime identity are unchanged: aliases, nominal
    /// applications, and promise payloads share one value representation. Genuine mismatches
    /// pass through untouched for validation to report.
    pub(super) fn lower_return_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        if self.is_device_lowering()
            && let Some(expected) = self.signature.declared_return
            && let Type::Point(space) = self.normalized_type(expected.semantic_id()).clone()
            && radix_types::space_mapping::is_mapping_ref(&space, self.types)
        {
            self.refuse_device_mapping_return(&space, expr.span);
            return None;
        }
        let operand = self.lower_transfer_expr(expr)?;
        let Some(expected) = self.signature.declared_return else {
            return Some(operand);
        };
        let Some(value_ty) = self.return_operand_ty(&operand) else {
            return Some(operand);
        };
        if self
            .types
            .is_assignable(value_ty.semantic_id(), expected.semantic_id())
            || !self.return_spelling_is_transparent(expr, value_ty, expected)
        {
            return Some(operand);
        }
        Some(self.assign_temp(MirValueKind::Operand(operand), expected, expr.span))
    }

    /// Read a transferred return operand's storage type: direct temps and unprojected temp or
    /// local places. Other places return `None`, leaving the operand unreconciled.
    fn return_operand_ty(&self, operand: &MirOperand) -> Option<MirType> {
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
                    .rev()
                    .find(|candidate| candidate.id == local)
                    .map(|local| local.ty),
            },
            _ => None,
        }
    }

    /// Whether a returned value's type and the declared return type are two spellings of one
    /// storage-identical type. Recognizes an async call's payload under a promise return, an
    /// applied alias against its substituted body, and a bare nominal against its checked
    /// application on the same definition. Everything else, including real mismatches, is
    /// `false`.
    fn return_spelling_is_transparent(&self, expr: &HirExpression, value_ty: MirType, expected: MirType) -> bool {
        let value_id = value_ty.semantic_id();
        let expected_id = expected.semantic_id();
        // A promise-typed return stores its payload: an async call's result is the future's
        // resolved carrier, exactly as await paths already treat it.
        if matches!(
            self.normalized_type(expected_id),
            Type::Promise(_) | Type::PromiseFailable(_, _)
        ) && let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
            && let HirExpressionKind::Path(def_id) = &callee.kind
            && self.definition_call_is_async(*def_id, expr)
        {
            return true;
        }
        // An applied defaulted alias is its substituted body; substitution is only decidable
        // without the declaration's parameter order when exactly one type argument applies,
        // which the structural matcher then binds through the application's base.
        if let Type::Applied(base, args) = self.normalized_type(value_id)
            && let [AppliedArg::Type(arg)] = args.as_slice()
        {
            return self.applied_alias_body_matches(*base, expected_id, *arg);
        }
        if let Type::Applied(base, args) = self.normalized_type(expected_id)
            && let [AppliedArg::Type(arg)] = args.as_slice()
            && self.applied_alias_body_matches(*base, value_id, *arg)
        {
            return true;
        }
        // A bare nominal and its checked application on the same definition share one runtime
        // representation; analysis proved the application at the store this value flows from.
        if let Type::Struct(def) | Type::Enum(def) = self.normalized_type(value_id)
            && let Type::Applied(base, _) = self.normalized_type(expected_id)
            && matches!(self.normalized_type(*base), Type::Struct(found) | Type::Enum(found) if found == def)
        {
            return true;
        }
        false
    }

    /// Structural match of a single-argument application's base against `expected` with the
    /// application's type argument bound to `arg`: substituting that argument for the base's
    /// parameter must yield exactly `expected`. Parameter bases and the common one-child
    /// containers recurse; anything else — multi-parameter references, parameterized index
    /// terms, constructor mismatches — is conservatively `false`. Leaves compare by arena
    /// equality, which peels aliases.
    fn applied_alias_body_matches(&self, body: TypeId, expected: TypeId, arg: TypeId) -> bool {
        if matches!(self.types.get(body), Type::Param(_)) {
            return self.types.equals(arg, expected);
        }
        if self.types.equals(body, expected) {
            return true;
        }
        match (self.types.get(body), self.types.get(expected)) {
            (Type::Array(a), Type::Array(b))
            | (Type::Set(a), Type::Set(b))
            | (Type::Queue(a), Type::Queue(b))
            | (Type::Stack(a), Type::Stack(b))
            | (Type::Cursor(a), Type::Cursor(b))
            | (Type::Promise(a), Type::Promise(b))
            | (Type::Option(a), Type::Option(b)) => self.applied_alias_body_matches(*a, *b, arg),
            (Type::Map(ak, av), Type::Map(bk, bv)) | (Type::Ledger(ak, av), Type::Ledger(bk, bv)) => {
                self.applied_alias_body_matches(*ak, *bk, arg) && self.applied_alias_body_matches(*av, *bv, arg)
            }
            _ => false,
        }
    }
}
