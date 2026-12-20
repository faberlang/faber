//! Checked collection and tensor accesses lowered through cached failable helpers.

use super::runtime::SyntheticHelperKey;
#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirCallArg;

impl FunctionBuilder<'_> {
    /// Strip access markers from any checked receiver, not just tensors.
    ///
    /// Parameter modes carry access intent. Missing expression type diagnoses and returns `None`.
    pub(super) fn checked_tensor_receiver_ty(&mut self, receiver: &HirExpression) -> Option<MirType> {
        let ty = self.expr_ty(receiver)?;
        Some(MirType::semantic(self.method_receiver_payload_id(ty.semantic_id())))
    }

    /// Whether a host fixed-capacity append has a recovery route for its failure: an active
    /// handler, an active trap, or the enclosing function's declared error channel. With none,
    /// the bare operation stays and the backend's capacity trap is the documented death.
    pub(super) fn is_bounded_append_recoverable(&self, receiver: &HirExpression) -> bool {
        let Some(receiver_ty) = receiver.ty else {
            return false;
        };
        self.device.role.is_none()
            && (!self.scopes.handlers.is_empty() || !self.scopes.traps.is_empty() || self.signature.error_ty.is_some())
            && matches!(
                self.types.get(self.method_receiver_payload_id(receiver_ty)),
                Type::BoundedArray { .. }
                    | Type::BoundedQueue { .. }
                    | Type::BoundedStack { .. }
                    | Type::Heap { capacity: Some(_), .. }
            )
    }

    /// Return the maximum for ranged-list append or minimum for removal; `None` means no check.
    ///
    /// Unbounded-above append, other operations/receivers, and device bodies keep the bare
    /// operation.
    pub(super) fn ranged_list_limit(&self, receiver: &HirExpression, op: MirCollectionOp) -> Option<u64> {
        if self.device.role.is_some() {
            return None;
        }
        let Type::RangedArray { min, max, .. } = self
            .types
            .get(self.method_receiver_payload_id(receiver.ty?))
        else {
            return None;
        };
        match op {
            MirCollectionOp::Append => *max,
            MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast => Some(*min),
            _ => None,
        }
    }

    /// Cache a ranged-list helper that checks live length before mutation.
    ///
    /// `Append` requires `item_ty` and vacuum result; removals omit the item.
    /// Push fails at `len >= limit`; removal fails at `len <= limit`. Limits above `i64::MAX` use
    /// that sentinel comparison bound. Failure returns error text before the collection op, leaving
    /// the receiver untouched; matching keys reuse the first helper/span.
    #[expect(clippy::too_many_arguments, reason = "one helper-key field per argument")]
    pub(super) fn push_ranged_list_helper(
        &mut self,
        op: MirCollectionOp,
        receiver_ty: MirType,
        item_ty: Option<MirType>,
        limit: u64,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::RangedList { op, receiver_ty, item_ty, limit, return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut locals = Vec::with_capacity(2);
        let params = std::iter::once((receiver_ty, MirParamMode::MutRef))
            .chain(item_ty.map(|item_ty| (item_ty, MirParamMode::Owned)));
        for (ty, mode) in params {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let operands: Vec<MirOperand> = locals
            .iter()
            .map(|local| MirOperand::Place(MirPlace::local(*local)))
            .collect();
        let is_push = op == MirCollectionOp::Append;
        let limit_operand = MirOperand::Constant(MirConstant::Int(i64::try_from(limit).unwrap_or(i64::MAX)));

        let entry = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        nested.switch_to(entry);
        let length = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![operands[0].clone()],
            numerus,
            span,
        );
        let violated = nested.binary_temp(
            if is_push { MirBinOp::GtEq } else { MirBinOp::LtEq },
            length,
            limit_operand,
            bivalens,
            span,
        );
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: violated, then_block: fail, else_block: ok },
            span,
        );

        nested.switch_to(ok);
        if is_push {
            nested.runtime_call_to_place(None, MirIntrinsic::Collection(op), operands, return_ty, span);
            nested.terminate_current(MirTerminatorKind::Return(None), span);
        } else {
            let removed = nested.runtime_call_value(MirIntrinsic::Collection(op), operands, return_ty, span);
            nested.terminate_current(MirTerminatorKind::Return(Some(removed)), span);
        }

        nested.switch_to(fail);
        let message = if is_push {
            nested.context.diagnostics.ranged_push_past_maximum
        } else {
            nested.context.diagnostics.ranged_remove_below_minimum
        };
        nested.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(message))),
            span,
        );

        let id = Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetics.helpers.insert(key, id);
        id
    }

    /// A bounded append's helper reports capacity as an error before mutating the receiver.
    /// Literal capacities are available in the type arena; symbolic capacities retain the
    /// backend/runtime's normal handling rather than being guessed here.
    pub(super) fn push_bounded_append_helper(
        &mut self,
        receiver_ty: MirType,
        item_ty: MirType,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::BoundedAppend { receiver_ty, item_ty, return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let heap = matches!(self.types.get(receiver_ty.semantic_id()), Type::Heap { .. });
        let bounded_capacity = match self.types.get(receiver_ty.semantic_id()) {
            Type::BoundedArray { capacity, .. }
            | Type::BoundedQueue { capacity, .. }
            | Type::BoundedStack { capacity, .. } => match self.types.get_index(*capacity) {
                IndexExpr::Literal(capacity) => i64::try_from(*capacity).ok(),
                _ => None,
            },
            _ => None,
        };
        let mut locals = Vec::with_capacity(2);
        for (ty, mode) in [(receiver_ty, MirParamMode::MutRef), (item_ty, MirParamMode::Owned)] {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let operands: Vec<MirOperand> = locals
            .iter()
            .map(|local| MirOperand::Place(MirPlace::local(*local)))
            .collect();
        let entry = nested.fresh_block(span);
        let append = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        nested.switch_to(entry);
        if heap {
            let full = nested.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::HeapIsFull),
                vec![operands[0].clone()],
                MirType::semantic(self.types.primitive(Primitive::Bool)),
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: full, then_block: fail, else_block: append },
                span,
            );
        } else if let Some(capacity) = bounded_capacity {
            let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
            let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
            let length = nested.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![operands[0].clone()],
                numerus,
                span,
            );
            let full = nested.binary_temp(
                MirBinOp::GtEq,
                length,
                MirOperand::Constant(MirConstant::Int(capacity)),
                bivalens,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: full, then_block: fail, else_block: append },
                span,
            );
        } else {
            nested.terminate_current(MirTerminatorKind::Goto(append), span);
        }
        nested.switch_to(append);
        nested.runtime_call_to_place(
            None,
            MirIntrinsic::Collection(if heap {
                MirCollectionOp::HeapPush
            } else {
                MirCollectionOp::Append
            }),
            operands,
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(None), span);
        nested.switch_to(fail);
        nested.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                nested.context.diagnostics.bounded_push_past_capacity,
            ))),
            span,
        );
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.helpers.insert(key, id);
        id
    }

    /// Use failable tensor/matrix helper routing only outside device bodies.
    pub(super) fn is_checked_tensor_method(
        &self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
    ) -> bool {
        self.device.role.is_none() && self.is_failable_tensor_method(receiver, method_name, args)
    }

    /// Classify a registry-marked failable method unless its literal index is statically in bounds.
    ///
    /// Peels receiver access markers and ignores device role. Missing types/rows or a non-failable
    /// row return false; a dynamic, malformed, or out-of-range coordinate cannot discharge the
    /// check. This is a local classification, not a fresh semantic analysis or a runtime bounds
    /// proof.
    pub(super) fn is_failable_tensor_method(
        &self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
    ) -> bool {
        let Some(receiver_ty) = receiver.ty else {
            return false;
        };
        let payload_id = self.method_receiver_payload_id(receiver_ty);
        let payload = self.types.get(payload_id);
        let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, method_name, args.len()) else {
            return false;
        };
        if !entry.failable {
            return false;
        }
        if entry.mir_kind == radix_intrinsics::IntrinsicMirKind::Collection(MirCollectionOp::TensorSlice) {
            return !self.literal_tensor_slice_in_static_bounds(payload_id, args);
        }
        let proven_in_range = entry
            .range_checked_arg
            .and_then(|position| args.get(position))
            .is_some_and(|arg| self.literal_index_in_static_bounds(payload_id, &arg.expr));
        !proven_in_range
    }

    /// Whether literal slice bounds fit a literal axis-zero extent, matching the checker proof.
    fn literal_tensor_slice_in_static_bounds(&self, payload: TypeId, args: &[HirCallArg]) -> bool {
        let Type::Tensor(_, shape) = self.types.get(payload) else {
            return false;
        };
        let axis = match self.types.get_index(*shape) {
            IndexExpr::Literal(extent) => *extent,
            IndexExpr::Tuple(axes) => {
                let Some(first) = axes.first() else {
                    return false;
                };
                let IndexExpr::Literal(extent) = self.types.get_index(*first) else {
                    return false;
                };
                *extent
            }
            _ => return false,
        };
        let Some((start, end)) = args.first().zip(args.get(1)) else {
            return false;
        };
        let literal = |expr: &HirExpression| -> Option<i128> {
            match &expr.kind {
                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => Some(i128::from(*value)),
                HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => i128::from(*value).checked_neg(),
                    _ => None,
                },
                _ => None,
            }
        };
        if args
            .get(2)
            .is_some_and(|step| literal(&step.expr).is_none_or(|step| step <= 0))
        {
            return false;
        }
        let (Some(start), Some(end)) = (literal(&start.expr), literal(&end.expr)) else {
            return false;
        };
        start >= 0 && start <= end && u128::try_from(end).is_ok_and(|end| end <= u128::from(axis))
    }

    /// Recognize literal coordinates inside direct literal tensor/matrix extents.
    ///
    /// Rank must match exactly; negative literals are understood, spreads/dynamic expressions are
    /// not. Agreement with semantic classification avoids adding error channels to proven-safe
    /// calls.
    fn literal_index_in_static_bounds(&self, payload: TypeId, index: &HirExpression) -> bool {
        let (Type::Tensor(_, shape) | Type::Matrix(_, shape)) = self.types.get(payload) else {
            return false;
        };
        let bounds: Option<Vec<u64>> = match self.types.get_index(*shape) {
            IndexExpr::Literal(value) => Some(vec![*value]),
            IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| match self.types.get_index(*dim) {
                    IndexExpr::Literal(value) => Some(*value),
                    _ => None,
                })
                .collect(),
            _ => None,
        };
        let Some(bounds) = bounds else {
            return false;
        };
        let literal = |expr: &HirExpression| -> Option<i128> {
            match &expr.kind {
                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => Some(i128::from(*value)),
                HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => i128::from(*value).checked_neg(),
                    _ => None,
                },
                _ => None,
            }
        };
        let coordinates: Option<Vec<i128>> = match &index.kind {
            HirExpressionKind::Array(elements) => elements
                .iter()
                .map(|element| match element {
                    radix_hir::HirArrayElement::Expr(inner) => literal(inner),
                    _ => None,
                })
                .collect(),
            _ => literal(index).map(|value| vec![value]),
        };
        let Some(coordinates) = coordinates else {
            return false;
        };
        coordinates.len() == bounds.len()
            && coordinates
                .iter()
                .zip(&bounds)
                .all(|(value, bound)| u128::try_from(*value).is_ok_and(|value| value < u128::from(*bound)))
    }

    /// Call a shared bounds-check helper through ordinary failable-call routing.
    ///
    /// Requires receiver/index types and a value type for stores. Missing integer-list shape type
    /// prevents helper construction and returns `None`; the helper protects the bare tensor op.
    pub(super) fn lower_checked_tensor_access(
        &mut self,
        op: MirCollectionOp,
        lowered_args: Vec<MirOperand>,
        param_tys: &[MirType],
        ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let helper = self.push_checked_tensor_helper(op, param_tys, ty, textus, span)?;
        self.lower_failable_call(MirCallee::Function(helper), lowered_args, ty, textus, None, span)
    }

    /// The variant definition of the exact payload-free fault `channel` raises when it is the
    /// registered built-in family naming `variant`; `None` keeps the text channel.
    pub(super) fn fault_variant_def(&self, channel: MirType, variant: &str) -> Option<DefId> {
        let Type::Enum(def_id) = self.types.get(channel.semantic_id()) else {
            return None;
        };
        let variant = self.context.interner?.lookup(variant)?;
        self.context
            .frozen
            .enums
            .enum_variant_by_name
            .get(&(*def_id, variant))
            .copied()
    }

    /// The exact payload-free variant a checked read raises on `channel`; see
    /// [`Self::fault_variant_def`].
    pub(super) fn fault_variant(&mut self, channel: MirType, variant: &str, span: Span) -> Option<MirOperand> {
        let variant = self.fault_variant_def(channel, variant)?;
        Some(self.construct_temp(
            MirAggregateKind::EnumVariant(variant),
            MirAggregateFields::Ordered(Vec::new()),
            channel,
            span,
        ))
    }

    /// Cache a borrowed-receiver strict read guarded by key presence or `0 <= index < length`.
    ///
    /// `keyed` selects map/ledger membership, not numeric indexing. A failed guard returns the
    /// interned error text, or the exact `NegativeIndex` / `ListIndexOutOfBounds` /
    /// `MapFault.MissingKey` variant when the error channel is that built-in family; only
    /// success reaches `Index`. Matching keys reuse the first helper/span.
    pub(super) fn push_checked_at_helper(
        &mut self,
        keyed: bool,
        param_tys: [MirType; 2],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::CheckedAt { keyed, params: param_tys, return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut locals = Vec::with_capacity(2);
        for (ty, mode) in param_tys
            .into_iter()
            .zip([MirParamMode::Ref, MirParamMode::Owned])
        {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let receiver = MirOperand::Place(MirPlace::local(locals[0]));
        let index = MirOperand::Place(MirPlace::local(locals[1]));

        // A keyed read fails one way; a numeric read keeps its two failures apart so
        // each raises its own exact variant when the channel is the family.
        let entry = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let (negative, past_end) = if keyed {
            let fail = nested.fresh_block(span);
            (fail, fail)
        } else {
            (nested.fresh_block(span), nested.fresh_block(span))
        };
        nested.switch_to(entry);
        if keyed {
            let present = nested.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![receiver.clone(), index.clone()],
                bivalens,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: present, then_block: ok, else_block: negative },
                span,
            );
        } else {
            let upper = nested.fresh_block(span);
            let length = nested.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![receiver.clone()],
                numerus,
                span,
            );
            let is_negative = nested.binary_temp(
                MirBinOp::Lt,
                index.clone(),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: is_negative, then_block: negative, else_block: upper },
                span,
            );
            nested.switch_to(upper);
            let is_past_end = nested.binary_temp(MirBinOp::GtEq, index.clone(), length, bivalens, span);
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: is_past_end, then_block: past_end, else_block: ok },
                span,
            );
        }

        nested.switch_to(ok);
        let element = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Index),
            vec![receiver, index],
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(element)), span);

        let failures: Vec<(MirBlockId, &str)> = if keyed {
            vec![(negative, "MissingKey")]
        } else {
            let past_end_variant = match self.types.get(param_tys[0].semantic_id()) {
                // Bare and bounded `ascii` are text (ASCII-only cords with `ascii[1]`
                // elements), so they raise the text variant like `textus`.
                Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. } => "TextIndexOutOfBounds",
                Type::Primitive(Primitive::Bytes) => "BytesIndexOutOfBounds",
                _ => "ListIndexOutOfBounds",
            };
            vec![(negative, "NegativeIndex"), (past_end, past_end_variant)]
        };
        for (block, variant) in failures {
            nested.switch_to(block);
            let failure = nested
                .fault_variant(error_ty, variant, span)
                .unwrap_or_else(|| {
                    MirOperand::Constant(MirConstant::String(nested.context.diagnostics.at_out_of_range))
                });
            nested.terminate_current(MirTerminatorKind::ReturnError(failure), span);
        }

        let id = Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetics.helpers.insert(key, id);
        id
    }

    /// Recognize dynamic, bounded, or length-ranged lists after receiver payload normalization.
    pub(super) fn is_lista_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.method_receiver_payload_id(ty)),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            )
        })
    }

    /// Recognize a byte-list receiver (`octeti`, `list<b8>`) after payload normalization.
    pub(super) fn is_byte_list_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.method_receiver_payload_id(ty)),
                Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
            )
        })
    }

    /// Recognize any text or ASCII receiver (bare or bounded) after payload normalization.
    pub(super) fn is_text_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.method_receiver_payload_id(ty)),
                Type::Primitive(Primitive::String | Primitive::Ascii)
                    | Type::BoundedString { .. }
                    | Type::BoundedAscii { .. }
            )
        })
    }

    /// Call a strict axis-zero slice helper through ordinary failable-call routing.
    ///
    /// `params` contains receiver, start, end, and optional step types. The helper
    /// checks the complete half-open window against axis zero before reaching the
    /// bare `TensorSlice` operation, and returns `slice_out_of_range start end len`.
    pub(super) fn lower_checked_tensor_slice(
        &mut self,
        lowered_args: Vec<MirOperand>,
        param_tys: &[MirType],
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let helper = self.push_checked_tensor_slice_helper(param_tys, return_ty, textus, span)?;
        self.lower_failable_call(MirCallee::Function(helper), lowered_args, return_ty, textus, None, span)
    }

    /// Cache and build a failable tensor slice that checks `0 <= start <= end <= axis0`.
    pub(super) fn push_checked_tensor_slice_helper(
        &mut self,
        param_tys: &[MirType],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
        if !(param_tys.len() == 3 || param_tys.len() == 4) {
            self.errors
                .push(MirError::unsupported(span, "tensor slice helper arity"));
            return None;
        }
        let key = SyntheticHelperKey::CheckedTensorSlice { params: param_tys.to_vec(), return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return Some(id);
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut locals = Vec::with_capacity(param_tys.len());
        for (position, ty) in param_tys.iter().copied().enumerate() {
            let local = nested.next_local_id();
            nested.storage.params.push(MirParam {
                local,
                name: None,
                ty,
                mode: if position == 0 {
                    MirParamMode::Ref
                } else {
                    MirParamMode::Owned
                },
                span,
            });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let receiver = MirOperand::Place(MirPlace::local(locals[0]));
        let start = MirOperand::Place(MirPlace::local(locals[1]));
        let end = MirOperand::Place(MirPlace::local(locals[2]));
        let mut operands = vec![receiver.clone(), start.clone(), end.clone()];
        if let Some(step) = locals.get(3) {
            operands.push(MirOperand::Place(MirPlace::local(*step)));
        }
        let entry = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        nested.switch_to(entry);
        // Read one scalar carrier extent; do not allocate a shape list to check a window.
        let axis = nested.assign_temp(MirValueKind::TensorExtent { tensor: receiver, axis: 0 }, numerus, span);
        let zero = MirOperand::Constant(MirConstant::Int(0));
        let nonnegative = nested.binary_temp(MirBinOp::GtEq, start.clone(), zero, bivalens, span);
        let ordered = nested.binary_temp(MirBinOp::LtEq, start.clone(), end.clone(), bivalens, span);
        let within_axis = nested.binary_temp(MirBinOp::LtEq, end.clone(), axis.clone(), bivalens, span);
        let ordered_bounds = nested.binary_temp(MirBinOp::And, nonnegative, ordered, bivalens, span);
        let valid = nested.binary_temp(MirBinOp::And, ordered_bounds, within_axis, bivalens, span);
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: valid, then_block: ok, else_block: fail },
            span,
        );
        nested.switch_to(ok);
        let sliced = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
            operands,
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(sliced)), span);
        nested.switch_to(fail);
        let payload = nested.runtime_call_value(
            MirIntrinsic::FormatString { template: nested.context.diagnostics.slice_out_of_range },
            vec![start, end, axis],
            error_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::ReturnError(payload), span);
        let id = Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetics.helpers.insert(key, id);
        Some(id)
    }

    /// Static window length of a read-only `ref list<b8, size N>` result type, when the
    /// capacity is already a literal.
    pub(super) fn byte_view_static_size_in(types: &TypeTable, return_ty: MirType) -> Option<i64> {
        byte_view_static_size_in(types, return_ty)
    }

    /// Cache a failable byte-view helper whose bounds decision MIR owns.
    ///
    /// The receiver's visible length is read once. One logical decision reaches the single
    /// error block: `off < 0`, `off > len`, or `size > len - off`, where the subtraction runs
    /// only once `0 <= off <= len` is known, so it cannot overflow. The error block alone
    /// derives the display end `saturating(off + size)` and formats
    /// `slice_view_out_of_range off end len`; only the success block runs `ByteViewChecked`,
    /// the form a backend may lower to the prevalidated constructor. Distinct sizes share no
    /// helper: the key carries `return_ty`.
    ///
    /// When `return_ty` still carries a forwarded `size` parameter before specialization, the
    /// checked CFG uses placeholder constants that [`Self::finalize_byte_view_helper_size`]
    /// replaces with the instantiated `i64` size on both local and merged-package paths.
    pub(super) fn push_byte_view_helper(
        &mut self,
        param_tys: &[MirType; 2],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::ByteView { params: *param_tys, return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut locals = Vec::with_capacity(param_tys.len());
        for (index, &ty) in param_tys.iter().enumerate() {
            let mode = if index == 0 {
                MirParamMode::Ref
            } else {
                MirParamMode::Owned
            };
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let size = match Self::byte_view_static_size_in(self.types, return_ty) {
            Some(size) => size,
            None if radix_mir::type_contains_param(self.types, return_ty.semantic_id()) => 0,
            None => {
                self.errors.push(MirError::validation(
                    span,
                    "byte-view helper requires a concrete nonnegative i64 size",
                ));
                0
            }
        };
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let receiver = MirOperand::Place(MirPlace::local(locals[0]));
        let offset = MirOperand::Place(MirPlace::local(locals[1]));
        let entry = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        let fits = nested.fresh_block(span);
        let capped = nested.fresh_block(span);
        let plain = nested.fresh_block(span);
        let message = nested.fresh_block(span);
        nested.switch_to(entry);
        let length = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![receiver.clone()],
            numerus,
            span,
        );
        let zero = MirOperand::Constant(MirConstant::Int(0));
        let negative = nested.binary_temp(MirBinOp::Lt, offset.clone(), zero, bivalens, span);
        let past_end = nested.binary_temp(MirBinOp::Gt, offset.clone(), length.clone(), bivalens, span);
        let bad_offset = nested.binary_temp(MirBinOp::Or, negative, past_end, bivalens, span);
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: bad_offset, then_block: fail, else_block: fits },
            span,
        );
        // The subtraction runs only once `0 <= off <= len` holds, so it cannot overflow.
        nested.switch_to(fits);
        let remaining = nested.binary_temp(MirBinOp::Sub, length.clone(), offset.clone(), numerus, span);
        let size_value = MirOperand::Constant(MirConstant::Int(size));
        let too_large = nested.binary_temp(MirBinOp::Gt, size_value.clone(), remaining, bivalens, span);
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: too_large, then_block: fail, else_block: ok },
            span,
        );
        // Failure region: the display end is `saturating(off + size)`. `off > i64::MAX - size`
        // would overflow, so that case stores `i64::MAX`; both edges join one error block.
        let template = nested.context.diagnostics.slice_view_out_of_range;
        let end_local = nested.next_local_id();
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: end_local, name: None, ty: numerus, mutable: true, span });
        nested.switch_to(fail);
        let room = MirOperand::Constant(MirConstant::Int(i64::MAX - size));
        let overflows = nested.binary_temp(MirBinOp::Gt, offset.clone(), room, bivalens, span);
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: overflows, then_block: capped, else_block: plain },
            span,
        );
        nested.switch_to(capped);
        nested.assign(
            MirPlace::local(end_local),
            MirOperand::Constant(MirConstant::Int(i64::MAX)),
            numerus,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Goto(message), span);
        nested.switch_to(plain);
        let end = nested.binary_temp(MirBinOp::Add, offset.clone(), size_value, numerus, span);
        nested.assign(MirPlace::local(end_local), end, numerus, span);
        nested.terminate_current(MirTerminatorKind::Goto(message), span);
        nested.switch_to(message);
        let payload = nested.runtime_call_value(
            MirIntrinsic::FormatString { template },
            vec![offset.clone(), MirOperand::Place(MirPlace::local(end_local)), length],
            error_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::ReturnError(payload), span);
        // Success alone constructs the view.
        nested.switch_to(ok);
        let view = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked),
            vec![receiver, offset],
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(view)), span);
        Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetics.helpers.insert(key, id);
        id
    }

    /// Cache a strict slice/prefix helper while preserving the bare intrinsic's trimming behavior.
    ///
    /// `Slice` requires receiver/start/end types and checks `0 <= start <= end <= len`; `Take`,
    /// `TakeLast` and `DropFirst` require receiver/count and check `0 <= count <= len`. Empty
    /// windows at legal positions succeed. Failure returns a formatted fault kind plus
    /// bounds/length; the collection op runs only on success. Equal keys reuse the first span.
    ///
    /// # Panics
    /// Panics if parameter types omit the receiver or bounds required by the selected operation.
    pub(super) fn push_checked_trim_helper(
        &mut self,
        op: MirCollectionOp,
        param_tys: &[MirType],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::CheckedTrim { op, params: param_tys.to_vec(), return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut locals = Vec::with_capacity(param_tys.len());
        for (index, &ty) in param_tys.iter().enumerate() {
            let mode = if index == 0 {
                MirParamMode::Ref
            } else {
                MirParamMode::Owned
            };
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let receiver = MirOperand::Place(MirPlace::local(locals[0]));
        let bounds: Vec<MirOperand> = locals[1..]
            .iter()
            .map(|&local| MirOperand::Place(MirPlace::local(local)))
            .collect();

        let entry = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        nested.switch_to(entry);
        let len_op = if op == MirCollectionOp::TextSliceBytes {
            MirCollectionOp::TextByteLen
        } else {
            MirCollectionOp::Length
        };
        let length = nested.runtime_call_value(MirIntrinsic::Collection(len_op), vec![receiver.clone()], numerus, span);
        let zero = MirOperand::Constant(MirConstant::Int(0));
        let count_window = matches!(
            op,
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst
        );
        let suffix_window =
            op == MirCollectionOp::SliceFrom || (op == MirCollectionOp::TextSliceBytes && bounds.len() == 1);
        let checks = if count_window || suffix_window {
            vec![
                (bounds[0].clone(), MirBinOp::Lt, zero),
                (bounds[0].clone(), MirBinOp::Gt, length.clone()),
            ]
        } else {
            vec![
                (bounds[0].clone(), MirBinOp::Lt, zero),
                (bounds[0].clone(), MirBinOp::Gt, bounds[1].clone()),
                (bounds[1].clone(), MirBinOp::Gt, length.clone()),
            ]
        };
        for (index, (lhs, comparison, rhs)) in checks.iter().enumerate() {
            let condition = nested.binary_temp(*comparison, lhs.clone(), rhs.clone(), bivalens, span);
            let next = if index + 1 == checks.len() {
                ok
            } else {
                nested.fresh_block(span)
            };
            nested.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: fail, else_block: next },
                span,
            );
            nested.switch_to(next);
        }

        nested.switch_to(ok);
        let mut call_args = vec![receiver];
        call_args.extend(bounds.iter().cloned());
        if op == MirCollectionOp::TextSliceBytes && suffix_window {
            call_args.push(length.clone());
        }
        let trimmed = nested.runtime_call_value(MirIntrinsic::Collection(op), call_args, return_ty, span);
        nested.terminate_current(MirTerminatorKind::Return(Some(trimmed)), span);

        nested.switch_to(fail);
        let template = if op == MirCollectionOp::Take {
            nested.context.diagnostics.take_out_of_range
        } else if op == MirCollectionOp::TakeLast {
            nested.context.diagnostics.take_last_out_of_range
        } else if op == MirCollectionOp::DropFirst {
            nested.context.diagnostics.drop_out_of_range
        } else {
            nested.context.diagnostics.slice_out_of_range
        };
        // A window failure under the `IndexFault` family raises its exact payload-free
        // variant; any other channel keeps the formatted text.
        let window_variant = match self.types.get(param_tys[0].semantic_id()) {
            // Bare `ascii` is text (ASCII-only string with `littera`
            // elements), so it raises the text variant like `textus`.
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => "TextWindowOutOfBounds",
            _ => "ListWindowOutOfBounds",
        };
        let failure = nested
            .fault_variant(error_ty, window_variant, span)
            .unwrap_or_else(|| {
                let textus = MirType::semantic(self.types.primitive(Primitive::String));
                let mut payload = bounds;
                if suffix_window {
                    payload.push(length.clone());
                }
                payload.push(length);
                nested.runtime_call_value(MirIntrinsic::FormatString { template }, payload, textus, span)
            });
        nested.terminate_current(MirTerminatorKind::ReturnError(failure), span);

        Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetics.helpers.insert(key, id);
        id
    }

    /// Cache a borrowed-receiver tensor/matrix access helper with a per-axis bounds loop.
    ///
    /// Requires `TensorGet` with two parameter types or `TensorSet` with three. The receiver is
    /// borrowed mutably only for stores. Rank mismatch, negative coordinates, or coordinates
    /// at/past an extent return error text before the bare op; only safe accesses execute. Missing
    /// interned integer-list type diagnoses and returns `None`.
    ///
    /// # Panics
    /// Panics if parameter types omit receiver/index, or the value for `TensorSet`.
    pub(super) fn push_checked_tensor_helper(
        &mut self,
        op: MirCollectionOp,
        param_tys: &[MirType],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
        let key = SyntheticHelperKey::CheckedTensor { op, params: param_tys.to_vec(), return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return Some(id);
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let Some(array) = self.types.find_array(numerus.semantic_id()) else {
            self.errors
                .push(MirError::missing_type(span, "tensor bounds check shape list"));
            return None;
        };
        let array_ty = MirType::semantic(array);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let receiver_mode = if op == MirCollectionOp::TensorSet {
            MirParamMode::MutRef
        } else {
            MirParamMode::Ref
        };
        // Borrow only the collection: coordinates and stored values remain owned parameters.
        let modes = [receiver_mode, MirParamMode::Owned, MirParamMode::Owned];
        let mut locals = Vec::with_capacity(3);
        for (&ty, mode) in param_tys.iter().zip(modes) {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let axis = nested.next_local_id();
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: axis, name: None, ty: numerus, mutable: true, span });
        let receiver = MirOperand::Place(MirPlace::local(locals[0]));
        let index = MirOperand::Place(MirPlace::local(locals[1]));
        let axis_place = MirPlace::local(axis);

        let entry = nested.fresh_block(span);
        let cond = nested.fresh_block(span);
        let body = nested.fresh_block(span);
        let upper = nested.fresh_block(span);
        let step = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);

        let (shape, rank) = emit_checked_tensor_helper_entry(
            &mut nested,
            &receiver,
            &index,
            axis_place.clone(),
            array_ty,
            numerus,
            bivalens,
            entry,
            cond,
            fail,
            span,
        );
        emit_checked_tensor_helper_loop(
            &mut nested,
            &index,
            shape,
            rank,
            axis_place,
            numerus,
            bivalens,
            cond,
            body,
            upper,
            step,
            ok,
            fail,
            span,
        );
        emit_checked_tensor_helper_result(&mut nested, op, receiver, index, &locals, return_ty, ok, fail, span);

        let id = Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetics.helpers.insert(key, id);
        Some(id)
    }

    /// Append a source-anonymous, synchronous, failable helper and merge its construction errors.
    ///
    /// Finishes open blocks but does not validate the function. Separate arena borrows allow the
    /// nested builder to remain alive without borrowing the parent's entire receiver.
    pub(super) fn finish_synthetic_function(
        errors: &mut Vec<MirError>,
        synthetic_functions: &mut Vec<MirFunction>,
        id: MirFunctionId,
        mut nested: FunctionBuilder<'_>,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let blocks = nested.finish_blocks();
        errors.extend(nested.errors);
        synthetic_functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        id
    }
}

/// Seed axis zero and reject a coordinate-list rank mismatch before the per-axis loop.
///
/// Returns stored shape/rank operands valid across blocks; the caller supplies fresh block IDs.
fn emit_checked_tensor_helper_entry(
    nested: &mut FunctionBuilder<'_>,
    receiver: &MirOperand,
    index: &MirOperand,
    axis: MirPlace,
    array_ty: MirType,
    numerus: MirType,
    bivalens: MirType,
    entry: MirBlockId,
    cond: MirBlockId,
    fail: MirBlockId,
    span: Span,
) -> (MirOperand, MirOperand) {
    nested.switch_to(entry);
    let shape = nested.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorShape),
        vec![receiver.clone()],
        array_ty,
        span,
    );
    let rank = nested.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::Length),
        vec![shape.clone()],
        numerus,
        span,
    );
    let index_len = nested.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::Length),
        vec![index.clone()],
        numerus,
        span,
    );
    nested.assign(axis, MirOperand::Constant(MirConstant::Int(0)), numerus, span);
    let same_rank = nested.binary_temp(MirBinOp::Eq, index_len, rank.clone(), bivalens, span);
    nested.terminate_current(
        MirTerminatorKind::Branch { condition: same_rank, then_block: cond, else_block: fail },
        span,
    );
    (shape, rank)
}

/// Check each coordinate's lower and upper bounds before advancing the shared axis local.
///
/// Entry must have proved both list lengths equal rank and initialized the axis to zero. Those
/// facts justify strict index reads; any failed coordinate branches before the actual access.
fn emit_checked_tensor_helper_loop(
    nested: &mut FunctionBuilder<'_>,
    index: &MirOperand,
    shape: MirOperand,
    rank: MirOperand,
    axis: MirPlace,
    numerus: MirType,
    bivalens: MirType,
    cond: MirBlockId,
    body: MirBlockId,
    upper: MirBlockId,
    step: MirBlockId,
    ok: MirBlockId,
    fail: MirBlockId,
    span: Span,
) {
    let axis_operand = MirOperand::Place(axis.clone());
    nested.switch_to(cond);
    let more = nested.binary_temp(MirBinOp::Lt, axis_operand.clone(), rank, bivalens, span);
    nested.terminate_current(
        MirTerminatorKind::Branch { condition: more, then_block: body, else_block: ok },
        span,
    );

    nested.switch_to(body);
    // axis < rank and the entry rank check prove both strict list reads are in bounds.
    let extent_at = |nested: &mut FunctionBuilder<'_>, list: MirOperand| {
        nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Index),
            vec![list, axis_operand.clone()],
            numerus,
            span,
        )
    };
    let coordinate = extent_at(nested, index.clone());
    let extent = extent_at(nested, shape);
    let negative = nested.binary_temp(
        MirBinOp::Lt,
        coordinate.clone(),
        MirOperand::Constant(MirConstant::Int(0)),
        bivalens,
        span,
    );
    nested.terminate_current(
        MirTerminatorKind::Branch { condition: negative, then_block: fail, else_block: upper },
        span,
    );

    nested.switch_to(upper);
    let past_end = nested.binary_temp(MirBinOp::GtEq, coordinate, extent, bivalens, span);
    nested.terminate_current(
        MirTerminatorKind::Branch { condition: past_end, then_block: fail, else_block: step },
        span,
    );

    nested.switch_to(step);
    let next = nested.binary_temp(
        MirBinOp::Add,
        axis_operand,
        MirOperand::Constant(MirConstant::Int(1)),
        numerus,
        span,
    );
    nested.assign(axis, next, numerus, span);
    nested.terminate_current(MirTerminatorKind::Goto(cond), span);
}

/// Emit guarded tensor read/store success and invalid-index `ReturnError` blocks.
///
/// # Panics
/// Panics for `TensorSet` without a third parameter local. The caller must use `TensorGet` or
/// `TensorSet` and supply their respective two/three locals and compatible return type.
fn emit_checked_tensor_helper_result(
    nested: &mut FunctionBuilder<'_>,
    op: MirCollectionOp,
    receiver: MirOperand,
    index: MirOperand,
    locals: &[MirLocalId],
    return_ty: MirType,
    ok: MirBlockId,
    fail: MirBlockId,
    span: Span,
) {
    nested.switch_to(ok);
    if op == MirCollectionOp::TensorSet {
        let value = MirOperand::Place(MirPlace::local(locals[2]));
        nested.runtime_call_to_place(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![receiver, index, value],
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(None), span);
    } else {
        let element = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![receiver, index],
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(element)), span);
    }

    nested.switch_to(fail);
    let invalid_index = if op == MirCollectionOp::TensorSet {
        nested.context.diagnostics.ponde_invalid_index
    } else {
        nested.context.diagnostics.accipe_invalid_index
    };
    let message = MirOperand::Constant(MirConstant::String(invalid_index));
    nested.terminate_current(MirTerminatorKind::ReturnError(message), span);
}

fn byte_view_static_size_in(types: &TypeTable, return_ty: MirType) -> Option<i64> {
    let Type::Ref(SemanticMutability::Immutable, inner) = types.get(return_ty.semantic_id()) else {
        return None;
    };
    let capacity = match types.get(*inner) {
        Type::BoundedBytes { capacity } => *capacity,
        Type::BoundedArray { element, capacity }
            if matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8)) =>
        {
            *capacity
        }
        _ => return None,
    };
    match types.get_index(capacity) {
        radix_types::IndexExpr::Literal(size) => i64::try_from(*size).ok(),
        _ => None,
    }
}

/// Materialize the concrete `i64` window size into a specialized byte-view helper's
/// bounds check and display-end calculation, refusing any unresolved executable size.
pub(super) fn finalize_byte_view_helper_size(
    types: &TypeTable,
    function: &mut MirFunction,
    errors: &mut Vec<MirError>,
) {
    if function.source.is_some() {
        return;
    }
    let has_byte_view_checked = function.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked))
            )
        })
    });
    if !has_byte_view_checked {
        return;
    }
    let Some(size) = byte_view_static_size_in(types, function.return_ty) else {
        errors.push(MirError::validation(
            function.span,
            "byte-view helper has unresolved or out-of-range static size",
        ));
        return;
    };
    let room = i64::MAX - size;
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Assign {
                value: MirValue { kind: MirValueKind::Binary { op, lhs, rhs }, .. },
                ..
            } = &mut statement.kind
            {
                match op {
                    MirBinOp::Gt => {
                        if let MirOperand::Constant(MirConstant::Int(value)) = lhs {
                            *value = size;
                        } else if let MirOperand::Constant(MirConstant::Int(value)) = rhs {
                            *value = room;
                        }
                    }
                    MirBinOp::Add => {
                        if let MirOperand::Constant(MirConstant::Int(value)) = rhs {
                            *value = size;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
