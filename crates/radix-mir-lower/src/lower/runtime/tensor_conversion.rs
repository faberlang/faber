//! List, vector and matrix conversions to and from tensors: flat, padded and
//! rectangular forms, shape resolution, and tensor formatting.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Evaluate a flat list once and choose a failable helper only for handled literal target
    /// shapes.
    pub(super) fn lower_lista_to_tensor_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let flat = self.lower_expr_value(source)?;
        if self.tensor_from_flat_is_handled(target) {
            let flat_ty = self.expr_ty(source)?;
            return self.lower_handled_tensor_from_flat(flat, flat_ty, target, return_ty, span);
        }
        self.lower_tensor_from_flat_conversio(flat, target, return_ty, span)
    }

    /// Whether a host conversion with literal target extents has an active handler, trap, or
    /// declared error channel.
    ///
    /// Symbolic/runtime shapes stay in the caller so finalization can see their shape-size
    /// operands; device bodies likewise retain the bare operation.
    pub(super) fn tensor_from_flat_is_handled(&self, target: TypeId) -> bool {
        self.device.role.is_none()
            && (!self.scopes.handlers.is_empty() || !self.scopes.traps.is_empty() || self.signature.error_ty.is_some())
            && matches!(
                resolve_lista_to_tensor_shape(target, self.types),
                Some(ListaToTensorShape::Literal(_))
            )
    }

    /// Pass flat data and literal shape to a helper whose count failure uses `TryCall` routing.
    ///
    /// Requires the interned integer-list shape type; unavailable shape operands return `None`.
    pub(super) fn lower_handled_tensor_from_flat(
        &mut self,
        flat: MirOperand,
        flat_ty: MirType,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let shape = self.lower_lista_to_tensor_shape(flat.clone(), target, span)?;
        let shape_ty = MirType::semantic(lista_numerus_type(self.types)?);
        let destination = if let Some(trap) = self.take_innermost_trap() {
            self.conversio_capture_error_ty(&trap, span)?
        } else if let Some(handler) = self.scopes.handlers.last() {
            handler.error_ty
        } else {
            self.signature.error_ty?
        };
        let error_ty = if matches!(self.normalized_type(destination.semantic_id()), Type::Union(_)) {
            self.conversio_handler_payload_ty(flat_ty.semantic_id(), target, false)?
        } else {
            destination
        };
        let helper = self.push_tensor_from_flat_helper(flat_ty, shape_ty, return_ty, error_ty, span);
        self.lower_failable_call(MirCallee::Function(helper), vec![flat, shape], return_ty, error_ty, None, span)
    }

    /// Cache a helper that calls `TensorFromFlat` and returns a tensor through its declared error
    /// channel.
    ///
    /// An empty tensor aggregate is the placeholder receiver, not source data. Matching keys reuse
    /// the first helper and its span; runtime consumers deliver count failures through the channel.
    pub(super) fn push_tensor_from_flat_helper(
        &mut self,
        flat_ty: MirType,
        shape_ty: MirType,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::TensorFromFlat { flat_ty, shape_ty, return_ty, error_ty };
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
        let mut locals = Vec::with_capacity(2);
        for ty in [flat_ty, shape_ty] {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode: MirParamMode::Owned, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let seed = nested.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            return_ty,
            span,
        );
        let tensor = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                seed,
                MirOperand::Place(MirPlace::local(locals[0])),
                MirOperand::Place(MirPlace::local(locals[1])),
            ],
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(tensor)), span);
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

    /// Flatten a tensor once and construct vector lanes from successive list indices.
    ///
    /// Requires a literal vector width and interned element-list type; missing facts diagnose.
    /// Semantic admission must have proved the source element/count compatibility.
    pub(super) fn lower_tensor_to_vector_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Type::Vector(element, width) = self.normalized_type(target).clone() else {
            return None;
        };
        let Some(lanes) = radix_semantic_core::literal_vector_width(width, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "vector width before MIR lowering"));
            return None;
        };
        let Some(flat_ty) = self.types.find_array(element) else {
            self.errors
                .push(MirError::unsupported(span, "vector element lista type before MIR lowering"));
            return None;
        };
        let flat_ty = MirType::semantic(flat_ty);
        let tensor = self.lower_expr_value(source)?;
        let flat = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
            vec![tensor],
            flat_ty,
            span,
        );
        let flat = self.value_base_place(flat, flat_ty, span);
        let fields = (0..lanes)
            .map(|lane| {
                MirAggregateItem::Operand(projected_operand(
                    &flat,
                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(i64::from(lane)))),
                ))
            })
            .collect();
        Some(self.construct_temp(MirAggregateKind::Vector, MirAggregateFields::Ordered(fields), return_ty, span))
    }

    /// Flatten a tensor once and project row-major slot `r * columns + c` into each matrix cell.
    ///
    /// Requires a literal matrix shape and interned element-list type. Source shape compatibility
    /// is an upstream obligation, not checked again by these projections.
    pub(super) fn lower_tensor_to_matrix_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Type::Matrix(element, shape) = self.normalized_type(target).clone() else {
            return None;
        };
        let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(shape, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "matrix shape before MIR lowering"));
            return None;
        };
        let Some(flat_ty) = self.types.find_array(element) else {
            self.errors
                .push(MirError::unsupported(span, "matrix element lista type before MIR lowering"));
            return None;
        };
        let flat_ty = MirType::semantic(flat_ty);
        let tensor = self.lower_expr_value(source)?;
        let flat = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
            vec![tensor],
            flat_ty,
            span,
        );
        let flat = self.value_base_place(flat, flat_ty, span);
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let index = i64::from(row) * i64::from(columns) + i64::from(column);
                fields.push(MirAggregateItem::Operand(projected_operand(
                    &flat,
                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(index))),
                )));
            }
        }
        Some(self.construct_temp(MirAggregateKind::Matrix, MirAggregateFields::Ordered(fields), return_ty, span))
    }

    /// Find the target element type for a bounded numeric padded snapshot, otherwise `None`.
    ///
    /// Admitted literals may adopt the tensor element type through `padded_literal_facts` even when
    /// their own untyped constants do not yet have that element identity.
    pub(super) fn padded_snapshot_elem(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target: TypeId,
    ) -> Option<TypeId> {
        if let Some((elem, _)) = resolve_bounded_lista_padded_shape(source_ty, target, self.types) {
            return Some(elem);
        }
        if !matches!(source.kind, HirExpressionKind::Array(_)) {
            return None;
        }
        padded_literal_facts(source_ty, target, self.types).map(|(elem, _, _)| elem)
    }

    /// Emit a bounded-list tensor snapshot with a real fill operand, never reads of dead list
    /// slots.
    ///
    /// `recovery` is an element fill here, not a conversion fallback; it is evaluated eagerly after
    /// the source. Absent fill uses the numeric zero. Shape lowering follows before tensor
    /// creation.
    pub(super) fn lower_bounded_lista_to_padded_tensor_conversio(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target: TypeId,
        return_ty: MirType,
        recovery: Option<&HirExpression>,
        span: Span,
    ) -> Option<MirOperand> {
        let elem = self.padded_snapshot_elem(source, source_ty, target)?;
        let flat = self.lower_expr_value(source)?;
        let fill = match recovery {
            Some(fill) => self.lower_expr_value(fill)?,
            None => MirOperand::Constant(numeric_zero_constant(elem, self.types)),
        };
        let shape = self.lower_lista_to_tensor_shape(flat.clone(), target, span)?;
        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            return_ty,
            span,
        );
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![seed, flat, shape, fill],
            return_ty,
            span,
        ))
    }

    /// Flatten analyzed rectangular literal leaves in order, then use the ordinary flat tensor
    /// path.
    ///
    /// Requires an interned leaf-list type; missing type metadata diagnoses, while a nonmatching
    /// literal analysis simply returns `None`. No row expression is re-evaluated.
    pub(super) fn lower_rectangular_lista_literal_to_tensor_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let rectangular = analyze_rectangular_lista_literal(source, target, self.types).ok()?;
        let flat_ty = self.types.find_array(rectangular.leaf_elem).or_else(|| {
            self.errors.push(MirError::unsupported(
                span,
                "lista element type missing before rectangular lista literal tensor lowering",
            ));
            None
        })?;
        let fields = rectangular
            .flat_leaves
            .into_iter()
            .map(|leaf| self.lower_expr_value(leaf).map(MirAggregateItem::Operand))
            .collect::<Option<Vec<_>>>()?;
        let flat = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(fields),
            MirType::semantic(flat_ty),
            span,
        );
        self.lower_tensor_from_flat_conversio(flat, target, return_ty, span)
    }

    /// Build target shape plus an empty tensor seed, then emit unpadded `TensorFromFlat`.
    ///
    /// Shape-lowering failure returns `None`; runtime consumers enforce the element count.
    pub(super) fn lower_tensor_from_flat_conversio(
        &mut self,
        flat: MirOperand,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let shape = self.lower_lista_to_tensor_shape(flat.clone(), target, span)?;
        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            return_ty,
            span,
        );
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![seed, flat, shape],
            return_ty,
            span,
        ))
    }

    /// Recognize byte-string/byte-list conversion targets needing runtime shape operands.
    ///
    /// Witnessed size parameters count as runtime extents here because bytes carry no tensor axes.
    pub(super) fn is_octeti_runtime_extent_tensor(&self, source_ty: TypeId, target: TypeId) -> bool {
        let Type::Tensor(_, shape) = self.normalized_type(target) else {
            return false;
        };
        let octeti_source = match self.normalized_type(source_ty) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            Type::Array(element) => matches!(self.normalized_type(*element), Type::Bits(radix_types::BitsWidth::B8)),
            _ => false,
        };
        octeti_source && self.body_index_contains_runtime_extent(*shape, &mut FxHashSet::default(), true)
    }

    /// Build an integer-list shape operand and its type for byte-to-tensor conversion/helper
    /// parameters.
    ///
    /// Unlike list-source lowering, witnessed size parameters are resolved to runtime tensor-axis
    /// reads. Missing shape data returns `None`.
    pub(super) fn lower_octeti_tensor_shape(
        &mut self,
        source: MirOperand,
        target: TypeId,
        span: Span,
    ) -> Option<(MirOperand, MirType)> {
        let shape = self.lower_lista_to_tensor_shape_with_expression(source, target, None, span, true)?;
        let shape_ty = MirType::semantic(lista_numerus_type(self.types)?);
        Some((shape, shape_ty))
    }

    /// Build a list-source shape, retaining symbolic size parameters for generic finalization.
    ///
    /// Declared runtime extents read `TensorShapeSize`; witnessed parameters alone must not replace
    /// symbolic axes with reads. Byte-source conversion opts into witness reads separately.
    pub(super) fn lower_lista_to_tensor_shape(
        &mut self,
        flat: MirOperand,
        target: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        self.lower_lista_to_tensor_shape_with_expression(flat, target, None, span, false)
    }

    /// Reuse a lexical integer-list binding when the target's entire shape is that runtime value.
    ///
    /// A one-member tuple is unwrapped. Other shapes, missing bindings, or noninteger-list bindings
    /// return `None` and leave per-axis lowering to the caller; captured bindings are not searched.
    pub(super) fn lower_value_shape_operand(&self, target: TypeId) -> Option<MirOperand> {
        let Type::Tensor(_, shape) = self.normalized_type(target) else {
            return None;
        };
        let shape = match self.types.get_index(*shape) {
            IndexExpr::Tuple(dims) if dims.len() == 1 => *dims.first()?,
            _ => *shape,
        };
        let IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)) = self.types.get_index(shape) else {
            return None;
        };
        let binding = self.bindings.get(def_id)?;
        if !radix_types::numeric_width::is_integer_index_vector(self.types, binding.ty.semantic_id()) {
            return None;
        }
        Some(MirOperand::Place(MirPlace::local(binding.local)))
    }

    /// Build a shape operand from a value binding, literal axes, symbolic axes, or inferred 1-D length.
    ///
    /// `flat` supplies length only for the inferred case, never a replacement for symbolic axes.
    /// `expression_value` makes one HIR expression available as a runtime witness. The flag permits
    /// witnessed size parameters to become reads only for byte-source conversions. `ShapeSize` terms
    /// and runtime reads use `fractus` scalars, then convert to integer-list elements; direct
    /// literal and scalar-binding axes already use integer operands. Missing shape types/sources
    /// diagnose; unsupported target classification or unrepresentable dimensions can return `None`
    /// directly.
    pub(super) fn lower_lista_to_tensor_shape_with_expression(
        &mut self,
        flat: MirOperand,
        target: TypeId,
        expression_value: Option<&(u32, MirOperand)>,
        span: Span,
        witnessed_size_params: bool,
    ) -> Option<MirOperand> {
        let shape_type = lista_numerus_type(self.types).or_else(|| {
            self.errors.push(MirError::unsupported(
                span,
                "lista<signatus> shape type missing before lista-to-tensor MIR lowering",
            ));
            None
        })?;
        let shape_ty = MirType::semantic(shape_type);

        if let Some(shape_operand) = self.lower_value_shape_operand(target) {
            return Some(shape_operand);
        }

        let fields = match resolve_lista_to_tensor_shape(target, self.types)? {
            ListaToTensorShape::Literal(dims) => dims
                .into_iter()
                .map(|dim| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(dim))))
                .collect(),
            // Symbolic axes are not the flat list's length. Preserve finalizable placeholders,
            // and convert their float carrier to the required integer shape-list element type.
            ListaToTensorShape::Symbolic { shape, rank } => {
                let dimensions = match self.types.get_index(shape) {
                    IndexExpr::Tuple(dimensions) => dimensions.clone(),
                    _ => vec![shape],
                };
                (0..rank)
                    .map(|axis| {
                        let axis_id = i64::try_from(axis).ok()?;
                        let dimension = *dimensions.get(axis)?;
                        let direct = match self.types.get_index(dimension) {
                            IndexExpr::Literal(value) => {
                                Some(MirOperand::Constant(MirConstant::Int(i64::try_from(*value).ok()?)))
                            }
                            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
                                if let Some(place) = self.closures.captured_bindings.get(binding) {
                                    Some(MirOperand::Place(place.clone()))
                                } else {
                                    self.bindings
                                        .get(binding)
                                        .map(|binding| MirOperand::Place(MirPlace::local(binding.local)))
                                }
                            }
                            _ => None,
                        };
                        let dim = if let Some(direct) = direct {
                            self.coerce_shape_extent_dimension(direct, span)?
                        } else {
                            let numerus = self.types.primitive(Primitive::Int);
                            if self.body_index_contains_runtime_extent(
                                dimension,
                                &mut FxHashSet::default(),
                                witnessed_size_params,
                            ) {
                                let mut shape_arguments = Vec::new();
                                let expression = match self.lower_shape_expr(
                                    dimension,
                                    &mut shape_arguments,
                                    expression_value,
                                    ShapeRelationBoundary::FunctionEntry,
                                    0,
                                ) {
                                    Ok(expression) => expression,
                                    Err(message) => {
                                        self.errors.push(MirError::not_yet(span, message));
                                        return None;
                                    }
                                };
                                self.runtime_call_value(
                                    MirIntrinsic::TensorShapeSize(expression),
                                    shape_arguments,
                                    MirType::semantic(numerus),
                                    span,
                                )
                            } else {
                                let scalar =
                                    MirOperand::Constant(MirConstant::ShapeSize { shape, axis: Some(axis_id) });
                                self.runtime_call_value(
                                    MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: MirType::semantic(self.types.primitive(Primitive::Float)),
                                        target_ty: MirType::semantic(numerus),
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    vec![scalar],
                                    MirType::semantic(numerus),
                                    span,
                                )
                            }
                        };
                        Some(MirAggregateItem::Operand(dim))
                    })
                    .collect::<Option<Vec<_>>>()?
            }
            ListaToTensorShape::InferOneD => {
                let len = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![flat],
                    MirType::semantic(self.types.primitive(Primitive::Int)),
                    span,
                );
                vec![MirAggregateItem::Operand(len)]
            }
        };

        Some(self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(fields), shape_ty, span))
    }

    /// Fit a runtime extent binding into the shape buffer's `numerus` element carrier.
    ///
    /// A `size` witness may be backed by an unsigned binding (`unsigned`/`u64`) whose
    /// full range is not widening-assignable to `numerus`; the runtime conversion keeps
    /// the checked store into the shape list instead of passing a mismatched local type.
    fn coerce_shape_extent_dimension(&mut self, operand: MirOperand, span: Span) -> Option<MirOperand> {
        let shape_element = MirType::semantic(self.types.primitive(Primitive::Int));
        let source_ty = match &operand {
            MirOperand::Place(place) => self.place_ty(place),
            _ => return Some(operand),
        };
        let Some(source_ty) = source_ty else {
            return Some(operand);
        };
        if self
            .types
            .is_assignable(source_ty.semantic_id(), shape_element.semantic_id())
        {
            return Some(operand);
        }
        Some(self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty: shape_element,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![operand],
            shape_element,
            span,
        ))
    }

    /// Lower a zero-value-argument tensor reshape using the analyzed result type's shape.
    ///
    /// The explicit-shape method shares `TensorReshape` but follows ordinary argument lowering.
    pub(super) fn lower_tensor_formata(
        &mut self,
        receiver: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_value = self.lower_expr_value(receiver)?;
        let expr_ty = self.expr_ty(expr)?;
        let shape = self.lower_lista_to_tensor_shape_with_expression(
            receiver_value.clone(),
            expr_ty.semantic_id(),
            None,
            expr.span,
            false,
        )?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
            vec![receiver_value, shape],
            expr_ty,
            expr.span,
        ))
    }
}

#[cfg(test)]
#[path = "tensor_conversion_test.rs"]
mod tensor_conversion_test;
