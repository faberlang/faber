//! Shape obligations at call, store, entry and return boundaries, and runtime shape
//! expressions and their sources.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Emit call-boundary obligations and runtime size bindings recorded for `site`.
    ///
    /// `arguments` are already lowered in ABI order; `callee_parameter_offset` skips an implicit
    /// receiver when mapping source parameter ordinals. Missing tables or empty obligations emit
    /// nothing. Returns `None` after an unsupported shape source is diagnosed; success may emit a
    /// `TensorShapeCheck` even when only size bindings, and no relations, remain.
    pub(in crate::lower) fn emit_call_shape_check(
        &mut self,
        site: radix_hir::HirId,
        arguments: &mut [MirOperand],
        callee_parameter_offset: u32,
        span: Span,
    ) -> Option<()> {
        self.emit_call_shape_check_for_callee(site, arguments, callee_parameter_offset, span, None)
    }

    /// Emit a definition call's shape check, then drain its deferred witness-ended stores.
    pub(in crate::lower) fn emit_definition_call_shape_check(
        &mut self,
        site: radix_hir::HirId,
        arguments: &mut [MirOperand],
        callee_parameter_offset: u32,
        span: Span,
        callee: DefId,
    ) -> Option<()> {
        self.emit_call_shape_check_for_callee(site, arguments, callee_parameter_offset, span, Some(callee))
    }

    /// Shared call-boundary emission; `callee` selects the resolved generic row exactly.
    fn emit_call_shape_check_for_callee(
        &mut self,
        site: radix_hir::HirId,
        arguments: &mut [MirOperand],
        callee_parameter_offset: u32,
        span: Span,
        callee: Option<DefId>,
    ) -> Option<()> {
        let substitution = CallWitnessSubstitution { site, callee, parameter_offset: callee_parameter_offset };
        let saved = self.scopes.call_witness_substitution.replace(substitution);
        let checked = self.emit_checked_call_shape_check(site, arguments, callee_parameter_offset, span, callee);
        self.scopes.call_witness_substitution = saved;
        checked
    }

    /// Relations, size bindings, and the deferred witness drain for one call.
    fn emit_checked_call_shape_check(
        &mut self,
        site: radix_hir::HirId,
        arguments: &mut [MirOperand],
        callee_parameter_offset: u32,
        span: Span,
        callee: Option<DefId>,
    ) -> Option<()> {
        let relations = self.context.shapes.calls.get(&site).cloned();
        let bindings = self
            .context
            .shapes
            .call_size_bindings
            .get(&site)
            .cloned()
            .unwrap_or_default();
        if relations.is_some() || !bindings.is_empty() {
            self.emit_shape_check(
                relations.as_deref().unwrap_or_default(),
                &bindings,
                ShapeRelationBoundary::Call,
                arguments,
                None,
                callee_parameter_offset,
                span,
            )?;
        }
        self.drain_call_witness_stores(site, callee, arguments, callee_parameter_offset, span)
    }

    /// Check recorded store relations against the already lowered value of `expression`.
    ///
    /// The HIR ID and operand must describe the same expression. No recorded relations is a no-op;
    /// `None` reports a shape-source failure without rollback.
    pub(in crate::lower) fn emit_store_shape_check(
        &mut self,
        expression: radix_hir::HirId,
        value: MirOperand,
        span: Span,
    ) -> Option<()> {
        let relations = self
            .context
            .shapes
            .stores
            .get(&expression)
            .cloned()
            .unwrap_or_default();
        if relations.is_empty() {
            return Some(());
        }
        self.emit_shape_check(
            &relations,
            &[],
            ShapeRelationBoundary::Store,
            &[],
            Some(&(expression.0, value)),
            0,
            span,
        )
    }

    /// Emit this function's entry-boundary shape relations using its MIR parameter locals.
    ///
    /// Empty relations succeed without emission; shape-lowering failures diagnose and return
    /// `None`.
    pub(in crate::lower) fn emit_function_entry_shape_check(&mut self, span: Span) -> Option<()> {
        let relations = self.signature.function_shape_relations.clone();
        self.emit_shape_check(&relations, &[], ShapeRelationBoundary::FunctionEntry, &[], None, 0, span)
    }

    /// Emit return relations relevant to the analyzed `expression` and its lowered `value`.
    ///
    /// Relations tied only to other result expressions are skipped. Parameter sources refer to this
    /// function's locals. An empty retained set succeeds without emission; `None` denotes failure.
    pub(in crate::lower) fn emit_function_return_shape_check(
        &mut self,
        expression: u32,
        value: MirOperand,
        span: Span,
    ) -> Option<()> {
        let relations = self.signature.function_shape_relations.clone();
        let expression_value = (expression, value);
        self.emit_shape_check(
            &relations,
            &[],
            ShapeRelationBoundary::FunctionReturn,
            &[],
            Some(&expression_value),
            0,
            span,
        )
    }

    /// Translate the selected boundary's relations and bindings into one shape-check intrinsic.
    ///
    /// Bindings are lowered before relations so all operand references share one argument vector.
    /// The first retained relation supplies the check span; a bindings-only check uses `span`.
    /// Unavailable or unresolved extents append an unsupported error and return `None`.
    pub(super) fn emit_shape_check(
        &mut self,
        relations: &[ShapeRelation],
        size_bindings: &[RuntimeSizeBinding],
        boundary: ShapeRelationBoundary,
        arguments: &[MirOperand],
        expression_value: Option<&(u32, MirOperand)>,
        callee_parameter_offset: u32,
        span: Span,
    ) -> Option<()> {
        let retained: Vec<_> = relations
            .iter()
            .filter(|relation| relation.boundary == boundary)
            .filter(|relation| {
                boundary != ShapeRelationBoundary::FunctionReturn
                    || expression_value.is_none_or(|(expression, _)| {
                        shape_relation_applies_to_return(self.types, relation, *expression)
                    })
            })
            .copied()
            .collect();
        if retained.is_empty() && size_bindings.is_empty() {
            return Some(());
        }
        let mut check_arguments = arguments.to_vec();
        let mut lowered = Vec::with_capacity(retained.len());
        let mut lowered_bindings = Vec::with_capacity(size_bindings.len());
        for binding in size_bindings {
            // Binding witnesses are already expressed in the caller's scope.
            let result = if boundary == ShapeRelationBoundary::Call && self.scopes.call_witness_substitution.is_some() {
                self.lower_bound_call_witness(
                    binding.witness,
                    &mut check_arguments,
                    expression_value,
                    callee_parameter_offset,
                )
            } else {
                self.lower_shape_expr(
                    binding.witness,
                    &mut check_arguments,
                    expression_value,
                    boundary,
                    callee_parameter_offset,
                )
            };
            let witness = match result {
                Ok(expression) => expression,
                Err(message) => {
                    self.errors.push(MirError::not_yet(binding.span, message));
                    return None;
                }
            };
            lowered_bindings.push(MirShapeBinding { parameter: binding.parameter, witness });
        }
        for relation in &retained {
            let left = match self.lower_shape_expr(
                relation.left,
                &mut check_arguments,
                expression_value,
                boundary,
                callee_parameter_offset,
            ) {
                Ok(expression) => expression,
                Err(message) => {
                    self.errors.push(MirError::not_yet(relation.span, message));
                    return None;
                }
            };
            let right = match self.lower_shape_expr(
                relation.right,
                &mut check_arguments,
                expression_value,
                boundary,
                callee_parameter_offset,
            ) {
                Ok(expression) => expression,
                Err(message) => {
                    self.errors.push(MirError::not_yet(relation.span, message));
                    return None;
                }
            };
            lowered.push(MirShapeRelation { left, right });
        }
        let check_span = retained.first().map_or(span, |relation| relation.span);
        self.runtime_call_to_place(
            None,
            MirIntrinsic::TensorShapeCheck(MirShapeCheck { relations: lowered, size_bindings: lowered_bindings }),
            check_arguments,
            MirType::semantic(self.types.primitive(Primitive::Void)),
            check_span,
        );
        Some(())
    }

    /// Translate a scalar semantic index into an operand-indexed MIR shape expression.
    ///
    /// `arguments` starts with ABI operands (empty outside calls); witness operands are deduplicated
    /// into it. `expression_value` exposes one HIR expression at stores/returns; `None` exposes none.
    /// Call ordinals use `callee_parameter_offset`; other boundaries use formal locals. Known size
    /// parameters without usable witnesses retain `ShapeSize` placeholders for substitution.
    ///
    /// # Errors
    /// Returns text for unresolved/unbound indices, tuple-valued dimensions, zero divisors,
    /// unavailable witnesses, or unaddressable ordinals. Caller diagnoses; appended operands are not
    /// rolled back. Indices must be valid and acyclic in the builder's type table.
    pub(in crate::lower) fn lower_shape_expr(
        &mut self,
        index: IndexId,
        arguments: &mut Vec<MirOperand>,
        expression_value: Option<&(u32, MirOperand)>,
        boundary: ShapeRelationBoundary,
        callee_parameter_offset: u32,
    ) -> Result<MirShapeExpr, String> {
        match self.types.get_index(index).clone() {
            IndexExpr::Literal(value) => Ok(MirShapeExpr::Literal(value)),
            IndexExpr::Runtime(source) => {
                self.lower_runtime_shape_source(source, arguments, expression_value, boundary, callee_parameter_offset)
            }
            IndexExpr::Affine { base, offset } => Ok(MirShapeExpr::Affine {
                base: Box::new(self.lower_shape_expr(
                    base,
                    arguments,
                    expression_value,
                    boundary,
                    callee_parameter_offset,
                )?),
                offset,
            }),
            IndexExpr::Divide { numerator, divisor } if divisor != 0 => Ok(MirShapeExpr::Divide {
                numerator: Box::new(self.lower_shape_expr(
                    numerator,
                    arguments,
                    expression_value,
                    boundary,
                    callee_parameter_offset,
                )?),
                divisor,
            }),
            IndexExpr::Divide { .. } => Err("runtime shape division has a zero divisor".to_owned()),
            IndexExpr::Scale { .. } | IndexExpr::Add { .. } | IndexExpr::Subtract { .. } => {
                match radix_types::evaluate_index_dimension(index, self.types) {
                    Ok(Some(value)) => Ok(MirShapeExpr::Literal(value)),
                    _ => Err("runtime shape check does not support symbolic binary arithmetic yet".to_owned()),
                }
            }
            IndexExpr::Param(symbol) => {
                if let Some(substitution) = self.scopes.call_witness_substitution {
                    return self.lower_call_scope_size_param(symbol, index, arguments, expression_value, substitution);
                }
                if let Some(source) = self.size_param_source(symbol) {
                    return self.lower_shape_expr(
                        source,
                        arguments,
                        expression_value,
                        boundary,
                        callee_parameter_offset,
                    );
                }

                let known_size_parameter = self
                    .signature
                    .size_params
                    .iter()
                    .any(|(_, name)| *name == symbol);
                if !known_size_parameter
                    && !self
                        .context
                        .interner
                        .is_some_and(|interner| radix_types::parse_assoc_size(interner.resolve(symbol)).is_some())
                {
                    return Err("runtime shape relation retains an unbound generic dimension".to_owned());
                }

                // An affine parameter cannot be recovered by simply reading a formal tensor axis.
                // Keep the placeholder until instantiation substitutes the actual size argument.
                let argument = self.shape_size_placeholder_argument(index, arguments)?;
                Ok(MirShapeExpr::ScalarArgument { argument })
            }
            IndexExpr::LengthRange { .. } => Err("bounded shape dimension has no runtime witness".to_owned()),
            IndexExpr::Tuple(_) => Err("runtime shape relation expected a scalar dimension".to_owned()),
            IndexExpr::Infer(_) | IndexExpr::Unspecified => {
                Err("runtime shape relation retains an unresolved dimension".to_owned())
            }
        }
    }

    /// Resolve callee-owned terms first; terms not in the callee row belong to the caller.
    fn lower_call_scope_size_param(
        &mut self,
        symbol: Symbol,
        index: IndexId,
        arguments: &mut Vec<MirOperand>,
        expression_value: Option<&(u32, MirOperand)>,
        substitution: CallWitnessSubstitution,
    ) -> Result<MirShapeExpr, String> {
        let is_callee_param = self
            .call_resolved_generic_row(substitution.callee, substitution.site)
            .is_some_and(|row| {
                row.bindings.iter().any(|binding| {
                    binding.name == symbol && matches!(binding.witness, radix_types::GenericWitness::Size(_))
                })
            });
        if is_callee_param {
            match self.call_witness_for_symbol(symbol, index, substitution.site, substitution.callee)? {
                radix_types::GenericWitness::Size(witness) => {
                    self.lower_bound_call_witness(witness, arguments, expression_value, substitution.parameter_offset)
                }
                radix_types::GenericWitness::Type(_) => Err("runtime witness store names a type parameter".to_owned()),
                radix_types::GenericWitness::Policy(_) => {
                    Err("runtime witness store names a policy parameter".to_owned())
                }
            }
        } else {
            self.lower_bound_call_witness(index, arguments, expression_value, substitution.parameter_offset)
        }
    }

    /// A call binding is in caller scope. Never substitute its parameters through the callee row
    /// again, even when caller and callee use the same spelling.
    pub(super) fn lower_bound_call_witness(
        &mut self,
        index: IndexId,
        arguments: &mut Vec<MirOperand>,
        expression_value: Option<&(u32, MirOperand)>,
        offset: u32,
    ) -> Result<MirShapeExpr, String> {
        match self.types.get_index(index).clone() {
            IndexExpr::Affine { base, offset: delta } => Ok(MirShapeExpr::Affine {
                base: Box::new(self.lower_bound_call_witness(base, arguments, expression_value, offset)?),
                offset: delta,
            }),
            IndexExpr::Divide { numerator, divisor } if divisor != 0 => Ok(MirShapeExpr::Divide {
                numerator: Box::new(self.lower_bound_call_witness(numerator, arguments, expression_value, offset)?),
                divisor,
            }),
            IndexExpr::Param(_) => {
                let saved = self.scopes.call_witness_substitution.take();
                let result = self.lower_shape_expr(
                    index,
                    arguments,
                    expression_value,
                    ShapeRelationBoundary::FunctionEntry,
                    offset,
                );
                self.scopes.call_witness_substitution = saved;
                result
            }
            _ => self.lower_shape_expr(index, arguments, expression_value, ShapeRelationBoundary::Call, offset),
        }
    }

    /// Append the deduplicated `ShapeSize` placeholder operand for a witnessed size term.
    ///
    /// Instantiation substitutes the actual size argument for the placeholder.
    fn shape_size_placeholder_argument(
        &mut self,
        index: IndexId,
        arguments: &mut Vec<MirOperand>,
    ) -> Result<u32, String> {
        let operand = MirOperand::Constant(MirConstant::ShapeSize { shape: index, axis: None });
        if let Some(position) = arguments.iter().position(|existing| existing == &operand) {
            return u32::try_from(position).map_err(|_| "runtime shape check has too many operands".to_owned());
        }
        let position =
            u32::try_from(arguments.len()).map_err(|_| "runtime shape check has too many operands".to_owned())?;
        arguments.push(operand);
        Ok(position)
    }

    /// Map call/formal parameter extents to operands before resolving lexical/expression sources.
    ///
    /// The same semantic ordinal names a call argument at `Call`, but a local parameter elsewhere.
    /// Both implicit-receiver offsets and operand bounds are checked before constructing a
    /// reference.
    pub(super) fn lower_runtime_shape_source(
        &mut self,
        source: RuntimeExtentId,
        arguments: &mut Vec<MirOperand>,
        expression_value: Option<&(u32, MirOperand)>,
        boundary: ShapeRelationBoundary,
        callee_parameter_offset: u32,
    ) -> Result<MirShapeExpr, String> {
        let formal_operand = |this: &Self, parameter: u32| -> Result<MirOperand, String> {
            let ordinal = parameter
                .checked_add(this.signature.formal_parameter_offset)
                .ok_or_else(|| "runtime shape formal parameter ordinal overflow".to_owned())?;
            let param = this
                .storage
                .params
                .get(
                    usize::try_from(ordinal)
                        .map_err(|_| "runtime shape formal ordinal is not addressable".to_owned())?,
                )
                .ok_or_else(|| "runtime shape formal parameter is out of range".to_owned())?;
            Ok(MirOperand::Place(MirPlace::local(param.local)))
        };
        let call_operand = |arguments: &[MirOperand], parameter: u32| -> Result<u32, String> {
            let ordinal = parameter
                .checked_add(callee_parameter_offset)
                .ok_or_else(|| "runtime shape call argument ordinal overflow".to_owned())?;
            if usize::try_from(ordinal).map_or(true, |index| index >= arguments.len()) {
                return Err("runtime shape call argument is out of range".to_owned());
            }
            Ok(ordinal)
        };
        let parameter_shape = |this: &Self,
                               arguments: &mut Vec<MirOperand>,
                               parameter: u32,
                               axis: Option<(Vec<Symbol>, u32)>|
         -> Result<MirShapeExpr, String> {
            if boundary == ShapeRelationBoundary::Call {
                let argument = call_operand(arguments, parameter)?;
                return Ok(match axis {
                    Some((fields, axis)) => MirShapeExpr::TensorFieldAxis { argument, fields, axis },
                    None => MirShapeExpr::ScalarArgument { argument },
                });
            }
            let argument = append_runtime_shape_argument(arguments, formal_operand(this, parameter)?)?;
            Ok(match axis {
                Some((fields, axis)) => MirShapeExpr::TensorFieldAxis { argument, fields, axis },
                None => MirShapeExpr::ScalarArgument { argument },
            })
        };
        match source {
            RuntimeExtentId::CallArgumentAxis { argument, axis } => {
                let argument = if boundary == ShapeRelationBoundary::Call {
                    argument
                        .checked_add(callee_parameter_offset)
                        .ok_or_else(|| "runtime shape call-argument ordinal overflow".to_owned())?
                } else {
                    argument
                };
                if usize::try_from(argument).map_or(true, |index| index >= arguments.len()) {
                    return Err("runtime shape call-argument axis is out of range".to_owned());
                }
                Ok(MirShapeExpr::TensorAxis { argument, axis })
            }
            RuntimeExtentId::CallArgumentElementAxis { argument, axis } => {
                if boundary != ShapeRelationBoundary::Call {
                    return Err("runtime shape call-argument element axis appeared outside a call".to_owned());
                }
                let argument = argument
                    .checked_add(callee_parameter_offset)
                    .ok_or_else(|| "runtime shape call-argument ordinal overflow".to_owned())?;
                let list = usize::try_from(argument)
                    .ok()
                    .and_then(|index| arguments.get(index))
                    .cloned()
                    .ok_or_else(|| "runtime shape call-argument element axis is out of range".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, first_element_operand(list)?)?;
                Ok(MirShapeExpr::TensorAxis { argument, axis })
            }
            RuntimeExtentId::CallArgumentFieldAxis { argument, fields, axis } => {
                let argument = if boundary == ShapeRelationBoundary::Call {
                    argument
                        .checked_add(callee_parameter_offset)
                        .ok_or_else(|| "runtime shape call-argument ordinal overflow".to_owned())?
                } else {
                    argument
                };
                if usize::try_from(argument).map_or(true, |index| index >= arguments.len()) {
                    return Err("runtime shape call-argument field axis is out of range".to_owned());
                }
                Ok(MirShapeExpr::TensorFieldAxis { argument, fields, axis })
            }
            RuntimeExtentId::ScalarParameter { parameter }
                if boundary != ShapeRelationBoundary::Call
                    && self
                        .signature
                        .hidden_size_start
                        .is_some_and(|start| parameter >= start) =>
            {
                let operand = self
                    .storage
                    .params
                    .get(parameter as usize)
                    .map(|param| MirOperand::Place(MirPlace::local(param.local)))
                    .ok_or_else(|| "runtime shape hidden size parameter is out of range".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::ScalarArgument { argument })
            }
            RuntimeExtentId::ScalarParameter { parameter } => parameter_shape(self, arguments, parameter, None),
            RuntimeExtentId::FunctionParameterAxis { parameter, axis } => {
                if boundary == ShapeRelationBoundary::Call {
                    let argument = call_operand(arguments, parameter)?;
                    Ok(MirShapeExpr::TensorAxis { argument, axis })
                } else {
                    let argument = append_runtime_shape_argument(arguments, formal_operand(self, parameter)?)?;
                    Ok(MirShapeExpr::TensorAxis { argument, axis })
                }
            }
            RuntimeExtentId::FunctionParameterFieldAxis { parameter, fields, axis } => {
                parameter_shape(self, arguments, parameter, Some((fields, axis)))
            }
            RuntimeExtentId::FunctionParameterElementAxis { parameter, axis } => {
                // The carrier is the list's first element, read as an indexed place operand; an
                // empty list fails that read like any other out-of-range index.
                let list = if boundary == ShapeRelationBoundary::Call {
                    let ordinal = call_operand(arguments, parameter)?;
                    arguments
                        .get(
                            usize::try_from(ordinal)
                                .map_err(|_| "runtime shape call argument is out of range".to_owned())?,
                        )
                        .cloned()
                        .ok_or_else(|| "runtime shape call argument is out of range".to_owned())?
                } else {
                    formal_operand(self, parameter)?
                };
                let argument = append_runtime_shape_argument(arguments, first_element_operand(list)?)?;
                Ok(MirShapeExpr::TensorAxis { argument, axis })
            }
            other => self.lower_runtime_shape_leaf_source(other, arguments, expression_value),
        }
    }

    /// Resolve lexical/captured bindings or the one exposed expression to shape operands.
    ///
    /// Captured projections take precedence over locals. Appends deduplicated operands; returns an
    /// error for unavailable sources or families owned by the parameter dispatcher.
    pub(super) fn lower_runtime_shape_leaf_source(
        &self,
        source: RuntimeExtentId,
        arguments: &mut Vec<MirOperand>,
        expression_value: Option<&(u32, MirOperand)>,
    ) -> Result<MirShapeExpr, String> {
        match source {
            RuntimeExtentId::ScalarBinding(binding) => {
                let operand = self
                    .runtime_shape_binding_operand(binding)
                    .ok_or_else(|| "runtime scalar extent binding is unavailable in MIR".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::ScalarArgument { argument })
            }
            RuntimeExtentId::TensorBindingAxis { binding, axis } => {
                let operand = self
                    .runtime_shape_binding_operand(binding)
                    .ok_or_else(|| "runtime tensor extent binding is unavailable in MIR".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::TensorAxis { argument, axis })
            }
            RuntimeExtentId::TensorBindingElementAxis { binding, axis } => {
                let list = self
                    .runtime_shape_binding_operand(binding)
                    .ok_or_else(|| "runtime list extent binding is unavailable in MIR".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, first_element_operand(list)?)?;
                Ok(MirShapeExpr::TensorAxis { argument, axis })
            }
            RuntimeExtentId::TensorFieldAxis { binding, fields, axis } => {
                let operand = self
                    .runtime_shape_binding_operand(binding)
                    .ok_or_else(|| "runtime tensor-field extent binding is unavailable in MIR".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::TensorFieldAxis { argument, fields, axis })
            }
            RuntimeExtentId::ScalarExpression { expression } => {
                let operand = expression_value
                    .filter(|(available, _)| *available == expression)
                    .map(|(_, operand)| operand.clone())
                    .ok_or_else(|| "runtime scalar expression source is unavailable at this boundary".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::ScalarArgument { argument })
            }
            RuntimeExtentId::ExpressionAxis { expression, axis } => {
                let operand = expression_value
                    .filter(|(available, _)| *available == expression)
                    .map(|(_, operand)| operand.clone())
                    .ok_or_else(|| "runtime shape expression source is unavailable at this boundary".to_owned())?;
                let argument = append_runtime_shape_argument(arguments, operand.clone())?;
                if let Some((fields, field_axis)) = self.expression_tensor_field_axis(&operand, axis) {
                    Ok(MirShapeExpr::TensorFieldAxis { argument, fields, axis: field_axis })
                } else {
                    Ok(MirShapeExpr::TensorAxis { argument, axis })
                }
            }
            RuntimeExtentId::ExpressionFieldAxis { expression, fields, axis } => {
                let operand = expression_value
                    .filter(|(available, _)| *available == expression)
                    .map(|(_, operand)| operand.clone())
                    .ok_or_else(|| {
                        "runtime tensor-field expression source is unavailable at this boundary".to_owned()
                    })?;
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::TensorFieldAxis { argument, fields, axis })
            }
            _ => Err("runtime shape relation reached an unexpected extent source".to_owned()),
        }
    }

    /// Resolve a generic class value's tensor-field axis when an expression-level shape source
    /// points at the class value itself. Type checking records the expression root; its applied
    /// size argument identifies the tensor field that physically carries that axis.
    fn expression_tensor_field_axis(&self, operand: &MirOperand, axis: u32) -> Option<(Vec<Symbol>, u32)> {
        let MirOperand::Temp(temp) = operand else {
            return None;
        };
        let value_ty = self
            .temps
            .get(usize::try_from(temp.0).ok()?)?
            .ty
            .semantic_id();
        let Type::Applied(base, args) = self.types.get(value_ty) else {
            return None;
        };
        let Type::Struct(def_id) = self.types.get(*base) else {
            return None;
        };
        let params = self
            .context
            .frozen
            .dispatch
            .struct_type_params
            .get(def_id)?;
        let fields = self.context.body_tables.struct_field_types.get(def_id)?;
        let mut candidates = Vec::new();
        for (parameter, argument) in params.iter().zip(args) {
            if !matches!(argument, AppliedArg::Size(_)) {
                continue;
            }
            for (field, field_ty) in fields {
                if tensor_field_axis_parameter(self.types, field_ty.semantic_id(), axis) == Some(*parameter) {
                    candidates.push(*field);
                }
            }
        }
        (candidates.len() == 1).then(|| (vec![candidates[0]], axis))
    }

    /// Read the captured place, otherwise the lexical local, named by a shape binding.
    ///
    /// `None` means this builder cannot provide the binding; no expression is re-evaluated.
    pub(super) fn runtime_shape_binding_operand(&self, binding: DefId) -> Option<MirOperand> {
        if let Some(place) = self.closures.captured_bindings.get(&binding) {
            Some(MirOperand::Place(place.clone()))
        } else {
            self.bindings
                .get(&binding)
                .map(|binding| MirOperand::Place(MirPlace::local(binding.local)))
        }
    }
}

/// Name of the generic size parameter carried by one axis of a tensor field.
fn tensor_field_axis_parameter(types: &TypeTable, mut ty: TypeId, axis: u32) -> Option<Symbol> {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(_, shape) => {
                let index = match types.get_index(*shape) {
                    IndexExpr::Tuple(members) => *members.get(usize::try_from(axis).ok()?)?,
                    _ if axis == 0 => *shape,
                    _ => return None,
                };
                return match types.get_index(index) {
                    IndexExpr::Param(parameter) => Some(*parameter),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
}

/// The first element of a list operand, as an indexed place read. Only a place can be indexed;
/// reading it out of an empty list fails as any other out-of-range index does.
fn first_element_operand(list: MirOperand) -> Result<MirOperand, String> {
    let MirOperand::Place(mut place) = list else {
        return Err("runtime shape element-axis source is not a list place".to_owned());
    };
    place
        .projections
        .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
    Ok(MirOperand::Place(place))
}

#[cfg(test)]
#[path = "shape_field_axis_test.rs"]
mod shape_field_axis_test;
