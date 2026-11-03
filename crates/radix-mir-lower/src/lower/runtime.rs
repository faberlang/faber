//! Analyzed HIR calls, runtime intrinsics, and their supporting MIR control flow.
//!
//! Owns calls, shaped arithmetic, diagnostics, formatting, conversions, conversations, and checked
//! helpers. Expression dispatch lives in `expr.rs`, aggregates in `aggregate.rs`, registered rows
//! in `conversio_route.rs`, and list loops in `collection_higher_order.rs`.
//!
//! Entry requires analyzed HIR with matching type/symbol arenas and context facts for signatures,
//! imports, methods, tensor policies, and shape obligations. Operands must be available at the
//! current frontier; receiver offsets map source parameters to ABI operands. Emission extends
//! function-local storage/CFG and cached synthetic functions. Custom tensor policies enqueue
//! fixups in the shared mutex-protected pending table. Conversion defaults evaluate in the caller
//! and cross helper boundaries as parameters, never as references to caller-local storage.
//!
//! Calls yield temps or unit for canonical `vacuum`; failable calls construct `TryCall` edges.
//! Generic `ShapeSize` terms await finalization in `lower.rs` and `monomorphize.rs`.
//! `lower_analyzed_unit` validates completed MIR before publication; emission here is not proof.
//!
//! Missing facts and unsupported forms append `MirError`; partial state is not rolled back or
//! published on error. `None` can also mean divergence or a probe's no-match result. Arena IDs
//! and acyclic type/index graphs are trusted. Emitted I/O, diagnostics, and panics are data only:
//! lowering neither reads files nor launches processes nor executes runtime effects.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirCallArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_mir::lane_op::stored_lane;
use radix_semantic::IndexExpr;
use radix_semantic::lista_tensor_conversio::{
    ListaToTensorShape, analyze_rectangular_lista_literal, lista_numerus_type, padded_literal_facts,
    resolve_bounded_lista_padded_shape, resolve_lista_to_tensor_shape, validate_lista_to_tensor_source,
};

/// Whether a shape relation belongs to the return expression identified by `expression`.
///
/// The number is the analyzed `HirId.0`, not a MIR value ID. Both relation indices must belong
/// to `types`. A relation is retained if either side mentions this expression, or neither side
/// mentions any expression source. A relation mentioning only other expressions is excluded.
/// Affine bases, division numerators, and tuples are searched recursively; the boundary tag is
/// not checked here. This is a relevance filter, not a proof that either extent is available.
///
/// # Panics
/// Panics on an out-of-range index in `types`; cyclic index graphs are not supported.
pub fn shape_relation_applies_to_return(types: &TypeTable, relation: &ShapeRelation, expression: u32) -> bool {
    /// Search only expression-backed runtime extents, including those nested in index arithmetic.
    fn mentions_expression(types: &TypeTable, index: IndexId, expression: u32) -> bool {
        match types.get_index(index) {
            IndexExpr::Runtime(
                RuntimeExtentId::ScalarExpression { expression: source }
                | RuntimeExtentId::ExpressionAxis { expression: source, .. }
                | RuntimeExtentId::ExpressionFieldAxis { expression: source, .. },
            ) => *source == expression,
            IndexExpr::Affine { base, .. } => mentions_expression(types, *base, expression),
            IndexExpr::Divide { numerator, .. } => mentions_expression(types, *numerator, expression),
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| mentions_expression(types, *dimension, expression)),
            _ => false,
        }
    }

    /// Distinguish universally applicable relations from ones tied to another return expression.
    fn has_expression_source(types: &TypeTable, index: IndexId) -> bool {
        match types.get_index(index) {
            IndexExpr::Runtime(
                RuntimeExtentId::ScalarExpression { .. }
                | RuntimeExtentId::ExpressionAxis { .. }
                | RuntimeExtentId::ExpressionFieldAxis { .. },
            ) => true,
            IndexExpr::Affine { base, .. } => has_expression_source(types, *base),
            IndexExpr::Divide { numerator, .. } => has_expression_source(types, *numerator),
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| has_expression_source(types, *dimension)),
            _ => false,
        }
    }

    mentions_expression(types, relation.left, expression)
        || mentions_expression(types, relation.right, expression)
        || (!has_expression_source(types, relation.left) && !has_expression_source(types, relation.right))
}

/// Per-builder cache identity for a synthetic helper's body and signature.
///
/// Types and symbols use the lowering arenas; context and device role are fixed within the cache.
/// Equal keys reuse a function ID, including the first site's span, rather than cloning a helper.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum SyntheticHelperKey {
    /// Strict positional or keyed lookup guarded before reading.
    CheckedAt {
        /// True for map/ledger membership; false for a numeric bounds check.
        keyed: bool,
        /// Receiver, then index/key type in ABI order.
        params: [MirType; 2],
        /// Strict element type returned on success.
        return_ty: MirType,
        /// Alternate-exit payload type, currently text.
        error_ty: MirType,
    },
    /// Tensor/matrix access guarded by rank and per-axis checks.
    CheckedTensor {
        /// `TensorGet` or `TensorSet`.
        op: MirCollectionOp,
        /// Receiver, coordinate list, then value type for stores only.
        params: Vec<MirType>,
        /// Read result, or vacuum for a store.
        return_ty: MirType,
        /// Invalid-index error type.
        error_ty: MirType,
    },
    /// Runtime conversion isolated behind a function error channel.
    Conversio {
        /// ABI types: source, optional runtime shape, then flattened declared defaults; not empty.
        params: Vec<MirType>,
        /// Semantic conversion target, distinct from a nullable result carrier.
        target: TypeId,
        /// Interned conversion modifiers in authored order; empty means none.
        conversion_params: Vec<Symbol>,
        /// Ordered struct IDs and field name/type pairs; empty means no declared defaults.
        /// Values are call arguments, not part of cache identity.
        struct_defaults: Vec<(DefId, Vec<(Symbol, MirType)>)>,
        /// Analyzed success carrier, which may be nullable rather than identical to `target`.
        return_ty: MirType,
        /// Helper's failure payload type.
        error_ty: MirType,
    },
    /// Fixed-capacity append whose intrinsic failure crosses an error channel.
    BoundedAppend {
        /// Access-peeled receiver type; the parameter is a mutable borrow.
        receiver_ty: MirType,
        /// Owned appended value's type.
        item_ty: MirType,
        /// Vacuum success result.
        return_ty: MirType,
        /// Capacity-failure payload type.
        error_ty: MirType,
    },
    /// Append/removal that checks a live-length limit before mutation.
    RangedList {
        /// `Append`, `RemoveFirst`, or `RemoveLast`.
        op: MirCollectionOp,
        /// Access-peeled list type, borrowed mutably.
        receiver_ty: MirType,
        /// Appended item type; `None` for removals with no item parameter.
        item_ty: Option<MirType>,
        /// Maximum for append, minimum for removal, measured in elements.
        limit: u64,
        /// Vacuum for append; the analyzed removal carrier otherwise.
        return_ty: MirType,
        /// Length-violation payload type.
        error_ty: MirType,
    },
    /// Unpadded flat-list tensor construction with a recoverable count check.
    TensorFromFlat {
        /// Flat element-list parameter type.
        flat_ty: MirType,
        /// Integer-list shape parameter type.
        shape_ty: MirType,
        /// Constructed tensor type.
        return_ty: MirType,
        /// Count-mismatch payload type.
        error_ty: MirType,
    },
    /// Slice/prefix whose bounds are checked before a trimming runtime op.
    CheckedTrim {
        /// `Slice` or `Take`.
        op: MirCollectionOp,
        /// Receiver and bounds: three types for slice, two for prefix.
        params: Vec<MirType>,
        /// Trimmed collection result type.
        return_ty: MirType,
        /// Formatted bounds-failure payload type.
        error_ty: MirType,
    },
}

/// Call-deferral heuristic for conversion fallbacks, not a general effect analysis.
/// Other forms do not set the flag, though their children are visited.
fn recovery_contains_call(recovery: &HirExpression) -> bool {
    // Keep walking nested expressions, including arguments and closure bodies.
    struct CallScan {
        // Sticky once any explicit call form is visited.
        found: bool,
    }
    impl HirVisitor for CallScan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)) {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = CallScan { found: false };
    scan.visit_expr(recovery);
    scan.found
}

/// Already evaluated operands and the selected handler for a runtime conversion helper.
struct HandledConversio<'a> {
    /// Source operand, lowered before any helper call.
    source: MirOperand,
    /// Byte-to-tensor shape and its type; `None` omits the second operand/parameter.
    shape: Option<(MirOperand, MirType)>,
    /// Operand type after access peeling or literal materialization.
    source_ty: MirType,
    /// Target in the builder's semantic arena.
    target: TypeId,
    /// Interned conversion modifiers; empty means none.
    params: &'a [Symbol],
    /// Analyzed success carrier for the call destination.
    return_ty: MirType,
    /// Caller-evaluated field defaults; empty means none. Remapped to helper parameters on emission.
    struct_defaults: Vec<MirStructFieldDefaults>,
    /// Selected handler's error type, destination, and continuation; used without trap selection.
    handler: HandlerContext,
    /// Source conversion span used for generated MIR.
    span: Span,
}

impl FunctionBuilder<'_> {
    /// Emit call-boundary obligations and runtime size bindings recorded for `site`.
    ///
    /// `arguments` are already lowered in ABI order; `callee_parameter_offset` skips an implicit
    /// receiver when mapping source parameter ordinals. Missing tables or empty obligations emit
    /// nothing. Returns `None` after an unsupported shape source is diagnosed; success may emit a
    /// `TensorShapeCheck` even when only size bindings, and no relations, remain.
    pub(super) fn emit_call_shape_check(
        &mut self,
        site: radix_hir::HirId,
        arguments: &[MirOperand],
        callee_parameter_offset: u32,
        span: Span,
    ) -> Option<()> {
        let Some(relations) = self.context.shape_calls.get(&site).cloned() else {
            let bindings = self
                .context
                .call_size_bindings
                .get(&site)
                .cloned()
                .unwrap_or_default();
            if bindings.is_empty() {
                return Some(());
            }
            return self.emit_shape_check(
                &[],
                &bindings,
                ShapeRelationBoundary::Call,
                arguments,
                None,
                callee_parameter_offset,
                span,
            );
        };
        let bindings = self
            .context
            .call_size_bindings
            .get(&site)
            .cloned()
            .unwrap_or_default();
        self.emit_shape_check(
            &relations,
            &bindings,
            ShapeRelationBoundary::Call,
            arguments,
            None,
            callee_parameter_offset,
            span,
        )
    }

    /// Check recorded store relations against the already lowered value of `expression`.
    ///
    /// The HIR ID and operand must describe the same expression. No recorded relations is a no-op;
    /// `None` reports a shape-source failure without rollback.
    pub(super) fn emit_store_shape_check(
        &mut self,
        expression: radix_hir::HirId,
        value: MirOperand,
        span: Span,
    ) -> Option<()> {
        let relations = self
            .context
            .shape_stores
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
    pub(super) fn emit_function_entry_shape_check(&mut self, span: Span) -> Option<()> {
        let relations = self.function_shape_relations.clone();
        self.emit_shape_check(&relations, &[], ShapeRelationBoundary::FunctionEntry, &[], None, 0, span)
    }

    /// Emit return relations relevant to the analyzed `expression` and its lowered `value`.
    ///
    /// Relations tied only to other result expressions are skipped. Parameter sources refer to this
    /// function's locals. An empty retained set succeeds without emission; `None` denotes failure.
    pub(super) fn emit_function_return_shape_check(
        &mut self,
        expression: u32,
        value: MirOperand,
        span: Span,
    ) -> Option<()> {
        let relations = self.function_shape_relations.clone();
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
    fn emit_shape_check(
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
            let witness = match self.lower_shape_expr(
                binding.witness,
                &mut check_arguments,
                expression_value,
                boundary,
                callee_parameter_offset,
            ) {
                Ok(expression) => expression,
                Err(message) => {
                    self.errors
                        .push(MirError::unsupported(binding.span, message));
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
                    self.errors
                        .push(MirError::unsupported(relation.span, message));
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
                    self.errors
                        .push(MirError::unsupported(relation.span, message));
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
            MirType::semantic(self.types.primitive(Primitive::Vacuum)),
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
    pub(super) fn lower_shape_expr(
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
            IndexExpr::Param(symbol) => {
                if let Some(source) = self.size_param_source(symbol) {
                    return self.lower_shape_expr(
                        source,
                        arguments,
                        expression_value,
                        boundary,
                        callee_parameter_offset,
                    );
                }

                let known_size_parameter = self.size_params.iter().any(|(_, name)| *name == symbol);
                if !known_size_parameter {
                    return Err("runtime shape relation retains an unbound generic dimension".to_owned());
                }

                // An affine parameter cannot be recovered by simply reading a formal tensor axis.
                // Keep the placeholder until instantiation substitutes the actual size argument.
                let operand = MirOperand::Constant(MirConstant::ShapeSize { shape: index, axis: None });
                let argument = if let Some(position) = arguments.iter().position(|existing| existing == &operand) {
                    u32::try_from(position).map_err(|_| "runtime shape check has too many operands".to_owned())?
                } else {
                    let position = u32::try_from(arguments.len())
                        .map_err(|_| "runtime shape check has too many operands".to_owned())?;
                    arguments.push(operand);
                    position
                };
                Ok(MirShapeExpr::ScalarArgument { argument })
            }
            IndexExpr::Tuple(_) => Err("runtime shape relation expected a scalar dimension".to_owned()),
            IndexExpr::Infer(_) | IndexExpr::Unspecified => {
                Err("runtime shape relation retains an unresolved dimension".to_owned())
            }
        }
    }

    /// Map call/formal parameter extents to operands before resolving lexical/expression sources.
    ///
    /// The same semantic ordinal names a call argument at `Call`, but a local parameter elsewhere.
    /// Both implicit-receiver offsets and operand bounds are checked before constructing a
    /// reference.
    fn lower_runtime_shape_source(
        &mut self,
        source: RuntimeExtentId,
        arguments: &mut Vec<MirOperand>,
        expression_value: Option<&(u32, MirOperand)>,
        boundary: ShapeRelationBoundary,
        callee_parameter_offset: u32,
    ) -> Result<MirShapeExpr, String> {
        let formal_operand = |this: &Self, parameter: u32| -> Result<MirOperand, String> {
            let ordinal = parameter
                .checked_add(this.formal_parameter_offset)
                .ok_or_else(|| "runtime shape formal parameter ordinal overflow".to_owned())?;
            let param = this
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
            other => self.lower_runtime_shape_leaf_source(other, arguments, expression_value),
        }
    }

    /// Resolve lexical/captured bindings or the one exposed expression to shape operands.
    ///
    /// Captured projections take precedence over locals. Appends deduplicated operands; returns an
    /// error for unavailable sources or families owned by the parameter dispatcher.
    fn lower_runtime_shape_leaf_source(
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
                let argument = append_runtime_shape_argument(arguments, operand)?;
                Ok(MirShapeExpr::TensorAxis { argument, axis })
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

    /// Read the captured place, otherwise the lexical local, named by a shape binding.
    ///
    /// `None` means this builder cannot provide the binding; no expression is re-evaluated.
    fn runtime_shape_binding_operand(&self, binding: DefId) -> Option<MirOperand> {
        if let Some(place) = self.captured_bindings.get(&binding) {
            Some(MirOperand::Place(place.clone()))
        } else {
            self.bindings
                .get(&binding)
                .map(|binding| MirOperand::Place(MirPlace::local(binding.local)))
        }
    }

    /// Lower argument expressions in order, preserving contextual scalar constant types.
    ///
    /// Caller selects positions; names/spread/access flags are ignored. Empty input yields an empty
    /// vector; failed/divergent children return `None`, retaining earlier emission.
    pub(super) fn lower_hir_call_args(&mut self, args: &[HirCallArg]) -> Option<Vec<MirOperand>> {
        let mut lowered = Vec::with_capacity(args.len());
        for arg in args {
            lowered.push(self.lower_call_arg_value(&arg.expr)?);
        }
        Some(lowered)
    }

    /// Resolve a method call and write back nullable receiver assertions only for registry mutations.
    ///
    /// Requires analyzed receiver/result types and canonical symbols. The inner dispatcher selects
    /// definition, bound, union, provider, callable-field, or intrinsic routes. `conversion` is the
    /// optional error row for definition/value calls. Other assertions are discarded; `None` means
    /// no value, and unsupported methods diagnose.
    pub(super) fn lower_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mark = self.asserted_receivers.len();
        let result = self.lower_method_call_on_receiver(receiver, method, generic_args, args, conversion, expr);
        if self.method_writes_receiver(receiver, method, args.len()) {
            self.store_back_asserted_receivers(mark, expr.span);
        } else {
            self.asserted_receivers.truncate(mark);
        }
        result
    }

    /// Use the source module's canonical name when an imported Norma namespace is aliased.
    ///
    /// Namespace imports such as `import from "norma:sink" snk` bind `snk` locally, but
    /// provider method identities belong to the source module (`sink`), not the local binding.
    /// Other provider paths retain their explicitly imported item name.
    fn imported_method_provider_item(&self, provider: &ProviderImport) -> Symbol {
        let Some(interner) = self.context.interner else {
            return provider.item;
        };
        let Some(path) = provider.module.last().map(|path| interner.resolve(*path)) else {
            return provider.item;
        };
        let Some(module_name) = path.strip_prefix("norma:").filter(|name| !name.is_empty()) else {
            return provider.item;
        };
        let Some(source_name) = module_name.rsplit(':').next() else {
            return provider.item;
        };
        if interner.resolve(provider.item) == source_name {
            provider.item
        } else {
            interner.lookup(source_name).unwrap_or(provider.item)
        }
    }

    /// Use the intrinsic registry's mutation flag to decide whether asserted receivers need
    /// write-back.
    ///
    /// Missing receiver type, interner, or matching row is treated as non-mutating.
    fn method_writes_receiver(&self, receiver: &HirExpression, method: Symbol, arg_count: usize) -> bool {
        let (Some(ty), Some(name)) = (receiver.ty, self.resolve_method_name(method)) else {
            return false;
        };
        let payload = self.types.get(self.method_receiver_payload_id(ty));
        radix_intrinsics::lookup_method_for_type(payload, name, arg_count)
            .is_some_and(radix_intrinsics::is_mutating_receiver)
    }

    /// Try semantic method targets before spelling-based intrinsics and collection fallback.
    ///
    /// Receiver-first definition/provider calls use parameter offset one for shape checks;
    /// namespace provider calls use zero. Specialized vector/matrix, conversation, and higher-order
    /// routes must run before generic collection dispatch, which cannot encode their CFG or lane
    /// work.
    fn lower_method_call_on_receiver(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let Some(target) = self.genus_method_target(receiver, method) {
            let mut lowered_args = Vec::with_capacity(args.len() + 1);
            lowered_args.push(self.lower_expr_value(receiver)?);
            lowered_args.extend(self.lower_hir_call_args(args)?);
            return self.lower_definition_call(target.def_id, Vec::new(), lowered_args, conversion, 1, expr);
        }
        if let Some(result) = self.lower_union_method_call(receiver, method, args, conversion, expr) {
            return result.ok();
        }
        if let Some(target) = self.bound_method_target(receiver, method) {
            // The receiver type is a witness: monomorphization retargets this contract method.
            let receiver_ty = MirType::semantic(receiver.ty?);
            let mut lowered_args = Vec::with_capacity(args.len() + 1);
            lowered_args.push(self.lower_expr_value(receiver)?);
            lowered_args.extend(self.lower_hir_call_args(args)?);
            return self.lower_definition_call(target, vec![receiver_ty], lowered_args, conversion, 1, expr);
        }

        let imported_method_target = receiver.ty.and_then(|receiver_ty| {
            let def_id = self.method_receiver_struct_def(receiver_ty)?;
            self.context
                .imported_method_providers
                .get(&(def_id, method))
                .cloned()
        });
        if let Some(target) = imported_method_target {
            let mut lowered_args = Vec::with_capacity(args.len() + 1);
            lowered_args.push(self.lower_expr_value(receiver)?);
            lowered_args.extend(self.lower_hir_call_args(args)?);
            self.emit_call_shape_check(expr.id, &lowered_args, 1, expr.span)?;
            let ty = self.expr_ty(expr)?;
            let provider_item = self.imported_method_provider_item(&target.provider);
            let mut module = target.provider.module;
            module.push(provider_item);
            return Some(self.runtime_call_value(
                MirIntrinsic::Provider(MirProvider { kind: target.provider.kind, module, name: target.canonical_name }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        if let HirExpressionKind::Path(def_id) = receiver.kind
            && let Some(import) = self.context.provider_imports.get(&def_id).cloned()
        {
            // A resolved source-module export is a definition call, not a host provider ABI call.
            if let Some(verb_def) = import
                .file_interface_functions
                .as_ref()
                .and_then(|functions| functions.get(&method))
            {
                let lowered_args = self.lower_hir_call_args(args)?;
                return self.lower_definition_call(*verb_def, Vec::new(), lowered_args, conversion, 0, expr);
            }
            let lowered_args = self.lower_hir_call_args(args)?;
            self.emit_call_shape_check(expr.id, &lowered_args, 0, expr.span)?;
            let ty = self.expr_ty(expr)?;
            let mut module = import.module;
            module.push(import.item);
            return Some(self.runtime_call_value(
                MirIntrinsic::Provider(MirProvider { kind: import.kind, module, name: method }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        // Callable fields are values, not methods. Only local struct-field metadata enables this;
        // absent imported field metadata must not be guessed into a method target.
        if let Some(receiver_ty) = receiver.ty
            && let Some(def_id) = self.method_receiver_struct_def(receiver_ty)
            && let Some(field_ty) = self
                .context
                .struct_field_types
                .get(&def_id)
                .and_then(|fields| fields.get(&method))
                .copied()
        {
            let field_signature = match self.normalized_type(field_ty.semantic_id()) {
                Type::Func(signature) => Some(signature.clone()),
                _ => None,
            };
            if let Some(signature) = field_signature {
                let callee = self.lower_field(receiver, method, expr)?;
                let lowered_args = self.lower_positional_call_args(args)?;
                self.emit_call_shape_check(expr.id, &lowered_args, 0, expr.span)?;
                let ty = self.expr_ty(expr)?;
                if let Some(err) = signature.err {
                    return Some(self.lower_failable_call(
                        MirCallee::Value(callee),
                        lowered_args,
                        ty,
                        MirType::semantic(err),
                        conversion,
                        expr.span,
                    ));
                }
                return Some(self.call_value_operand(callee, lowered_args, ty, expr.span));
            }
        }

        let method_name = self.resolve_method_name(method)?.to_owned();
        if let Some(receiver_ty) = receiver.ty {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                .is_some_and(|entry| matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::TensorLimes))
            {
                return self.lower_tensor_limes(receiver, args, expr);
            }
        }
        if method_name == "rope_norm" || method_name == "rope_half" {
            return self.lower_tensor_rope(receiver, method, &method_name, generic_args, args, expr);
        }
        if let Some(lowered) = self.lower_sermo_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let [arg] = args
            && let Some(lowered) = self.lower_register_extremum(receiver, &method_name, &arg.expr, expr)
        {
            return lowered.ok();
        }
        if let Some(lowered) = self.lower_vector_method(receiver, &method_name, args, expr) {
            return lowered.ok();
        }
        if let Some(lowered) = self.lower_matrix_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let Some(lowered) = self.lower_numeric_operator_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        // Scalar text methods use the same display carriers as diagnostic arguments.
        if (method_name == "to_text" || method_name == "ad_textum") && args.is_empty() {
            let rec_ty = self.expr_ty(receiver)?;
            let value = self.lower_expr_value(receiver)?;
            let text_ty = self.expr_ty(expr)?;
            return Some(self.render_scribe_value_text(value, rec_ty, text_ty, expr.span));
        }
        if let Some(lowered) = self.lower_atomic_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let Some(lowered) = self.lower_lista_ordina(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if method_name == "silu"
            && let Some(receiver_ty) = receiver.ty
        {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor)
            {
                return self.lower_tensor_silu(receiver, expr);
            }
        }

        if let Some(receiver_ty) = receiver.ty {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::ListExtend)
            {
                return self.lower_extende(receiver, &args[0].expr, expr);
            }
        }

        if let Some(receiver_ty) = receiver.ty {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && radix_intrinsics::mir_is_higher_order_lista(entry)
            {
                let closure = &args[0].expr;
                return match entry.mir_kind {
                    radix_intrinsics::IntrinsicMirKind::HigherOrderAll => self.lower_omnia(receiver, closure, expr),
                    radix_intrinsics::IntrinsicMirKind::HigherOrderAny => self.lower_quilibet(receiver, closure, expr),
                    radix_intrinsics::IntrinsicMirKind::HigherOrderFind => self.lower_reperta(receiver, closure, expr),
                    radix_intrinsics::IntrinsicMirKind::HigherOrderFiltrata => {
                        self.lower_filtrata(receiver, closure, expr)
                    }
                    radix_intrinsics::IntrinsicMirKind::HigherOrderMap => self.lower_mappata(receiver, closure, expr),
                    radix_intrinsics::IntrinsicMirKind::HigherOrderReduce => {
                        let initial = &args[1].expr;
                        self.lower_reducta(receiver, closure, initial, expr)
                    }
                    radix_intrinsics::IntrinsicMirKind::HigherOrderCumulata => {
                        let initial = &args[1].expr;
                        self.lower_cumulata(receiver, closure, initial, expr)
                    }
                    radix_intrinsics::IntrinsicMirKind::HigherOrderSortBy => {
                        self.lower_sort_by_key(receiver, closure, expr)
                    }
                    _ => None,
                };
            }
        }

        if let Some(receiver_ty) = receiver.ty {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && entry
                    .params
                    .contains(&radix_intrinsics::IntrinsicParamKind::TextusOrReplacer)
                && matches!(args[1].expr.kind, HirExpressionKind::Clausura(..))
            {
                return self.lower_regex_replace_closure(receiver, &args[0].expr, &args[1].expr, expr);
            }
        }

        let Some(op) = self.collection_method_op(receiver, method, args, expr.span) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "method call before runtime/provider MIR lowering",
            ));
            return None;
        };

        // The zero-argument generic reshape gets its shape from the result type, not value args.
        if op == MirCollectionOp::TensorReshape && args.is_empty() {
            return self.lower_tensor_formata(receiver, expr);
        }

        let mut lowered_receiver = self.lower_expr_value(receiver)?;
        if matches!(op, MirCollectionOp::Minimum | MirCollectionOp::Maximum) {
            lowered_receiver = self.adapt_lane_coordinate_operand(lowered_receiver, receiver);
        }
        let expr_ty = self.expr_ty(expr)?;
        if matches!(
            op,
            MirCollectionOp::ScalarMath(_) | MirCollectionOp::Absolute | MirCollectionOp::Signum
        ) {
            lowered_receiver = self.settle_unsized_float_receiver(receiver, lowered_receiver, expr_ty, expr.span)?;
        }
        // The registry admits bounded cords, but these text intrinsic rows require `textus`.
        if is_text_receiver_op(op)
            && let Some(source_ty) = self.expr_ty(receiver)
            && matches!(
                self.normalized_type(source_ty.semantic_id()),
                Type::BoundedTextus { .. } | Type::BoundedAscii { .. }
            )
        {
            let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
            lowered_receiver = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty: textus,
                    params: Vec::new(),
                    recovery: None,
                    struct_defaults: Vec::new(),
                }),
                vec![lowered_receiver],
                textus,
                expr.span,
            );
        }
        if matches!(op, MirCollectionOp::TensorGet | MirCollectionOp::TensorSet)
            && let Some(lowered) = self.lower_kernel_checked_tensor_access(
                op,
                &lowered_receiver,
                receiver,
                &method_name,
                args,
                expr_ty,
                expr.span,
            )
        {
            return lowered.ok();
        }
        let shape_arg = tensor_shape_hole_argument(op, args);
        let mut lowered_flat = None;
        let lowered_shape = if shape_arg.is_some() {
            let flat = if op == MirCollectionOp::TensorFromFlat {
                let flat = self.lower_expr_value(&args[0].expr)?;
                lowered_flat = Some(flat.clone());
                flat
            } else {
                lowered_receiver.clone()
            };
            let expression_value = (receiver.id.0, lowered_receiver.clone());
            // Witnessed generic axes must stay symbolic for finalization on this list-source path.
            Some(self.lower_lista_to_tensor_shape_with_expression(
                flat,
                expr_ty.semantic_id(),
                Some(&expression_value),
                expr.span,
                false,
            )?)
        } else {
            None
        };
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(lowered_receiver);
        for (index, arg) in args.iter().enumerate() {
            if Some(index) == shape_arg
                && let Some(shape) = &lowered_shape
            {
                lowered_args.push(shape.clone());
                continue;
            }
            if index == 0
                && let Some(flat) = &lowered_flat
            {
                lowered_args.push(flat.clone());
                continue;
            }
            let mut lowered_arg = self.lower_collection_call_arg(op, index, &arg.expr)?;
            if matches!(op, MirCollectionOp::Minimum | MirCollectionOp::Maximum) {
                lowered_arg = self.adapt_lane_coordinate_operand(lowered_arg, &arg.expr);
            }
            lowered_args.push(lowered_arg);
        }
        // Intrinsic contracts stay strict even if contextual typing made the HIR result nullable.
        // Restore the optional carrier only after the checked read has produced its element.
        let call_ty = match op {
            MirCollectionOp::Length => MirType::semantic(self.types.primitive(Primitive::Numerus)),
            MirCollectionOp::Index | MirCollectionOp::TensorGet => self
                .checked_read_result_type(op, receiver.ty, expr_ty)
                .or_else(|| self.index_read_result_type(receiver.ty, expr_ty))
                .unwrap_or(expr_ty),
            _ => expr_ty,
        };
        if op == MirCollectionOp::TensorSet && self.is_checked_tensor_method(receiver, &method_name, args) {
            let (Some(index_ty), Some(value_ty), Some(receiver_ty)) = (
                self.expr_ty(&args[0].expr),
                self.expr_ty(&args[1].expr),
                self.checked_tensor_receiver_ty(receiver),
            ) else {
                return None;
            };
            return self.lower_checked_tensor_access(
                op,
                lowered_args,
                &[receiver_ty, index_ty, value_ty],
                call_ty,
                expr.span,
            );
        }
        if op == MirCollectionOp::TensorGet && self.is_checked_tensor_method(receiver, &method_name, args) {
            let (Some(index_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
            else {
                return None;
            };
            return self.lower_checked_tensor_access(op, lowered_args, &[receiver_ty, index_ty], expr_ty, expr.span);
        }
        if op == MirCollectionOp::Index && method_name == "apud" && args.len() == 1 && self.device_role.is_none() {
            let (Some(index_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
            else {
                return None;
            };
            let keyed = matches!(self.types.get(receiver_ty.semantic_id()), Type::Map(..) | Type::Ledger(..));
            let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
            // The bare read has no recoverable edge; guard it in a failable helper first.
            let helper = self.push_checked_at_helper(keyed, [receiver_ty, index_ty], expr_ty, textus, expr.span);
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                expr_ty,
                textus,
                None,
                expr.span,
            ));
        }
        if op == MirCollectionOp::Slice
            && method_name == "sectio"
            && args.len() == 2
            && self.device_role.is_none()
            && (self.is_lista_receiver(receiver) || self.is_textus_receiver(receiver))
            && let (Some(start_ty), Some(end_ty), Some(receiver_ty)) = (
                self.expr_ty(&args[0].expr),
                self.expr_ty(&args[1].expr),
                self.checked_window_receiver_ty(receiver),
            )
        {
            let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
            let helper =
                self.push_checked_trim_helper(op, &[receiver_ty, start_ty, end_ty], expr_ty, textus, expr.span);
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                expr_ty,
                textus,
                None,
                expr.span,
            ));
        }
        if op == MirCollectionOp::Take
            && method_name == "prima"
            && args.len() == 1
            && self.device_role.is_none()
            && self.is_lista_receiver(receiver)
            && let (Some(count_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
        {
            let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
            let helper = self.push_checked_trim_helper(op, &[receiver_ty, count_ty], expr_ty, textus, expr.span);
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                expr_ty,
                textus,
                None,
                expr.span,
            ));
        }
        if matches!(
            op,
            MirCollectionOp::Append | MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast
        ) && let Some(limit) = self.ranged_list_limit(receiver, op)
            && let Some(receiver_ty) = self.checked_tensor_receiver_ty(receiver)
        {
            // Check before mutation, so a captured length failure leaves the list unchanged.
            let item_ty = if op == MirCollectionOp::Append {
                Some(self.expr_ty(&args[0].expr)?)
            } else {
                None
            };
            let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
            let helper = self.push_ranged_list_helper(op, receiver_ty, item_ty, limit, call_ty, textus, expr.span);
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                call_ty,
                textus,
                None,
                expr.span,
            ));
        }
        if op == MirCollectionOp::Append
            && self.is_bounded_append_under_handler(receiver)
            && let (Some(item_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
        {
            let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
            let helper = self.push_bounded_append_helper(receiver_ty, item_ty, call_ty, textus, expr.span);
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                call_ty,
                textus,
                None,
                expr.span,
            ));
        }
        let value = self.runtime_call_value(MirIntrinsic::Collection(op), lowered_args, call_ty, expr.span);
        if call_ty != expr_ty && self.types.nullable_inner(expr_ty.semantic_id()) == Some(call_ty.semantic_id()) {
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Some(value)), expr_ty, expr.span));
        }
        Some(value)
    }

    /// Give an unsized float receiver the sized float result's width when contextual typing
    /// selected it.
    ///
    /// Otherwise preserve the operand. This prevents same-as-receiver math intrinsics from carrying
    /// inconsistent input/result widths; a missing receiver type returns `None`.
    fn settle_unsized_float_receiver(
        &mut self,
        receiver: &HirExpression,
        lowered: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let receiver_ty = self.expr_ty(receiver)?;
        let unsized_float = matches!(
            self.normalized_type(receiver_ty.semantic_id()),
            Type::Primitive(Primitive::Fractus)
        );
        let sized_float = matches!(
            self.normalized_type(result_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Fractus, _)
        );
        if unsized_float && sized_float {
            return Some(self.assign_temp(MirValueKind::Operand(lowered), result_ty, span));
        }
        Some(lowered)
    }

    /// Lower the analyzed tensor edge policy, queuing custom/deferred dispatch for later
    /// resolution.
    ///
    /// No value arguments are allowed. Custom policies temporarily use a builtin tag keyed by the
    /// result temp; missing policy facts, a non-temp result, or a poisoned pending queue diagnose.
    fn lower_tensor_limes(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if !args.is_empty() {
            self.errors.push(MirError::validation(
                expr.span,
                "tensor edge resolution does not accept value arguments",
            ));
            return None;
        }
        let Some(policy) = self
            .context
            .tensor_edge_policies
            .calls
            .get(&expr.id)
            .copied()
        else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "tensor edge resolution policy resolution is missing from semantic analysis",
            ));
            return None;
        };
        let (mir_policy, pending) = match policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => (
                MirEdgePolicy::Builtin(match policy {
                    radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                    radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                    radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
                }),
                None,
            ),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => (
                // Staging tag only: pending dispatch must replace it before final validation.
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                Some(super::PendingTensorLimesDispatch::Custom { policy_def, remap, transform }),
            ),
            radix_hir::ResolvedTensorEdgePolicy::Deferred { policy_type } => (
                // Generic templates retain this tag until a concrete policy can be instantiated.
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                Some(super::PendingTensorLimesDispatch::Deferred { policy_type }),
            ),
        };
        let lowered_receiver = self.lower_expr_value(receiver)?;
        let return_ty = self.expr_ty(expr)?;
        let value = self.runtime_call_value(
            MirIntrinsic::TensorLimes(mir_policy),
            vec![lowered_receiver],
            return_ty,
            expr.span,
        );
        if let Some(dispatch) = pending {
            let MirOperand::Temp(destination) = value else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "custom tensor edge resolution did not lower to a value temporary",
                ));
                return None;
            };
            if let Ok(mut queue) = self.context.pending_tensor_limes.lock() {
                queue.push(super::PendingTensorLimes {
                    function: self.parent_function_id,
                    destination,
                    dispatch,
                    span: expr.span,
                });
            } else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "tensor edge resolution callback queue was poisoned during lowering",
                ));
                return None;
            }
        }
        Some(value)
    }

    /// Emit the registry-selected rotary tensor operation with operands `[receiver, pos, dim,
    /// table]`.
    ///
    /// Requires two value arguments and an explicit size argument. Concrete dimensions are integer
    /// constants; symbolic dimensions remain `ShapeSize` terms until generic instantiation.
    fn lower_tensor_rope(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        method_name: &str,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(op) = self.collection_method_op(receiver, method, args, expr.span) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                format!("{method_name} method is not admitted for this receiver"),
            ));
            return None;
        };
        let (MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf) = op else {
            self.errors.push(MirError::unsupported(
                expr.span,
                format!("{method_name} is not backed by a TensorRope MIR collection"),
            ));
            return None;
        };
        let [pos, rope_table] = args else {
            self.errors.push(MirError::validation(
                expr.span,
                format!("{method_name} requires a position and an explicit rope table argument"),
            ));
            return None;
        };
        let receiver = self.lower_expr_value(receiver)?;
        let pos = self.lower_expr_value(&pos.expr)?;
        let rope_table = self.lower_expr_value(&rope_table.expr)?;
        let dim = self.lower_rope_dim(method_name, generic_args, expr.span)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(op),
            vec![receiver, pos, dim, rope_table],
            ty,
            expr.span,
        ))
    }

    /// Read the first explicit size argument as a natural dimension or an interned symbolic
    /// witness.
    ///
    /// Missing/non-size arguments or names without a matching index parameter diagnose and return
    /// `None`. This relies on semantic admission for dimension bounds and generic arity.
    fn lower_rope_dim(&mut self, method_name: &str, generic_args: &[TypeId], span: Span) -> Option<MirOperand> {
        let Some(&generic_arg) = generic_args.first() else {
            self.errors.push(MirError::validation(
                span,
                format!("{method_name} requires one concrete magnitudo generic argument"),
            ));
            return None;
        };
        let size = match self.types.get(generic_arg) {
            Type::Param(symbol) => self
                .context
                .interner
                .and_then(|interner| radix_types::parse_explicit_size(interner.resolve(*symbol))),
            _ => None,
        };
        let name = match size {
            Some(radix_types::ExplicitSize::Natural(value)) => {
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "Faber natural capacities are bounded before MIR lowering"
                )]
                return Some(MirOperand::Constant(MirConstant::Int(value as i64)));
            }
            Some(radix_types::ExplicitSize::Name(name)) => name,
            Some(radix_types::ExplicitSize::Shape(_)) | None => {
                self.errors.push(MirError::validation(
                    span,
                    format!("{method_name} generic dimension is not a magnitudo argument"),
                ));
                return None;
            }
        };
        let symbol = self
            .context
            .interner
            .and_then(|interner| interner.lookup(name));
        let Some(shape) = symbol.and_then(|symbol| {
            (0..self.types.index_count()).find_map(|ordinal| {
                #[expect(clippy::cast_possible_truncation, reason = "IndexId is a bounded arena index")]
                let id = IndexId(ordinal as u32);
                matches!(self.types.get_index(id), IndexExpr::Param(found) if *found == symbol).then_some(id)
            })
        }) else {
            self.errors.push(MirError::validation(
                span,
                format!("{method_name} generic dimension has no shape witness"),
            ));
            return None;
        };
        Some(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }))
    }

    /// Lower admitted list arithmetic, comparisons, and Boolean pairs to one collection intrinsic.
    ///
    /// Operands are evaluated left to right and the result uses `expr`'s analyzed type. Live-length
    /// agreement is runtime work, not inferred from bounded capacities. An unrecognized operator
    /// records an unsupported error; failed/divergent operands or missing result types return
    /// `None`.
    pub(super) fn lower_lista_elementwise(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let collection_op = match op {
            HirBinOp::Add => MirCollectionOp::ArrayAdd,
            HirBinOp::Sub => MirCollectionOp::ArraySub,
            HirBinOp::Mul | HirBinOp::Hadamard => MirCollectionOp::ArrayMul,
            HirBinOp::Div | HirBinOp::HadamardDiv => MirCollectionOp::ArrayDiv,
            HirBinOp::Mod => MirCollectionOp::ArrayMod,
            HirBinOp::TrueDiv => MirCollectionOp::ArrayTrueDiv,
            HirBinOp::Lt => MirCollectionOp::ArrayLt,
            HirBinOp::Gt => MirCollectionOp::ArrayGt,
            HirBinOp::LtEq => MirCollectionOp::ArrayLtEq,
            HirBinOp::GtEq => MirCollectionOp::ArrayGtEq,
            HirBinOp::ApproxEq => MirCollectionOp::ArrayValueEq,
            HirBinOp::ApproxNotEq => MirCollectionOp::ArrayValueNotEq,
            HirBinOp::And => MirCollectionOp::ArrayAnd,
            HirBinOp::Or => MirCollectionOp::ArrayOr,
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "lista elementwise lowering received a non-arithmetic operator",
                ));
                return None;
            }
        };
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        let result_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(collection_op),
            vec![lhs_value, rhs_value],
            result_ty,
            expr.span,
        ))
    }

    /// Probe list negation or Boolean complement after peeling access markers.
    ///
    /// The caller must supply `Neg` or `Not`. Outer `None` means no receiver type or no list
    /// carrier; `Some(Err(_))` means a recognized list failed to lower; `Some(Ok(value))` is the
    /// result.
    pub(super) fn lower_lista_negate(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let ty = operand.ty?;
        let payload = self.types.peel_access_marker(ty).1;
        if !matches!(
            self.normalized_type(payload),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            return None;
        }
        let lowered = (|| {
            let value = self.lower_expr_value(operand)?;
            let result_ty = self.expr_ty(expr)?;
            Some(self.runtime_call_value(
                MirIntrinsic::Collection(if op == HirUnOp::Not {
                    MirCollectionOp::ArrayNot
                } else {
                    MirCollectionOp::ArrayNeg
                }),
                vec![value],
                result_ty,
                expr.span,
            ))
        })();
        Some(lowered.ok_or(LoweringFailure))
    }

    /// Lower shaped arithmetic through vector/matrix/tensor method equivalents.
    ///
    /// Covers elementwise addition/subtraction, dot/cross, outer, and Hadamard operations; Kronecker
    /// products are refused. Missing types/unsupported families diagnose. Selected routes evaluate
    /// operands once; failure returns `None`.
    pub(super) fn lower_glyph_product(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(lhs_ty_id) = lhs.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "glyph product lhs operand"));
            return None;
        };
        let Some(rhs_ty_id) = rhs.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "glyph product rhs operand"));
            return None;
        };
        let lhs_ty = self
            .normalized_type(self.types.peel_access_marker(lhs_ty_id).1)
            .clone();
        let rhs_ty = self
            .normalized_type(self.types.peel_access_marker(rhs_ty_id).1)
            .clone();

        if op == HirBinOp::TensorProduct {
            if matches!((&lhs_ty, &rhs_ty), (Type::Vector(..), Type::Vector(..))) {
                return self.lower_vector_outer(lhs, rhs, expr);
            }
            let detail = if matches!((&lhs_ty, &rhs_ty), (Type::Matrix(..), Type::Matrix(..))) {
                "matrix tensor product (Kronecker)"
            } else if matches!((&lhs_ty, &rhs_ty), (Type::Tensor(..), Type::Tensor(..))) {
                "tensor tensor product (Kronecker)"
            } else {
                "tensor product"
            };
            self.glyph_fail_closed(detail, expr.span);
            return None;
        }

        if op == HirBinOp::Dot && matches!((&lhs_ty, &rhs_ty), (Type::Vector(..), Type::Matrix(..))) {
            return self.lower_vector_matrix_dot(lhs, rhs, expr);
        }

        let Some(method_name) = glyph_method_name(op, &lhs_ty, &rhs_ty) else {
            self.glyph_fail_closed("glyph product operand types", expr.span);
            return None;
        };

        match (&lhs_ty, &rhs_ty) {
            (Type::Tensor(..), Type::Tensor(..)) => self.lower_glyph_collection_op(lhs, method_name, rhs, expr),
            (Type::Vector(..), Type::Vector(..)) => {
                let arg = HirCallArg { name: None, spread: false, marker: None, expr: rhs.clone(), span: rhs.span };
                self.lower_vector_method(lhs, method_name, std::slice::from_ref(&arg), expr)
                    .and_then(Result::ok)
            }
            (Type::Matrix(..), Type::Matrix(..) | Type::Vector(..)) => {
                let arg = HirCallArg { name: None, spread: false, marker: None, expr: rhs.clone(), span: rhs.span };
                self.lower_matrix_method(lhs, method_name, std::slice::from_ref(&arg), expr)
            }
            _ => {
                self.glyph_fail_closed("glyph product operand types", expr.span);
                None
            }
        }
    }

    /// Record unsupported shaped arithmetic instead of inventing a replacement intrinsic.
    fn glyph_fail_closed(&mut self, detail: &str, span: Span) {
        self.errors.push(MirError::unsupported(
            span,
            format!("{detail} is not supported on the MIR target"),
        ));
    }

    /// Reuse the tensor method registry for a binary glyph with one peer operand.
    ///
    /// A missing receiver type diagnoses; no matching row/op returns `None` without a new
    /// diagnostic.
    fn lower_glyph_collection_op(
        &mut self,
        lhs: &HirExpression,
        method_name: &str,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = lhs.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "glyph collection receiver"));
            return None;
        };
        let receiver_ty = self.normalized_type(self.method_receiver_payload_id(receiver_ty));
        let entry = radix_intrinsics::lookup_method_for_type(receiver_ty, method_name, 1)?;
        let op = radix_intrinsics::mir_collection_op(entry)?;
        let lowered_args = vec![self.lower_expr_value(lhs)?, self.lower_expr_value(rhs)?];
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Collection(op), lowered_args, ty, expr.span))
    }

    /// Build row-major outer-product cells, evaluating each vector operand once.
    ///
    /// Requires literal widths and a result no larger than 4x4; other shapes diagnose. Cell
    /// products use the left vector's element type and the aggregate uses the analyzed result type.
    fn lower_vector_outer(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (Type::Vector(lhs_elem, lhs_width), Type::Vector(_, rhs_width)) =
            (self.normalized_type(lhs.ty?).clone(), self.normalized_type(rhs.ty?).clone())
        else {
            self.errors
                .push(MirError::unsupported(expr.span, "outer product requires vector operands"));
            return None;
        };
        let Some(rows) = radix_semantic::literal_vector_width(lhs_width, self.types) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "outer product with non-literal width before MIR lowering",
            ));
            return None;
        };
        let Some(columns) = radix_semantic::literal_vector_width(rhs_width, self.types) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "outer product with non-literal width before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors.push(MirError::unsupported(
                expr.span,
                "outer product matrix register exceeds 4x4 CPU subset",
            ));
            return None;
        }
        let lhs_operand = self.lower_expr_value(lhs)?;
        let lhs_place = self.value_base_place(lhs_operand, MirType::semantic(lhs.ty?), lhs.span);
        let rhs_operand = self.lower_expr_value(rhs)?;
        let rhs_place = self.value_base_place(rhs_operand, MirType::semantic(rhs.ty?), rhs.span);
        let elem_ty = MirType::semantic(lhs_elem);
        let matrix_ty = self.expr_ty(expr)?;
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let lhs = vector_lane_operand(&lhs_place, row);
                let rhs = vector_lane_operand(&rhs_place, column);
                let value = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Mul, lhs, rhs }, elem_ty, expr.span);
                fields.push(MirAggregateItem::Operand(value));
            }
        }
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            matrix_ty,
            expr.span,
        )
        .into()
    }

    /// Recognize conversation handles and send/receive views by their analyzed struct identities.
    ///
    /// Ordinary view operations become `Sermo` intrinsics; close and resource lookup need explicit
    /// failure branches. `None` can mean no matching identity/method or a failed child lowering.
    fn lower_sermo_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_ty = receiver.ty?;
        let receiver_def = match self.normalized_type(receiver_ty) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Applied(base, _) => match self.normalized_type(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        }?;
        let op = if Some(receiver_def) == self.context.sermo_def {
            match method_name {
                "meus" => radix_mir::MirSermoOp::ViewMeus,
                "tuus" => radix_mir::MirSermoOp::ViewTuus,
                "close" if args.is_empty() => return self.lower_sermo_close(receiver, expr),
                "resource_id" if args.len() == 1 => {
                    return self.lower_sermo_resource_id(receiver, &args[0], expr);
                }
                _ => return None,
            }
        } else if Some(receiver_def) == self.context.meus_def {
            match method_name {
                "sink" => radix_mir::MirSermoOp::Send,
                "flush" => radix_mir::MirSermoOp::Flush,
                "fini" => radix_mir::MirSermoOp::Finish,
                _ => return None,
            }
        } else if Some(receiver_def) == self.context.tuus_def {
            match method_name {
                "accipe" => radix_mir::MirSermoOp::Receive { frame: self.context.scrinium_def? },
                "cursor" => radix_mir::MirSermoOp::Cursor { frame: self.context.scrinium_def? },
                "fini" => radix_mir::MirSermoOp::Finish,
                _ => return None,
            }
        } else {
            return None;
        };
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(self.lower_expr_value(receiver)?);
        lowered_args.extend(self.lower_hir_call_args(args)?);
        let return_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Sermo(op), lowered_args, return_ty, expr.span))
    }

    /// Lower a sink write, making failures of checked collection/contract writes panic locally.
    ///
    /// Send views emit `Sermo::Send`; lists/sets append; bounded/ranged lists use checked helpers.
    /// Other sinks resolve their contract method. Operands evaluate before the local death trap,
    /// preserving ambient error routing. Missing types/names diagnose; child failures return
    /// `None`. Imported provider routes retain method-call behavior.
    pub(super) fn lower_sink_into(
        &mut self,
        sink: &HirExpression,
        item: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let vacuum = self.expr_ty(expr)?;
        let Some(sink_ty) = sink.ty else {
            self.errors
                .push(MirError::missing_type(span, "sink-into receiver"));
            return None;
        };

        if self
            .context
            .meus_def
            .is_some_and(|meus| self.method_receiver_struct_def(sink_ty) == Some(meus))
        {
            let view = self.lower_expr_value(sink)?;
            let item = self.lower_expr_value(item)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Sermo(radix_mir::MirSermoOp::Send),
                vec![view, item],
                vacuum,
                span,
            ));
        }

        let payload = self
            .types
            .get(self.method_receiver_payload_id(sink_ty))
            .clone();
        match payload {
            Type::Array(_) | Type::Set(_) | Type::RangedArray { max: None, .. } => {
                let receiver = self.lower_expr_value(sink)?;
                let item = self.lower_expr_value(item)?;
                return Some(self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Append),
                    vec![receiver, item],
                    vacuum,
                    span,
                ));
            }
            Type::RangedArray { max: Some(max), .. } => {
                let receiver_ty = MirType::semantic(self.method_receiver_payload_id(sink_ty));
                let item_ty = self.expr_ty(item)?;
                let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
                let helper = self.push_ranged_list_helper(
                    MirCollectionOp::Append,
                    receiver_ty,
                    Some(item_ty),
                    max,
                    vacuum,
                    textus,
                    span,
                );
                let receiver = self.lower_expr_value(sink)?;
                let item = self.lower_expr_value(item)?;
                return self.lower_dying_failable_call(
                    MirCallee::Function(helper),
                    vec![receiver, item],
                    vacuum,
                    textus,
                    span,
                );
            }
            Type::BoundedArray { .. } => {
                let receiver_ty = MirType::semantic(self.method_receiver_payload_id(sink_ty));
                let item_ty = self.expr_ty(item)?;
                let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
                let helper = self.push_bounded_append_helper(receiver_ty, item_ty, vacuum, textus, span);
                let receiver = self.lower_expr_value(sink)?;
                let item = self.lower_expr_value(item)?;
                return self.lower_dying_failable_call(
                    MirCallee::Function(helper),
                    vec![receiver, item],
                    vacuum,
                    textus,
                    span,
                );
            }
            _ => {}
        }

        let Some(method) = self
            .context
            .interner
            .and_then(|interner| interner.lookup(radix_semantic::radix_contract::SINKING_METHOD))
        else {
            self.errors.push(MirError::unsupported(
                span,
                "sink-into before the sinking contract's method name is interned",
            ));
            return None;
        };

        let target = self
            .genus_method_target(sink, method)
            .map(|target| target.def_id)
            .or_else(|| self.bound_method_target(sink, method))
            .and_then(|def_id| {
                self.context
                    .function_errors
                    .get(&def_id)
                    .map(|err_ty| (def_id, *err_ty))
            });
        let Some((def_id, err_ty)) = target else {
            let argument = HirCallArg { name: None, spread: false, marker: None, expr: item.clone(), span: item.span };
            return self.lower_method_call(sink, method, &[], &[argument], None, expr);
        };

        // Do not capture failures from operand evaluation in the sink call's local death trap.
        let receiver = self.lower_expr_value(sink)?;
        let item = self.lower_expr_value(item)?;
        let call_ty = self.expr_ty(expr)?;
        self.lower_dying_failable_call(MirCallee::definition(def_id), vec![receiver, item], call_ty, err_ty, span)
    }

    /// Install a deeper raw-error trap around a call so its failure panics, not an enclosing
    /// handler.
    ///
    /// Arguments must already be evaluated. Restores the trap stack and joins only reachable
    /// success flow; returns a unit operand on success.
    fn lower_dying_failable_call(
        &mut self,
        callee: MirCallee,
        args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let error_temp = self.push_temp(err_ty, span);
        let fail_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        let resource_depth = self.resource_scope_depth();
        self.capture_depth += 1;
        self.traps.push(TrapContext {
            destination: MirPlace::temp(error_temp),
            join_block: fail_block,
            error_paths: false,
            depth: self.capture_depth,
            carrier: TrapCarrier::RawError,
            resource_depth,
        });
        self.lower_failable_call(callee, args, ty, err_ty, None, span);
        let error_paths = self.traps.pop().is_some_and(|trap| {
            self.drop_inner_resource_scopes(trap.resource_depth);
            trap.error_paths
        });
        let call_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join), span);
        if error_paths {
            self.switch_to(fail_block);
            self.die_on_failure(MirOperand::Temp(error_temp), span);
        } else {
            self.seal_unreachable(fail_block, span);
        }
        if call_reaches {
            self.switch_to(join);
        } else {
            self.seal_unreachable(join, span);
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// End this path with a panic carrying the failure operand, followed by `Unreachable`.
    fn die_on_failure(&mut self, error: MirOperand, span: Span) {
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![error], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    /// Close once, inspect the close-failure flag, and route its text payload via
    /// `fail_with_textus`.
    ///
    /// The success path yields the close result; failures use the innermost alternate exit or
    /// panic.
    fn lower_sermo_close(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let span = expr.span;
        let sermo = self.lower_expr_value(receiver)?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
        let sermo_op = |op| MirIntrinsic::Sermo(op);
        let closed =
            self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::Close), vec![sermo.clone()], bool_ty, span);
        let failed =
            self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::CloseFailed), vec![sermo.clone()], bool_ty, span);
        let fail_id = self.fresh_block(span);
        let ok_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: failed, then_block: fail_id, else_block: ok_id },
            span,
        );
        self.switch_to(fail_id);
        let message = self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::CloseError), vec![sermo], textus, span);
        self.fail_with_textus(message, span);
        self.switch_to(ok_id);
        Some(closed)
    }

    /// Emit resource lookup, then branch on its failure flag before exposing the returned ID.
    ///
    /// The failure path retrieves the lease's error text and uses `fail_with_textus`; this lowerer
    /// does not authenticate native handles itself.
    fn lower_sermo_resource_id(
        &mut self,
        receiver: &HirExpression,
        kind: &HirCallArg,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let sermo = self.lower_expr_value(receiver)?;
        let mut args = vec![sermo.clone()];
        args.extend(self.lower_hir_call_args(std::slice::from_ref(kind))?);
        let id_ty = self.expr_ty(expr)?;
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
        let sermo_op = |op| MirIntrinsic::Sermo(op);
        let id = self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::ResourceId), args, id_ty, span);
        let failed = self.runtime_call_value(
            sermo_op(radix_mir::MirSermoOp::ResourceIdFailed),
            vec![sermo.clone()],
            bivalens,
            span,
        );
        let fail_id = self.fresh_block(span);
        let ok_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: failed, then_block: fail_id, else_block: ok_id },
            span,
        );
        self.switch_to(fail_id);
        let message =
            self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::ResourceIdError), vec![sermo], textus, span);
        self.fail_with_textus(message, span);
        self.switch_to(ok_id);
        Some(id)
    }

    /// Look through receiver access markers and emit a registry-selected atomic intrinsic.
    ///
    /// A non-atomic receiver or unmatched row returns `None`, as does failed argument lowering.
    fn lower_atomic_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let payload_ty = self.method_receiver_payload_id(receiver.ty?);
        if !matches!(self.normalized_type(payload_ty), Type::Atomic(_)) {
            return None;
        }
        let entry =
            radix_intrinsics::lookup_method_for_type(self.normalized_type(payload_ty), method_name, args.len())?;
        let op = radix_intrinsics::mir_atomic_op(entry)?;
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(self.lower_expr_value(receiver)?);
        lowered_args.extend(self.lower_hir_call_args(args)?);
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Atomic(op), lowered_args, ty, expr.span))
    }

    /// Defer vector methods to `MirIntrinsic::VectorOp` at literal and symbolic widths alike.
    ///
    /// `radix_mir::vector_expand` owns concrete lane rules. Outer `None` means no match (including
    /// wrong arity or missing type); `Some(Err(_))` means a recognized operation could not be
    /// lowered. Swizzle syntax is checked here, but width-dependent bounds are left to expansion.
    fn lower_vector_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let method = vector_method_kind(method_name)?;
        let receiver_ty = receiver.ty?;
        let Type::Vector(element_ty, _) = self.normalized_type(receiver_ty).clone() else {
            return None;
        };
        let vector_ty = MirType::semantic(receiver_ty);
        let (op, peer_args): (MirVectorOp, &[HirCallArg]) = match method {
            VectorMethodKind::Crea
            | VectorMethodKind::Longitudo
            | VectorMethodKind::Norm
            | VectorMethodKind::Normalizata => {
                if !args.is_empty() {
                    return None;
                }
                let op = match method {
                    VectorMethodKind::Crea => MirVectorOp::Crea,
                    VectorMethodKind::Longitudo => MirVectorOp::Count,
                    VectorMethodKind::Norm => MirVectorOp::Norm,
                    _ => MirVectorOp::Normalized,
                };
                (op, &[])
            }
            VectorMethodKind::Swizzle => {
                let [arg] = args else {
                    return None;
                };
                let Some(lanes) = self.vector_swizzle_pattern(&arg.expr, expr) else {
                    return Some(Err(LoweringFailure));
                };
                (MirVectorOp::Swizzle(lanes), &[])
            }
            VectorMethodKind::Elementwise(_) | VectorMethodKind::Cross | VectorMethodKind::Dot => {
                if args.len() != 1 {
                    return None;
                }
                let op = match method {
                    VectorMethodKind::Elementwise(op) => {
                        // Apply the store policy per lane, not once to the aggregate carrier.
                        let checked = self.register_lanes_are_checked(expr);
                        let peer_is_vector = args[0].expr.ty.is_some_and(|ty| {
                            matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Vector(..))
                        });
                        if peer_is_vector {
                            MirVectorOp::Elementwise { op, checked }
                        } else {
                            MirVectorOp::ElementwiseScalar { op, scalar_first: false, checked }
                        }
                    }
                    VectorMethodKind::Cross => MirVectorOp::Cross,
                    _ => MirVectorOp::Dot,
                };
                (op, args)
            }
        };

        let mut operands = Vec::with_capacity(op.arity());
        let Some(lhs) = self.lower_expr_value(receiver) else {
            return Some(Err(LoweringFailure));
        };
        operands.push(self.vector_operand_place(lhs, vector_ty, receiver.span));
        if let [arg] = peer_args {
            let Some(rhs) = self.lower_expr_value(&arg.expr) else {
                return Some(Err(LoweringFailure));
            };
            let rhs_ty = arg.expr.ty.map_or(vector_ty, MirType::semantic);
            operands.push(self.vector_operand_place(rhs, rhs_ty, arg.expr.span));
        }
        let result_ty = if op.returns_vector() {
            vector_ty
        } else if matches!(op, MirVectorOp::Count) {
            self.expr_ty(expr)?
        } else {
            MirType::semantic(element_ty)
        };
        Some(Ok(self.runtime_call_value(
            MirIntrinsic::VectorOp(op),
            operands,
            result_ty,
            expr.span,
        )))
    }

    /// Provide an unprojected temp/local operand from which the vector expander can read lanes.
    ///
    /// Existing temps and unprojected places pass through; other operands are copied into a new
    /// `ty`-typed temp. The caller supplies a matching type and an open emission block.
    pub(super) fn vector_operand_place(&mut self, operand: MirOperand, ty: MirType, span: Span) -> MirOperand {
        match operand {
            MirOperand::Temp(_) => operand,
            MirOperand::Place(ref place) if place.projections.is_empty() => operand,
            MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => {
                let temp = self.push_temp(ty, span);
                self.assign(MirPlace::temp(temp), operand, ty, span);
                MirOperand::Temp(temp)
            }
        }
    }

    /// Decode a literal swizzle into lane indices; defer width/length checks to vector expansion.
    ///
    /// Missing interner, nonliteral text, or characters outside `xyzw` diagnose and return `None`.
    fn vector_swizzle_pattern(&mut self, pattern_expr: &HirExpression, expr: &HirExpression) -> Option<Vec<u8>> {
        let Some(interner) = self.context.interner else {
            self.errors
                .push(MirError::unsupported(expr.span, "vector swizzle interner before MIR lowering"));
            return None;
        };
        let HirExpressionKind::Literal(HirLiteral::String(pattern)) = &pattern_expr.kind else {
            self.errors.push(MirError::unsupported(
                pattern_expr.span,
                "vector swizzle literal before MIR lowering",
            ));
            return None;
        };
        let lanes = interner
            .resolve(*pattern)
            .chars()
            .map(vector_swizzle_lane)
            .collect::<Option<Vec<_>>>();
        if lanes.is_none() {
            self.errors.push(MirError::unsupported(
                pattern_expr.span,
                "vector swizzle lane before MIR lowering",
            ));
        }
        lanes
    }

    /// Expand supported literal register-matrix methods, leaving coordinate/count methods to the
    /// registry.
    ///
    /// Requires shapes no larger than 4x4; matmul also checks the peer and result contraction.
    /// `None` covers both an unmatched method/arity and a diagnosed unsupported shape or child.
    fn lower_matrix_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Generic coordinate/count intrinsics must bypass the literal <=4x4 register subset.
        if matches!(method_name, "accipe" | "apud" | "ponde" | "longitudo") {
            return None;
        }
        let receiver_ty = receiver.ty?;
        let Type::Matrix(element_ty, shape) = self.normalized_type(receiver_ty).clone() else {
            return None;
        };
        let Some((rows, columns)) = radix_semantic::literal_matrix_shape(shape, self.types) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix method with non-literal shape before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix register method exceeds 4x4 CPU subset",
            ));
            return None;
        }
        let lhs = self.lower_expr_value(receiver)?;
        let matrix_ty = MirType::semantic(receiver_ty);
        let lhs = self.value_base_place(lhs, matrix_ty, receiver.span);
        let elem_ty = MirType::semantic(element_ty);

        if method_name == "inversa" {
            if !args.is_empty() {
                return None;
            }
            let result_ty = self.expr_ty(expr)?;
            return Some(self.lower_matrix_inversa(&lhs, rows, columns, elem_ty, matrix_ty, result_ty, expr));
        }
        if method_name == "transpone" {
            if !args.is_empty() {
                return None;
            }
            let result_ty = self.expr_ty(expr)?;
            return Some(self.lower_matrix_transpone(&lhs, rows, columns, result_ty, expr));
        }

        let [arg] = args else {
            return None;
        };
        let rhs = self.lower_expr_value(&arg.expr)?;
        let rhs_ty = arg.expr.ty.map_or(matrix_ty, MirType::semantic);
        let rhs = self.value_base_place(rhs, rhs_ty, arg.expr.span);
        if method_name == "matmul" {
            let Some(peer_ty) = arg.expr.ty else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix matmul peer without a type before MIR lowering",
                ));
                return None;
            };
            let Type::Matrix(_, peer_shape) = self.normalized_type(peer_ty).clone() else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix matmul peer must be a matrix before MIR lowering",
                ));
                return None;
            };
            let Some((rhs_rows, rhs_columns)) = radix_semantic::literal_matrix_shape(peer_shape, self.types) else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix matmul peer with non-literal shape before MIR lowering",
                ));
                return None;
            };
            return Some(self.lower_matrix_matmul(&lhs, &rhs, rows, columns, rhs_rows, rhs_columns, elem_ty, expr));
        }
        if method_name == "applica" {
            let arg_ty = arg.expr.ty?;
            let Type::Vector(_, width) = self.normalized_type(arg_ty).clone() else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix applica requires vector peer before MIR lowering",
                ));
                return None;
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "matrix peer vector width literal is bounded to 1..=4 by the pattern"
            )]
            let peer_width = if let IndexExpr::Literal(w @ 1..=4) = self.types.get_index(width) {
                *w as u8
            } else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix applica vector width before MIR lowering",
                ));
                return None;
            };
            if peer_width != columns {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix applica vector width must match matrix columns",
                ));
                return None;
            }
            let result_ty = self.expr_ty(expr)?;
            return Some(self.lower_matrix_applica(&lhs, &rhs, rows, columns, elem_ty, result_ty, expr));
        }
        let op = matrix_method_kind(method_name)?;
        Some(self.lower_matrix_elementwise_op(lhs, rhs, (rows, columns), op, (elem_ty, matrix_ty), expr))
    }

    /// Flatten exactly `rows` by `columns` literal cells into a row-major matrix aggregate.
    ///
    /// Rejects spreads, non-array rows, mismatched counts, and dimensions above four; children are
    /// lowered in row-major source order and failures propagate as `None`.
    fn lower_matrix_from_nested_lista(
        &mut self,
        elements: &[HirArrayElement],
        rows: u8,
        columns: u8,
        ty: MirType,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if rows > 4 || columns > 4 {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix register materialize exceeds 4x4 CPU subset",
            ));
            return None;
        }
        if elements.len() != usize::from(rows) {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix materialize row count mismatch before MIR lowering",
            ));
            return None;
        }
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in elements {
            let HirArrayElement::Expr(row_expr) = row else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix materialize forbids spreads before MIR lowering",
                ));
                return None;
            };
            let HirExpressionKind::Array(cells) = &row_expr.kind else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix materialize requires nested lista rows before MIR lowering",
                ));
                return None;
            };
            if cells.len() != usize::from(columns) {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix materialize column count mismatch before MIR lowering",
                ));
                return None;
            }
            for cell in cells {
                let HirArrayElement::Expr(cell_expr) = cell else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "matrix materialize forbids spreads before MIR lowering",
                    ));
                    return None;
                };
                fields.push(MirAggregateItem::Operand(self.lower_expr_value(cell_expr)?));
            }
        }
        Some(self.construct_temp(MirAggregateKind::Matrix, MirAggregateFields::Ordered(fields), ty, expr.span))
    }

    /// Expand row-vector times matrix: result lane `j` is the sum of `v[k] * m[k,j]`.
    ///
    /// Literal vector width must equal matrix rows, with matrix dimensions at most four; otherwise
    /// diagnose. Each operand is evaluated once before repeated lane/cell projections.
    fn lower_vector_matrix_dot(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (lhs_ty_id, rhs_ty_id) = (lhs.ty?, rhs.ty?);
        let Type::Vector(_, width) = self.normalized_type(lhs_ty_id).clone() else {
            self.errors
                .push(MirError::unsupported(expr.span, "vector·matrix requires a vector receiver"));
            return None;
        };
        let Type::Matrix(element_ty, shape) = self.normalized_type(rhs_ty_id).clone() else {
            self.errors
                .push(MirError::unsupported(expr.span, "vector·matrix requires a matrix peer"));
            return None;
        };
        let Some(lanes) = radix_semantic::literal_vector_width(width, self.types) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "vector·matrix vector width before MIR lowering",
            ));
            return None;
        };
        let Some((rows, columns)) = radix_semantic::literal_matrix_shape(shape, self.types) else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "vector·matrix with non-literal matrix shape before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors
                .push(MirError::unsupported(expr.span, "vector·matrix exceeds 4x4 CPU subset"));
            return None;
        }
        if lanes != rows {
            self.errors.push(MirError::unsupported(
                expr.span,
                "vector·matrix vector width must match matrix rows",
            ));
            return None;
        }
        let vector = self.lower_expr_value(lhs)?;
        let vector = self.value_base_place(vector, MirType::semantic(lhs_ty_id), lhs.span);
        let matrix = self.lower_expr_value(rhs)?;
        let matrix = self.value_base_place(matrix, MirType::semantic(rhs_ty_id), rhs.span);
        let elem_ty = MirType::semantic(element_ty);
        let result_ty = self.expr_ty(expr)?;
        let mut fields = Vec::with_capacity(usize::from(columns));
        for column in 0..columns {
            let mut acc = self.assign_temp(
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: vector_lane_operand(&vector, 0),
                    rhs: matrix_cell_operand(&matrix, 0, column),
                },
                elem_ty,
                expr.span,
            );
            for row in 1..rows {
                let product = self.assign_temp(
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: vector_lane_operand(&vector, row),
                        rhs: matrix_cell_operand(&matrix, row, column),
                    },
                    elem_ty,
                    expr.span,
                );
                acc = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: acc, rhs: product },
                    elem_ty,
                    expr.span,
                );
            }
            fields.push(MirAggregateItem::Operand(acc));
        }
        Some(self.construct_temp(
            MirAggregateKind::Vector,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        ))
    }

    /// Expand matrix times column-vector into row dot products and a vector aggregate.
    ///
    /// The caller supplies nonzero literal dimensions, matching vector width, and the result type;
    /// this emitter does not repeat those checks.
    fn lower_matrix_applica(
        &mut self,
        matrix: &MirPlace,
        vector: &MirPlace,
        rows: u8,
        columns: u8,
        elem_ty: MirType,
        vector_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let mut fields = Vec::with_capacity(usize::from(rows));
        for row in 0..rows {
            let mut acc = self.assign_temp(
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: matrix_cell_operand(matrix, row, 0),
                    rhs: vector_lane_operand(vector, 0),
                },
                elem_ty,
                expr.span,
            );
            for column in 1..columns {
                let product = self.assign_temp(
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: matrix_cell_operand(matrix, row, column),
                        rhs: vector_lane_operand(vector, column),
                    },
                    elem_ty,
                    expr.span,
                );
                acc = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: acc, rhs: product },
                    elem_ty,
                    expr.span,
                );
            }
            fields.push(MirAggregateItem::Operand(acc));
        }
        self.construct_temp(
            MirAggregateKind::Vector,
            MirAggregateFields::Ordered(fields),
            vector_ty,
            expr.span,
        )
    }

    /// Permute row-major `[R,C]` cells into `[C,R]` without arithmetic or re-evaluation.
    fn lower_matrix_transpone(
        &mut self,
        matrix: &MirPlace,
        rows: u8,
        columns: u8,
        result_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for column in 0..columns {
            for row in 0..rows {
                fields.push(MirAggregateItem::Operand(matrix_cell_operand(matrix, row, column)));
            }
        }
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        )
    }

    /// Build a nullable inverse for 2x2 or affine 4x4 matrices.
    ///
    /// Other or nonsquare shapes record an error and yield a placeholder `None` operand, not an
    /// accepted inverse. The 4x4 path assumes affine input; it does not inspect the bottom row.
    fn lower_matrix_inversa(
        &mut self,
        matrix: &MirPlace,
        rows: u8,
        columns: u8,
        elem_ty: MirType,
        matrix_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        if rows != columns {
            self.errors
                .push(MirError::unsupported(expr.span, "matrix inversa requires square shape"));
            return self.assign_temp(MirValueKind::Option(MirOptionOp::None), option_ty, expr.span);
        }
        match rows {
            2 => self.lower_matrix_inversa_2x2(matrix, elem_ty, matrix_ty, option_ty, expr),
            4 => self.lower_matrix_inversa_affine_4x4(matrix, elem_ty, matrix_ty, option_ty, expr),
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "matrix inversa CPU subset admits only 2x2 and affine 4x4",
                ));
                self.assign_temp(MirValueKind::Option(MirOptionOp::None), option_ty, expr.span)
            }
        }
    }

    /// Compute `ad - bc` and build the adjugate only on the invertible branch.
    fn lower_matrix_inversa_2x2(
        &mut self,
        matrix: &MirPlace,
        elem_ty: MirType,
        matrix_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let a = matrix_cell_operand(matrix, 0, 0);
        let b = matrix_cell_operand(matrix, 0, 1);
        let c = matrix_cell_operand(matrix, 1, 0);
        let d = matrix_cell_operand(matrix, 1, 1);
        let ad = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a.clone(), rhs: d.clone() },
            elem_ty,
            expr.span,
        );
        let bc = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: b.clone(), rhs: c.clone() },
            elem_ty,
            expr.span,
        );
        let det = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Sub, lhs: ad, rhs: bc }, elem_ty, expr.span);
        self.lower_matrix_inversa_with_det(det, elem_ty, option_ty, expr, |this, inv_det| {
            this.lower_matrix_2x2_inverse_with_det(a, b, c, d, inv_det, elem_ty, matrix_ty, expr)
        })
    }

    /// Invert the upper-left 3x3 and last-column translation, assuming affine bottom row
    /// `[0,0,0,1]`.
    ///
    /// No affine-row check is emitted; callers must respect this supported subset.
    fn lower_matrix_inversa_affine_4x4(
        &mut self,
        matrix: &MirPlace,
        elem_ty: MirType,
        matrix_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let a00 = matrix_cell_operand(matrix, 0, 0);
        let a01 = matrix_cell_operand(matrix, 0, 1);
        let a02 = matrix_cell_operand(matrix, 0, 2);
        let a10 = matrix_cell_operand(matrix, 1, 0);
        let a11 = matrix_cell_operand(matrix, 1, 1);
        let a12 = matrix_cell_operand(matrix, 1, 2);
        let a20 = matrix_cell_operand(matrix, 2, 0);
        let a21 = matrix_cell_operand(matrix, 2, 1);
        let a22 = matrix_cell_operand(matrix, 2, 2);
        let tx = matrix_cell_operand(matrix, 0, 3);
        let ty = matrix_cell_operand(matrix, 1, 3);
        let tz = matrix_cell_operand(matrix, 2, 3);

        let t0 = self.mul_sub_mul(&a11, &a22, &a12, &a21, elem_ty, expr.span);
        let t1 = self.mul_sub_mul(&a10, &a22, &a12, &a20, elem_ty, expr.span);
        let t2 = self.mul_sub_mul(&a10, &a21, &a11, &a20, elem_ty, expr.span);
        let p0 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a00.clone(), rhs: t0 },
            elem_ty,
            expr.span,
        );
        let p1 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a01.clone(), rhs: t1 },
            elem_ty,
            expr.span,
        );
        let p2 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a02.clone(), rhs: t2 },
            elem_ty,
            expr.span,
        );
        let det01 = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Sub, lhs: p0, rhs: p1 }, elem_ty, expr.span);
        let det = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Add, lhs: det01, rhs: p2 },
            elem_ty,
            expr.span,
        );

        self.lower_matrix_inversa_with_det(det, elem_ty, option_ty, expr, |this, inv_det| {
            this.lower_matrix_3x3_inverse_with_det(
                &a00, &a01, &a02, &a10, &a11, &a12, &a20, &a21, &a22, &tx, &ty, &tz, &inv_det, elem_ty, matrix_ty, expr,
            )
        })
    }

    /// Branch on `det > 1e-6 || det < -1e-6` before taking its reciprocal.
    ///
    /// Only the true arm invokes `build`; the other stores `None`. Both write a temp for the join.
    fn lower_matrix_inversa_with_det<F>(
        &mut self,
        det: MirOperand,
        elem_ty: MirType,
        option_ty: MirType,
        expr: &HirExpression,
        build: F,
    ) -> MirOperand
    where
        F: FnOnce(&mut Self, MirOperand) -> MirOperand,
    {
        let eps = MirOperand::Constant(MirConstant::Float(0.000_001));
        let neg_eps = MirOperand::Constant(MirConstant::Float(-0.000_001));
        let gt = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Gt, lhs: det.clone(), rhs: eps },
            MirType::semantic(self.types.primitive(radix_semantic::Primitive::Bivalens)),
            expr.span,
        );
        let lt = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Lt, lhs: det.clone(), rhs: neg_eps },
            MirType::semantic(self.types.primitive(radix_semantic::Primitive::Bivalens)),
            expr.span,
        );
        let invertible = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Or, lhs: gt, rhs: lt },
            MirType::semantic(self.types.primitive(radix_semantic::Primitive::Bivalens)),
            expr.span,
        );

        let result = self.push_temp(option_ty, expr.span);
        let ok_id = self.fresh_block(expr.span);
        let nil_id = self.fresh_block(expr.span);
        let join_id = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: invertible, then_block: ok_id, else_block: nil_id },
            expr.span,
        );

        self.switch_to(ok_id);
        {
            let one = MirOperand::Constant(MirConstant::Float(1.0));
            let inv_det = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::Div, lhs: one, rhs: det },
                elem_ty,
                expr.span,
            );
            let inverse = build(self, inv_det);
            let some = self.assign_temp(MirValueKind::Option(MirOptionOp::Some(inverse)), option_ty, expr.span);
            let value = self.new_value(MirValueKind::Operand(some), option_ty, expr.span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span: expr.span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), expr.span);
        }

        self.switch_to(nil_id);
        {
            let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), option_ty, expr.span);
            let value = self.new_value(MirValueKind::Operand(none), option_ty, expr.span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span: expr.span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), expr.span);
        }

        self.switch_to(join_id);
        MirOperand::Temp(result)
    }

    /// Build row-major `[[d,-b],[-c,a]] * inv_det` after the determinant check.
    fn lower_matrix_2x2_inverse_with_det(
        &mut self,
        a: MirOperand,
        b: MirOperand,
        c: MirOperand,
        d: MirOperand,
        inv_det: MirOperand,
        elem_ty: MirType,
        matrix_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let d_s = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: d, rhs: inv_det.clone() },
            elem_ty,
            expr.span,
        );
        let neg_b = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: b }, elem_ty, expr.span);
        let neg_b_s = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: neg_b, rhs: inv_det.clone() },
            elem_ty,
            expr.span,
        );
        let neg_c = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: c }, elem_ty, expr.span);
        let neg_c_scaled = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: neg_c, rhs: inv_det.clone() },
            elem_ty,
            expr.span,
        );
        let a_s = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a, rhs: inv_det },
            elem_ty,
            expr.span,
        );
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(d_s),
                MirAggregateItem::Operand(neg_b_s),
                MirAggregateItem::Operand(neg_c_scaled),
                MirAggregateItem::Operand(a_s),
            ]),
            matrix_ty,
            expr.span,
        )
    }

    /// Assemble the affine 4x4 inverse from cofactors and translation `-R^-1 * t`.
    ///
    /// `inv_det` is already checked; the bottom row is synthesized as `[0,0,0,1]`.
    fn lower_matrix_3x3_inverse_with_det(
        &mut self,
        a00: &MirOperand,
        a01: &MirOperand,
        a02: &MirOperand,
        a10: &MirOperand,
        a11: &MirOperand,
        a12: &MirOperand,
        a20: &MirOperand,
        a21: &MirOperand,
        a22: &MirOperand,
        tx: &MirOperand,
        ty: &MirOperand,
        tz: &MirOperand,
        inv_det: &MirOperand,
        elem_ty: MirType,
        matrix_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let i00 = self.scaled_mul_sub_mul(a11, a22, a12, a21, inv_det, elem_ty, expr.span);
        let i01 = self.scaled_mul_sub_mul(a02, a21, a01, a22, inv_det, elem_ty, expr.span);
        let i02 = self.scaled_mul_sub_mul(a01, a12, a02, a11, inv_det, elem_ty, expr.span);
        let i10 = self.scaled_mul_sub_mul(a12, a20, a10, a22, inv_det, elem_ty, expr.span);
        let i11 = self.scaled_mul_sub_mul(a00, a22, a02, a20, inv_det, elem_ty, expr.span);
        let i12 = self.scaled_mul_sub_mul(a02, a10, a00, a12, inv_det, elem_ty, expr.span);
        let i20 = self.scaled_mul_sub_mul(a10, a21, a11, a20, inv_det, elem_ty, expr.span);
        let i21 = self.scaled_mul_sub_mul(a01, a20, a00, a21, inv_det, elem_ty, expr.span);
        let i22 = self.scaled_mul_sub_mul(a00, a11, a01, a10, inv_det, elem_ty, expr.span);

        let ntx = self.neg_dot3(&i00, &i01, &i02, tx, ty, tz, elem_ty, expr.span);
        let nty = self.neg_dot3(&i10, &i11, &i12, tx, ty, tz, elem_ty, expr.span);
        let ntz = self.neg_dot3(&i20, &i21, &i22, tx, ty, tz, elem_ty, expr.span);
        let zero = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
            elem_ty,
            expr.span,
        );
        let one = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
            elem_ty,
            expr.span,
        );
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(i00),
                MirAggregateItem::Operand(i01),
                MirAggregateItem::Operand(i02),
                MirAggregateItem::Operand(ntx),
                MirAggregateItem::Operand(i10),
                MirAggregateItem::Operand(i11),
                MirAggregateItem::Operand(i12),
                MirAggregateItem::Operand(nty),
                MirAggregateItem::Operand(i20),
                MirAggregateItem::Operand(i21),
                MirAggregateItem::Operand(i22),
                MirAggregateItem::Operand(ntz),
                MirAggregateItem::Operand(zero.clone()),
                MirAggregateItem::Operand(zero.clone()),
                MirAggregateItem::Operand(zero),
                MirAggregateItem::Operand(one),
            ]),
            matrix_ty,
            expr.span,
        )
    }

    /// Emit the typed cofactor term `a*b - c*d` without host-side arithmetic.
    fn mul_sub_mul(
        &mut self,
        a: &MirOperand,
        b: &MirOperand,
        c: &MirOperand,
        d: &MirOperand,
        elem_ty: MirType,
        span: radix_lexer::Span,
    ) -> MirOperand {
        let ab = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: a.clone(), rhs: b.clone() },
            elem_ty,
            span,
        );
        let cd = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: c.clone(), rhs: d.clone() },
            elem_ty,
            span,
        );
        self.assign_temp(MirValueKind::Binary { op: MirBinOp::Sub, lhs: ab, rhs: cd }, elem_ty, span)
    }

    /// Scale a typed cofactor term by the already computed reciprocal determinant.
    fn scaled_mul_sub_mul(
        &mut self,
        a: &MirOperand,
        b: &MirOperand,
        c: &MirOperand,
        d: &MirOperand,
        scale: &MirOperand,
        elem_ty: MirType,
        span: radix_lexer::Span,
    ) -> MirOperand {
        let raw = self.mul_sub_mul(a, b, c, d, elem_ty, span);
        self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: raw, rhs: scale.clone() },
            elem_ty,
            span,
        )
    }

    /// Emit the negated three-term dot product used to transform affine translation.
    fn neg_dot3(
        &mut self,
        r0: &MirOperand,
        r1: &MirOperand,
        r2: &MirOperand,
        x: &MirOperand,
        y: &MirOperand,
        z: &MirOperand,
        elem_ty: MirType,
        span: radix_lexer::Span,
    ) -> MirOperand {
        let p0 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: r0.clone(), rhs: x.clone() },
            elem_ty,
            span,
        );
        let p1 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: r1.clone(), rhs: y.clone() },
            elem_ty,
            span,
        );
        let p2 = self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Mul, lhs: r2.clone(), rhs: z.clone() },
            elem_ty,
            span,
        );
        let s01 = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Add, lhs: p0, rhs: p1 }, elem_ty, span);
        let sum = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Add, lhs: s01, rhs: p2 }, elem_ty, span);
        self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: sum }, elem_ty, span)
    }

    /// Contract `[M,K]` with `[K,N]` into all row-major `[M,N]` result cells.
    ///
    /// Rejects mismatched inner/result dimensions and results above 4x4. Error paths return a
    /// scalar placeholder solely to continue construction; accumulated errors prevent publication.
    /// Completed cells pass through `stored_lane` for the selected checked-store policy.
    fn lower_matrix_matmul(
        &mut self,
        lhs: &MirPlace,
        rhs: &MirPlace,
        rows: u8,
        columns: u8,
        rhs_rows: u8,
        rhs_columns: u8,
        elem_ty: MirType,
        expr: &HirExpression,
    ) -> MirOperand {
        let Some(result_ty) = self.expr_ty(expr) else {
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                elem_ty,
                expr.span,
            );
        };
        if rhs_rows != columns {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix matmul inner dimension mismatch before MIR lowering",
            ));
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                elem_ty,
                expr.span,
            );
        }
        let declared = match self.types.get(result_ty.semantic_id()) {
            Type::Matrix(_, shape) => radix_semantic::literal_matrix_shape(*shape, self.types),
            _ => None,
        };
        if !matches!(declared, Some((r, c)) if r == rows && c == rhs_columns) {
            self.errors.push(MirError::unsupported(
                expr.span,
                "matrix matmul result shape before MIR lowering",
            ));
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                elem_ty,
                expr.span,
            );
        }
        if rows > 4 || rhs_columns > 4 {
            self.errors
                .push(MirError::unsupported(expr.span, "matrix matmul result exceeds 4x4 CPU subset"));
            return self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                elem_ty,
                expr.span,
            );
        }
        let checked = self.register_lanes_are_checked(expr);
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(rhs_columns));
        for row in 0..rows {
            for column in 0..rhs_columns {
                let mut acc = self.assign_temp(
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: matrix_cell_operand(lhs, row, 0),
                        rhs: matrix_cell_operand(rhs, 0, column),
                    },
                    elem_ty,
                    expr.span,
                );
                for k in 1..columns {
                    let product = self.assign_temp(
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: matrix_cell_operand(lhs, row, k),
                            rhs: matrix_cell_operand(rhs, k, column),
                        },
                        elem_ty,
                        expr.span,
                    );
                    acc = self.assign_temp(
                        MirValueKind::Binary { op: MirBinOp::Add, lhs: acc, rhs: product },
                        elem_ty,
                        expr.span,
                    );
                }
                let mut lanes = super::register_lift::MatrixLanes { builder: self, span: expr.span };
                fields.push(MirAggregateItem::Operand(stored_lane(&mut lanes, acc, elem_ty, checked)));
            }
        }
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        )
    }

    /// Apply shared lane arithmetic and store policy to matching row-major matrix cells.
    ///
    /// Dimensions and element/result types are supplied by the admitted method call.
    fn lower_matrix_elementwise_op(
        &mut self,
        lhs: MirPlace,
        rhs: MirPlace,
        (rows, columns): (u8, u8),
        op: MirLaneOp,
        (elem_ty, matrix_ty): (MirType, MirType),
        expr: &HirExpression,
    ) -> MirOperand {
        let lane_op = LaneOp {
            op,
            checked: self.register_lanes_are_checked(expr),
            lane_tys: (elem_ty, elem_ty),
            element: elem_ty,
            types: self.types,
        };
        self.matrix_lane_cells(
            &lane_op,
            (rows, columns),
            (&LaneSource::Cells(lhs), &LaneSource::Cells(rhs)),
            matrix_ty,
            expr.span,
        )
    }

    /// Make an operand addressable for aggregate projections, preserving existing projections.
    ///
    /// Places pass through and temps become temp places; constants/value IDs are assigned to a new
    /// `ty`-typed temp. Unlike `vector_operand_place`, projected places need not be flattened.
    /// Requires a matching operand type and an open block when a copy is necessary.
    pub(super) fn value_base_place(&mut self, operand: MirOperand, ty: MirType, span: Span) -> MirPlace {
        match operand {
            MirOperand::Place(place) => place,
            MirOperand::Temp(id) => MirPlace::temp(id),
            MirOperand::Value(_) | MirOperand::Constant(_) => {
                let temp = self.push_temp(ty, span);
                self.assign(MirPlace::temp(temp), operand, ty, span);
                MirPlace::temp(temp)
            }
        }
    }

    /// Compose `x / (1 + exp(-x))` from existing tensor/unary intrinsics, evaluating `x` once.
    fn lower_tensor_silu(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let tensor_ty = self.expr_ty(expr)?;
        let x = self.lower_expr_value(receiver)?;
        let negated = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorNeg),
            vec![x.clone()],
            tensor_ty,
            expr.span,
        );
        let exponent =
            self.assign_temp(MirValueKind::Unary { op: MirUnOp::Exp, operand: negated }, tensor_ty, expr.span);
        let denominator = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
            vec![exponent, MirOperand::Constant(MirConstant::Float(1.0))],
            tensor_ty,
            expr.span,
        );
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorDiv),
            vec![x, denominator],
            tensor_ty,
            expr.span,
        ))
    }

    /// Recognize the numeric `potentia` row, which needs an expansion rather than a late method
    /// call.
    ///
    /// Other numeric method twins normally arrive as operator HIR; no matching numeric row is a
    /// no-op.
    fn lower_numeric_operator_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if method_name != "potentia" {
            return None;
        }
        let receiver_ty = receiver.ty?;
        let normalized = self.normalized_type(receiver_ty);
        let entry = radix_intrinsics::lookup_method_for_type(normalized, method_name, args.len())?;
        if !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric) {
            return None;
        }
        self.lower_potentia(receiver, receiver_ty, args, expr)
    }

    /// Dispatch integer and float exponentiation; other receiver families return `None`.
    fn lower_potentia(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        match self.normalized_type(receiver_ty) {
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
                self.lower_integer_potentia(receiver, receiver_ty, args, expr)
            }
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
                self.lower_fractus_potentia(receiver, args, expr)
            }
            _ => None,
        }
    }

    /// Emit repeated squaring with a nonnegative exponent and a typed accumulator initialized to
    /// one.
    ///
    /// Operands evaluate once. Mutable locals carry loop state across blocks; skipping the last
    /// unneeded square avoids spurious overflow. Decimal counts convert once to plain integers so
    /// halving uses integer two rather than a scaled decimal carrier. Negative exponents panic.
    fn lower_integer_potentia(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let [arg] = args else {
            return None;
        };
        let decimal = self.is_decimal_receiver(receiver_ty);
        let numerus_ty = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let base = self.lower_expr_value(receiver)?;
        let argument = self.lower_expr_value(&arg.expr)?;
        let argument_ty = self.expr_ty(&arg.expr)?;
        let destination = self.push_temp(ty, expr.span);
        let accumulator = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: accumulator, name: None, ty, mutable: true, span: expr.span });
        let base_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: base_local, name: None, ty, mutable: true, span: expr.span });
        // Decimal division by raw Int(2) would divide by 2e-8, growing rather than halving counts.
        let (exponent_ty, exponent) = if decimal {
            // Convert a typed decimal source, not the untyped MIR literal's integer interpretation.
            let argument_temp = self.assign_new_temp(MirValueKind::Operand(argument), argument_ty, expr.span);
            let converted = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: argument_ty,
                    target_ty: numerus_ty,
                    params: Vec::new(),
                    recovery: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Temp(argument_temp)],
                numerus_ty,
                expr.span,
            );
            (numerus_ty, converted)
        } else {
            (argument_ty, argument)
        };
        let exponent_local = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: exponent_local,
            name: None,
            ty: exponent_ty,
            mutable: true,
            span: expr.span,
        });
        let accumulator_place = MirPlace::local(accumulator);
        let base_place = MirPlace::local(base_local);
        let exponent_place = MirPlace::local(exponent_local);
        // The raw decimal carrier Int(1) is not mathematical one.
        let accumulator_start = if decimal {
            self.lower_decimal_one(ty, numerus_ty, expr.span)
        } else {
            MirOperand::Constant(MirConstant::Int(1))
        };
        self.assign(accumulator_place.clone(), accumulator_start, ty, expr.span);
        self.assign(base_place.clone(), base, ty, expr.span);
        self.assign(exponent_place.clone(), exponent, exponent_ty, expr.span);

        let done =
            self.emit_potentia_loop(&accumulator_place, &base_place, &exponent_place, exponent_ty, ty, expr.span);
        self.switch_to(done);
        self.assign(MirPlace::temp(destination), MirOperand::Place(accumulator_place), ty, expr.span);
        Some(MirOperand::Temp(destination))
    }

    /// Whether exponentiation uses a width-scaled decimal carrier after alias normalization.
    fn is_decimal_receiver(&self, receiver_ty: TypeId) -> bool {
        matches!(
            self.normalized_type(receiver_ty),
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal()
        )
    }

    /// Convert plain integer one into the decimal accumulator type.
    ///
    /// A bare `Int(1)` stored directly would mean the raw scaled carrier, not decimal one.
    fn lower_decimal_one(&mut self, target_ty: MirType, numerus_ty: MirType, span: Span) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: numerus_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Constant(MirConstant::Int(1))],
            target_ty,
            span,
        )
    }

    /// Update initialized accumulator/base/exponent places by repeated squaring and return the exit
    /// block.
    ///
    /// Reject negative counts before iteration. The caller switches to the returned block; all loop
    /// state is addressable storage, and the base is squared only when another iteration remains.
    fn emit_potentia_loop(
        &mut self,
        accumulator_place: &MirPlace,
        base_place: &MirPlace,
        exponent_place: &MirPlace,
        exponent_ty: MirType,
        ty: MirType,
        span: Span,
    ) -> MirBlockId {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let loop_check = self.fresh_block(span);
        let body = self.fresh_block(span);
        let multiply = self.fresh_block(span);
        let shift = self.fresh_block(span);
        let square = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.trap_negative_potentia_exponent(exponent_place, loop_check, span);

        self.switch_to(loop_check);
        let has_exponent = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_exponent, then_block: body, else_block: done },
            span,
        );

        self.switch_to(body);
        let odd_part = self.binary_temp(
            MirBinOp::Mod,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            exponent_ty,
            span,
        );
        let is_odd = self.binary_temp(
            MirBinOp::NotEq,
            odd_part,
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_odd, then_block: multiply, else_block: shift },
            span,
        );

        self.switch_to(multiply);
        let product = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(accumulator_place.clone()),
            MirOperand::Place(base_place.clone()),
            ty,
            span,
        );
        self.assign(accumulator_place.clone(), product, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(shift), span);

        self.switch_to(shift);
        let half = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            exponent_ty,
            span,
        );
        self.assign(exponent_place.clone(), half, exponent_ty, span);
        let has_more = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_more, then_block: square, else_block: loop_check },
            span,
        );

        self.switch_to(square);
        let squared = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(base_place.clone()),
            MirOperand::Place(base_place.clone()),
            ty,
            span,
        );
        self.assign(base_place.clone(), squared, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(loop_check), span);
        done
    }

    /// Branch nonnegative exponents to `proceed`; negative counts panic rather than take an error
    /// channel.
    fn trap_negative_potentia_exponent(&mut self, exponent: &MirPlace, proceed: MirBlockId, span: Span) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(exponent.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        let trap = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: negative, then_block: trap, else_block: proceed },
            span,
        );
        self.switch_to(trap);
        let message = MirOperand::Constant(MirConstant::String(self.context.diagnostic_potentia_negative_exponent));
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    /// Replace an addressable plain list with its sorted result for zero-argument `ordina`.
    ///
    /// Access markers are peeled for dispatch. Other receivers/methods/arities return `None`; the
    /// successful operation stores back to the receiver and yields unit.
    fn lower_lista_ordina(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if method_name != "ordina" || !args.is_empty() {
            return None;
        }
        let payload_ty = self.method_receiver_payload_id(receiver.ty?);
        if !matches!(self.normalized_type(payload_ty), Type::Array(_)) {
            return None;
        }

        let collection_ty = self.expr_ty(receiver)?;
        let (place, ty) = self.lower_assignment_place_with_fallback(receiver, collection_ty)?;
        let sorted = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Sort),
            vec![MirOperand::Place(place.clone())],
            ty,
            expr.span,
        );
        self.assign(place, sorted, ty, expr.span);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Build ABI-order operands from known defaults and omitted-optional metadata for `callee`.
    ///
    /// Analysis must arrange positions and check arity; names are not resolved here. A sole spread
    /// expands only for multiple required known parameters. Local metadata wins; imported metadata
    /// applies only if it covers all actual arguments. Otherwise lower as given. Missing required
    /// arguments diagnose; empty input may synthesize defaults. Child failure returns `None`.
    pub(super) fn lower_direct_call_args(
        &mut self,
        callee: DefId,
        args: &[HirCallArg],
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        if args.len() == 1
            && args[0].spread
            && let Some(params) = self.context.function_params.get(&callee)
            && params.len() > 1
            && params.iter().all(|param| !param.optional)
        {
            return self.lower_spread_call_args(&args[0].expr, params.len(), span);
        }

        if let Some(params) = self.context.callable_param_lower_meta(callee) {
            let mut lowered = Vec::with_capacity(params.len());
            for (index, param) in params.iter().enumerate() {
                if let Some(arg) = args.get(index) {
                    lowered.push(self.lower_call_arg_value(&arg.expr)?);
                } else if let Some(default) = param.default {
                    lowered.push(self.lower_call_arg_value(default)?);
                } else if param.optional {
                    lowered.push(self.omitted_optional_operand(param.ty, span));
                } else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "call missing required argument before MIR lowering completed",
                    ));
                    return None;
                }
            }
            return Some(lowered);
        }

        // Short imported metadata must not silently drop trailing actual arguments.
        if let Some(params) = self.context.imported_function_params.get(&callee).cloned()
            && params.len() >= args.len()
        {
            let mut lowered = Vec::with_capacity(params.len());
            for (index, param) in params.iter().enumerate() {
                if let Some(arg) = args.get(index) {
                    lowered.push(self.lower_call_arg_value(&arg.expr)?);
                } else if let Some(default) = &param.default {
                    lowered.push(self.lower_call_arg_value(default)?);
                } else if param.optional {
                    lowered.push(self.omitted_optional_operand(None, span));
                } else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "call missing required argument before MIR lowering completed",
                    ));
                    return None;
                }
            }
            return Some(lowered);
        }

        let mut lowered = Vec::with_capacity(args.len());
        for arg in args {
            lowered.push(self.lower_call_arg_value(&arg.expr)?);
        }
        Some(lowered)
    }

    /// Evaluate a spread once into storage, then project the fixed number of positional arguments.
    ///
    /// Semantic analysis must have proved the collection has this arity; no length check is
    /// emitted.
    fn lower_spread_call_args(&mut self, spread: &HirExpression, arity: usize, span: Span) -> Option<Vec<MirOperand>> {
        let collection = self.lower_expr_value(spread)?;
        let collection_ty = self.expr_ty(spread)?;
        let temp = self.push_temp(collection_ty, span);
        self.assign(MirPlace::temp(temp), collection, collection_ty, span);
        let mut args = Vec::with_capacity(arity);
        for index in 0..arity {
            #[expect(
                clippy::cast_possible_wrap,
                reason = "call arity is bounded by source program size, far below i64::MAX"
            )]
            let index_operand = MirOperand::Constant(MirConstant::Int(index as i64));
            args.push(MirOperand::Place(MirPlace {
                base: radix_mir::MirPlaceBase::Temp(temp),
                projections: vec![MirProjection::Index(index_operand)],
            }));
        }
        Some(args)
    }

    /// Find the contract method for an access-peeled receiver type parameter's enclosing bound.
    ///
    /// `None` means no such bound, parameter type, or receiver type is available.
    fn bound_method_target(&self, receiver: &HirExpression, method: Symbol) -> Option<DefId> {
        let receiver_ty = receiver.ty?;
        let (_, payload) = self.types.peel_access_marker(receiver_ty);
        let Type::Param(param) = self.types.get(payload) else {
            return None;
        };
        self.bound_methods.get(&(*param, method)).copied()
    }

    /// Find a concrete struct method by resolved receiver definition and canonical method symbol.
    fn genus_method_target(&self, receiver: &HirExpression, method: Symbol) -> Option<MethodTarget> {
        let receiver_ty = receiver.ty?;
        let def_id = self.method_receiver_struct_def(receiver_ty)?;
        self.context.method_targets.get(&(def_id, method)).copied()
    }

    /// Lower analyzed definition, provider, constructor, or callable-value calls.
    ///
    /// Callable values reject explicit type arguments. Known functions support defaults/spreads;
    /// generators construct cursors, async calls use success payloads, and linked signatures supply
    /// missing generator/error facts. `conversion` is an optional analyzed error row. Most routes
    /// check shapes before calling. Returns temp/unit, or `None` for diagnosed missing/unsupported
    /// facts or failed/divergent children.
    pub(super) fn lower_call(
        &mut self,
        callee: &HirExpression,
        type_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let HirExpressionKind::OptionalChain(object, HirOptionalChainKind::Member(method)) = &callee.kind
            && let Some(object_ty) = object.ty
            && let Type::Option(inner) = *self.types.get(self.method_receiver_payload_id(object_ty))
            && let Some(def) = self.method_receiver_struct_def(inner)
            && let Some(target) = self.context.method_targets.get(&(def, *method)).copied()
        {
            let base = self.lower_expr_value(object)?;
            let ty = self.expr_ty(expr)?;
            let operands_effect_free = args.iter().all(|arg| arg.expr.is_effect_free_operand());
            return self.lower_option_chain_guarded(
                &base,
                object.ty,
                operands_effect_free,
                ty,
                expr.span,
                |this, captured_base| {
                    let mut call_args = Vec::with_capacity(args.len() + 1);
                    call_args.push(captured_base.clone());
                    call_args.extend(this.lower_hir_call_args(args)?);
                    this.emit_call_shape_check(expr.id, &call_args, 1, expr.span)?;
                    Some(MirOptionChainLink::Call {
                        callee: MirCallee::definition_with_type_args(target.def_id, Vec::new()),
                        args: call_args,
                    })
                },
            );
        }

        let value_callee = match &callee.kind {
            HirExpressionKind::Path(def_id)
                if self.bindings.contains_key(def_id) || self.captured_bindings.contains_key(def_id) =>
            {
                Some(self.lower_path(*def_id, callee)?)
            }
            HirExpressionKind::Path(_) => None,
            _ => Some(self.lower_expr_value(callee)?),
        };
        if let Some(callee_operand) = value_callee {
            if !type_args.is_empty() {
                self.errors
                    .push(MirError::unsupported(expr.span, "call-site type arguments on callable values"));
                return None;
            }
            let lowered_args = self.lower_positional_call_args(args)?;
            self.emit_call_shape_check(expr.id, &lowered_args, 0, expr.span)?;
            let ty = self.expr_ty(expr)?;
            if let Some(error_ty) = self.callable_error_ty(callee) {
                return Some(
                    self.lower_failable_call(
                        self.closure_callee_for_operand(&callee_operand)
                            .map_or_else(|| MirCallee::Value(callee_operand.clone()), MirCallee::Closure),
                        lowered_args,
                        ty,
                        error_ty,
                        conversion,
                        expr.span,
                    ),
                );
            }
            return Some(self.call_value_operand(callee_operand, lowered_args, ty, expr.span));
        }

        let HirExpressionKind::Path(def_id) = &callee.kind else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "call through a callee that is not a path or value callee",
            ));
            return None;
        };

        if let Some(builtin) = self.context.gpu_builtins.get(def_id).copied() {
            if !args.is_empty() {
                self.errors
                    .push(MirError::unsupported(expr.span, "GPU builtin call with arguments"));
                return None;
            }
            self.emit_call_shape_check(expr.id, &[], 0, expr.span)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.runtime_call_value(MirIntrinsic::GpuBuiltin(builtin), Vec::new(), ty, expr.span));
        }

        let lowered_args = self.lower_direct_call_args(*def_id, args, expr.span)?;
        let ty = self.expr_ty(expr)?;
        let callee_async = self
            .context
            .function_async
            .get(def_id)
            .copied()
            .unwrap_or(false)
            || self.callable_is_async(callee);
        let ty = if callee_async { self.async_payload_ty(ty) } else { ty };

        if let Some(import) = self.context.provider_imports.get(def_id).cloned() {
            self.emit_call_shape_check(expr.id, &lowered_args, 0, expr.span)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Provider(MirProvider { kind: import.kind, module: import.module, name: import.item }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        if self.context.variant_parents.contains_key(def_id) {
            self.emit_call_shape_check(expr.id, &lowered_args, 0, expr.span)?;
            let fields = self.variant_payload(*def_id, lowered_args, expr.span);
            let ty = self.variant_value_ty(expr)?;
            return Some(self.construct_temp(MirAggregateKind::EnumVariant(*def_id), fields, ty, expr.span));
        }

        let explicit_type_args = type_args.iter().copied().map(MirType::semantic).collect();

        // Linked IDs can be allocated after this module's context tables. Preserve generator
        // behavior from the callee signature instead of emitting a mismatched ordinary call.
        if !self
            .context
            .function_generator
            .get(def_id)
            .copied()
            .unwrap_or(false)
            && self.callable_is_generator(callee)
        {
            self.emit_call_shape_check(expr.id, &lowered_args, 0, expr.span)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::CursorStream(radix_mir::MirCursorStream { callee: *def_id, stepped: false }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        // Linked signatures can likewise be the only remaining source of an error channel.
        if !self.context.function_errors.contains_key(def_id)
            && !self
                .context
                .function_generator
                .get(def_id)
                .copied()
                .unwrap_or(false)
            && !self.callable_is_generator(callee)
            && let Some(error_ty) = self
                .callable_error_ty(callee)
                .or_else(|| self.callable_async_error_ty(callee))
        {
            let callee = MirCallee::definition_with_type_args(*def_id, explicit_type_args);
            return Some(self.lower_failable_call(callee, lowered_args, ty, error_ty, conversion, expr.span));
        }

        self.lower_definition_call(*def_id, explicit_type_args, lowered_args, conversion, 0, expr)
    }

    /// Lower an argument while preserving a contextual integer/decimal/word/range constant type.
    ///
    /// A bare MIR integer has no sized slot identity, so admitted scalar constants are materialized
    /// in a HIR-typed temp. Other operands and untyped constants pass through. Infinite-width
    /// integers are not fixed scalar slots. Child failure returns `None`; names/spread/access
    /// markers are outside this contract.
    pub(super) fn lower_call_arg_value(&mut self, arg: &HirExpression) -> Option<MirOperand> {
        let value = self.lower_expr_value(arg)?;
        if !matches!(value, MirOperand::Constant(MirConstant::Int(_) | MirConstant::UInt(_))) {
            return Some(value);
        }
        let Some(ty) = arg.ty else {
            return Some(value);
        };
        let sized = match self.normalized_type(self.types.peel_access_marker(ty).1) {
            Type::SizedNumeric(Primitive::Numerus, width) => width.integer_range().is_some() || width.is_decimal(),
            Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. } => true,
            _ => false,
        };
        Some(if sized {
            self.assign_temp(MirValueKind::Operand(value), MirType::semantic(ty), arg.span)
        } else {
            value
        })
    }

    /// Lower positional expressions in order with contextual constant typing.
    ///
    /// No defaults, spread expansion, or name handling. Empty input yields an empty vector; failed
    /// children return `None`, retaining prior emission.
    pub(super) fn lower_positional_call_args(&mut self, args: &[HirCallArg]) -> Option<Vec<MirOperand>> {
        let mut lowered = Vec::with_capacity(args.len());
        for arg in args {
            lowered.push(self.lower_call_arg_value(&arg.expr)?);
        }
        Some(lowered)
    }

    /// Apply an optional registered error conversion before returning through the declared channel.
    ///
    /// No row leaves the operand unchanged. A failable row uses `TryCall` and returns its own error
    /// on failure; semantic analysis must have checked that error against the enclosing channel.
    fn lower_propagated_error(
        &mut self,
        error_temp: MirTempId,
        destination_ty: MirType,
        conversion: Option<DefId>,
        span: Span,
    ) -> MirOperand {
        let Some(arm) = conversion else {
            return MirOperand::Temp(error_temp);
        };
        let converted = self.push_temp(destination_ty, span);
        // A conversion row can itself fail. Its error must use a terminator, not an ordinary Call.
        let Some(row_err_ty) = self.context.function_errors.get(&arm).copied() else {
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(converted)),
                    callee: MirCallee::definition(arm),
                    args: vec![MirOperand::Temp(error_temp)],
                },
                span,
            });
            return MirOperand::Temp(converted);
        };
        let ok_block = self.fresh_block(span);
        let error_block = self.fresh_block(span);
        let row_error_temp = self.push_temp(row_err_ty, span);
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: Some(MirPlace::temp(converted)),
                callee: MirCallee::definition(arm),
                args: vec![MirOperand::Temp(error_temp)],
                ok_block,
                error_place: MirPlace::temp(row_error_temp),
                error_block,
            },
            span,
        );
        self.switch_to(error_block);
        self.terminate_current(MirTerminatorKind::ReturnError(MirOperand::Temp(row_error_temp)), span);
        self.switch_to(ok_block);
        MirOperand::Temp(converted)
    }

    /// Choose a call-site error row, or recover an exact registered source/destination pair.
    ///
    /// Assignable errors need no inferred row. `None` leaves the raw error for final MIR validation
    /// to accept or reject; no transitive conversion search is attempted.
    fn declared_error_conversion(
        &self,
        source_ty: MirType,
        destination_ty: MirType,
        call_site: Option<DefId>,
    ) -> Option<DefId> {
        if call_site.is_some()
            || self
                .types
                .is_assignable(source_ty.semantic_id(), destination_ty.semantic_id())
        {
            return call_site;
        }
        self.context
            .conversion_rows
            .get(&ConversionPair::new(source_ty.semantic_id(), destination_ty.semantic_id()))
            .copied()
    }

    /// Find a registered `valor`-to-declared-error row for a conversation materialization failure.
    ///
    /// `None` means no matching conversation identity, declared error channel, or enrolled row.
    fn sermo_failure_row(&self, source_ty: TypeId) -> Option<DefId> {
        let sermo_def = self.context.sermo_def?;
        match self.normalized_type(source_ty) {
            Type::Struct(def_id) if *def_id == sermo_def => {}
            Type::Applied(base, _) if matches!(self.types.get(*base), Type::Struct(def_id) if *def_id == sermo_def) => {
            }
            _ => return None,
        }
        let destination = self.error_ty?;
        let value_ty = self.types.primitive(Primitive::Valor);
        self.context
            .conversion_rows
            .get(&ConversionPair::new(value_ty, destination.semantic_id()))
            .copied()
    }

    /// Emit a resolved definition call after checking its recorded shape obligations.
    ///
    /// Arguments must already be evaluated in ABI order; the offset accounts for an implicit
    /// receiver. Explicit types belong to this type arena. Generator facts select cursor
    /// construction before error-channel routing; async results unwrap their payload. `conversion`
    /// is used only when propagating an error through the declared channel. Returns temp/unit, or
    /// `None` on failed shape/type lookup. This does not verify the completed callee signature.
    pub(super) fn lower_definition_call(
        &mut self,
        def_id: DefId,
        explicit_type_args: Vec<MirType>,
        lowered_args: Vec<MirOperand>,
        conversion: Option<DefId>,
        callee_parameter_offset: u32,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.emit_call_shape_check(expr.id, &lowered_args, callee_parameter_offset, expr.span)?;
        let ty = self.expr_ty(expr)?;
        let ty = if self.definition_call_is_async(def_id, expr) {
            self.async_payload_ty(ty)
        } else {
            ty
        };
        let callee = MirCallee::definition_with_type_args(def_id, explicit_type_args);

        if self
            .context
            .function_generator
            .get(&def_id)
            .copied()
            .unwrap_or(false)
        {
            return Some(self.runtime_call_value(
                MirIntrinsic::CursorStream(radix_mir::MirCursorStream { callee: def_id, stepped: false }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        if let Some(err_ty) = self.context.function_errors.get(&def_id).copied() {
            return Some(self.lower_failable_call(callee, lowered_args, ty, err_ty, conversion, expr.span));
        }

        if self.is_vacuum(ty) {
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Call { destination: None, callee: callee.clone(), args: lowered_args },
                span: expr.span,
            });
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        let destination = self.push_temp(ty, expr.span);
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Call { destination: Some(MirPlace::temp(destination)), callee, args: lowered_args },
            span: expr.span,
        });
        Some(MirOperand::Temp(destination))
    }

    /// Read a function signature's explicit error type through aliases.
    ///
    /// `None` covers missing/non-function types and signatures without `err`; it does not inspect
    /// an async return wrapper (see `callable_async_error_ty`).
    pub(super) fn callable_error_ty(&self, callee: &HirExpression) -> Option<MirType> {
        fn error_ty(types: &TypeTable, ty: TypeId) -> Option<MirType> {
            match types.get(ty) {
                Type::Func(signature) => signature.err.map(MirType::semantic),
                Type::Alias(_, inner) => error_ty(types, *inner),
                _ => None,
            }
        }
        callee.ty.and_then(|ty| error_ty(self.types, ty))
    }

    /// Recover the error nested in an async signature's `PromissumFailable` return through aliases.
    ///
    /// Linked interfaces can move `err` into this wrapper. Non-async functions returning promises
    /// are deliberately not classified as failable by this fallback.
    fn callable_async_error_ty(&self, callee: &HirExpression) -> Option<MirType> {
        fn async_error(types: &TypeTable, ty: TypeId) -> Option<MirType> {
            match types.get(ty) {
                Type::Func(signature) if signature.is_async => match types.get(signature.ret) {
                    Type::PromissumFailable(_, err) => Some(MirType::semantic(*err)),
                    _ => None,
                },
                Type::Alias(_, inner) => async_error(types, *inner),
                _ => None,
            }
        }
        callee.ty.and_then(|ty| async_error(self.types, ty))
    }

    /// Read the generator bit through aliases; missing/non-function types return false.
    pub(super) fn callable_is_generator(&self, callee: &HirExpression) -> bool {
        fn is_generator(types: &TypeTable, ty: TypeId) -> bool {
            match types.get(ty) {
                Type::Func(signature) => signature.is_generator,
                Type::Alias(_, inner) => is_generator(types, *inner),
                _ => false,
            }
        }
        callee.ty.is_some_and(|ty| is_generator(self.types, ty))
    }

    /// Read the async bit through aliases; a promise return alone does not make a callee async.
    pub(super) fn callable_is_async(&self, callee: &HirExpression) -> bool {
        fn is_async(types: &TypeTable, ty: TypeId) -> bool {
            match types.get(ty) {
                Type::Func(signature) => signature.is_async,
                Type::Alias(_, inner) => is_async(types, *inner),
                _ => false,
            }
        }
        callee.ty.is_some_and(|ty| is_async(self.types, ty))
    }

    /// Unwrap a promise success payload after alias normalization; preserve other result types.
    fn async_payload_ty(&self, ty: MirType) -> MirType {
        match self.normalized_type(ty.semantic_id()) {
            Type::Promissum(inner) | Type::PromissumFailable(inner, _) => MirType::semantic(*inner),
            _ => ty,
        }
    }

    /// Combine definition facts with the HIR callee signature when this expression is a direct
    /// call.
    fn definition_call_is_async(&self, def_id: DefId, expr: &HirExpression) -> bool {
        self.context
            .function_async
            .get(&def_id)
            .copied()
            .unwrap_or(false)
            || match &expr.kind {
                HirExpressionKind::Call(callee, ..) => self.callable_is_async(callee),
                _ => false,
            }
    }

    /// Split an already evaluated call into `TryCall` success and error continuations.
    ///
    /// The deepest active trap/handler captures first. Otherwise the declared error channel
    /// receives the error (using `conversion` if supplied or recoverable from the registry), or
    /// failure panics. The caller supplies compatible success/error types and arguments; this does
    /// not validate them. Selects the new success block and returns its temp, or unit for `vacuum`.
    /// The current paths always return `Some`; builder construction errors remain in the shared
    /// error accumulator.
    pub(super) fn lower_failable_call(
        &mut self,
        callee: MirCallee,
        lowered_args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        conversion: Option<DefId>,
        span: Span,
    ) -> MirOperand {
        // Depth decides between traps and handlers; captured errors must not reach ReturnError.
        if let Some(trap) = self.take_innermost_trap() {
            let ok_block = self.fresh_block(span);
            let error_block = self.fresh_block(span);
            let error_temp = self.push_temp(err_ty, span);
            let error_place = MirPlace::temp(error_temp);
            if self.is_vacuum(ty) {
                self.terminate_current(
                    MirTerminatorKind::TryCall {
                        destination: None,
                        callee,
                        args: lowered_args,
                        ok_block,
                        error_place,
                        error_block,
                    },
                    span,
                );
                self.switch_to(error_block);
                self.store_trapped_error(&trap, MirOperand::Temp(error_temp), err_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(trap.join_block), span);
                self.switch_to(ok_block);
                return MirOperand::Constant(MirConstant::Unit);
            }

            let destination = self.push_temp(ty, span);
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: Some(MirPlace::temp(destination)),
                    callee,
                    args: lowered_args,
                    ok_block,
                    error_place,
                    error_block,
                },
                span,
            );
            self.switch_to(error_block);
            self.store_trapped_error(&trap, MirOperand::Temp(error_temp), err_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(trap.join_block), span);
            self.switch_to(ok_block);
            return MirOperand::Temp(destination);
        }

        if let Some(handler) = self.handlers.last().cloned() {
            let ok_block = self.fresh_block(span);
            if self.is_vacuum(ty) {
                self.terminate_current(
                    MirTerminatorKind::TryCall {
                        destination: None,
                        callee,
                        args: lowered_args,
                        ok_block,
                        error_place: handler.error_place,
                        error_block: handler.error_block,
                    },
                    span,
                );
                self.switch_to(ok_block);
                return MirOperand::Constant(MirConstant::Unit);
            }

            let destination = self.push_temp(ty, span);
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: Some(MirPlace::temp(destination)),
                    callee,
                    args: lowered_args,
                    ok_block,
                    error_place: handler.error_place,
                    error_block: handler.error_block,
                },
                span,
            );
            self.switch_to(ok_block);
            return MirOperand::Temp(destination);
        }

        self.lower_failable_call_declared(callee, lowered_args, ty, err_ty, conversion, span)
    }

    /// Send an uncaptured error through the declared channel, applying its conversion row if
    /// needed.
    ///
    /// Without a declared channel, use the unhandled-panic path. Leaves the success block selected.
    fn lower_failable_call_declared(
        &mut self,
        callee: MirCallee,
        lowered_args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        conversion: Option<DefId>,
        span: Span,
    ) -> MirOperand {
        let Some(destination_ty) = self.error_ty else {
            return self.lower_unhandled_call_panic(callee, lowered_args, ty, err_ty, span);
        };
        let conversion = self.declared_error_conversion(err_ty, destination_ty, conversion);

        let ok_block = self.fresh_block(span);
        let error_block = self.fresh_block(span);
        let error_temp = self.push_temp(err_ty, span);
        if self.is_vacuum(ty) {
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee,
                    args: lowered_args,
                    ok_block,
                    error_place: MirPlace::temp(error_temp),
                    error_block,
                },
                span,
            );
            self.switch_to(error_block);
            let propagated = self.lower_propagated_error(error_temp, destination_ty, conversion, span);
            self.terminate_current(MirTerminatorKind::ReturnError(propagated), span);
            self.switch_to(ok_block);
            return MirOperand::Constant(MirConstant::Unit);
        }

        let destination = self.push_temp(ty, span);
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: Some(MirPlace::temp(destination)),
                callee,
                args: lowered_args,
                ok_block,
                error_place: MirPlace::temp(error_temp),
                error_block,
            },
            span,
        );
        self.switch_to(error_block);
        let propagated = self.lower_propagated_error(error_temp, destination_ty, conversion, span);
        self.terminate_current(MirTerminatorKind::ReturnError(propagated), span);
        self.switch_to(ok_block);
        MirOperand::Temp(destination)
    }

    /// Use the error payload as a panic argument when no capture or declared error channel exists.
    ///
    /// Source legality is an upstream responsibility; this helper only constructs the split and
    /// leaves the normal continuation selected.
    fn lower_unhandled_call_panic(
        &mut self,
        callee: MirCallee,
        lowered_args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let ok_block = self.fresh_block(span);
        let error_block = self.fresh_block(span);
        let error_temp = self.push_temp(err_ty, span);
        let destination = (!self.is_vacuum(ty)).then(|| self.push_temp(ty, span));
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: destination.map(MirPlace::temp),
                callee,
                args: lowered_args,
                ok_block,
                error_place: MirPlace::temp(error_temp),
                error_block,
            },
            span,
        );
        self.switch_to(error_block);
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Temp(error_temp)],
                    return_ty: numquam,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(ok_block);
        destination.map_or(MirOperand::Constant(MirConstant::Unit), MirOperand::Temp)
    }

    /// Select a nonnullable read carrier for a literal-bound collection or literal-shaped tensor.
    ///
    /// Requires a nullable `expr_ty` and a known receiver; returns `None` for other
    /// types/operations. The strict carrier distinguishes trapping reads from optional lookup
    /// behavior; the method caller may wrap the successful value back into the source expression's
    /// nullable type.
    pub(super) fn checked_read_result_type(
        &self,
        op: MirCollectionOp,
        receiver_ty: Option<TypeId>,
        expr_ty: MirType,
    ) -> Option<MirType> {
        let receiver_ty = receiver_ty?;
        let result = self.types.nullable_inner(expr_ty.semantic_id())?;
        let checked = match op {
            MirCollectionOp::Index => self.declared_literal_bound(receiver_ty),
            MirCollectionOp::TensorGet => self.declared_literal_tensor_shape(receiver_ty),
            _ => false,
        };
        checked.then_some(MirType::semantic(result))
    }

    /// Replace an optional index result's nested inference hole with an already interned element
    /// option.
    ///
    /// No type-table mutation occurs. Unresolved elements or missing option carriers return `None`,
    /// leaving the original result type for later validation rather than guessing an element.
    fn index_read_result_type(&self, receiver_ty: Option<TypeId>, expr_ty: MirType) -> Option<MirType> {
        let receiver_ty = receiver_ty?;
        let Type::Option(inner) = self.types.get(expr_ty.semantic_id()) else {
            return None;
        };
        if !matches!(self.types.get(*inner), Type::Infer(_) | Type::InferUnion(_)) {
            return None;
        }
        let element = self.collection_element_ty(receiver_ty)?;
        if matches!(self.types.get(element.semantic_id()), Type::Infer(_) | Type::InferUnion(_)) {
            return None;
        }
        let option = self
            .types
            .find_equal(&Type::Option(element.semantic_id()))?;
        Some(MirType::semantic(option))
    }

    /// Recognize bounded list/text/ASCII/byte carriers whose capacity index is directly literal.
    fn declared_literal_bound(&self, ty: TypeId) -> bool {
        let ty = self.normalized_type(ty);
        let capacity = match ty {
            Type::BoundedArray { capacity, .. }
            | Type::BoundedTextus { capacity }
            | Type::BoundedAscii { capacity }
            | Type::BoundedOcteti { capacity } => *capacity,
            _ => return false,
        };
        matches!(self.types.get_index(capacity), radix_types::IndexExpr::Literal(_))
    }

    /// Require a tensor shape to be a literal scalar or a tuple of direct literal axes.
    fn declared_literal_tensor_shape(&self, ty: TypeId) -> bool {
        let Type::Tensor(_, shape) = self.normalized_type(ty) else {
            return false;
        };
        match self.types.get_index(*shape) {
            radix_types::IndexExpr::Literal(_) => true,
            radix_types::IndexExpr::Tuple(dims) => dims
                .iter()
                .all(|dim| matches!(self.types.get_index(*dim), radix_types::IndexExpr::Literal(_))),
            radix_types::IndexExpr::Param(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Divide { .. }
            | radix_types::IndexExpr::Infer(_)
            | radix_types::IndexExpr::Unspecified => false,
        }
    }

    /// Resolve collection fallback by analyzed payload type, canonical name, and arity.
    ///
    /// The vacua `crea` constructor is special-cased; ledgers reuse map rows. Missing receiver
    /// types diagnose; missing interner/registry/op mappings return `None` for the caller to
    /// reject.
    fn collection_method_op(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        span: Span,
    ) -> Option<MirCollectionOp> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(span, "collection method receiver"));
            return None;
        };
        let method_name = self.resolve_method_name(method)?;
        if matches!(receiver.kind, HirExpressionKind::Vacua) && method_name == "crea" && args.len() == 2 {
            return Some(MirCollectionOp::TensorCreate);
        }
        let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
        let entry = match payload {
            Type::Ledger(key, value) => {
                radix_intrinsics::lookup_method_for_type(&Type::Map(*key, *value), method_name, args.len())?
            }
            other => radix_intrinsics::lookup_method_for_type(other, method_name, args.len())?,
        };
        radix_intrinsics::mir_collection_op(entry)
    }

    /// Resolve a canonical method symbol using the context interner, or `None` if none was
    /// supplied.
    ///
    /// The symbol must belong to that interner; this does not localize or normalize method
    /// spelling.
    pub(super) fn resolve_method_name(&self, method: Symbol) -> Option<&str> {
        self.context
            .interner
            .map(|interner| interner.resolve(method))
    }

    /// Evaluate a panic payload, emit `Panic`, and terminate this path as `Unreachable`.
    ///
    /// Returns `None` even on successful lowering because no value reaches a continuation; child
    /// failure also returns `None`. Emitting this intrinsic does not panic the compiler.
    pub(super) fn lower_mori(&mut self, value: &HirExpression, span: Span) -> Option<MirOperand> {
        let value = self.lower_expr_value(value)?;
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: radix_mir::MirRuntimeCall {
                    intrinsic: radix_mir::MirIntrinsic::Panic,
                    args: vec![value],
                    return_ty: numquam,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        None
    }

    /// Emit stdin read with the analyzed result type: all input for `ReadLine(false)`, else one line.
    ///
    /// Dispatch supplies the read form. Missing type returns `None`; execution and read failures
    /// belong to the consumer, not lowering.
    pub(super) fn lower_read_line(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let intrinsic = match expr.kind {
            HirExpressionKind::ReadLine(false) => MirIntrinsic::ReadAll,
            _ => MirIntrinsic::ReadLine,
        };
        Some(self.runtime_call_value(intrinsic, Vec::new(), ty, expr.span))
    }

    /// Lower diagnostic arguments in order, yielding unit after the selected output operations.
    ///
    /// A leading literal template with up to two substitutions uses `FormatString`. Otherwise
    /// multiple renderable arguments join with spaces in one diagnostic call; unsupported grouping
    /// types retain one call per argument. Empty input emits nothing. Missing types or failed
    /// children return `None`; actual rendering/output occurs at execution, not here.
    pub(super) fn lower_scribe(
        &mut self,
        kind: HirScribeKind,
        args: &[HirExpression],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let intrinsic = MirIntrinsic::Diagnostic(mir_diagnostic_kind(kind));
        let return_ty = self.expr_ty(expr)?;
        let template = args
            .len()
            .checked_sub(1)
            .and_then(|index| self.context.diagnostic_format_templates.get(index))
            .copied();
        let has_literal_template = args
            .first()
            .is_some_and(|arg| matches!(arg.kind, HirExpressionKind::Literal(HirLiteral::String(_))));
        if let Some(template) = template
            && has_literal_template
            && args.len() > 1
            && args.len() <= 3
        {
            let mut lowered_args = Vec::with_capacity(args.len());
            for arg in args {
                lowered_args.push(self.lower_expr_value(arg)?);
            }
            let text_ty = MirType::semantic(self.types.primitive(Primitive::Textus));
            let formatted =
                self.runtime_call_value(MirIntrinsic::FormatString { template }, lowered_args, text_ty, expr.span);
            self.runtime_call_value(intrinsic, vec![formatted], return_ty, expr.span);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        let text_ty = MirType::semantic(self.types.primitive(Primitive::Textus));
        // A single joined diagnostic preserves argument grouping instead of emitting extra lines.
        if args.len() > 1
            && args.iter().all(|arg| {
                arg.ty
                    .is_some_and(|ty| self.scribe_arg_renders_to_text(MirType::semantic(ty), text_ty))
            })
        {
            let separator = MirOperand::Constant(MirConstant::String(self.context.diagnostic_separator));
            let mut rendered = None;
            for arg in args {
                let arg_ty = self.expr_ty(arg)?;
                let value = self.lower_expr_value(arg)?;
                let value = self.render_scribe_value_text(value, arg_ty, text_ty, expr.span);
                rendered = Some(match rendered {
                    None => value,
                    Some(current) => {
                        let separated = self.assign_temp(
                            MirValueKind::Binary { op: MirBinOp::Add, lhs: current, rhs: separator.clone() },
                            text_ty,
                            expr.span,
                        );
                        self.assign_temp(
                            MirValueKind::Binary { op: MirBinOp::Add, lhs: separated, rhs: value },
                            text_ty,
                            expr.span,
                        )
                    }
                });
            }
            let rendered = rendered?;
            self.runtime_call_value(intrinsic, vec![rendered], return_ty, expr.span);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        for arg in args {
            let arg = self.lower_expr_value(arg)?;
            self.runtime_call_value(intrinsic.clone(), vec![arg], return_ty, expr.span);
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Whether this type can use shared text rendering for space-joined diagnostic arguments.
    ///
    /// Text passes through; scalar/collection carriers format or convert; option payloads recurse.
    /// This predicate selects grouping, not backend capability or cross-target display equivalence.
    fn scribe_arg_renders_to_text(&self, arg_ty: MirType, text_ty: MirType) -> bool {
        if arg_ty == text_ty {
            return true;
        }
        match self.normalized_type(arg_ty.semantic_id()) {
            Type::Primitive(
                Primitive::Bivalens
                | Primitive::Numerus
                | Primitive::Fractus
                | Primitive::Octeti
                | Primitive::Valor
                | Primitive::Instans,
            )
            | Type::Array(_)
            // Literals may have bounded types; they share the list display path.
            | Type::BoundedArray { .. } | Type::RangedArray { .. }
            | Type::Map(_, _)
            | Type::Set(_)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::SizedInstans(_) => true,
            Type::Option(inner) => {
                let inner_ty = MirType::semantic(*inner);
                inner_ty != arg_ty && self.scribe_arg_renders_to_text(inner_ty, text_ty)
            }
            _ => false,
        }
    }

    /// Render one operand through shared format/convert operations or an option-presence branch.
    ///
    /// Grouped callers precheck the type; scalar text-method lowering also calls this directly.
    /// Unsupported types record an error and return empty text solely to continue construction.
    fn render_scribe_value_text(&mut self, value: MirOperand, ty: MirType, text_ty: MirType, span: Span) -> MirOperand {
        if ty == text_ty {
            return value;
        }
        match self.normalized_type(ty.semantic_id()) {
            Type::Primitive(Primitive::Textus) => value,
            Type::Primitive(
                Primitive::Bivalens | Primitive::Fractus | Primitive::Instans | Primitive::Octeti | Primitive::Valor,
            )
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::SizedInstans(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Map(_, _)
            | Type::Set(_) => self.runtime_call_value(
                MirIntrinsic::FormatString { template: self.context.diagnostic_format_templates[0] },
                vec![value],
                text_ty,
                span,
            ),
            Type::Primitive(Primitive::Numerus) => self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: ty,
                    target_ty: text_ty,
                    params: Vec::new(),
                    recovery: None,
                    struct_defaults: Vec::new(),
                }),
                vec![value],
                text_ty,
                span,
            ),
            Type::Option(inner) => {
                let inner_ty = MirType::semantic(*inner);
                self.lower_option_scribe_text(value, inner_ty, text_ty, span)
            }
            _ => {
                self.errors.push(MirError::unsupported(
                    span,
                    "scribe argument type outside the grouped display set",
                ));
                MirOperand::Constant(MirConstant::String(self.context.empty_textus))
            }
        }
    }

    /// Render a present option payload recursively or use the interned `nihil` text when absent.
    ///
    /// A presence branch dominates the assumed unwrap; both arms write a single text temp for the
    /// join.
    fn lower_option_scribe_text(
        &mut self,
        option: MirOperand,
        inner_ty: MirType,
        text_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let present = self.assign_temp(MirValueKind::Option(MirOptionOp::IsNotNil(option.clone())), bivalens, span);
        let result = self.push_temp(text_ty, span);
        let some_id = self.fresh_block(span);
        let nil_id = self.fresh_block(span);
        let join_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: present, then_block: some_id, else_block: nil_id },
            span,
        );

        self.switch_to(some_id);
        {
            let payload = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: option, mode: MirOptionUnwrapMode::Assume }),
                inner_ty,
                span,
            );
            let rendered = self.render_scribe_value_text(payload, inner_ty, text_ty, span);
            let value = self.new_value(MirValueKind::Operand(rendered), text_ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), span);
        }

        self.switch_to(nil_id);
        {
            let nihil = MirOperand::Constant(MirConstant::String(self.context.diagnostic_nihil));
            let value = self.new_value(MirValueKind::Operand(nihil), text_ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), span);
        }

        self.switch_to(join_id);
        MirOperand::Temp(result)
    }

    /// Emit a target-neutral assertion, evaluating condition before optional message.
    ///
    /// Analysis supplies Boolean condition and valid result/message types; validation rechecks
    /// compatibility. Absent message omits its operand; child/type failure returns `None`.
    pub(super) fn lower_adfirma(
        &mut self,
        cond: &HirExpression,
        message: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut args = vec![self.lower_expr_value(cond)?];
        if let Some(message) = message {
            args.push(self.lower_expr_value(message)?);
        }
        let return_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Assert, args, return_ty, expr.span))
    }

    /// Emit a template-format intrinsic after evaluating arguments in order.
    ///
    /// `template` must belong to the context interner and have been checked against the argument
    /// list. Empty arguments are allowed; child/type failures return `None`.
    pub(super) fn lower_scriptum(
        &mut self,
        template: Symbol,
        args: &[HirExpression],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut lowered_args = Vec::with_capacity(args.len());
        for arg in args {
            lowered_args.push(self.lower_expr_value(arg)?);
        }
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::FormatString { template }, lowered_args, ty, expr.span))
    }

    /// Emit one value-format intrinsic with an analyzed, interned format specification.
    ///
    /// The caller supplies a spec already checked against the value type; runtime consumers
    /// interpret it during execution. Child failure or missing expression type returns `None`.
    pub(super) fn lower_format(
        &mut self,
        value: &HirExpression,
        spec: Symbol,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(value)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::FormatValue { spec }, vec![value], ty, expr.span))
    }

    /// Lower an analyzed conversion or implicit store to explicit MIR.
    ///
    /// `target`/symbols use the builder's arenas; `expr` supplies the result type. `implicit` marks
    /// a trapping store, bypassing handlers. `recovery` is a fallback except for padded snapshots,
    /// where it is an eager fill. Register/tensor and interval paths precede ordinary `Convert`.
    /// Recovery-free authored conversions under a handler use a helper; call-containing fallbacks
    /// use detached regions. Registered rows live in `conversio_route.rs`. Declared defaults for
    /// `valor`/`json` sources evaluate after source/shape lowering, before fallback/helper emission.
    /// Failed children or missing facts return `None` without rollback; final validation certifies
    /// the conversion, not this emitter.
    pub(super) fn lower_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        implicit: Option<radix_hir::HirStoreSite>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if implicit.is_some()
            && let Some(folded) = self.fold_word_store_constant(source, target)
        {
            return Some(folded);
        }
        let source_ty = MirType::semantic(
            self.types
                .peel_access_marker(self.expr_ty(source)?.semantic_id())
                .1,
        );
        let source_type_id = source_ty.semantic_id();
        let ty = self.expr_ty(expr)?;
        let target = self.materialized_conversio_target(target, ty);
        if recovery.is_none()
            && matches!(self.normalized_type(source_type_id), Type::Intervallum(..))
            && matches!(self.normalized_type(target), Type::Array(_) | Type::Tensor(_, _))
        {
            let source = self.lower_expr_value(source)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::IntervalMaterialize),
                vec![source],
                ty,
                expr.span,
            ));
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Vector(_, _))
            && matches!(self.normalized_type(source_type_id), Type::Tensor(_, _))
        {
            return self.lower_tensor_to_vector_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Matrix(_, _))
            && matches!(self.normalized_type(source_type_id), Type::Tensor(_, _))
        {
            return self.lower_tensor_to_matrix_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Vector(_, _))
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_array(elements, expr, MirAggregateKind::Vector);
        }
        if recovery.is_none()
            && let Type::Matrix(_, shape) = self.normalized_type(target).clone()
            && let Some((rows, columns)) = radix_semantic::literal_matrix_shape(shape, self.types)
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_matrix_from_nested_lista(elements, rows, columns, ty, expr);
        }
        // Padded snapshots interpret recovery as an eager fill value, so they must precede the
        // ordinary fallback route even when a recovery expression is present.
        if self
            .padded_snapshot_elem(source, source_type_id, target)
            .is_some()
        {
            return self.lower_bounded_lista_to_padded_tensor_conversio(
                source,
                source_type_id,
                target,
                ty,
                recovery,
                expr.span,
            );
        }
        if recovery.is_none() && validate_lista_to_tensor_source(source_type_id, target, self.types).is_ok() {
            return self.lower_lista_to_tensor_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none() && analyze_rectangular_lista_literal(source, target, self.types).is_ok() {
            return self.lower_rectangular_lista_literal_to_tensor_conversio(source, target, ty, expr.span);
        }

        // Runtime axes come from the declared target, but result validation uses the expression's
        // solved type. Keep those identities separate when supplying an explicit shape operand.
        let declared_target = target;
        let runtime_extent_tensor = self.is_octeti_runtime_extent_tensor(source_type_id, declared_target);
        let target = if runtime_extent_tensor {
            ty.semantic_id()
        } else {
            declared_target
        };
        let conversion_source_ty = self.lowered_conversio_source_ty(source, source_type_id, target);
        let source = self.lower_conversio_source(source, target)?;
        let shape = if runtime_extent_tensor {
            Some(self.lower_octeti_tensor_shape(source.clone(), declared_target, expr.span)?)
        } else {
            None
        };
        let struct_defaults = self.valor_genus_struct_defaults(source_type_id, target, expr.span)?;
        let conversion_block = self.current;
        let lowered_recovery = match recovery {
            Some(recovery) => Some(self.lower_conversio_recovery(recovery, expr.span)?),
            None => None,
        };
        // Implicit stores trap; only authored conversions take this recoverable handler route.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && let Some(handler) = self.handlers.last().cloned()
        {
            return self.lower_handled_conversio(HandledConversio {
                source,
                shape,
                source_ty: conversion_source_ty,
                target,
                params,
                return_ty: ty,
                struct_defaults,
                handler,
                span: expr.span,
            });
        }
        // Conversation failure data is `valor`; adapt it on a helper error edge only when no
        // active capture owns the failure and a direct declared-channel conversion row exists.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && self.traps.is_empty()
            && let Some(row) = self.sermo_failure_row(source_type_id)
        {
            let param_tys: Vec<MirType> = std::iter::once(conversion_source_ty)
                .chain(shape.as_ref().map(|(_, ty)| *ty))
                .collect();
            let value_ty = MirType::semantic(self.types.primitive(Primitive::Valor));
            let (helper, default_args) =
                self.push_conversio_helper(&param_tys, target, params, ty, value_ty, &struct_defaults, expr.span)?;
            let args: Vec<MirOperand> = std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(default_args)
                .collect();
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                args,
                ty,
                value_ty,
                Some(row),
                expr.span,
            ));
        }
        let result = self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: implicit,
                flavor: MirConversionFlavor::Runtime,
                source_ty: conversion_source_ty,
                target_ty: MirType::semantic(target),
                params: params.to_vec(),
                recovery: lowered_recovery
                    .as_ref()
                    .map(|(operand, _)| operand.clone()),
                struct_defaults,
            }),
            std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .collect(),
            ty,
            expr.span,
        );
        self.wire_conversio_recovery_tail(lowered_recovery.as_ref(), conversion_block, &result, ty, expr.span);
        Some(result)
    }

    /// Join a deferred recovery tail to its conversion; eager or absent recoveries require no
    /// wiring.
    ///
    /// A missing conversion frontier records an error rather than wiring a sealed block.
    fn wire_conversio_recovery_tail(
        &mut self,
        lowered_recovery: Option<&(MirOperand, Option<MirBlockId>)>,
        conversion_block: Option<MirBlockId>,
        result: &MirOperand,
        ty: MirType,
        span: Span,
    ) {
        if let Some((recovery_value, Some(tail_block))) = lowered_recovery {
            let Some(conversion_block) = conversion_block else {
                self.errors
                    .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
                return;
            };
            self.wire_conversio_recovery_block(conversion_block, *tail_block, recovery_value.clone(), result, ty, span);
        }
    }

    /// Store an awaited success payload by implicit checked conversion into `destination`.
    ///
    /// `site` retains store posture; `slot_ty` must match storage. The promise wrapper is removed
    /// from the source type. Store failures trap despite handlers; child/type failure returns `None`.
    pub(super) fn lower_await_store(
        &mut self,
        init: &HirExpression,
        destination: MirPlace,
        slot_ty: MirType,
        site: radix_hir::HirStoreSite,
        span: Span,
    ) -> Option<()> {
        let init_ty = self.expr_ty(init)?.semantic_id();
        let awaited = match self.normalized_type(init_ty) {
            Type::Promissum(inner) | Type::PromissumFailable(inner, _) => *inner,
            _ => init_ty,
        };
        let future = self.lower_expr_value(init)?;
        // Conversion validation must see the payload type rather than the promise wrapper.
        let source = self.assign_temp(MirValueKind::Operand(future), MirType::semantic(awaited), span);
        self.runtime_call_to_place(
            Some(destination),
            MirIntrinsic::Convert(MirConversion {
                store: Some(site),
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(awaited),
                target_ty: slot_ty,
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![source],
            slot_ty,
            span,
        );
        Some(())
    }

    /// Fold a constant implicit store under wrapping/saturating word or ranged-integer policy.
    ///
    /// Returns `None` for nonconstants, unsupported targets, or unrepresentable carriers. Wrapping
    /// uses the declared range's modulus; saturation clamps. The checker owns trapping constant
    /// stores.
    fn fold_word_store_constant(&self, source: &HirExpression, target: TypeId) -> Option<MirOperand> {
        let value = radix_semantic::passes::const_int_value(source)?;
        let (width, saturating, lo, hi) = match self.normalized_type(target) {
            Type::ModularWord(width) => {
                let (lo, hi) = width.integer_range()?;
                (*width, false, lo, hi)
            }
            Type::SaturatingWord(width) => {
                let (lo, hi) = width.integer_range()?;
                (*width, true, lo, hi)
            }
            Type::RangedInt { policy: radix_types::IntPolicy::Wrapping, width, lo, hi } => (*width, false, *lo, *hi),
            Type::RangedInt { policy: radix_types::IntPolicy::Saturating, width, lo, hi } => (*width, true, *lo, *hi),
            _ => return None,
        };
        let folded = if saturating {
            value.clamp(lo, hi)
        } else {
            lo + (value - lo).rem_euclid(hi - lo + 1)
        };
        Some(MirOperand::Constant(if width.integer_range()?.0 >= 0 {
            MirConstant::UInt(u64::try_from(folded).ok()?)
        } else {
            MirConstant::Int(i64::try_from(folded).ok()?)
        }))
    }

    /// Use a literal-capacity ASCII result when inference left a hole in the authored target.
    ///
    /// Only this family is substituted; all other or still-symbolic targets remain unchanged.
    fn materialized_conversio_target(&self, target: TypeId, return_ty: MirType) -> TypeId {
        let Type::BoundedAscii { capacity } = self.normalized_type(target) else {
            return target;
        };
        if matches!(self.types.get_index(*capacity), IndexExpr::Literal(_)) {
            return target;
        }

        let result = return_ty.semantic_id();
        let Type::BoundedAscii { capacity } = self.normalized_type(result) else {
            return target;
        };
        if matches!(self.types.get_index(*capacity), IndexExpr::Literal(_)) {
            result
        } else {
            target
        }
    }

    /// Present an admitted lane coordinate using the semantic `i32` carrier when an intrinsic's
    /// contract is expressed in the HIR numeric type rather than the device's `Numerus` storage.
    ///
    /// The lane-region identity and exact HIR type guards preserve the admission proof: arbitrary
    /// integer locals are not retyped, and the checked coordinate range fits the signed carrier.
    fn adapt_lane_coordinate_operand(&mut self, operand: MirOperand, source: &HirExpression) -> MirOperand {
        let Some(source_ty) = source.ty else {
            return operand;
        };
        let is_coordinate = if let MirOperand::Place(place) = &operand
            && place.projections.is_empty()
            && let MirPlaceBase::Local(local) = place.base
            && self
                .lane_region
                .and_then(|region| region.coordinate_locals)
                .is_some_and(|(start, end)| local.0 >= start.0 && local.0 < end.0)
        {
            matches!(
                self.types.get(source_ty),
                Type::SizedNumeric(Primitive::Numerus, radix_types::NumericWidth::I32)
            )
        } else {
            false
        };
        if is_coordinate {
            self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(source_ty), source.span)
        } else {
            operand
        }
    }

    /// Preserve JSON literal target typing and admitted i32 lane-coordinate views at conversion
    /// sites.
    ///
    /// Ordinary source operands pass through; the typed coordinate temp makes the conversion's
    /// source contract agree with an otherwise integer-valued coordinate binder.
    fn lower_conversio_source(&mut self, source: &HirExpression, target: TypeId) -> Option<MirOperand> {
        if let HirExpressionKind::Literal(HirLiteral::JsonValor(value)) = &source.kind
            && matches!(self.normalized_type(target), Type::Primitive(Primitive::Valor))
        {
            return self.lower_json_valor_literal(value, Some(target), source.span);
        }
        let operand = self.lower_expr_value(source)?;
        Some(self.adapt_lane_coordinate_operand(operand, source))
    }

    /// Lower call-free fallbacks eagerly; isolate call-containing fallbacks from normal control
    /// flow.
    ///
    /// Returns the fallback operand and optional deferred tail block. `None` tail means eager;
    /// `Some(tail)` leaves a region for the caller to join after emitting `Convert`. A deferred
    /// fallback must leave an open frontier or a diagnostic is recorded. This uses only the call
    /// scan, not a general purity proof; deferral of other effectful forms is not verified.
    fn lower_conversio_recovery(
        &mut self,
        recovery: &HirExpression,
        span: Span,
    ) -> Option<(MirOperand, Option<MirBlockId>)> {
        if !recovery_contains_call(recovery) {
            return Some((self.lower_expr_value(recovery)?, None));
        }
        let Some(main_block) = self.current else {
            self.errors
                .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
            return None;
        };
        let recovery_block = self.fresh_block(span);
        self.switch_to(recovery_block);
        let operand = self.lower_expr_value(recovery)?;
        let Some(tail_block) = self.current else {
            self.errors
                .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
            return None;
        };
        self.switch_to(main_block);
        Some((operand, Some(tail_block)))
    }

    /// Connect normal and recovery tails to one join, copying the fallback into a temp destination.
    ///
    /// No explicit failure CFG edge is added: `MirConversion::recovery` names the operand whose
    /// detached region consumers must evaluate on failure. The runner locates this region by its
    /// temp definitions (`eval_recovery` in `radix-mir-runner/src/lib.rs`). A non-temp destination
    /// receives no fallback assignment; callers normally obtain a temp from `runtime_call_value`.
    fn wire_conversio_recovery_block(
        &mut self,
        conversion_block: MirBlockId,
        tail_block: MirBlockId,
        recovery_value: MirOperand,
        destination: &MirOperand,
        ty: MirType,
        span: Span,
    ) {
        let join_block = self.fresh_block(span);
        self.switch_to(tail_block);
        if let MirOperand::Temp(temp) = destination {
            let value = self.new_value(MirValueKind::Operand(recovery_value), ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(*temp), value },
                span,
            });
        }
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(conversion_block);
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(join_block);
    }

    /// Match a JSON literal materialized as `valor` to that type; preserve other source types.
    fn lowered_conversio_source_ty(&self, source: &HirExpression, source_type_id: TypeId, target: TypeId) -> MirType {
        if matches!(
            (&source.kind, self.normalized_type(target)),
            (
                HirExpressionKind::Literal(HirLiteral::JsonValor(_)),
                Type::Primitive(Primitive::Valor)
            )
        ) {
            return MirType::semantic(target);
        }
        MirType::semantic(source_type_id)
    }

    /// Emit a conversation open for an interned route, optionally followed by opener assignment.
    ///
    /// The open is emitted before evaluating `opener`; `None` leaves the new handle unchanged. An
    /// opener is converted to `valor` before `SermoSetOpener`. Returns the original handle operand,
    /// or `None` on missing types/child failure; opening and conversion execute only at runtime.
    pub(super) fn lower_ad_expr(
        &mut self,
        route: Symbol,
        opener: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let return_ty = self.expr_ty(expr)?;
        let route_operand = MirOperand::Constant(MirConstant::String(route));
        let sermo = self.runtime_call_value(MirIntrinsic::SermoOpen, vec![route_operand], return_ty, expr.span);
        let Some(opener) = opener else {
            return Some(sermo);
        };

        let opener_operand = self.lower_expr_value(opener)?;
        let opener_ty = self.expr_ty(opener)?;
        let valor_ty = self.types.primitive(Primitive::Valor);
        let opener_valor = self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: opener_ty,
                target_ty: MirType::semantic(valor_ty),
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![opener_operand],
            MirType::semantic(valor_ty),
            opener.span,
        );
        self.runtime_call_to_place(
            None,
            MirIntrinsic::SermoSetOpener,
            vec![sermo.clone(), opener_valor],
            MirType::semantic(self.types.primitive(Primitive::Vacuum)),
            expr.span,
        );
        Some(sermo)
    }

    /// Collect defaults for a `valor`/`json` source's target, once per struct definition.
    ///
    /// Other sources yield an empty vector. Defaults evaluate eagerly in the caller, not lazily per
    /// decoded instance or missing field. Child failure returns `None` without rollback.
    fn valor_genus_struct_defaults(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: Span,
    ) -> Option<Vec<MirStructFieldDefaults>> {
        if !matches!(
            self.normalized_type(source),
            Type::Primitive(Primitive::Valor | Primitive::Json)
        ) {
            return Some(Vec::new());
        }
        let mut seen = FxHashSet::default();
        let mut defaults = Vec::new();
        self.collect_type_struct_defaults(target, &mut seen, &mut defaults, span)?;
        Some(defaults)
    }

    /// Walk target wrappers/containers, collecting defaults once per reachable struct.
    ///
    /// Peels aliases/references; visits nullable unions, elements, map/ledger values, and applied
    /// bases without argument substitution. Other families stop. `seen` cuts struct recursion, not
    /// wrapper cycles. Child failure returns `None`, retaining prior defaults and emission.
    fn collect_type_struct_defaults(
        &mut self,
        ty: TypeId,
        seen: &mut FxHashSet<DefId>,
        defaults: &mut Vec<MirStructFieldDefaults>,
        span: Span,
    ) -> Option<()> {
        let mut ty = ty;
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        match self.types.get(ty).clone() {
            Type::Struct(def_id) => self.collect_struct_defaults(def_id, seen, defaults, span),
            Type::Union(_) => match self.types.nullable_inner(ty) {
                Some(inner) => self.collect_type_struct_defaults(inner, seen, defaults, span),
                None => Some(()),
            },
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Option(inner) => self.collect_type_struct_defaults(inner, seen, defaults, span),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => self.collect_type_struct_defaults(element, seen, defaults, span),
            Type::Map(_, value) | Type::Ledger(_, value) => {
                self.collect_type_struct_defaults(value, seen, defaults, span)
            }
            Type::Applied(base, _) => self.collect_type_struct_defaults(base, seen, defaults, span),
            _ => Some(()),
        }
    }

    /// Lower declared initializers once per struct, then visit field types for nested defaults.
    ///
    /// Local declarations override imported defaults. `seen` cuts cycles/duplicates; structs without
    /// initializers add no row. Missing field-type metadata stops recursion for that definition.
    /// Child failure returns `None` without rollback.
    fn collect_struct_defaults(
        &mut self,
        def_id: DefId,
        seen: &mut FxHashSet<DefId>,
        defaults: &mut Vec<MirStructFieldDefaults>,
        span: Span,
    ) -> Option<()> {
        if !seen.insert(def_id) {
            return Some(());
        }
        // Optional absence already decodes to nil; it is not a declared default. Synthesizing an
        // untyped nil here would also lose the field type when defaults become helper arguments.
        let mut fields = Vec::new();
        if let Some(field_defs) = self.context.structs.get(&def_id).cloned() {
            for field in field_defs {
                if let Some(init) = &field.init {
                    let value = self.lower_expr_value(init)?;
                    fields.push(MirNamedOperand { name: field.name, value });
                }
            }
        } else if let Some(imported) = self.context.imported_struct_defaults.get(&def_id).cloned() {
            for (name, init) in imported {
                let value = self.lower_expr_value(&init)?;
                fields.push(MirNamedOperand { name, value });
            }
        }
        if !fields.is_empty() {
            defaults.push(MirStructFieldDefaults { def_id, fields });
        }
        let field_types = self
            .context
            .structs
            .get(&def_id)
            .map(|fields| fields.iter().map(|field| field.ty).collect::<Vec<_>>())
            .or_else(|| {
                self.context.struct_field_types.get(&def_id).map(|fields| {
                    fields
                        .values()
                        .map(|ty| ty.semantic_id())
                        .collect::<Vec<_>>()
                })
            })
            .unwrap_or_default();
        for field_ty in field_types {
            self.collect_type_struct_defaults(field_ty, seen, defaults, span)?;
        }
        Some(())
    }

    /// Evaluate a flat list once and choose a failable helper only for handled literal target
    /// shapes.
    fn lower_lista_to_tensor_conversio(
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

    /// Whether a host conversion with literal target extents has an active handler or trap.
    ///
    /// Symbolic/runtime shapes stay in the caller so finalization can see their shape-size
    /// operands; device bodies likewise retain the bare operation.
    fn tensor_from_flat_is_handled(&self, target: TypeId) -> bool {
        self.device_role.is_none()
            && (!self.handlers.is_empty() || !self.traps.is_empty())
            && matches!(
                resolve_lista_to_tensor_shape(target, self.types),
                Some(ListaToTensorShape::Literal(_))
            )
    }

    /// Pass flat data and literal shape to a helper whose count failure uses `TryCall` routing.
    ///
    /// Requires the interned integer-list shape type; unavailable shape operands return `None`.
    fn lower_handled_tensor_from_flat(
        &mut self,
        flat: MirOperand,
        flat_ty: MirType,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let shape = self.lower_lista_to_tensor_shape(flat.clone(), target, span)?;
        let shape_ty = MirType::semantic(lista_numerus_type(self.types)?);
        let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
        let helper = self.push_tensor_from_flat_helper(flat_ty, shape_ty, return_ty, textus, span);
        Some(self.lower_failable_call(MirCallee::Function(helper), vec![flat, shape], return_ty, textus, None, span))
    }

    /// Cache a helper that calls `TensorFromFlat` and returns a tensor through its declared error
    /// channel.
    ///
    /// An empty tensor aggregate is the placeholder receiver, not source data. Matching keys reuse
    /// the first helper and its span; runtime consumers deliver count failures through the channel.
    fn push_tensor_from_flat_helper(
        &mut self,
        flat_ty: MirType,
        shape_ty: MirType,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::TensorFromFlat { flat_ty, shape_ty, return_ty, error_ty };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return id;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        let mut locals = Vec::with_capacity(2);
        for ty in [flat_ty, shape_ty] {
            let local = nested.next_local_id();
            nested
                .params
                .push(MirParam { local, name: None, ty, mode: MirParamMode::Owned, span });
            nested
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
            &mut self.synthetic_functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetic_helpers.insert(key, id);
        id
    }

    /// Flatten a tensor once and construct vector lanes from successive list indices.
    ///
    /// Requires a literal vector width and interned element-list type; missing facts diagnose.
    /// Semantic admission must have proved the source element/count compatibility.
    fn lower_tensor_to_vector_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Type::Vector(element, width) = self.normalized_type(target).clone() else {
            return None;
        };
        let Some(lanes) = radix_semantic::literal_vector_width(width, self.types) else {
            self.errors
                .push(MirError::unsupported(span, "vector width before MIR lowering"));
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
    fn lower_tensor_to_matrix_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        return_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Type::Matrix(element, shape) = self.normalized_type(target).clone() else {
            return None;
        };
        let Some((rows, columns)) = radix_semantic::literal_matrix_shape(shape, self.types) else {
            self.errors
                .push(MirError::unsupported(span, "matrix shape before MIR lowering"));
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
    fn padded_snapshot_elem(&self, source: &HirExpression, source_ty: TypeId, target: TypeId) -> Option<TypeId> {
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
    fn lower_bounded_lista_to_padded_tensor_conversio(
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
    fn lower_rectangular_lista_literal_to_tensor_conversio(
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
    fn lower_tensor_from_flat_conversio(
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
    fn is_octeti_runtime_extent_tensor(&self, source_ty: TypeId, target: TypeId) -> bool {
        let Type::Tensor(_, shape) = self.normalized_type(target) else {
            return false;
        };
        let octeti_source = match self.normalized_type(source_ty) {
            Type::Primitive(Primitive::Octeti) | Type::BoundedOcteti { .. } => true,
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
    fn lower_octeti_tensor_shape(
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
    fn lower_lista_to_tensor_shape(&mut self, flat: MirOperand, target: TypeId, span: Span) -> Option<MirOperand> {
        self.lower_lista_to_tensor_shape_with_expression(flat, target, None, span, false)
    }

    /// Reuse a lexical integer-list binding when the target's entire shape is that runtime value.
    ///
    /// A one-member tuple is unwrapped. Other shapes, missing bindings, or noninteger-list bindings
    /// return `None` and leave per-axis lowering to the caller; captured bindings are not searched.
    fn lower_value_shape_operand(&self, target: TypeId) -> Option<MirOperand> {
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
    fn lower_lista_to_tensor_shape_with_expression(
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
                "lista<numerus> shape type missing before lista-to-tensor MIR lowering",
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
            // and convert their fractus carrier to the required integer shape-list element type.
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
                                if let Some(place) = self.captured_bindings.get(binding) {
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
                            direct
                        } else {
                            let scalar = if self.body_index_contains_runtime_extent(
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
                                        self.errors.push(MirError::unsupported(span, message));
                                        return None;
                                    }
                                };
                                self.runtime_call_value(
                                    MirIntrinsic::TensorShapeSize(expression),
                                    shape_arguments,
                                    MirType::semantic(self.types.primitive(Primitive::Fractus)),
                                    span,
                                )
                            } else {
                                MirOperand::Constant(MirConstant::ShapeSize { shape, axis: Some(axis_id) })
                            };
                            let numerus = self.types.primitive(Primitive::Numerus);
                            self.runtime_call_value(
                                MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: MirType::semantic(self.types.primitive(Primitive::Fractus)),
                                    target_ty: MirType::semantic(numerus),
                                    params: Vec::new(),
                                    recovery: None,
                                    struct_defaults: Vec::new(),
                                }),
                                vec![scalar],
                                MirType::semantic(numerus),
                                span,
                            )
                        };
                        Some(MirAggregateItem::Operand(dim))
                    })
                    .collect::<Option<Vec<_>>>()?
            }
            ListaToTensorShape::InferOneD => {
                let len = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![flat],
                    MirType::semantic(self.types.primitive(Primitive::Numerus)),
                    span,
                );
                vec![MirAggregateItem::Operand(len)]
            }
        };

        Some(self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(fields), shape_ty, span))
    }

    /// Lower a zero-value-argument tensor reshape using the analyzed result type's shape.
    ///
    /// The explicit-shape method shares `TensorReshape` but follows ordinary argument lowering.
    fn lower_tensor_formata(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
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

    /// Call a conversion helper using the selected handler's error place and continuation.
    ///
    /// Source, optional shape, and defaults are already evaluated. Unlike `lower_failable_call`,
    /// this route does not select an innermost trap or declared error conversion. Success selects
    /// a fresh block and yields temp/unit; missing default field types diagnose and return `None`.
    fn lower_handled_conversio(&mut self, request: HandledConversio<'_>) -> Option<MirOperand> {
        let HandledConversio { source, shape, source_ty, target, params, return_ty, struct_defaults, handler, span } =
            request;
        let param_tys: Vec<MirType> = std::iter::once(source_ty)
            .chain(shape.as_ref().map(|(_, ty)| *ty))
            .collect();
        let args: Vec<MirOperand> = std::iter::once(source)
            .chain(shape.map(|(operand, _)| operand))
            .collect();
        let (callee, default_args) = self.push_conversio_helper(
            &param_tys,
            target,
            params,
            return_ty,
            handler.error_ty,
            &struct_defaults,
            span,
        )?;
        let args: Vec<MirOperand> = args.into_iter().chain(default_args).collect();
        let ok_block = self.fresh_block(span);
        if self.is_vacuum(return_ty) {
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee: MirCallee::Function(callee),
                    args,
                    ok_block,
                    error_place: handler.error_place,
                    error_block: handler.error_block,
                },
                span,
            );
            self.switch_to(ok_block);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        let destination = self.push_temp(return_ty, span);
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: Some(MirPlace::temp(destination)),
                callee: MirCallee::Function(callee),
                args,
                ok_block,
                error_place: handler.error_place,
                error_block: handler.error_block,
            },
            span,
        );
        self.switch_to(ok_block);
        Some(MirOperand::Temp(destination))
    }

    /// Cache a failable function containing one `Convert`, returning its ID and default arguments.
    ///
    /// `param_tys` contains source then optional runtime shape; defaults follow as owned parameters
    /// in row/field order. Returned operands stay caller-scoped, even on cache hits. Equal keys
    /// reuse the first helper/span, never a caller's default values. Missing field type metadata
    /// diagnoses and returns `None`; helper errors merge into `errors`.
    ///
    /// # Panics
    /// Panics on a cache miss if `param_tys` is empty; callers must supply a source type.
    fn push_conversio_helper(
        &mut self,
        param_tys: &[MirType],
        target: TypeId,
        params: &[Symbol],
        return_ty: MirType,
        error_ty: MirType,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Option<(MirFunctionId, Vec<MirOperand>)> {
        let mut default_signature = Vec::with_capacity(struct_defaults.len());
        let mut default_param_tys = Vec::new();
        for defaults in struct_defaults {
            let mut fields = Vec::with_capacity(defaults.fields.len());
            for field in &defaults.fields {
                let Some(ty) = self
                    .context
                    .struct_field_types
                    .get(&defaults.def_id)
                    .and_then(|fields| fields.get(&field.name))
                    .copied()
                else {
                    self.errors
                        .push(MirError::unsupported(span, "conversion default without field type metadata"));
                    return None;
                };
                fields.push((field.name, ty));
                default_param_tys.push(ty);
            }
            default_signature.push((defaults.def_id, fields));
        }
        let helper_param_tys: Vec<MirType> = param_tys
            .iter()
            .copied()
            .chain(default_param_tys.iter().copied())
            .collect();
        let default_args: Vec<MirOperand> = struct_defaults
            .iter()
            .flat_map(|defaults| defaults.fields.iter().map(|field| field.value.clone()))
            .collect();
        let key = SyntheticHelperKey::Conversio {
            params: helper_param_tys.clone(),
            target,
            conversion_params: params.to_vec(),
            struct_defaults: default_signature.clone(),
            return_ty,
            error_ty,
        };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return Some((id, default_args));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        let mut nested_args = Vec::with_capacity(helper_param_tys.len());
        for ty in &helper_param_tys {
            let param = nested.next_local_id();
            nested
                .params
                .push(MirParam { local: param, name: None, ty: *ty, mode: MirParamMode::Owned, span });
            nested
                .locals
                .push(MirLocalDecl { id: param, name: None, ty: *ty, mutable: false, span });
            nested_args.push(MirOperand::Place(MirPlace::local(param)));
        }
        let source_ty = param_tys[0];
        // Caller temp/local IDs cannot appear in another function's metadata. Rebind each default
        // to its owned helper parameter while preserving the signature's row/field order.
        let mut default_param_index = param_tys.len();
        let nested_defaults = struct_defaults
            .iter()
            .zip(&default_signature)
            .map(|(defaults, (def_id, fields))| {
                let remapped_fields = defaults
                    .fields
                    .iter()
                    .zip(fields)
                    .map(|(_, (name, _))| {
                        let value = nested_args[default_param_index].clone();
                        default_param_index += 1;
                        MirNamedOperand { name: *name, value }
                    })
                    .collect();
                MirStructFieldDefaults { def_id: *def_id, fields: remapped_fields }
            })
            .collect();

        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let destination = nested.push_temp(return_ty, span);
        nested.runtime_call_to_place(
            Some(MirPlace::temp(destination)),
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty: MirType::semantic(target),
                params: params.to_vec(),
                recovery: None,
                struct_defaults: nested_defaults,
            }),
            nested_args[..param_tys.len()].to_vec(),
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Temp(destination))), span);
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetic_functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.params,
            locals: nested.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        });
        self.synthetic_helpers.insert(key, id);
        Some((id, default_args))
    }

    /// Strip access markers from any checked receiver, not just tensors.
    ///
    /// Parameter modes carry access intent. Missing expression type diagnoses and returns `None`.
    fn checked_tensor_receiver_ty(&mut self, receiver: &HirExpression) -> Option<MirType> {
        let ty = self.expr_ty(receiver)?;
        Some(MirType::semantic(self.method_receiver_payload_id(ty.semantic_id())))
    }

    /// Whether a host fixed-capacity append needs a failable helper for an active handler or trap.
    fn is_bounded_append_under_handler(&self, receiver: &HirExpression) -> bool {
        let Some(receiver_ty) = receiver.ty else {
            return false;
        };
        self.device_role.is_none()
            && (!self.handlers.is_empty() || !self.traps.is_empty())
            && matches!(
                self.types.get(self.method_receiver_payload_id(receiver_ty)),
                Type::BoundedArray { .. }
            )
    }

    /// Return the maximum for ranged-list append or minimum for removal; `None` means no check.
    ///
    /// Unbounded-above append, other operations/receivers, and device bodies keep the bare
    /// operation.
    fn ranged_list_limit(&self, receiver: &HirExpression, op: MirCollectionOp) -> Option<u64> {
        if self.device_role.is_some() {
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
    fn push_ranged_list_helper(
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
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return id;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        let mut locals = Vec::with_capacity(2);
        let params = std::iter::once((receiver_ty, MirParamMode::MutRef))
            .chain(item_ty.map(|item_ty| (item_ty, MirParamMode::Owned)));
        for (ty, mode) in params {
            let local = nested.next_local_id();
            nested
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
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
            nested.context.diagnostic_ranged_push_past_maximum
        } else {
            nested.context.diagnostic_ranged_remove_below_minimum
        };
        nested.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(message))),
            span,
        );

        let id = Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetic_functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetic_helpers.insert(key, id);
        id
    }

    /// Cache a borrowed-receiver append helper with a declared error channel and vacuum return.
    ///
    /// The intrinsic, not an explicit MIR guard, detects capacity overflow; consumers must deliver
    /// that failure through the helper's channel. Matching keys reuse the first function/span.
    fn push_bounded_append_helper(
        &mut self,
        receiver_ty: MirType,
        item_ty: MirType,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::BoundedAppend { receiver_ty, item_ty, return_ty, error_ty };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return id;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        let mut locals = Vec::with_capacity(2);
        for (ty, mode) in [(receiver_ty, MirParamMode::MutRef), (item_ty, MirParamMode::Owned)] {
            let local = nested.next_local_id();
            nested
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        nested.runtime_call_to_place(
            None,
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![
                MirOperand::Place(MirPlace::local(locals[0])),
                MirOperand::Place(MirPlace::local(locals[1])),
            ],
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(None), span);
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetic_functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.params,
            locals: nested.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        });
        self.synthetic_helpers.insert(key, id);
        id
    }

    /// Use failable tensor/matrix helper routing only outside device bodies.
    fn is_checked_tensor_method(&self, receiver: &HirExpression, method_name: &str, args: &[HirCallArg]) -> bool {
        self.device_role.is_none() && self.is_failable_tensor_method(receiver, method_name, args)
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
        let proven_in_range = entry
            .range_checked_arg
            .and_then(|position| args.get(position))
            .is_some_and(|arg| self.literal_index_in_static_bounds(payload_id, &arg.expr));
        !proven_in_range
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
    fn lower_checked_tensor_access(
        &mut self,
        op: MirCollectionOp,
        lowered_args: Vec<MirOperand>,
        param_tys: &[MirType],
        ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
        let helper = self.push_checked_tensor_helper(op, param_tys, ty, textus, span)?;
        Some(self.lower_failable_call(MirCallee::Function(helper), lowered_args, ty, textus, None, span))
    }

    /// Cache a borrowed-receiver strict read guarded by key presence or `0 <= index < length`.
    ///
    /// `keyed` selects map/ledger membership, not numeric indexing. A failed guard returns the
    /// interned error text; only success reaches `Index`. Matching keys reuse the first
    /// helper/span.
    fn push_checked_at_helper(
        &mut self,
        keyed: bool,
        param_tys: [MirType; 2],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::CheckedAt { keyed, params: param_tys, return_ty, error_ty };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return id;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        let mut locals = Vec::with_capacity(2);
        for (ty, mode) in param_tys
            .into_iter()
            .zip([MirParamMode::Ref, MirParamMode::Owned])
        {
            let local = nested.next_local_id();
            nested
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let receiver = MirOperand::Place(MirPlace::local(locals[0]));
        let index = MirOperand::Place(MirPlace::local(locals[1]));

        let entry = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        nested.switch_to(entry);
        if keyed {
            let present = nested.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![receiver.clone(), index.clone()],
                bivalens,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: present, then_block: ok, else_block: fail },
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
            let negative = nested.binary_temp(
                MirBinOp::Lt,
                index.clone(),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: negative, then_block: fail, else_block: upper },
                span,
            );
            nested.switch_to(upper);
            let past_end = nested.binary_temp(MirBinOp::GtEq, index.clone(), length, bivalens, span);
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: past_end, then_block: fail, else_block: ok },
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

        nested.switch_to(fail);
        let message = MirOperand::Constant(MirConstant::String(nested.context.diagnostic_at_out_of_range));
        nested.terminate_current(MirTerminatorKind::ReturnError(message), span);

        let id = Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetic_functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetic_helpers.insert(key, id);
        id
    }

    /// Use widened `textus` for cord window helpers, otherwise the access-peeled receiver type.
    fn checked_window_receiver_ty(&mut self, receiver: &HirExpression) -> Option<MirType> {
        if self.is_textus_receiver(receiver) {
            return Some(MirType::semantic(self.types.primitive(Primitive::Textus)));
        }
        self.checked_tensor_receiver_ty(receiver)
    }

    /// Recognize unbounded text or bounded text/ASCII after receiver payload normalization.
    fn is_textus_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.method_receiver_payload_id(ty)),
                Type::Primitive(Primitive::Textus) | Type::BoundedTextus { .. } | Type::BoundedAscii { .. }
            )
        })
    }

    /// Recognize dynamic, bounded, or length-ranged lists after receiver payload normalization.
    fn is_lista_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| {
            matches!(
                self.types.get(self.method_receiver_payload_id(ty)),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            )
        })
    }

    /// Cache a strict slice/prefix helper while preserving the bare intrinsic's trimming behavior.
    ///
    /// `Slice` requires receiver/start/end types and checks `0 <= start <= end <= len`; `Take`
    /// requires receiver/count and checks `0 <= count <= len`. Empty windows at legal positions
    /// succeed. Failure returns a formatted fault kind plus bounds/length; the collection op runs
    /// only on success. Equal keys reuse the first span.
    ///
    /// # Panics
    /// Panics if parameter types omit the receiver or bounds required by the selected operation.
    fn push_checked_trim_helper(
        &mut self,
        op: MirCollectionOp,
        param_tys: &[MirType],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = SyntheticHelperKey::CheckedTrim { op, params: param_tys.to_vec(), return_ty, error_ty };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return id;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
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
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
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
        let length = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![receiver.clone()],
            numerus,
            span,
        );
        let zero = MirOperand::Constant(MirConstant::Int(0));
        let checks = if op == MirCollectionOp::Take {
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
        let trimmed = nested.runtime_call_value(MirIntrinsic::Collection(op), call_args, return_ty, span);
        nested.terminate_current(MirTerminatorKind::Return(Some(trimmed)), span);

        nested.switch_to(fail);
        let template = if op == MirCollectionOp::Take {
            nested.context.diagnostic_take_out_of_range
        } else {
            nested.context.diagnostic_slice_out_of_range
        };
        let mut payload = bounds;
        payload.push(length);
        let message = nested.runtime_call_value(MirIntrinsic::FormatString { template }, payload, error_ty, span);
        nested.terminate_current(MirTerminatorKind::ReturnError(message), span);

        Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetic_functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetic_helpers.insert(key, id);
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
    fn push_checked_tensor_helper(
        &mut self,
        op: MirCollectionOp,
        param_tys: &[MirType],
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
        let key = SyntheticHelperKey::CheckedTensor { op, params: param_tys.to_vec(), return_ty, error_ty };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return Some(id);
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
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
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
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
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let axis = nested.next_local_id();
        nested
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
            &mut self.synthetic_functions,
            id,
            nested,
            return_ty,
            error_ty,
            span,
        );
        self.synthetic_helpers.insert(key, id);
        Some(id)
    }

    /// Append a source-anonymous, synchronous, failable helper and merge its construction errors.
    ///
    /// Finishes open blocks but does not validate the function. Separate arena borrows allow the
    /// nested builder to remain alive without borrowing the parent's entire receiver.
    fn finish_synthetic_function(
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
            params: nested.params,
            locals: nested.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        });
        id
    }

    /// Emit an intrinsic, returning its temp or unit for canonical `vacuum`.
    ///
    /// Arguments must be evaluated with compatible types. Value returns allocate one temp; no
    /// validation or failure edges are added. Sealed frontiers record builder errors even though an
    /// operand is returned.
    pub(super) fn runtime_call_value(
        &mut self,
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) -> MirOperand {
        if self.is_vacuum(return_ty) {
            self.runtime_call_to_place(None, intrinsic, args, return_ty, span);
            return MirOperand::Constant(MirConstant::Unit);
        }

        let temp = self.push_temp(return_ty, span);
        self.runtime_call_to_place(Some(MirPlace::temp(temp)), intrinsic, args, return_ty, span);
        MirOperand::Temp(temp)
    }

    /// Append an intrinsic with an explicit destination, allocating no result storage.
    ///
    /// `None` discards results (required for vacuum); `Some(place)` must accept `return_ty` in this
    /// builder's storage/arenas. Sealed frontiers diagnose without appending. No validation, error
    /// continuation, or execution occurs.
    pub(super) fn runtime_call_to_place(
        &mut self,
        destination: Option<MirPlace>,
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) {
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall { destination, call: MirRuntimeCall { intrinsic, args, return_ty } },
            span,
        });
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
        nested.context.diagnostic_ponde_invalid_index
    } else {
        nested.context.diagnostic_accipe_invalid_index
    };
    let message = MirOperand::Constant(MirConstant::String(invalid_index));
    nested.terminate_current(MirTerminatorKind::ReturnError(message), span);
}

/// Return an existing equal operand's position or append it once to the shape argument vector.
///
/// Returns an error if the position cannot fit in `u32`; failed conversion does not append.
fn append_runtime_shape_argument(arguments: &mut Vec<MirOperand>, operand: MirOperand) -> Result<u32, String> {
    if let Some(position) = arguments.iter().position(|existing| existing == &operand) {
        return u32::try_from(position).map_err(|_| "runtime shape check has too many operands".to_owned());
    }
    let argument =
        u32::try_from(arguments.len()).map_err(|_| "runtime shape check has too many operands".to_owned())?;
    arguments.push(operand);
    Ok(argument)
}

/// Preserve the HIR diagnostic category as MIR data, without selecting an output stream here.
fn mir_diagnostic_kind(kind: HirScribeKind) -> MirDiagnosticKind {
    match kind {
        HirScribeKind::Nota => MirDiagnosticKind::Nota,
        HirScribeKind::Vide => MirDiagnosticKind::Vide,
        HirScribeKind::Mone => MirDiagnosticKind::Mone,
        HirScribeKind::Scribe => MirDiagnosticKind::Scribe,
    }
}

/// Private vector dispatch classification; concrete lane expansion belongs to MIR.
#[derive(Clone, Copy)]
enum VectorMethodKind {
    /// Inner product, yielding an element scalar.
    Dot,
    /// Cross product, yielding a vector.
    Cross,
    /// Literal lane selection/permutation.
    Swizzle,
    /// Lane count.
    Longitudo,
    /// Euclidean magnitude.
    Norm,
    /// Unit-length vector.
    Normalizata,
    /// Vector creation operation.
    Crea,
    /// Per-lane arithmetic, with scalar/vector peer classification deferred to the caller.
    Elementwise(MirLaneOp),
}

/// Map canonical vector method spellings to deferred operations; `None` lets dispatch continue.
fn vector_method_kind(method_name: &str) -> Option<VectorMethodKind> {
    match method_name {
        "productum" => Some(VectorMethodKind::Dot),
        "transversum" => Some(VectorMethodKind::Cross),
        "swizzle" => Some(VectorMethodKind::Swizzle),
        "longitudo" => Some(VectorMethodKind::Longitudo),
        "norm" => Some(VectorMethodKind::Norm),
        "normalizata" => Some(VectorMethodKind::Normalizata),
        "crea" => Some(VectorMethodKind::Crea),
        "addita" => Some(VectorMethodKind::Elementwise(MirLaneOp::Add)),
        "subtracta" => Some(VectorMethodKind::Elementwise(MirLaneOp::Sub)),
        "multiplicata" => Some(VectorMethodKind::Elementwise(MirLaneOp::Mul)),
        "divisa" => Some(VectorMethodKind::Elementwise(MirLaneOp::Div)),
        _ => None,
    }
}

/// Map elementwise matrix methods to shared lane arithmetic; specialized methods dispatch earlier.
fn matrix_method_kind(method_name: &str) -> Option<MirLaneOp> {
    match method_name {
        "addita" => Some(MirLaneOp::Add),
        "subtracta" => Some(MirLaneOp::Sub),
        "multiplicata" => Some(MirLaneOp::Mul),
        "divisa" => Some(MirLaneOp::Div),
        _ => None,
    }
}

/// Choose the canonical method twin for a supported glyph/operand family.
///
/// `None` means no mapping; callers reject it rather than inventing an intrinsic. Outer products
/// and row-vector/matrix contraction are handled before this mapping.
fn glyph_method_name(op: HirBinOp, lhs_ty: &Type, rhs_ty: &Type) -> Option<&'static str> {
    match (op, lhs_ty, rhs_ty) {
        (HirBinOp::Dot, Type::Vector(..), Type::Vector(..)) => Some("productum"),
        (HirBinOp::Dot, Type::Matrix(..), Type::Matrix(..)) | (HirBinOp::Dot, Type::Tensor(..), Type::Tensor(..)) => {
            Some("matmul")
        }
        (HirBinOp::Dot, Type::Matrix(..), Type::Vector(..)) => Some("applica"),
        (HirBinOp::Cross, Type::Vector(..), Type::Vector(..)) => Some("transversum"),
        (HirBinOp::Hadamard, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::Hadamard, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::Hadamard, Type::Tensor(..), Type::Tensor(..)) => Some("multiplicata"),
        (HirBinOp::HadamardDiv, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::HadamardDiv, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::HadamardDiv, Type::Tensor(..), Type::Tensor(..)) => Some("divisa"),
        (HirBinOp::Add, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::Add, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::Add, Type::Tensor(..), Type::Tensor(..)) => Some("addita"),
        (HirBinOp::Sub, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::Sub, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::Sub, Type::Tensor(..), Type::Tensor(..)) => Some("subtracta"),
        _ => None,
    }
}

/// Map `xyzw` to zero-based lane ordinals; bounds against the vector width are checked later.
fn vector_swizzle_lane(ch: char) -> Option<u8> {
    match ch {
        'x' => Some(0),
        'y' => Some(1),
        'z' => Some(2),
        'w' => Some(3),
        _ => None,
    }
}

/// Identify operations needing bounded-cord widening when used on a text receiver.
///
/// The same operations can accept nontext collections; this predicate alone is not dispatch.
fn is_text_receiver_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::Slice
            | MirCollectionOp::Index
            | MirCollectionOp::Contains
            | MirCollectionOp::StartsWith
            | MirCollectionOp::EndsWith
            | MirCollectionOp::Split
            | MirCollectionOp::Uppercase
            | MirCollectionOp::Lowercase
            | MirCollectionOp::Trim
            | MirCollectionOp::Replace
            | MirCollectionOp::TextEscape
    )
}

/// Find a structural shape argument containing `_` whose operand must come from the result type.
///
/// Returns `None` for other ops, missing/non-array arguments, or arrays without inference holes.
fn tensor_shape_hole_argument(op: MirCollectionOp, args: &[HirCallArg]) -> Option<usize> {
    let index = match op {
        MirCollectionOp::TensorReshape | MirCollectionOp::TensorExpand => 0,
        MirCollectionOp::TensorCreate | MirCollectionOp::TensorFromFlat => 1,
        _ => return None,
    };
    let HirExpressionKind::Array(elements) = &args.get(index)?.expr.kind else {
        return None;
    };
    elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Infer(_)))
        .then_some(index)
}

/// Append a projection without changing the base or earlier projections; callers prove its
/// validity.
fn projected_operand(place: &MirPlace, projection: MirProjection) -> MirOperand {
    let mut projections = place.projections.clone();
    projections.push(projection);
    MirOperand::Place(MirPlace { base: place.base.clone(), projections })
}

/// Project a zero-based lane from an addressable vector; this does not check its width.
fn vector_lane_operand(place: &MirPlace, lane: u8) -> MirOperand {
    projected_operand(place, MirProjection::VectorLane(lane))
}

/// Project a zero-based row/column from an addressable matrix, preserving prior projections.
///
/// The caller must supply in-bounds coordinates and compatible matrix metadata; no storage is
/// allocated and no bounds check or arithmetic is emitted.
pub(super) fn matrix_cell_operand(place: &MirPlace, row: u8, column: u8) -> MirOperand {
    projected_operand(place, MirProjection::MatrixCell { row, column })
}

#[cfg(test)]
#[path = "octeti_tensor_size_param_test.rs"]
mod octeti_tensor_size_param_test;

#[cfg(test)]
#[path = "sink_into_test.rs"]
mod sink_into_test;

#[cfg(test)]
#[path = "imported_default_test.rs"]
mod imported_default_test;

#[cfg(test)]
#[path = "unary_mut_param_test.rs"]
mod unary_mut_param_test;

#[cfg(test)]
#[path = "alias_chain_defaults_test.rs"]
mod alias_chain_defaults_test;

#[cfg(test)]
#[path = "omitted_optional_test.rs"]
mod omitted_optional_test;

#[cfg(test)]
#[path = "lane_coordinate_test.rs"]
mod lane_coordinate_test;
