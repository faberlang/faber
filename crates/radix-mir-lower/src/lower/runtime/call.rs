//! Call lowering below the `lower_call` dispatcher: argument lists, method targets,
//! definition and failable calls, async and generator facts, and error propagation.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Build ABI-order operands from known defaults and omitted-optional metadata for `callee`.
    ///
    /// Analysis must arrange positions and check arity; names are not resolved here. A sole spread
    /// expands only for multiple required known parameters. Local metadata wins; imported metadata
    /// applies only if it covers all actual arguments. Otherwise lower as given. Missing required
    /// arguments diagnose; empty input may synthesize defaults. Child failure returns `None`.
    pub(in crate::lower) fn lower_direct_call_args(
        &mut self,
        callee: DefId,
        args: &[HirCallArg],
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        self.begin_witness_call_frame();
        let lowered = self.lower_direct_call_args_in_frame(callee, None, args, span, 0);
        self.end_witness_call_frame();
        lowered
    }

    /// Build ABI-order non-receiver operands for a struct method call using local or imported
    /// parameter default/optional metadata for `callee`.
    ///
    /// Both local `function_params` and imported `imported_function_params` reserve index 0 for
    /// the receiver on struct methods, so method lowering skips that slot when `args` omits `self`.
    pub(in crate::lower) fn lower_method_call_args(
        &mut self,
        callee: DefId,
        receiver: &HirExpression,
        args: &[HirCallArg],
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        self.begin_witness_call_frame();
        let lowered = self.lower_direct_call_args_in_frame(callee, Some(receiver), args, span, 1);
        self.end_witness_call_frame();
        lowered
    }

    /// Lower a direct or method call's argument list inside the witness frame opened by the caller.
    fn lower_direct_call_args_in_frame(
        &mut self,
        callee: DefId,
        receiver: Option<&HirExpression>,
        args: &[HirCallArg],
        span: Span,
        skip_receiver: usize,
    ) -> Option<Vec<MirOperand>> {
        if args.len() == 1
            && args[0].spread
            && let Some(params) = self
                .context
                .body_tables
                .function_params
                .get(&callee)
                .and_then(|params| params.get(skip_receiver..))
            && params.len() > 1
            && params.iter().all(|param| !param.optional)
        {
            return self.lower_spread_call_args(&args[0].expr, params.len(), span);
        }

        if let Some(params) = self
            .context
            .callable_param_lower_meta(callee)
            .and_then(|params| (skip_receiver <= params.len()).then(|| params[skip_receiver..].to_vec()))
        {
            return self.lower_callable_meta_args(&params, receiver, args, span);
        }

        // Short imported metadata must not silently drop trailing actual arguments.
        if let Some(params) = self
            .context
            .body_tables
            .imported_function_params
            .get(&callee)
            .and_then(|params| params.get(skip_receiver..))
            .map(<[_]>::to_vec)
            && params.len() >= args.len()
        {
            let meta: Vec<CallableParamLowerMeta<'_>> = params
                .iter()
                .map(|param| CallableParamLowerMeta {
                    ty: param.ty,
                    optional: param.optional,
                    default: param.default.as_ref(),
                })
                .collect();
            return self.lower_callable_meta_args(&meta, receiver, args, span);
        }

        let mut lowered = Vec::with_capacity(args.len());
        for (ordinal, arg) in args.iter().enumerate() {
            self.set_witness_call_argument(u32::try_from(ordinal).unwrap_or(u32::MAX));
            lowered.push(self.lower_marked_call_arg(arg)?);
        }
        Some(lowered)
    }

    /// Lower direct call arguments against ordered parameter metadata, filling omitted defaults
    /// and bare-optional placeholders with instantiated parameter types.
    fn lower_callable_meta_args(
        &mut self,
        params: &[CallableParamLowerMeta<'_>],
        receiver: Option<&HirExpression>,
        args: &[HirCallArg],
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let mut lowered = Vec::with_capacity(params.len());
        for (index, param) in params.iter().enumerate() {
            if let Some(arg) = args.get(index) {
                self.set_witness_call_argument(u32::try_from(index).unwrap_or(u32::MAX));
                let value = self.lower_marked_call_arg(arg)?;
                lowered.push(self.widen_device_call_argument(value, param.ty, arg.expr.span));
            } else if let Some(default) = param.default {
                let value = self.lower_call_arg_value(default)?;
                lowered.push(self.widen_device_call_argument(value, param.ty, default.span));
            } else if param.optional {
                let instantiated = self.instantiate_omitted_optional_param_ty(param.ty, params, receiver, args, span);
                lowered.push(self.omitted_optional_operand(instantiated, span));
            } else {
                self.errors.push(MirError::unsupported(
                    span,
                    "call missing required argument before MIR lowering completed",
                ));
                return None;
            }
        }
        Some(lowered)
    }

    /// A device fragment's ABI needs an explicit, lossless signed widening: semantic
    /// call checking permits i32 arguments at an i64 parameter, but fragment
    /// composition requires the operand and parameter carriers to match exactly.
    fn widen_device_call_argument(&mut self, value: MirOperand, expected: Option<TypeId>, span: Span) -> MirOperand {
        let Some(target) = expected else { return value };
        let Some(source) = self.operand_storage_ty(&value) else {
            return value;
        };
        if self.device.role.is_some()
            && matches!(
                self.normalized_type(target),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
            )
            && matches!(
                self.normalized_type(source.semantic_id()),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
            )
        {
            self.convert_operand_to(value, source, target, span)
        } else {
            value
        }
    }

    /// Resolve the effective semantic receiver type for a struct method call, falling back from
    /// bare nominal `ego`/`self` HIR types to the local binding's applied generic type.
    fn effective_method_receiver_ty(&self, receiver_expr: Option<&HirExpression>) -> Option<TypeId> {
        receiver_expr.and_then(|receiver| {
            let semantic = receiver.ty?;
            if matches!(self.types.get(self.method_receiver_payload_id(semantic)), Type::Applied(..)) {
                return Some(semantic);
            }
            // `ego` can carry a bare nominal HIR type; its MIR parameter retains
            // the enclosing class's applied generic arguments.
            let HirExpressionKind::Path(def) = receiver.kind else {
                return Some(semantic);
            };
            self.bindings
                .get(&def)
                .map(|binding| binding.ty.semantic_id())
                .or(Some(semantic))
        })
    }

    /// Instantiate a generic or size-parameterized omitted optional parameter type against the
    /// call's receiver and provided arguments so the caller's nil placeholder does not retain
    /// callee-local `Type::Param` or `IndexExpr::Param` nodes.
    fn instantiate_omitted_optional_param_ty(
        &mut self,
        param_ty: Option<TypeId>,
        params: &[CallableParamLowerMeta<'_>],
        receiver: Option<&HirExpression>,
        args: &[HirCallArg],
        span: Span,
    ) -> Option<TypeId> {
        let ty = param_ty?;
        if !radix_mir::type_contains_param(self.types, ty) {
            return Some(ty);
        }
        let mut generic_bindings = radix_mir::MirGenericBindings::default();
        let mut shape_bindings = radix_mir::generic::MirShapeBindings::default();
        if let Some(receiver_ty) = self.effective_method_receiver_ty(receiver) {
            let mut payload_ty = self.method_receiver_payload_id(receiver_ty);
            if let Some(inner) = self.types.nullable_inner(payload_ty) {
                payload_ty = self.method_receiver_payload_id(inner);
            }
            if let Type::Applied(base, type_args) = self.types.get(payload_ty)
                && let Type::Struct(owner) = self.types.get(*base)
                && let Some(owner_params) = self.context.frozen.dispatch.struct_type_params.get(owner)
                && owner_params.len() == type_args.len()
            {
                for (name, arg) in owner_params.iter().zip(type_args) {
                    match arg {
                        radix_types::AppliedArg::Type(ty)
                            if !matches!(
                                self.types.get(*ty),
                                Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. }
                            ) =>
                        {
                            generic_bindings
                                .entry(*name)
                                .or_insert(MirType::semantic(*ty));
                        }
                        radix_types::AppliedArg::Size(size) => {
                            shape_bindings.entry(*name).or_insert(*size);
                        }
                        radix_types::AppliedArg::Type(_) | radix_types::AppliedArg::Policy(_) => {}
                    }
                }
            }
        }
        for (index, arg) in args.iter().enumerate() {
            let Some(expected_ty) = params.get(index).and_then(|param| param.ty) else {
                continue;
            };
            let Some(actual_ty) = self.expr_ty(&arg.expr) else {
                continue;
            };
            let (_, expected_inner) = self.types.peel_access_marker(expected_ty);
            let (_, actual_inner) = self.types.peel_access_marker(actual_ty.semantic_id());
            radix_mir::generic::bind_generic_type_witness_with_shapes(
                self.types,
                MirType::semantic(expected_inner),
                MirType::semantic(actual_inner),
                &mut generic_bindings,
                &mut shape_bindings,
            );
        }
        let index = radix_mir::generic::ExistingTypeIndex::default();
        match radix_mir::generic::instantiate_existing_generic_type_with_index(
            self.types,
            MirType::semantic(ty),
            &generic_bindings,
            &shape_bindings,
            span,
            &index,
        ) {
            Ok(instantiated) => Some(instantiated.semantic_id()),
            // A nullable parameter (`T ∪ none`) whose concrete `Option<T'>` was not already
            // interned can cross as bare `nil` instead of leaking callee-local `Param` nodes.
            Err(_) if self.types.nullable_inner(ty).is_some() => None,
            Err(_) => Some(ty),
        }
    }

    /// Evaluate a spread once into storage, then project the fixed number of positional arguments.
    ///
    /// Semantic analysis must have proved the collection has this arity; no length check is
    /// emitted.
    pub(super) fn lower_spread_call_args(
        &mut self,
        spread: &HirExpression,
        arity: usize,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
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
    pub(super) fn bound_method_target(&self, receiver: &HirExpression, method: Symbol) -> Option<DefId> {
        let receiver_ty = receiver.ty?;
        let (_, payload) = self.types.peel_access_marker(receiver_ty);
        let Type::Param(param) = self.types.get(payload) else {
            return None;
        };
        self.signature.bound_methods.get(&(*param, method)).copied()
    }

    /// Find a concrete struct method by resolved receiver definition and canonical method symbol.
    pub(super) fn genus_method_target(&self, receiver: &HirExpression, method: Symbol) -> Option<MethodTarget> {
        let receiver_ty = receiver.ty?;
        let def_id = self.method_receiver_struct_def(receiver_ty)?;
        self.context
            .frozen
            .dispatch
            .method_targets
            .get(&(def_id, method))
            .copied()
    }

    /// Lower an argument while preserving a contextual integer/decimal/word/range constant type.
    ///
    /// A bare MIR integer has no sized slot identity, and a bare `MirConstant::UInt` falls back
    /// to `Primitive::Int` when `u64` is absent from the type table, so admitted scalar constants
    /// are materialized in a HIR-typed temp. Other operands and untyped constants pass through.
    /// Infinite-width integers are not fixed scalar slots. An admitted lane coordinate keeps the
    /// device form's `Numerus` storage, so a call into an i32 parameter takes the same typed
    /// coordinate view the conversion and intrinsic seams materialize; without it the callee's
    /// specialized signature and fragment instantiation would see an unsized `Numerus` argument.
    /// Child failure returns `None`; names/spread/access markers are outside this contract.
    pub(in crate::lower) fn lower_call_arg_value(&mut self, arg: &HirExpression) -> Option<MirOperand> {
        if let Some(value) = self.active_async_args.get(&arg.id) {
            return Some(value.clone());
        }
        let value = self.lower_expr_value(arg)?;
        // Async calls are emitted as eager payloads, but an argument position must
        // retain the checked promise type just like a promise-typed local slot.
        if let HirExpressionKind::Call(callee, ..) = &arg.kind
            && let HirExpressionKind::Path(def) = callee.kind
            && self.definition_call_is_async(def, arg)
            && !self.callable_is_generator(callee)
            && let Some(ty) = arg.ty
            && matches!(self.normalized_type(ty), Type::Promise(_))
        {
            return Some(self.assign_temp(MirValueKind::Operand(value), MirType::semantic(ty), arg.span));
        }
        if !matches!(value, MirOperand::Constant(MirConstant::Int(_) | MirConstant::UInt(_))) {
            return Some(self.adapt_lane_coordinate_operand(value, arg));
        }
        let Some(ty) = arg.ty else {
            return Some(value);
        };
        let sized = match self.normalized_type(self.types.peel_access_marker(ty).1) {
            Type::SizedNumeric(Primitive::Int, width) => width.integer_range().is_some() || width.is_decimal(),
            Type::Primitive(Primitive::Unsigned)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. } => true,
            _ => false,
        };
        Some(if sized {
            self.assign_temp(MirValueKind::Operand(value), MirType::semantic(ty), arg.span)
        } else {
            value
        })
    }

    /// Snapshot an explicit copy at argument evaluation, before later arguments run.
    pub(in crate::lower) fn lower_marked_call_arg(&mut self, arg: &HirCallArg) -> Option<MirOperand> {
        // A refined integer read may materialize a temporary to hold its range.
        // A mutable argument must instead write back to the original binding.
        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
            && let HirExpressionKind::Path(def) = arg.expr.kind
            && self.bindings.contains_key(&def)
        {
            return self
                .lower_projectable_place(&arg.expr)
                .map(MirOperand::Place);
        }
        if arg.marker == Some(radix_hir::HirArgMarker::Mut) && self.is_tensor_window(&arg.expr) {
            let value = self.lower_expr_value(&arg.expr)?;
            let place = match value {
                MirOperand::Place(place) => place,
                MirOperand::Temp(temp) => MirPlace::temp(temp),
                other => {
                    let ty = self.expr_ty(&arg.expr)?;
                    self.assign_temp_place(MirValueKind::Operand(other), ty, arg.span)
                }
            };
            return Some(MirOperand::Place(place));
        }
        let value = self.lower_call_arg_value(&arg.expr)?;
        if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
            let ty = self.expr_ty(&arg.expr)?;
            let payload = self.types.peel_access_marker(ty.semantic_id()).1;
            Some(self.runtime_call_value(MirIntrinsic::Duplicate, vec![value], MirType::semantic(payload), arg.span))
        } else {
            Some(value)
        }
    }

    /// Lower positional expressions in order with contextual constant typing.
    ///
    /// No defaults, spread expansion, or name handling. Empty input yields an empty vector; failed
    /// children return `None`, retaining prior emission.
    pub(in crate::lower) fn lower_positional_call_args(&mut self, args: &[HirCallArg]) -> Option<Vec<MirOperand>> {
        self.begin_witness_call_frame();
        let mut lowered = Vec::with_capacity(args.len());
        for (ordinal, arg) in args.iter().enumerate() {
            self.set_witness_call_argument(u32::try_from(ordinal).unwrap_or(u32::MAX));
            let Some(value) = self.lower_marked_call_arg(arg) else {
                self.end_witness_call_frame();
                return None;
            };
            lowered.push(value);
        }
        self.end_witness_call_frame();
        Some(lowered)
    }

    /// Apply an optional registered error conversion before returning through the declared channel.
    ///
    /// No row leaves the operand unchanged. A failable row uses `TryCall` and returns its own error
    /// on failure; semantic analysis must have checked that error against the enclosing channel.
    pub(super) fn lower_propagated_error(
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
        let Some(row_err_ty) = self
            .context
            .frozen
            .callables
            .function_errors
            .get(&arm)
            .copied()
        else {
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
    pub(super) fn declared_error_conversion(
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
            .frozen
            .dispatch
            .conversion_rows
            .get(&ConversionPair::new(source_ty.semantic_id(), destination_ty.semantic_id()))
            .copied()
    }

    /// Find a registered `valor`-to-declared-error row for a conversation materialization failure.
    ///
    /// `None` means no matching conversation identity, declared error channel, or enrolled row.
    pub(super) fn sermo_failure_row(&self, source_ty: TypeId) -> Option<DefId> {
        let sermo_def = self.context.frozen.channels.sermo?;
        match self.normalized_type(source_ty) {
            Type::Struct(def_id) if *def_id == sermo_def => {}
            Type::Applied(base, _) if matches!(self.types.get(*base), Type::Struct(def_id) if *def_id == sermo_def) => {
            }
            _ => return None,
        }
        let destination = self.signature.error_ty?;
        let value_ty = self.types.primitive(Primitive::Value);
        self.context
            .frozen
            .dispatch
            .conversion_rows
            .get(&ConversionPair::new(value_ty, destination.semantic_id()))
            .copied()
    }

    /// Resolve per-ABI-parameter payload types for parameters of `def_id` carrying an access
    /// marker (`ref`, `mut`, `copy`, `own`).
    ///
    /// Checks declaration/import signature metadata first, then any semantic callable type on
    /// `callee` (covering rewritten package/library calls absent from local validation metadata),
    /// then imported parameter metadata. Returns `None` when the callee has no known
    /// access-marked parameters.
    fn access_marked_params_for_definition(
        &self,
        def_id: DefId,
        callee: Option<&HirExpression>,
    ) -> Option<Vec<Option<TypeId>>> {
        if let Some(params) = self
            .context
            .frozen
            .callables
            .function_access_params
            .get(&def_id)
        {
            return Some(params.clone());
        }
        if let Some(callee) = callee
            && let Some(params) = self.access_marked_params_for_callable_ty(callee.ty)
        {
            return Some(params);
        }
        if let Some(params) = self
            .context
            .body_tables
            .imported_function_params
            .get(&def_id)
        {
            let markers: Vec<Option<TypeId>> = params
                .iter()
                .map(|param| {
                    let ty = param.ty?;
                    let (marker, payload) = self.types.peel_access_marker(ty);
                    marker.map(|_| payload)
                })
                .collect();
            if markers.iter().any(Option::is_some) {
                return Some(markers);
            }
        }
        None
    }

    /// Resolve per-parameter payload types for parameters of a semantic callable type carrying an
    /// access marker or borrow/move passing mode.
    fn access_marked_params_for_callable_ty(&self, ty: Option<TypeId>) -> Option<Vec<Option<TypeId>>> {
        let mut current = ty?;
        loop {
            match self.types.get(current) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => current = *inner,
                Type::Func(signature) => {
                    let markers: Vec<Option<TypeId>> = signature
                        .params
                        .iter()
                        .map(|param| {
                            let (marker, payload) = self.types.peel_access_marker(param.ty);
                            if marker.is_some()
                                || matches!(
                                    param.mode,
                                    radix_types::SemanticParamMode::Ref
                                        | radix_types::SemanticParamMode::MutRef
                                        | radix_types::SemanticParamMode::Move
                                )
                            {
                                Some(payload)
                            } else {
                                None
                            }
                        })
                        .collect();
                    return markers.iter().any(Option::is_some).then_some(markers);
                }
                _ => return None,
            }
        }
    }

    /// Select the concrete temporary storage type when materializing a constant or SSA value for
    /// an access-marked parameter.
    fn access_marked_temp_ty(
        &self,
        arg_ty: Option<TypeId>,
        expected_payload: TypeId,
        operand: &MirOperand,
    ) -> Option<MirType> {
        let concrete_expected =
            (!radix_mir::type_contains_param(self.types, expected_payload)).then_some(expected_payload);
        if let Some(ty) = arg_ty {
            let (_, payload) = self.types.peel_access_marker(ty);
            // An explicit `null` passed to a nullable `ref` parameter has HIR type `nihil`, while
            // the temporary slot must carry the concrete `T ∪ none` carrier expected by the callee.
            if matches!(operand, MirOperand::Constant(MirConstant::Nil))
                && matches!(self.normalized_type(payload), Type::Primitive(Primitive::None))
                && let Some(expected) = concrete_expected
            {
                return Some(MirType::semantic(expected));
            }
            return Some(MirType::semantic(payload));
        }
        concrete_expected.map(MirType::semantic)
    }

    /// Ensure an argument passed to an access-marked parameter (`ref`, `mut`, `copy`, `own`) is an
    /// addressable `MirOperand::Place`.
    ///
    /// Places pass through unchanged, temps become temp places with no extra instructions, and
    /// constants/values materialize into fresh temporary slots. A bare `nil` placeholder without an
    /// argument type (omitted optional) stays `MirConstant::Nil` for the validator's optional-nil
    /// rule.
    fn coerce_access_marked_operand(
        &mut self,
        operand: MirOperand,
        arg_ty: Option<TypeId>,
        expected_payload: TypeId,
        span: Span,
    ) -> MirOperand {
        match operand {
            MirOperand::Place(_) => operand,
            MirOperand::Temp(id) => MirOperand::Place(MirPlace::temp(id)),
            MirOperand::Constant(MirConstant::Nil) if arg_ty.is_none() => operand,
            MirOperand::Constant(_) | MirOperand::Value(_) => {
                let Some(storage_ty) = self.access_marked_temp_ty(arg_ty, expected_payload, &operand) else {
                    return operand;
                };
                let place = self.assign_temp_place(MirValueKind::Operand(operand), storage_ty, span);
                MirOperand::Place(place)
            }
        }
    }

    /// Coerce lowered ABI arguments for a definition call so every access-marked parameter receives
    /// a `MirOperand::Place`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower) fn coerce_call_args_for_definition(
        &mut self,
        def_id: DefId,
        callee: Option<&HirExpression>,
        receiver: Option<&HirExpression>,
        hir_args: &[HirCallArg],
        lowered_args: &mut [MirOperand],
        callee_parameter_offset: u32,
        span: Span,
    ) {
        let Some(params) = self.access_marked_params_for_definition(def_id, callee) else {
            return;
        };
        let offset = callee_parameter_offset as usize;
        for (index, (operand, expected_payload)) in lowered_args.iter_mut().zip(params).enumerate() {
            let Some(expected_payload) = expected_payload else {
                continue;
            };
            let arg_ty = if offset == 1 && index == 0 {
                receiver.and_then(|expr| expr.ty)
            } else {
                index
                    .checked_sub(offset)
                    .and_then(|arg_index| hir_args.get(arg_index))
                    .and_then(|arg| arg.expr.ty)
            };
            let current = std::mem::replace(operand, MirOperand::Constant(MirConstant::Unit));
            *operand = self.coerce_access_marked_operand(current, arg_ty, expected_payload, span);
        }
    }

    /// Coerce lowered positional arguments for a callable-value call so every access-marked
    /// parameter receives a `MirOperand::Place`.
    pub(in crate::lower) fn coerce_call_args_for_callable_ty(
        &mut self,
        callable_ty: Option<TypeId>,
        hir_args: &[HirCallArg],
        lowered_args: &mut [MirOperand],
        span: Span,
    ) {
        let Some(params) = self.access_marked_params_for_callable_ty(callable_ty) else {
            return;
        };
        for (index, (operand, expected_payload)) in lowered_args.iter_mut().zip(params).enumerate() {
            let Some(expected_payload) = expected_payload else {
                continue;
            };
            let arg_ty = hir_args.get(index).and_then(|arg| arg.expr.ty);
            let current = std::mem::replace(operand, MirOperand::Constant(MirConstant::Unit));
            *operand = self.coerce_access_marked_operand(current, arg_ty, expected_payload, span);
        }
    }

    /// Emit a resolved definition call after checking its recorded shape obligations.
    ///
    /// Arguments must already be evaluated in ABI order; the offset accounts for an implicit
    /// receiver. Explicit types belong to this type arena. Generator facts select cursor
    /// construction before error-channel routing; the destination temp stores the result's
    /// access-marker payload, and async results unwrap their promise payload too. `conversion`
    /// is used only when propagating an error through the declared channel. Returns temp/unit, or
    /// `None` on failed shape/type lookup. This does not verify the completed callee signature.
    pub(in crate::lower) fn lower_definition_call(
        &mut self,
        def_id: DefId,
        mut explicit_type_args: Vec<MirType>,
        mut lowered_args: Vec<MirOperand>,
        conversion: Option<DefId>,
        callee_parameter_offset: u32,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (callee_expr, receiver_expr, hir_args): (Option<&HirExpression>, Option<&HirExpression>, &[HirCallArg]) =
            match &expr.kind {
                HirExpressionKind::Call(callee, _, args, _) => (Some(callee.as_ref()), None, args.as_slice()),
                HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                    (None, Some(receiver.as_ref()), args.as_slice())
                }
                _ => (None, None, &[]),
            };
        self.coerce_call_args_for_definition(
            def_id,
            callee_expr,
            receiver_expr,
            hir_args,
            &mut lowered_args,
            callee_parameter_offset,
            expr.span,
        );
        self.emit_definition_call_shape_check(expr.id, &mut lowered_args, callee_parameter_offset, expr.span, def_id)?;
        let ty = self.expr_ty(expr)?;
        let is_async = self.definition_call_is_async(def_id, expr);
        let ty = if is_async {
            self.async_payload_ty(ty)
        } else {
            self.access_payload_ty(ty)
        };

        if self
            .context
            .frozen
            .callables
            .function_generator
            .get(&def_id)
            .copied()
            .unwrap_or(false)
            || callee_expr.is_some_and(|callee| self.callable_is_generator(callee))
        {
            // A generator call constructs a cursor; its error channel belongs
            // to iteration, never to an ordinary TryCall. Imported definitions
            // may carry this fact only in the callee's HIR signature.
            return Some(self.runtime_call_value(
                MirIntrinsic::CursorStream(radix_mir::MirCursorStream { callee: def_id, stepped: false }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        if is_async && self.is_never(ty) && self.awaited_operand != Some(expr.id) {
            // The eager host lowering cannot represent deferred execution
            // of a bottom-success future as a normally returned promise.
            self.errors
                .push(MirError::not_yet(expr.span, "async value carrier"));
            return None;
        }

        let error = self
            .context
            .frozen
            .callables
            .function_errors
            .get(&def_id)
            .copied()
            .or_else(|| {
                callee_expr.and_then(|callee| {
                    self.callable_error_ty(callee)
                        .or_else(|| self.callable_async_error_ty(callee))
                })
            });
        let row = self.call_resolved_generic_row(Some(def_id), expr.id);
        // Method rows omit owner parameters, which precede them in the MIR
        // template. Prefix the checked method witnesses with receiver witnesses.
        let receiver_ty = self.effective_method_receiver_ty(receiver_expr);
        if let (Some(receiver_ty), Some(row)) = (receiver_ty, row)
            && callee_parameter_offset == 1
            && let Type::Applied(base, args) = self.types.get(self.method_receiver_payload_id(receiver_ty))
            && let Type::Struct(owner) = self.types.get(*base)
            && let Some(params) = self.context.frozen.dispatch.struct_type_params.get(owner)
            && params.len() == args.len()
            && args.iter().all(|arg| match arg {
                radix_types::AppliedArg::Type(ty) => !matches!(
                    self.types.get(*ty),
                    Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. }
                ),
                _ => true,
            })
        {
            let mut witnesses: Vec<_> = params
                .iter()
                .zip(args)
                .filter_map(|(name, arg)| {
                    if row.bindings.iter().any(|binding| binding.name == *name) {
                        return None;
                    }
                    match arg {
                        radix_types::AppliedArg::Type(ty) => Some(MirType::semantic(*ty)),
                        _ => None,
                    }
                })
                .collect();
            witnesses.extend(
                row.bindings
                    .iter()
                    .filter_map(|binding| match binding.witness {
                        radix_types::GenericWitness::Type(ty) => Some(MirType::semantic(ty)),
                        _ => None,
                    }),
            );
            if !witnesses.is_empty() {
                explicit_type_args.retain(|arg| {
                    let Type::Param(symbol) = self.types.get(arg.semantic_id()) else {
                        return false;
                    };
                    self.context.interner.is_some_and(|interner| {
                        let name = interner.resolve(*symbol);
                        radix_types::parse_explicit_size(name).is_some()
                            || radix_types::parse_explicit_policy(name).is_some()
                    })
                });
                explicit_type_args.extend(witnesses);
            }
        }
        let error = error.map(|error| self.substitute_call_error(error, row, expr.span));
        let has_explicit_type = explicit_type_args.iter().any(|arg| {
            let Type::Param(symbol) = self.types.get(arg.semantic_id()) else {
                return true;
            };
            self.context.interner.is_none_or(|interner| {
                let name = interner.resolve(*symbol);
                radix_types::parse_explicit_size(name).is_none() && radix_types::parse_explicit_policy(name).is_none()
            })
        });
        // A field-walk instance is already concrete; its checked template call row
        // may still have witnesses, especially for imported namespace calls.
        if !has_explicit_type
            && !self
                .context
                .frozen
                .callables
                .field_walk_instances
                .contains(&def_id)
            && let Some(row) = row
        {
            // Preserve checked type witnesses that cannot be reconstructed from
            // argument carriers, including inverse associated-size inference.
            explicit_type_args.extend(
                row.bindings
                    .iter()
                    .filter_map(|binding| match binding.witness {
                        radix_types::GenericWitness::Type(ty) => Some(MirType::semantic(ty)),
                        _ => None,
                    }),
            );
        }
        // A checked concrete policy is not a reference into the caller's
        // environment, even when a caller parameter has the same spelling.
        if let (Some(row), Some(interner)) = (row, self.context.interner) {
            let policies = row
                .bindings
                .iter()
                .filter_map(|binding| match binding.witness {
                    radix_types::GenericWitness::Policy(policy) => Some(policy),
                    _ => None,
                })
                .map(|policy| {
                    let marker = super::super::checked_policy_marker(interner, policy)?;
                    self.types
                        .find_equal(&Type::Param(interner.lookup(&marker)?))
                        .map(MirType::semantic)
                })
                .collect::<Option<Vec<_>>>();
            if let Some(policies) = policies.filter(|args| !args.is_empty()) {
                explicit_type_args.retain(|arg| !matches!(self.types.get(arg.semantic_id()), Type::Param(name) if radix_types::parse_explicit_policy(interner.resolve(*name)).is_some()));
                explicit_type_args.extend(policies);
            }
        }
        let callee = MirCallee::definition_with_type_args(def_id, explicit_type_args);
        if let Some(err_ty) = error.filter(|error| !self.is_never(*error)) {
            // Without a deferred-error carrier, only immediately awaited calls are safe.
            if self.awaited_operand != Some(expr.id) && is_async {
                self.errors
                    .push(MirError::not_yet(expr.span, "async value carrier"));
                return None;
            }
            return self.lower_failable_call(callee, lowered_args, ty, err_ty, conversion, expr.span);
        }

        self.emit_call(callee, lowered_args, ty, expr.span)
    }

    fn substitute_call_error(
        &self,
        error: MirType,
        row: Option<&radix_types::ResolvedGenericCall>,
        span: Span,
    ) -> MirType {
        let Some(row) = row else { return error };
        let bindings = row
            .bindings
            .iter()
            .filter_map(|binding| {
                let radix_types::GenericWitness::Type(ty) = binding.witness else {
                    return None;
                };
                Some((binding.name, MirType::semantic(ty)))
            })
            .collect();
        let index = self.existing_type_index();
        radix_mir::generic::instantiate_existing_generic_type_with_index(
            self.types,
            error,
            &bindings,
            &radix_mir::generic::MirShapeBindings::default(),
            span,
            index,
        )
        .unwrap_or(error)
    }

    /// Read a function signature's explicit error type through aliases.
    ///
    /// `None` covers missing/non-function types and signatures without `err`; it does not inspect
    /// an async return wrapper (see `callable_async_error_ty`).
    pub(in crate::lower) fn callable_error_ty(&self, callee: &HirExpression) -> Option<MirType> {
        fn error_ty(types: &TypeTable, ty: TypeId) -> Option<MirType> {
            match types.get(ty) {
                Type::Func(signature) => signature
                    .err
                    .filter(|err| !types.equals(*err, types.primitive(Primitive::Never)))
                    .map(MirType::semantic),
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
    pub(super) fn callable_async_error_ty(&self, callee: &HirExpression) -> Option<MirType> {
        fn async_error(types: &TypeTable, ty: TypeId) -> Option<MirType> {
            match types.get(ty) {
                Type::Func(signature) if signature.is_async => match types.get(signature.ret) {
                    Type::PromiseFailable(_, err) => Some(MirType::semantic(*err)),
                    _ => None,
                },
                Type::Alias(_, inner) => async_error(types, *inner),
                _ => None,
            }
        }
        callee.ty.and_then(|ty| async_error(self.types, ty))
    }

    /// Read the generator bit through aliases; missing/non-function types return false.
    pub(in crate::lower) fn callable_is_generator(&self, callee: &HirExpression) -> bool {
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
    pub(in crate::lower) fn callable_is_async(&self, callee: &HirExpression) -> bool {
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
    pub(super) fn async_payload_ty(&self, ty: MirType) -> MirType {
        match self.normalized_type(ty.semantic_id()) {
            Type::Promise(inner) | Type::PromiseFailable(inner, _) => MirType::semantic(*inner),
            _ => ty,
        }
    }

    /// Peel an access-discipline wrapper so a call destination temp stores the payload, the same
    /// storage law parameters and locals follow — keeping immutable byte-list references for the
    /// borrowed carrier ABI.
    pub(super) fn access_payload_ty(&self, ty: MirType) -> MirType {
        MirType::semantic(super::super::return_storage_ty(self.types, ty.semantic_id()))
    }

    /// Combine definition facts with the HIR callee signature when this expression is a direct
    /// call.
    pub(in crate::lower) fn definition_call_is_async(&self, def_id: DefId, expr: &HirExpression) -> bool {
        self.context
            .frozen
            .callables
            .function_async
            .get(&def_id)
            .copied()
            .unwrap_or(false)
            || match &expr.kind {
                HirExpressionKind::Call(callee, ..) => self.callable_is_async(callee),
                _ => false,
            }
    }

    /// Split an evaluated call. The nearest capture owns the error edge; only
    /// inhabited success types allocate a destination. `None` with the success
    /// frontier sealed means the call has no normal operand, not a failed lowering.
    pub(in crate::lower) fn lower_failable_call(
        &mut self,
        callee: MirCallee,
        args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        conversion: Option<DefId>,
        span: Span,
    ) -> Option<MirOperand> {
        if let Some(trap) = self.take_innermost_trap() {
            let ok_block = self.fresh_block(span);
            let error_block = self.fresh_block(span);
            let error_temp = self.push_temp(err_ty, span);
            let destination = self.call_success_destination(ty, span);
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: destination.map(MirPlace::temp),
                    callee,
                    args,
                    ok_block,
                    error_place: MirPlace::temp(error_temp),
                    error_block,
                },
                span,
            );
            self.switch_to(error_block);
            self.store_trapped_error(&trap, MirOperand::Temp(error_temp), err_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(trap.join_block), span);
            return self.finish_call_success(ok_block, destination, ty, span);
        }

        if let Some(handler) = self.scopes.handlers.last().cloned() {
            if !self.handler_accepts_error(&handler, err_ty, span) {
                return None;
            }
            // Widen a member error only after TryCall writes its own representation.
            let inject = matches!(self.normalized_type(handler.error_ty.semantic_id()), Type::Union(_))
                && !self
                    .types
                    .equals(handler.error_ty.semantic_id(), err_ty.semantic_id());
            let edge = inject.then(|| (self.push_temp(err_ty, span), self.fresh_block(span)));
            let (error_place, error_block) = edge.map_or_else(
                || (handler.error_place.clone(), handler.error_block),
                |(temp, block)| (MirPlace::temp(temp), block),
            );
            let ok_block = self.fresh_block(span);
            let destination = self.call_success_destination(ty, span);
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: destination.map(MirPlace::temp),
                    callee,
                    args,
                    ok_block,
                    error_place,
                    error_block,
                },
                span,
            );
            if let Some((temp, block)) = edge {
                self.switch_to(block);
                self.assign(handler.error_place, MirOperand::Temp(temp), err_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(handler.error_block), span);
            }
            return self.finish_call_success(ok_block, destination, ty, span);
        }

        let Some(destination_ty) = self.signature.error_ty else {
            return self.lower_unhandled_call_panic(callee, args, ty, err_ty, span);
        };
        let conversion = self.declared_error_conversion(err_ty, destination_ty, conversion);
        let ok_block = self.fresh_block(span);
        let error_block = self.fresh_block(span);
        let error_temp = self.push_temp(err_ty, span);
        let destination = self.call_success_destination(ty, span);
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: destination.map(MirPlace::temp),
                callee,
                args,
                ok_block,
                error_place: MirPlace::temp(error_temp),
                error_block,
            },
            span,
        );
        self.switch_to(error_block);
        let propagated = self.lower_propagated_error(error_temp, destination_ty, conversion, span);
        self.terminate_current(MirTerminatorKind::ReturnError(propagated), span);
        self.finish_call_success(ok_block, destination, ty, span)
    }

    pub(in crate::lower) fn is_never(&self, ty: MirType) -> bool {
        matches!(self.normalized_type(ty.semantic_id()), Type::Primitive(Primitive::Never))
    }

    pub(in crate::lower) fn call_success_destination(
        &mut self,
        ty: MirType,
        span: Span,
    ) -> Option<radix_mir::MirTempId> {
        (!self.is_vacuum(ty) && !self.is_never(ty)).then(|| self.push_temp(ty, span))
    }

    fn finish_call_success(
        &mut self,
        ok_block: radix_mir::MirBlockId,
        destination: Option<radix_mir::MirTempId>,
        ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if self.is_never(ty) {
            self.seal_unreachable(ok_block, span);
            None
        } else {
            self.switch_to(ok_block);
            Some(destination.map_or(MirOperand::Constant(MirConstant::Unit), MirOperand::Temp))
        }
    }

    /// Use the error payload as a panic argument when no capture or declared error channel exists.
    ///
    /// Source legality is an upstream responsibility; this helper only constructs the split and
    /// leaves the normal continuation selected.
    pub(super) fn lower_unhandled_call_panic(
        &mut self,
        callee: MirCallee,
        lowered_args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let ok_block = self.fresh_block(span);
        let error_block = self.fresh_block(span);
        let error_temp = self.push_temp(err_ty, span);
        let destination = self.call_success_destination(ty, span);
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
        let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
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
        self.finish_call_success(ok_block, destination, ty, span)
    }
    /// Lower an optional-chain struct method call (`maybe?method(args...)`) by branching on nil,
    /// unwrapping the receiver to its concrete nominal type on the present arm, and emitting a
    /// normal definition call so validation, generic instantiation, error propagation, and
    /// backend lowering all see the real receiver type and call statement.
    pub(super) fn lower_option_chain_method_call(
        &mut self,
        object: &HirExpression,
        method: Symbol,
        target: MethodTarget,
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let object_ty = object.ty?;
        let object_payload_ty = self.method_receiver_payload_id(object_ty);
        let Type::Option(inner) = *self.types.get(object_payload_ty) else {
            return None;
        };
        let result_ty = self.expr_ty(expr)?;
        let (call_ret_ty, wrap_some) = if self
            .context
            .frozen
            .dispatch
            .optional_return_methods
            .contains(&target.def_id)
        {
            (result_ty, false)
        } else if let Some(inner_ret) = self.types.nullable_inner(result_ty.semantic_id()) {
            (MirType::semantic(inner_ret), true)
        } else {
            (result_ty, false)
        };
        let base_val = self.lower_expr_value(object)?;
        let base_ty = MirType::semantic(object_payload_ty);
        let base = self.assign_temp(MirValueKind::Operand(base_val), base_ty, expr.span);
        let result = self.push_temp(result_ty, expr.span);
        let result_place = MirPlace::temp(result);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_nil = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::IsNil, operand: base.clone() },
            bool_ty,
            object.span,
        );
        let absent_id = self.fresh_block(expr.span);
        let present_id = self.fresh_block(expr.span);
        let join_id = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_nil, then_block: absent_id, else_block: present_id },
            expr.span,
        );

        self.switch_to(absent_id);
        let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), result_ty, expr.span);
        self.assign(result_place.clone(), none, result_ty, expr.span);
        let absent_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        self.switch_to(present_id);
        let unwrapped = self.assign_temp(
            MirValueKind::Option(MirOptionOp::Unwrap { value: base, mode: MirOptionUnwrapMode::Assume }),
            MirType::semantic(inner),
            object.span,
        );
        let mut object_inner = object.clone();
        object_inner.ty = Some(inner);
        let mut present_reaches = false;
        if let Some(rest_args) = self.lower_method_call_args(target.def_id, &object_inner, args, expr.span) {
            let mut call_args = Vec::with_capacity(rest_args.len() + 1);
            call_args.push(unwrapped);
            call_args.extend(rest_args);
            let call_expr = HirExpression {
                id: expr.id,
                kind: HirExpressionKind::MethodCall(Box::new(object_inner), method, Vec::new(), args.to_vec(), None),
                ty: Some(call_ret_ty.semantic_id()),
                span: expr.span,
            };
            if let Some(call_result) =
                self.lower_definition_call(target.def_id, Vec::new(), call_args, conversion, 1, &call_expr)
            {
                let value = if wrap_some {
                    self.assign_temp(MirValueKind::Option(MirOptionOp::Some(call_result)), result_ty, expr.span)
                } else {
                    call_result
                };
                self.assign(result_place, value, result_ty, expr.span);
                present_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);
            } else if self.current_is_open() {
                return None;
            }
        } else if self.current_is_open() {
            return None;
        }

        if absent_reaches || present_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        Some(MirOperand::Temp(result))
    }
}

#[cfg(all(test, feature = "private-tests"))]
#[path = "call_test.rs"]
mod tests;
