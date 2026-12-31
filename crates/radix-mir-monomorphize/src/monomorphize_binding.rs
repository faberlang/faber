use super::*;

impl<'a, 'lowerer, 'unit> MonomorphizationState<'a, 'lowerer, 'unit> {
    /// Serialize bindings into separate type-only, size-only, and policy-only argument lists,
    /// preserving declaration order within each kind. Runtime-bearing sizes use
    /// stable formal witnesses; other sizes resolve through the parent instance.
    /// Missing bindings or unstable/unresolved sizes append an error and fail.
    /// Shape canonicalization collapses structurally equal arena nodes; it does
    /// not prove algebraic equivalence. Type arguments retain their bound IDs.
    pub(super) fn build_call_type_args(
        &mut self,
        input: &CallTypeArgsInput<'_>,
    ) -> Option<(
        Vec<MirType>,
        Vec<IndexId>,
        Vec<Symbol>,
        Vec<RuntimeCarrierSource>,
    )> {
        let mut type_args = Vec::with_capacity(input.params.len());
        let mut shape_args = Vec::with_capacity(input.params.len());
        let mut policy_args = Vec::new();
        let mut carrier_sources = Vec::new();
        for param in input.params {
            match param.kind {
                ParamKind::Typus => {
                    let Some(bound) = input.bindings.get(&param.name).copied() else {
                        self.lowerer.errors.push(MirError::validation(
                            input.span,
                            "generic call signature has unresolved type parameter",
                        ));
                        return None;
                    };
                    type_args.push(bound);
                }
                ParamKind::Via => {
                    if let Some(&bound) = input.policy_bindings.get(&param.name) {
                        // Explicit forwarding already crossed the lexical boundary once.
                        policy_args.push(bound);
                    }
                }
                ParamKind::Magnitudo => {
                    let concrete =
                        self.resolve_shape_param_arg(param, input, &mut carrier_sources)?;
                    shape_args.push(canonical_index(self.types(), concrete));
                }
            }
        }
        Some((type_args, shape_args, policy_args, carrier_sources))
    }

    /// Resolve one `magnitudo` parameter into its concrete canonicalizable
    /// index and record any hidden scalar runtime carrier source it requires.
    pub(super) fn resolve_shape_param_arg(
        &mut self,
        param: &OrderedParam,
        input: &CallTypeArgsInput<'_>,
        carrier_sources: &mut Vec<RuntimeCarrierSource>,
    ) -> Option<IndexId> {
        let Some(bound) = input.shape_bindings.get(&param.name).copied() else {
            self.lowerer.errors.push(MirError::validation(
                input.span,
                "generic call signature has unresolved type parameter",
            ));
            return None;
        };
        let explicitly_supplied = input.explicit_shape_params.contains(&param.name);
        if explicitly_supplied
            && let IndexExpr::Param(symbol) = self.types().get_index(bound)
            && radix_types::parse_assoc_size(self.lowerer.interner.resolve(*symbol)).is_some()
        {
            let Some(resolved) =
                resolve_parent_shape_binding(self.types(), bound, input.parent_shape_bindings)
            else {
                self.lowerer.errors.push(MirError::validation(
                    input.span,
                    "associated size projection has no checked witness",
                ));
                return None;
            };
            // Only scalar-witnessed size formals need an appended operand. A
            // tensor-axis witness is already available in the authored argument.
            if let Some(value) = literal_size_product(self.types(), resolved) {
                if param
                    .runtime_witness
                    .and_then(|w| scalar_parameter_of(self.types(), w))
                    .is_some()
                {
                    carrier_sources.push(RuntimeCarrierSource::Literal(value));
                }
            } else if super::super::index_contains_runtime_extent(
                self.types(),
                resolved,
                &mut FxHashSet::default(),
            ) && param
                .runtime_witness
                .and_then(|w| scalar_parameter_of(self.types(), w))
                .is_some()
            {
                let ForwardedCarrier::Found(CarrierOperand::Direct(MirOperand::Place(place))) =
                    self.forwarded_instance_carrier(input.caller, resolved, input.span)
                else {
                    self.lowerer.errors.push(MirError::validation(
                        input.span,
                        "runtime associated size projection has no executable carrier",
                    ));
                    return None;
                };
                let Some(function) = self
                    .function_index
                    .function(&self.lowerer.functions, input.caller)
                else {
                    return None;
                };
                let Some(position) = function
                    .params
                    .iter()
                    .position(|p| place == MirPlace::local(p.local))
                else {
                    return None;
                };
                carrier_sources.push(RuntimeCarrierSource::Parameter(
                    u32::try_from(position).ok()?,
                ));
            } else if !super::super::index_contains_runtime_extent(
                self.types(),
                resolved,
                &mut FxHashSet::default(),
            ) {
                self.lowerer.errors.push(MirError::validation(
                    input.span,
                    "associated size projection has no checked witness",
                ));
                return None;
            }
            return Some(resolved);
        }
        let direct_source = if explicitly_supplied {
            direct_runtime_carrier_source(self.types(), bound)
        } else {
            None
        };
        let contains_runtime = super::super::index_contains_runtime_extent(
            self.types(),
            bound,
            &mut FxHashSet::default(),
        );
        let shape_input = ShapeParamInput {
            bound,
            explicitly_supplied,
            contains_runtime,
            direct_source,
        };
        let concrete_index =
            self.resolve_concrete_shape_index(param, shape_input, input, carrier_sources)?;
        // Applied class types must keep the caller's index identity, even when a
        // separate hidden scalar formal supplies that index's runtime value.
        match finalize_shape_carrier(
            self.types(),
            param,
            concrete_index,
            shape_input,
            carrier_sources,
            match self.types().get_index(shape_input.bound) {
                IndexExpr::Param(name) => input
                    .parent_params
                    .iter()
                    .find(|p| p.name == *name)
                    .and_then(|p| p.runtime_witness)
                    .and_then(|w| scalar_parameter_of(self.types(), w)),
                _ => None,
            },
            matches!(
                shape_input.direct_source,
                Some(RuntimeCarrierSource::Binding(_))
            ) && (input
                .template_params
                .iter()
                .any(|p| applied_type_carries_size(self.types(), p.ty.semantic_id(), param.name))
                || super::super::runtime_size_carrier::return_tensor_carries_size(
                    self.types(),
                    input.template_return.semantic_id(),
                    param.name,
                )),
        ) {
            Ok(resolved) => Some(resolved),
            Err(message) => {
                self.lowerer
                    .errors
                    .push(MirError::validation(input.span, message));
                None
            }
        }
    }

    /// Choose the initial concrete shape index for a size parameter before
    /// hidden scalar-carrier rebinding.
    pub(super) fn resolve_concrete_shape_index(
        &mut self,
        param: &OrderedParam,
        shape_input: ShapeParamInput,
        input: &CallTypeArgsInput<'_>,
        carrier_sources: &mut Vec<RuntimeCarrierSource>,
    ) -> Option<IndexId> {
        let concrete = if shape_input.contains_runtime
            && input
                .template_params
                .iter()
                .any(|p| applied_type_carries_size(self.types(), p.ty.semantic_id(), param.name))
            && param
                .runtime_witness
                .is_some_and(|w| formal_runtime_witness(self.types(), w))
        {
            // An applied argument retains the caller's origin in its type. The
            // body reads the value through its own formal witness instead.
            Some(shape_input.bound)
        } else if shape_input.contains_runtime
            && shape_input.direct_source.is_some()
            && param
                .runtime_witness
                .is_some_and(|w| scalar_parameter_of(self.types(), w).is_some())
        {
            // Keep the original scalar origin until the carrier is recorded below.
            Some(shape_input.bound)
        } else if !shape_input.contains_runtime {
            resolve_parent_shape_binding(
                self.types(),
                shape_input.bound,
                input.parent_shape_bindings,
            )
        } else if shape_input.explicitly_supplied {
            param.runtime_witness.or_else(|| {
                let source = shape_input.direct_source?;
                self.runtime_carrier_shape_index(
                    input.authored_params,
                    carrier_sources,
                    source,
                    input.span,
                )
            })
        } else {
            formal_inferred_runtime_index(self.types(), param.runtime_witness, shape_input.bound)
        };
        if let Some(index) = concrete {
            return Some(index);
        }
        let message = if shape_input.contains_runtime {
            "runtime generic shape has no stable formal carrier witness"
        } else {
            "generic call signature has unresolved type parameter"
        };
        self.lowerer
            .errors
            .push(MirError::validation(input.span, message));
        None
    }

    /// Intern the stable scalar-parameter extent used by a shape carrier formal.
    /// The argument position follows authored parameters and earlier runtime sizes.
    pub(super) fn runtime_carrier_shape_index(
        &mut self,
        authored_params: usize,
        carrier_sources: &mut Vec<RuntimeCarrierSource>,
        source: RuntimeCarrierSource,
        span: Span,
    ) -> Option<IndexId> {
        let parameter = authored_params
            .checked_add(carrier_sources.len())
            .and_then(|index| u32::try_from(index).ok());
        let Some(parameter) = parameter else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            return None;
        };
        let Some(index) = find_scalar_parameter_index(self.types(), parameter) else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "missing pre-interned scalar shape carrier index",
            ));
            return None;
        };
        carrier_sources.push(source);
        Some(index)
    }

    /// Partition explicit arguments by their encoded size marker, then bind each
    /// kind in declaration order. Either kind may be omitted for inference, but
    /// a supplied nonempty kind must cover every parameter of that kind. Kind,
    /// arity, and conflicting-type failures append one error and return `None`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_explicit_type_args(
        &mut self,
        caller_source: Option<DefId>,
        source: DefId,
        explicit_type_args: &[MirType],
        parent_policy_bindings: &MirPolicyBindings,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
        span: Span,
    ) -> Option<()> {
        if explicit_type_args.is_empty() {
            return Some(());
        }
        let Some(params) = self.templates.generic_param_order.get(&source).cloned() else {
            return Some(());
        };
        let type_params: Vec<&OrderedParam> = params
            .iter()
            .filter(|param| param.kind == ParamKind::Typus)
            .collect();
        let shape_params: Vec<&OrderedParam> = params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .collect();
        let policy_params: Vec<&OrderedParam> = params
            .iter()
            .filter(|param| param.kind == ParamKind::Via)
            .collect();
        // Type, size, and policy arguments have independent declaration-order positions.
        // Forwarded symbolic size/policy markers must not accidentally consume a
        // type parameter's slot.
        let mut type_args = Vec::new();
        let mut size_args = Vec::new();
        let mut policy_args = Vec::new();
        for &concrete in explicit_type_args {
            if self.explicit_arg_is_policy(concrete) {
                policy_args.push(concrete);
            } else if self.explicit_arg_is_size(concrete) {
                size_args.push(concrete);
            } else {
                type_args.push(concrete);
            }
        }
        for (param, concrete) in policy_params.iter().zip(policy_args.iter().copied()) {
            if let Some(word_sym) = self.explicit_policy_symbol(concrete, parent_policy_bindings) {
                policy_bindings.insert(param.name, word_sym);
            }
        }
        self.bind_explicit_size_args(
            caller_source,
            &shape_params,
            &size_args,
            shape_bindings,
            span,
        )?;
        self.bind_explicit_typus_args(&type_params, &type_args, bindings, span)
    }

    pub(super) fn explicit_policy_symbol(
        &self,
        concrete: MirType,
        parent_policy_bindings: &MirPolicyBindings,
    ) -> Option<Symbol> {
        let Type::Param(sym) = self.types().get(concrete.semantic_id()) else {
            return None;
        };
        let marker = self.lowerer.interner.resolve(*sym);
        let word = radix_types::parse_explicit_policy(marker)?;
        if marker.starts_with(radix_types::RESOLVED_POLICY_MARKER) {
            return self.lowerer.interner.lookup(word);
        }
        if let Some(operand) = self.lowerer.interner.lookup(word)
            && let Some(&bound) = parent_policy_bindings.get(&operand)
        {
            return Some(bound);
        }
        self.lowerer.interner.lookup(word)
    }

    /// Bind explicitly supplied `magnitudo` arguments in declaration order.
    pub(super) fn bind_explicit_size_args(
        &mut self,
        caller_source: Option<DefId>,
        shape_params: &[&OrderedParam],
        size_args: &[MirType],
        shape_bindings: &mut MirShapeBindings,
        span: Span,
    ) -> Option<()> {
        if size_args.is_empty() {
            return Some(());
        }
        if size_args.len() != shape_params.len() {
            self.lowerer.errors.push(MirError::validation(
                span,
                format!(
                    "generic call supplied {} size arguments for {} parameters",
                    size_args.len(),
                    shape_params.len()
                ),
            ));
            return None;
        }
        for (param, concrete) in shape_params.iter().zip(size_args.iter().copied()) {
            let index = match self.explicit_shape_witness(caller_source, concrete, span) {
                ExplicitShapeWitness::Found(index) => index,
                ExplicitShapeWitness::MissingReported => return None,
                ExplicitShapeWitness::MissingUnreported => {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic call type argument does not match parameter kind",
                    ));
                    return None;
                }
            };
            shape_bindings.insert(param.name, canonical_index(self.types(), index));
        }
        Some(())
    }

    /// Bind explicitly supplied `typus` arguments in declaration order, skipping
    /// explicit inference holes so later argument/destination witnesses solve them.
    pub(super) fn bind_explicit_typus_args(
        &mut self,
        type_params: &[&OrderedParam],
        type_args: &[MirType],
        bindings: &mut MirGenericBindings,
        span: Span,
    ) -> Option<()> {
        if type_args.is_empty() {
            return Some(());
        }
        if type_args.len() != type_params.len() {
            self.lowerer.errors.push(MirError::validation(
                span,
                format!(
                    "generic call supplied {} type arguments for {} parameters",
                    type_args.len(),
                    type_params.len()
                ),
            ));
            return None;
        }
        for (param, concrete) in type_params.iter().zip(type_args.iter().copied()) {
            // A written inference hole (`id<_>(42)`) is an explicit omission, not a witness:
            // it occupies its slot for the arity check above, and the argument and destination
            // witnesses below solve it. Binding the unsolved hole here would conflict with
            // every later concrete witness for the same parameter.
            if matches!(
                self.types().get(concrete.semantic_id()),
                Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. }
            ) {
                continue;
            }
            if let Some(existing) = bindings.get(&param.name).copied() {
                if existing != concrete {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "explicit generic type argument conflicts with witness",
                    ));
                    return None;
                }
            } else {
                bindings.insert(param.name, concrete);
            }
        }
        Some(())
    }

    /// Compute the deterministic runtime projection carrier plan for `template`
    /// instantiated at `key`. Returns `None` if key metadata is malformed or
    /// parameter ordinals overflow.
    pub(super) fn projection_carrier_plan(
        &self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
    ) -> Option<super::super::projection_carrier::ProjectionCarrierPlan> {
        let params = self.templates.generic_param_order.get(&key.source)?;
        let type_bindings = build_typus_bindings(params, &key.type_args)?;
        let ordinary_positions =
            ordinary_appended_carrier_positions(self.types(), params, key, template.params.len());
        let base_param_count = template
            .params
            .len()
            .checked_add(ordinary_positions.len())?;
        let existing_carriers =
            existing_ordinary_scalar_carriers(self.types(), params, &key.shape_args);
        super::super::projection_carrier::plan_projection_carriers(
            template,
            self.types(),
            self.lowerer.unit.resolver,
            self.lowerer.interner,
            &type_bindings,
            &existing_carriers,
            base_param_count,
        )
    }

    /// Materialize the hidden scalar carrier operands required by `template`'s
    /// runtime associated-size projections for one call inside `caller`.
    pub(super) fn projection_carrier_operands(
        &mut self,
        caller: MirFunctionId,
        caller_source: Option<DefId>,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> Option<Vec<CarrierOperand>> {
        let Some(plan) = self.projection_carrier_plan(template, key) else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "associated size projection has no checked witness",
            ));
            return None;
        };
        let mut operands = Vec::with_capacity(plan.appended_carriers.len());
        for (witness, _) in plan.appended_carriers {
            operands.push(self.projection_carrier_operand(caller, caller_source, witness, span)?);
        }
        Some(operands)
    }

    /// Resolve one runtime projection witness into an executable carrier operand
    /// in `caller`, preferring an already-forwarded parent carrier formal over
    /// direct caller-local lookup.
    pub(super) fn projection_carrier_operand(
        &mut self,
        caller: MirFunctionId,
        caller_source: Option<DefId>,
        witness: IndexId,
        span: Span,
    ) -> Option<CarrierOperand> {
        match self.forwarded_instance_carrier(caller, witness, span) {
            ForwardedCarrier::Found(operand) => return Some(operand),
            ForwardedCarrier::Failed => return None,
            ForwardedCarrier::NotForwarded => {}
        }
        match self.types().get_index(witness).clone() {
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Binding(binding), span)
                .map(CarrierOperand::Direct),
            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Parameter(parameter), span)
                .map(CarrierOperand::Direct),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) => {
                self.caller_param_axis_carrier(caller, caller_source, parameter, axis, span)
            }
            IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis { binding, axis }) => self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Binding(binding), span)
                .map(|tensor| CarrierOperand::Axis { tensor, axis }),
            _ => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "runtime associated size projection has no executable carrier",
                ));
                None
            }
        }
    }

    /// When `caller` is itself a monomorphized instance carrying `witness` on a
    /// formal parameter (either a projection carrier or an ordinary size carrier),
    /// forward that formal rather than searching for an originating caller's local.
    pub(super) fn forwarded_instance_carrier(
        &mut self,
        caller: MirFunctionId,
        witness: IndexId,
        span: Span,
    ) -> ForwardedCarrier {
        let Some((parent_key, _)) = self
            .worklist
            .published()
            .iter()
            .find(|(_, id)| *id == caller)
            .cloned()
        else {
            return ForwardedCarrier::NotForwarded;
        };
        if let Some(parent_template) = self.templates.templates.get(&parent_key.source).cloned()
            && let Some(parent_plan) = self.projection_carrier_plan(&parent_template, &parent_key)
            && let Some(&(_, formal)) = parent_plan
                .witness_params
                .iter()
                .find(|(candidate, _)| self.types().index_equals(*candidate, witness))
        {
            return match self
                .runtime_carrier_operand(caller, RuntimeCarrierSource::Parameter(formal), span)
                .map(CarrierOperand::Direct)
            {
                Some(operand) => ForwardedCarrier::Found(operand),
                None => ForwardedCarrier::Failed,
            };
        }
        let Some(parent_params) = self
            .templates
            .generic_param_order
            .get(&parent_key.source)
            .cloned()
        else {
            return ForwardedCarrier::NotForwarded;
        };
        for (param, &shape_arg) in parent_params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .zip(&parent_key.shape_args)
        {
            if !self.types().index_equals(shape_arg, witness) {
                continue;
            }
            if let Some(formal) = param
                .runtime_witness
                .and_then(|runtime| scalar_parameter_of(self.types(), runtime))
                .or_else(|| scalar_parameter_of(self.types(), shape_arg))
            {
                return match self
                    .runtime_carrier_operand(caller, RuntimeCarrierSource::Parameter(formal), span)
                    .map(CarrierOperand::Direct)
                {
                    Some(operand) => ForwardedCarrier::Found(operand),
                    None => ForwardedCarrier::Failed,
                };
            }
            if let Some(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter,
                axis,
            })) = param
                .runtime_witness
                .map(|runtime| self.types().get_index(runtime).clone())
            {
                return match self.caller_param_axis_carrier(
                    caller,
                    Some(parent_key.source),
                    parameter,
                    axis,
                    span,
                ) {
                    Some(operand) => ForwardedCarrier::Found(operand),
                    None => ForwardedCarrier::Failed,
                };
            }
        }
        ForwardedCarrier::NotForwarded
    }

    /// Build an axis-read carrier from a caller's formal tensor parameter.
    pub(super) fn caller_param_axis_carrier(
        &mut self,
        caller: MirFunctionId,
        caller_source: Option<DefId>,
        parameter: u32,
        axis: u32,
        span: Span,
    ) -> Option<CarrierOperand> {
        let Some(function) = self
            .function_index
            .function(&self.lowerer.functions, caller)
        else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "runtime associated size projection has no executable carrier",
            ));
            return None;
        };
        let offset = usize::from(self.lowerer.unit.hir.items.iter().any(|item| {
            matches!(&item.kind, HirItemKind::Struct(s) if s.methods.iter().any(|m| Some(m.def_id) == caller_source))
        }));
        let Some(local) = usize::try_from(parameter)
            .ok()
            .and_then(|ordinal| ordinal.checked_add(offset))
            .and_then(|position| function.params.get(position))
            .map(|param| param.local)
        else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "runtime associated size projection has no executable carrier",
            ));
            return None;
        };
        Some(CarrierOperand::Axis {
            tensor: MirOperand::Place(MirPlace::local(local)),
            axis,
        })
    }

    /// Add the scalar formals referenced by runtime-size key terms and any
    /// runtime associated-size projections used by `template`'s generated shape
    /// checks. Ordinary carrier positions come from `ScalarParameter` in
    /// `shape_args`; projection carriers follow immediately in deterministic
    /// template order, and corresponding `TensorShapeCheck` `ShapeSize` operands
    /// are rewritten to `MirOperand::Place` reads of those formals.
    pub(super) fn append_runtime_carrier_params(
        &mut self,
        template: &MirFunction,
        function: &mut MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> bool {
        let positions = self
            .templates
            .generic_param_order
            .get(&key.source)
            .map_or_else(Vec::new, |params| {
                ordinary_appended_carrier_positions(
                    self.types(),
                    params,
                    key,
                    function.params.len(),
                )
            });
        let Some(projection_plan) = self.projection_carrier_plan(template, key) else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "associated size projection has no checked witness",
            ));
            return false;
        };
        let next_local = match function.locals.iter().map(|local| local.id.0).max() {
            Some(maximum) => maximum.checked_add(1),
            None => Some(0),
        };
        let Some(mut next_local) = next_local else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            return false;
        };
        let ty = MirType::semantic(self.types().primitive(Primitive::Int));
        for position in positions.into_iter().chain(
            projection_plan
                .appended_carriers
                .iter()
                .map(|(_, pos)| *pos),
        ) {
            if position as usize != function.params.len() {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic call signature has unresolved type parameter",
                ));
                return false;
            }
            let local = MirLocalId(next_local);
            let Some(following_local) = next_local.checked_add(1) else {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic call signature has unresolved type parameter",
                ));
                return false;
            };
            next_local = following_local;
            function.locals.push(MirLocalDecl {
                id: local,
                name: None,
                ty,
                mutable: false,
                span: function.span,
            });
            function.params.push(MirParam {
                local,
                name: None,
                ty,
                mode: MirParamMode::Owned,
                span: function.span,
            });
        }
        super::super::projection_carrier::rewrite_projection_shape_check_operands(
            self.types(),
            function,
            &projection_plan.symbol_params,
        );
        true
    }

    /// Resolve a hidden size carrier from the corresponding local or forwarded
    /// parameter in its caller. Missing storage is an unresolved witness, not
    /// permission to specialize using the caller's local identity.
    pub(super) fn runtime_carrier_operand(
        &mut self,
        caller: MirFunctionId,
        source: RuntimeCarrierSource,
        span: Span,
    ) -> Option<MirOperand> {
        let Some(function) = self
            .lowerer
            .functions
            .iter()
            .find(|function| function.id == caller)
        else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            return None;
        };
        let local = match source {
            RuntimeCarrierSource::Parameter(parameter) => function
                .params
                .get(parameter as usize)
                .map(|param| param.local),
            RuntimeCarrierSource::Binding(binding) => {
                // Inside a closure the size binding belongs to the enclosing function. The
                // environment carries it beside every captured value whose type names it, so
                // the carrier is read from that capture slot, matched by definition identity.
                if let Some(place) = self.closure_capture_place(caller, binding) {
                    return Some(MirOperand::Place(place));
                }
                let name = self.value_binding_symbol(binding);
                name.and_then(|name| {
                    function
                        .params
                        .iter()
                        .find(|param| param.name == Some(name))
                        .map(|param| param.local)
                        .or_else(|| {
                            function
                                .locals
                                .iter()
                                .find(|local| local.name == Some(name))
                                .map(|local| local.id)
                        })
                })
            }
            RuntimeCarrierSource::Literal(value) => {
                let value = i64::try_from(value).ok()?;
                return Some(MirOperand::Constant(MirConstant::Int(value)));
            }
        };
        let Some(local) = local else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "runtime size caller value has no MIR local",
            ));
            return None;
        };
        Some(MirOperand::Place(MirPlace::local(local)))
    }

    /// The place a closure body reads its capture of `binding` through, or `None` when `caller`
    /// is not a closure or does not capture that definition. A shared capture addresses the
    /// cell's content, as every other read of that capture in the body does.
    pub(super) fn closure_capture_place(
        &self,
        caller: MirFunctionId,
        binding: DefId,
    ) -> Option<MirPlace> {
        let environment = self
            .lowerer
            .closure_environments
            .iter()
            .find(|environment| environment.function == caller)?;
        let capture = environment
            .captures
            .iter()
            .find(|capture| capture.source == binding)?;
        let mut projections = vec![MirProjection::ClosureCapture {
            environment: environment.id,
            source: binding,
        }];
        if capture.mode == radix_mir::MirCaptureMode::Shared {
            projections.push(MirProjection::SharedCell);
        }
        Some(MirPlace {
            base: MirPlaceBase::Local(environment.environment_local),
            projections,
        })
    }

    /// Recover a local's source name by its resolved HIR identity, not by a global spelling guess.
    pub(super) fn value_binding_symbol(&self, binding: DefId) -> Option<Symbol> {
        struct NameFinder {
            binding: DefId,
            name: Option<Symbol>,
        }
        impl radix_hir::visit::HirVisitor for NameFinder {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                if param.def_id == self.binding {
                    self.name = Some(param.name);
                }
            }

            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if local.def_id == self.binding {
                    self.name = Some(local.name);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut finder = NameFinder {
            binding,
            name: None,
        };
        finder.visit_program(self.lowerer.unit.hir);
        finder.name
    }

    /// Whether an explicit call argument is a `size` argument: the marker
    /// reaches MIR in the spelling of the lowered `Type::Param`.
    pub(super) fn explicit_arg_is_size(&self, concrete: MirType) -> bool {
        self.explicit_size_of(concrete).is_some()
    }

    pub(super) fn explicit_arg_is_policy(&self, concrete: MirType) -> bool {
        let Type::Param(sym) = self.types().get(concrete.semantic_id()) else {
            return false;
        };
        radix_types::parse_explicit_policy(self.lowerer.interner.resolve(*sym)).is_some()
    }

    /// Decode the marker stored as a parameter-type symbol; ordinary types and
    /// unrecognized spellings return `None` without changing the arena.
    pub(super) fn explicit_size_of(
        &self,
        concrete: MirType,
    ) -> Option<radix_types::ExplicitSize<'_>> {
        let Type::Param(sym) = self.types().get(concrete.semantic_id()) else {
            return None;
        };
        radix_types::parse_explicit_size(self.lowerer.interner.resolve(*sym))
    }

    /// Find a value binding spelled `sym` for an explicit runtime size name.
    /// The whole-HIR visitor keeps the last matching parameter/local; only if
    /// none is found does it search the named top-level caller's parameters.
    /// This is a spelling-based lookup, not lexical scope reconstruction;
    /// `None` permits lookup of a symbolic size parameter instead.
    pub(super) fn value_binding_named(
        &self,
        caller_source: Option<DefId>,
        sym: Symbol,
    ) -> Option<DefId> {
        // Visiting local initializers also finds bindings in nested expressions;
        // the scan does not stop at the first same-spelled declaration.
        struct LocalFinder {
            name: Symbol,
            found: Option<DefId>,
        }
        impl radix_hir::visit::HirVisitor for LocalFinder {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                if param.name == self.name {
                    self.found = Some(param.def_id);
                }
            }
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if local.name == self.name {
                    self.found = Some(local.def_id);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut finder = LocalFinder {
            name: sym,
            found: None,
        };
        finder.visit_program(self.lowerer.unit.hir);
        finder.found.or_else(|| {
            caller_source.and_then(|source| {
                self.lowerer
                    .unit
                    .hir
                    .items
                    .iter()
                    .find(|item| item.def_id == source)
                    .and_then(|item| match &item.kind {
                        radix_hir::HirItemKind::Function(function) => function
                            .params
                            .iter()
                            .find(|p| p.name == sym)
                            .map(|p| p.def_id),
                        radix_hir::HirItemKind::Struct(_)
                        | radix_hir::HirItemKind::Enum(_)
                        | radix_hir::HirItemKind::Interface(_)
                        | radix_hir::HirItemKind::TypeAlias(_)
                        | radix_hir::HirItemKind::Schema(_)
                        | radix_hir::HirItemKind::Constant(_)
                        | radix_hir::HirItemKind::Import(_)
                        | radix_hir::HirItemKind::Space(_) => None,
                    })
            })
        })
    }

    /// Resolve an explicit size to an existing literal/tuple index, a recorded
    /// scalar-binding runtime witness, or a symbolic size parameter. Forwarded
    /// parameters remain rigid nodes until key derivation applies parent shapes.
    /// No arena entries are created here. The outcome records whether this
    /// lookup already diagnosed failure or leaves kind rejection to its caller.
    pub(super) fn explicit_shape_witness(
        &mut self,
        caller_source: Option<DefId>,
        concrete: MirType,
        span: Span,
    ) -> ExplicitShapeWitness {
        let unresolved = |this: &mut Self| {
            this.lowerer.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            ExplicitShapeWitness::MissingReported
        };
        let Some(size) = self.explicit_size_of(concrete) else {
            return ExplicitShapeWitness::MissingUnreported;
        };
        let name = match size {
            radix_types::ExplicitSize::Natural(value) => {
                return match find_literal_index(self.types(), value) {
                    Some(index) => ExplicitShapeWitness::Found(index),
                    None => unresolved(self),
                };
            }
            radix_types::ExplicitSize::Shape(dims) => {
                return match find_literal_shape_index(self.types(), &dims) {
                    Some(index) => ExplicitShapeWitness::Found(index),
                    None => unresolved(self),
                };
            }
            radix_types::ExplicitSize::Name(name) => name.to_owned(),
        };
        let Some(sym) = self.lowerer.interner.lookup(&name) else {
            return unresolved(self);
        };
        if radix_types::parse_assoc_size(&name).is_some() {
            return find_param_index(self.types(), sym)
                .map_or_else(|| unresolved(self), ExplicitShapeWitness::Found);
        }
        if let Some(binding) = self.value_binding_named(caller_source, sym) {
            return self.lowerer.unit.shape_obligations.call_size_bindings.values().flatten()
                .find(|row| matches!(self.types().get_index(row.witness), IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(found)) if *found == binding))
                .map_or(ExplicitShapeWitness::MissingUnreported, |row| ExplicitShapeWitness::Found(row.witness));
        }
        if let Some(index) = find_param_index(self.types(), sym) {
            ExplicitShapeWitness::Found(index)
        } else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "generic call type argument does not match parameter kind",
            ));
            ExplicitShapeWitness::MissingReported
        }
    }
}
