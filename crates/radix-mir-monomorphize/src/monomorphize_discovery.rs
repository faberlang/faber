use super::*;

impl<'a, 'lowerer, 'unit> MonomorphizationState<'a, 'lowerer, 'unit> {
    /// Snapshot local templates and enrich parameter order with analyzed formal
    /// size witnesses. Missing retained fields or exhausted initial function-ID
    /// space records an error so `run` will not allocate from fallback state.
    pub(super) fn new(lowerer: &'lowerer mut MonomorphizeContext<'a, 'unit>) -> Self {
        let templates = TemplateTables::build(lowerer);
        let struct_fields = lowerer.struct_field_types.take().unwrap_or_else(|| {
            // Retained from the earlier lowering pass; `run` aborts on the
            // recorded error before any instance reads the empty table.
            lowerer.errors.push(MirError::validation(
                Span::new(0, 0),
                "struct field types were not retained for monomorphization",
            ));
            Arc::new(FxHashMap::default())
        });
        let next_id = match MirProgram::allocate_function_id(&lowerer.functions) {
            Ok(id) => Some(id),
            Err(_) => {
                lowerer.errors.push(MirError::validation(
                    Span::new(0, 0),
                    "package MIR function id space is exhausted",
                ));
                None
            }
        };
        let function_index = MirFunctionIndex::for_functions(&lowerer.functions);
        let contracts = ContractDispatchTables::build(lowerer);
        let type_index = ExistingTypeIndex::build(lowerer.types);
        Self {
            lowerer,
            templates,
            field_types: FieldTypeIndex {
                struct_fields,
                type_index,
            },
            contracts,
            worklist: SpecializationWorklist::new(MAX_MONOMORPHIZATIONS, next_id),
            function_index,
            helper_seed_clones: Vec::new(),
        }
    }

    /// Export deferred selectors using type-only argument ordinals and original
    /// destination IDs. Package specialization needs these even after executable
    /// templates have been pruned. Malformed owners/policies/ranks append errors
    /// and omit the affected selector rather than guessing a provider.
    pub(super) fn tensor_limes_templates(&mut self) -> Vec<super::super::MirTensorLimesTemplate> {
        let pending = self.lowerer.deferred_tensor_limes;
        let mut templates = Vec::with_capacity(pending.len());
        for pending in pending {
            let Some(template) = self
                .templates
                .templates
                .values()
                .find(|template| template.id == pending.function)
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution has no generic template owner",
                ));
                continue;
            };
            let Some(source) = template.source else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template has no source identity",
                ));
                continue;
            };
            let PendingTensorLimesDispatch::Deferred { policy_type } = pending.dispatch else {
                continue;
            };
            let Some(policy_symbol) = tensor_edge_policy_param_symbol(self.types(), policy_type)
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy is not a generic type parameter",
                ));
                continue;
            };
            let Some(parameters) = self.templates.generic_param_order.get(&source) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template has no generic parameter metadata",
                ));
                continue;
            };
            let Some(policy_type_argument) = via_param_ordinal(parameters, policy_symbol) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy does not name a policy parameter",
                ));
                continue;
            };
            let call_return_ty =
                deferred_limes_placeholder_return_ty(template, pending.destination);
            let Some((_, rank)) = call_return_ty
                .and_then(|ty| tensor_element_and_rank(self.types(), ty.semantic_id()))
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution template result has no static tensor rank",
                ));
                continue;
            };
            templates.push(super::super::MirTensorLimesTemplate {
                source,
                destination: pending.destination,
                policy_type_argument,
                rank,
            });
        }
        templates
    }

    /// Export deferred list sort direction sites using policy-only argument ordinals
    /// and original destination temporary IDs so package instantiation can specialize
    /// imported library templates (`from_map`, `insert`, etc.).
    pub(super) fn sort_direction_templates(
        &mut self,
    ) -> Vec<super::super::MirSortDirectionTemplate> {
        let pending = self.lowerer.deferred_sort_directions;
        let mut templates = Vec::with_capacity(pending.len());
        for pending in pending {
            let Some(template) = self
                .templates
                .templates
                .values()
                .find(|template| template.id == pending.function)
            else {
                continue;
            };
            let Some(source) = template.source else {
                continue;
            };
            let Some(parameters) = self.templates.generic_param_order.get(&source) else {
                continue;
            };
            let Some(policy_argument) = via_param_ordinal(parameters, pending.policy_param) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred list sort direction policy does not name a via parameter",
                ));
                continue;
            };
            templates.push(super::super::MirSortDirectionTemplate {
                source,
                destination: pending.destination,
                policy_argument,
                policy_map: pending.policy_map.clone(),
            });
        }
        templates
    }

    /// Export deferred tensor rope/softmax policy sites using policy-only argument
    /// ordinals and template-local destination temporary IDs for package instantiation.
    pub(super) fn tensor_policy_templates(&mut self) -> Vec<super::super::MirTensorPolicyTemplate> {
        let pending = self.lowerer.deferred_tensor_policies;
        let mut templates = Vec::with_capacity(pending.len());
        for pending in pending {
            let Some(template) = self
                .templates
                .templates
                .values()
                .find(|template| template.id == pending.function)
            else {
                continue;
            };
            let Some(source) = template.source else {
                continue;
            };
            let Some(parameters) = self.templates.generic_param_order.get(&source) else {
                continue;
            };
            let Some(policy_argument) = via_param_ordinal(parameters, pending.policy_param) else {
                self.lowerer.errors.push(MirError::validation(
                    pending.span,
                    "deferred tensor policy does not name a via parameter",
                ));
                continue;
            };
            templates.push(super::super::MirTensorPolicyTemplate {
                source,
                destination: pending.destination,
                policy_argument,
                policy_map: pending.policy_map.clone(),
                op: pending.op,
            });
        }
        templates
    }

    /// Export deferred tensor rope/softmax policy sites located in source-less synthetic helpers.
    ///
    /// A helper has no template source, so the site keeps the helper's function identity and the
    /// enclosing policy parameter; package instantiation resolves it from the parent instance's
    /// policy bindings when it clones the helper.
    pub(super) fn tensor_policy_helper_templates(
        &mut self,
    ) -> Vec<super::super::MirTensorPolicyHelperTemplate> {
        let pending = self.lowerer.deferred_tensor_policies;
        let mut templates = Vec::new();
        for pending in pending {
            if self
                .templates
                .templates
                .values()
                .any(|template| template.id == pending.function)
            {
                continue;
            }
            templates.push(super::super::MirTensorPolicyHelperTemplate {
                helper: pending.function,
                destination: pending.destination,
                policy_param: pending.policy_param,
                policy_map: pending.policy_map.clone(),
                op: pending.op,
            });
        }
        templates
    }

    /// Process each seed or fresh instance once, then prune unused templates.
    /// Errors stop the next worklist iteration; work already performed is kept
    /// for the parent to discard, not rolled back into a reusable lowerer.
    pub(super) fn run(&mut self) {
        // Reused keys already name queued or scanned instances, so only a fresh
        // key schedules another body (inside `worklist.commit_admission`). This
        // bounds revisits for ordinary recursive calls without repeatedly
        // scanning or cloning the whole function set. Call-site snapshots
        // release the function borrow before instantiation appends to the same
        // vector.
        for seed in self.seed_worklist() {
            self.worklist.seed_caller(seed);
        }
        while let Some(function_id) = self.worklist.pop_work() {
            if !self.lowerer.errors.is_empty() {
                self.worklist.halt();
                break;
            }
            self.process_worklist_function(function_id);
        }

        self.remove_templates();
    }

    /// Collect generic call sites in `function_id`, specialize their targets,
    /// and patch the caller in place.
    pub(super) fn process_worklist_function(&mut self, function_id: MirFunctionId) {
        let call_sites = {
            let Some(function) = self
                .function_index
                .function(&self.lowerer.functions, function_id)
            else {
                return;
            };
            self.collect_call_sites(function)
        };
        if call_sites.is_empty() {
            return;
        }
        let mut rewrites = Vec::with_capacity(call_sites.len());
        for site in call_sites {
            if let Some(rewrite) = self.rewrite_for_call(site) {
                rewrites.push(rewrite);
            }
        }
        self.apply_rewrites(rewrites);
    }

    /// Non-template functions whose bodies already call a generic definition.
    /// These seed the worklist; every later entry is a freshly created instance.
    ///
    /// Only callers with no parameters in their declaration types are seeds.
    /// A param-bearing caller can still offer unresolved witnesses for a nested
    /// generic call, so specializing from it could mint an unresolved instance.
    /// Its calls stay definition-addressed; template pruning retains the targets
    /// transitively needed by those calls.
    pub(super) fn seed_worklist(&self) -> Vec<MirFunctionId> {
        self.lowerer
            .functions
            .iter()
            .filter(|function| {
                !self.is_template_function(function)
                    && !function_contains_param(self.types(), function)
                    && self.function_has_generic_callee(function)
            })
            .map(|function| function.id)
            .collect()
    }

    /// True when any statement or terminator call targets a generic definition
    /// (the same guard `rewrite_for_call` applies). Cheap seed predicate; the
    /// scan phase re-walks matching functions for exact call-site metadata.
    /// A `cursor_stream` runtime call names its generic generator through the
    /// intrinsic's `DefId`, not a `MirCallee`, so it is matched here too.
    pub(super) fn function_has_generic_callee(&self, function: &MirFunction) -> bool {
        function.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Call { callee, .. } if self.is_generic_callee(callee)
                ) || matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if self.is_generic_cursor_stream(&call.intrinsic)
                )
            }) || matches!(
                &block.terminator.kind,
                MirTerminatorKind::TryCall { callee, .. } if self.is_generic_callee(callee)
            )
        })
    }

    /// Walk one function and snapshot every call site that may require a
    /// rewrite. The owned snapshot (operands/places/callee plus the type scope
    /// at that point in the walk) lets the instantiate phase mutate
    /// `lowerer.functions` without holding a borrow into it.
    pub(super) fn collect_call_sites(&self, function: &MirFunction) -> Vec<CallSite> {
        let mut sites = Vec::new();
        let mut scope = FunctionTypeScope::from_function(function);
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if let Some(site) = self.collect_statement_call_site(
                    function,
                    block_index,
                    statement_index,
                    statement,
                    &mut scope,
                ) {
                    sites.push(site);
                }
            }
            if let Some(site) =
                self.collect_terminator_call_site(function, block_index, &block.terminator, &scope)
            {
                sites.push(site);
            }
        }
        sites
    }

    /// Update `scope` for assignment statements and snapshot generic call or
    /// cursor-stream statements.
    pub(super) fn collect_statement_call_site(
        &self,
        function: &MirFunction,
        block_index: usize,
        statement_index: usize,
        statement: &MirStatement,
        scope: &mut FunctionTypeScope,
    ) -> Option<CallSite> {
        match &statement.kind {
            MirStatementKind::Assign { value, .. } => {
                scope.values.insert(value.id, value.ty);
                None
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if !self.is_generic_callee(callee) {
                    return None;
                }
                let location = CallLocation::Statement(statement_index);
                Some(CallSite {
                    function: function.id,
                    block_index,
                    shape_check: shape_check_before_call(function, block_index, &location, args),
                    location,
                    results: CallResultPlaces::Normal {
                        destination: destination.clone(),
                    },
                    callee: callee.clone(),
                    args: args.clone(),
                    span: statement.span,
                    scope: scope.clone(),
                })
            }
            MirStatementKind::RuntimeCall { call, .. } => {
                // A generic generator is named inside the intrinsic, not in a
                // MirCallee field. Discovery creates an instance but leaves
                // this DefId unchanged; the runner's source index selects the
                // last function with that source. The destination is a cursor
                // carrier, so only the arguments provide type witnesses.
                let MirIntrinsic::CursorStream(stream) = &call.intrinsic else {
                    return None;
                };
                if !self
                    .templates
                    .generic_param_order
                    .contains_key(&stream.callee)
                {
                    return None;
                }
                let location = CallLocation::Statement(statement_index);
                Some(CallSite {
                    function: function.id,
                    block_index,
                    shape_check: shape_check_before_call(
                        function,
                        block_index,
                        &location,
                        &call.args,
                    ),
                    location,
                    results: CallResultPlaces::Normal { destination: None },
                    callee: MirCallee::Definition {
                        source: stream.callee,
                        type_args: Vec::new(),
                    },
                    args: call.args.clone(),
                    span: statement.span,
                    scope: scope.clone(),
                })
            }
            MirStatementKind::Construct { .. } => None,
        }
    }

    /// Snapshot a generic `TryCall` block terminator when its callee is generic.
    pub(super) fn collect_terminator_call_site(
        &self,
        function: &MirFunction,
        block_index: usize,
        terminator: &MirTerminator,
        scope: &FunctionTypeScope,
    ) -> Option<CallSite> {
        let MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } = &terminator.kind
        else {
            return None;
        };
        if !self.is_generic_callee(callee) {
            return None;
        }
        let location = CallLocation::Terminator;
        Some(CallSite {
            function: function.id,
            block_index,
            shape_check: shape_check_before_call(function, block_index, &location, args),
            location,
            results: CallResultPlaces::Failable {
                destination: destination.clone(),
                error_place: error_place.clone(),
            },
            callee: callee.clone(),
            args: args.clone(),
            span: terminator.span,
            scope: scope.clone(),
        })
    }

    /// Recognize definition calls with generic declaration metadata, even when
    /// the corresponding local MIR template is absent and will need a diagnostic.
    pub(super) fn is_generic_callee(&self, callee: &MirCallee) -> bool {
        matches!(
            callee,
            MirCallee::Definition { source, .. } if self.templates.generic_param_order.contains_key(source)
        )
    }

    /// Recognize a generic generator named inside a cursor-stream intrinsic;
    /// this route has no `MirCallee` field for the seed predicate to inspect.
    pub(super) fn is_generic_cursor_stream(&self, intrinsic: &MirIntrinsic) -> bool {
        matches!(
            intrinsic,
            MirIntrinsic::CursorStream(stream) if self.templates.generic_param_order.contains_key(&stream.callee)
        )
    }

    /// Infer an instance key from an owned call snapshot and request its callee.
    /// `None` means a non-generic site or failed inference/creation; inspect the
    /// error list to distinguish them. Missing local templates receive a specific
    /// air-template error when lane metadata identifies that case.
    pub(super) fn rewrite_for_call(&mut self, site: CallSite) -> Option<Rewrite> {
        let CallSite {
            function,
            block_index,
            location,
            results,
            callee,
            args,
            span,
            scope,
            shape_check,
        } = site;
        let MirCallee::Definition {
            source,
            type_args: explicit_type_args,
        } = &callee
        else {
            return None;
        };
        if !self.templates.generic_param_order.contains_key(source) {
            return None;
        }
        let template = self.templates.templates.get(source).cloned().or_else(|| {
            let error = if self.lowerer.unit.radix_lanes.lane_for(*source)
                == Some(radix_semantic_core::RadixLane::Air)
            {
                MirError::missing_generic_air_template(span, source.0)
            } else {
                MirError::validation(
                    span,
                    format!("generic definition #{} has no MIR template", source.0),
                )
            };
            self.lowerer.errors.push(error);
            None
        })?;

        let caller_source = self
            .function_index
            .function(&self.lowerer.functions, function)
            .and_then(|f| f.source);
        let witness = CallWitness {
            caller: function,
            caller_source,
            args: &args,
            results: results.as_witness(),
            span,
            scope: &scope,
            shape_check: shape_check.as_ref(),
        };
        let parent_shape_bindings = self.instance_shape_bindings(function);
        let parent_policy_bindings = self.instance_policy_bindings(function);
        let (key, carrier_sources, axis_carriers) = self.key_for_call(
            &template,
            explicit_type_args,
            &witness,
            &parent_shape_bindings,
            &parent_policy_bindings,
        )?;
        let mut shape_carriers: Vec<_> = carrier_sources
            .iter()
            .map(|source| {
                self.runtime_carrier_operand(function, *source, span)
                    .map(CarrierOperand::Direct)
            })
            .collect::<Option<Vec<_>>>()?;
        shape_carriers.extend(axis_carriers);
        let projection_carriers =
            self.projection_carrier_operands(function, caller_source, &template, &key, span)?;
        shape_carriers.extend(projection_carriers);
        let target = self.ensure_instance(&template, &key, span)?;
        Some(Rewrite {
            function,
            block_index,
            location,
            target,
            shape_carriers,
            span,
        })
    }

    /// Reconstruct the concrete policy environment of the instance containing a
    /// nested call so forwarded `<via Dir>` arguments resolve to the caller's
    /// bound concrete policy word.
    pub(super) fn instance_policy_bindings(&self, function: MirFunctionId) -> MirPolicyBindings {
        let Some((key, _)) = self
            .worklist
            .published()
            .iter()
            .find(|(_, id)| *id == function)
        else {
            return MirPolicyBindings::default();
        };
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return MirPolicyBindings::default();
        };
        policy_bindings_for_key(params, &key.policy_args)
    }

    /// Reconstruct the concrete shape environment of the instance containing
    /// a nested call. Fresh instances are scanned before the final mutable
    /// shape-substitution pass, so their body types may still carry the
    /// template's `IndexExpr::Param` nodes. Resolving the child key through
    /// the parent's already-canonical key keeps worklist identity concrete.
    pub(super) fn instance_shape_bindings(&self, function: MirFunctionId) -> MirShapeBindings {
        let Some((key, _)) = self
            .worklist
            .published()
            .iter()
            .find(|(_, id)| *id == function)
        else {
            return MirShapeBindings::default();
        };
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return MirShapeBindings::default();
        };
        let mut bindings = shape_bindings_for_key(params, &key.shape_args);
        let type_bindings = type_bindings_for_key(params, &key.type_args);
        if !type_bindings.is_empty()
            && let Some(parent_template) = self.templates.templates.get(&key.source)
        {
            let projections = super::super::projection_carrier::collect_template_projection_symbols(
                parent_template,
                self.types(),
                self.lowerer.interner,
            );
            if !projections.is_empty() {
                let mut scratch = self.types().clone();
                for symbol in projections {
                    if let Some(witness) =
                        super::super::projection_carrier::resolve_checked_projection(
                            self.lowerer.unit.resolver,
                            self.lowerer.interner,
                            &mut scratch,
                            &type_bindings,
                            symbol,
                        )
                        && let Some(existing) =
                            super::super::projection_carrier::find_existing_index(
                                &scratch,
                                witness,
                                self.types(),
                            )
                    {
                        bindings.insert(symbol, existing);
                    }
                }
            }
        }
        bindings
    }

    /// Combine explicit arguments, argument types, and both result destinations
    /// into one source/type/shape key. Argument binding is transactional: failed
    /// trials must not poison later witnesses. Unequal runtime origins are only
    /// retried when adjacent shape-check evidence proves their equality.
    /// Rejected or unresolved witnesses append an error and return `None`.
    ///
    /// This is not full signature validation: extra operands are skipped, absent
    /// operands contribute no witness, and the shared binder accepts a
    /// parameter-free expected type without comparison. The later MIR validator
    /// owns call arity and assignability checks.
    pub(super) fn key_for_call(
        &mut self,
        template: &MirFunction,
        explicit_type_args: &[MirType],
        witness: &CallWitness<'_>,
        parent_shape_bindings: &MirShapeBindings,
        parent_policy_bindings: &MirPolicyBindings,
    ) -> Option<(
        MirMonomorphizationKey,
        Vec<RuntimeCarrierSource>,
        Vec<CarrierOperand>,
    )> {
        let (source, params, mut bindings, mut shape_bindings, mut policy_bindings) = self
            .prepare_call_bindings(
                template,
                explicit_type_args,
                witness.caller_source,
                parent_policy_bindings,
                witness.span,
            )?;
        // Projection atoms are rigid: seed them only from checked nominal supplies,
        // never from argument shapes. Missing evidence remains unresolved.
        let mut scratch = self.types().clone();
        let mut projection_bindings = MirShapeBindings::default();
        bind_assoc_size_projections(
            &mut scratch,
            self.lowerer.unit.resolver,
            self.lowerer.interner,
            &bindings,
            &mut projection_bindings,
        );
        for (&symbol, &index) in &projection_bindings {
            if let Some(existing) = (0..self.types().index_count()).find_map(|ordinal| {
                let candidate = IndexId(u32::try_from(ordinal).ok()?);
                (scratch.get_index(index) == self.types().get_index(candidate)).then_some(candidate)
            }) {
                shape_bindings.insert(symbol, existing);
            }
        }
        let explicit_size_count = explicit_type_args
            .iter()
            .filter(|argument| self.explicit_arg_is_size(**argument))
            .count();
        let explicit_shape_params = params
            .iter()
            .filter(|param| param.kind == ParamKind::Magnitudo)
            .take(explicit_size_count)
            .map(|param| param.name)
            .collect::<FxHashSet<_>>();
        let mut state = CallBindingContext {
            params: &params,
            bindings: &mut bindings,
            shape_bindings: &mut shape_bindings,
            policy_bindings: &mut policy_bindings,
            parent_shape_bindings,
        };
        let shadows = shadowed_owner_sizes(self.lowerer.unit.hir, source);
        for (index, arg) in witness.args.iter().enumerate() {
            let Some(expected) = template.params.get(index) else {
                continue;
            };
            if index == 0 && !shadows.is_empty() {
                let saved: Vec<_> = shadows
                    .iter()
                    .map(|(_, name)| (*name, state.shape_bindings.remove(name)))
                    .collect();
                self.bind_call_argument(index, expected.ty, arg, witness, &mut state)?;
                for (name, value) in saved {
                    state.shape_bindings.remove(&name);
                    if let Some(value) = value {
                        state.shape_bindings.insert(name, value);
                    }
                }
            } else {
                self.bind_call_argument(index, expected.ty, arg, witness, &mut state)?;
            }
        }

        self.bind_call_destination(
            template.return_ty,
            witness.results.destination(),
            witness.scope,
            witness.span,
            &mut bindings,
            &mut shape_bindings,
            &mut policy_bindings,
        )?;

        if let (Some(expected), Some(error_place)) =
            (template.error_ty, witness.results.error_place())
        {
            self.bind_call_error_place(
                expected,
                error_place,
                witness.scope,
                witness.span,
                &mut bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            )?;
        }

        // Recheck after type inference: argument shapes are not evidence, even
        // when they happen to infer the projection's nominal base type.
        let mut checked = self.types().clone();
        let mut checked_projections = MirShapeBindings::default();
        bind_assoc_size_projections(
            &mut checked,
            self.lowerer.unit.resolver,
            self.lowerer.interner,
            &bindings,
            &mut checked_projections,
        );
        if shape_bindings.iter().any(|(symbol, value)| {
            radix_types::parse_assoc_size(self.lowerer.interner.resolve(*symbol)).is_some()
                && checked_projections.get(symbol).is_none_or(|supply| {
                    let resolved_value =
                        resolve_parent_shape_binding(self.types(), *value, parent_shape_bindings)
                            .unwrap_or(*value);
                    checked.get_index(*supply) != checked.get_index(resolved_value)
                })
        }) {
            self.lowerer.errors.push(MirError::validation(
                witness.span,
                "associated size projection has no checked witness",
            ));
            return None;
        }
        shape_bindings.retain(|symbol, _| {
            radix_types::parse_assoc_size(self.lowerer.interner.resolve(*symbol)).is_none()
        });
        let parent_params = witness
            .caller_source
            .and_then(|source| self.templates.generic_param_order.get(&source))
            .cloned()
            .unwrap_or_default();
        let input = CallTypeArgsInput {
            params: &params,
            bindings: &bindings,
            shape_bindings: &shape_bindings,
            policy_bindings: &policy_bindings,
            parent_shape_bindings,
            parent_params: &parent_params,
            explicit_shape_params: &explicit_shape_params,
            template_params: &template.params,
            template_return: template.return_ty,
            authored_params: template.params.len(),
            span: witness.span,
            caller: witness.caller,
        };
        let (type_args, mut shape_args, policy_args, carrier_sources) =
            self.build_call_type_args(&input)?;
        let owner_carriers = (|| -> Option<Vec<CarrierOperand>> {
            let mut owner_carriers = Vec::new();
            if !shadows.is_empty() {
                let receiver =
                    self.operand_ty(witness.args.first()?, witness.scope, witness.span)?;
                let Type::Applied(_, args) = self.types().get(receiver.semantic_id()) else {
                    return None;
                };
                let owner_indices: Vec<_> = shadows
                    .iter()
                    .map(|(position, _)| match args.get(*position) {
                        Some(radix_types::AppliedArg::Size(index)) => Some(*index),
                        _ => None,
                    })
                    .collect::<Option<_>>()?;
                for (shadow_ordinal, owner_index) in owner_indices.into_iter().enumerate() {
                    // A receiver of `self` refers to the caller's owner declaration, not
                    // the same-named method generic. Its carrier is already a formal.
                    let forwarded_owner = witness.caller_source.and_then(|caller_source| {
                        let caller = self
                            .function_index
                            .function(&self.lowerer.functions, witness.caller)?;
                        let receiver = caller.params.first()?;
                        if witness.args.first()?
                            != &MirOperand::Place(MirPlace::local(receiver.local))
                        {
                            return None;
                        }
                        let caller_owners =
                            shadowed_owner_declarations(self.lowerer.unit.hir, caller_source);
                        let callee_owners =
                            shadowed_owner_declarations(self.lowerer.unit.hir, source);
                        let owner = callee_owners.get(shadow_ordinal)?;
                        let ordinal = caller_owners
                            .iter()
                            .position(|candidate| candidate == owner)?;
                        let (key, _) = self
                            .worklist
                            .published()
                            .iter()
                            .find(|(_, id)| *id == witness.caller)?;
                        let visible = self
                            .templates
                            .generic_param_order
                            .get(&caller_source)?
                            .iter()
                            .filter(|param| param.kind == ParamKind::Magnitudo)
                            .count();
                        let resolved = *key.shape_args.get(visible + ordinal)?;
                        let template = self.templates.templates.get(&caller_source)?;
                        let position =
                            template.params.len().checked_sub(caller_owners.len())? + ordinal;
                        let local = caller.params.get(position)?.local;
                        Some((resolved, MirOperand::Place(MirPlace::local(local))))
                    });
                    if let Some((resolved, operand)) = forwarded_owner {
                        shape_args.push(canonical_index(self.types(), resolved));
                        owner_carriers.push(CarrierOperand::Direct(operand));
                        continue;
                    }
                    let resolved = resolve_parent_shape_binding(
                        self.types(),
                        owner_index,
                        parent_shape_bindings,
                    )?;
                    shape_args.push(canonical_index(self.types(), resolved));
                    let source_index = match self.types().get_index(owner_index) {
                        _ if matches!(self.types().get_index(resolved), IndexExpr::Literal(_)) => {
                            resolved
                        }
                        IndexExpr::Param(name) => parent_params
                            .iter()
                            .find(|p| p.name == *name)
                            .and_then(|p| p.runtime_witness)
                            .unwrap_or(resolved),
                        _ => resolved,
                    };
                    let carrier = match self.types().get_index(source_index) {
                        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                            parameter,
                            axis,
                        }) => {
                            let caller = self
                                .function_index
                                .function(&self.lowerer.functions, witness.caller)?;
                            let offset = usize::from(self.lowerer.unit.hir.items.iter().any(|item| matches!(&item.kind, HirItemKind::Struct(s) if s.methods.iter().any(|m| Some(m.def_id) == witness.caller_source))));
                            let local = caller.params.get(*parameter as usize + offset)?.local;
                            CarrierOperand::Axis {
                                tensor: MirOperand::Place(MirPlace::local(local)),
                                axis: *axis,
                            }
                        }
                        IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => {
                            CarrierOperand::Direct(self.runtime_carrier_operand(
                                witness.caller,
                                RuntimeCarrierSource::Parameter(*parameter),
                                witness.span,
                            )?)
                        }
                        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
                            CarrierOperand::Direct(self.runtime_carrier_operand(
                                witness.caller,
                                RuntimeCarrierSource::Binding(*binding),
                                witness.span,
                            )?)
                        }
                        IndexExpr::Literal(value) => CarrierOperand::Direct(MirOperand::Constant(
                            MirConstant::Int(i64::try_from(*value).ok()?),
                        )),
                        _ => return None,
                    };
                    owner_carriers.push(carrier);
                }
            }
            Some(owner_carriers)
        })();
        let Some(owner_carriers) = owner_carriers else {
            self.lowerer.errors.push(MirError::validation(
                witness.span,
                "shadowed owner size has no runtime carrier",
            ));
            return None;
        };
        Some((
            MirMonomorphizationKey {
                source,
                type_args,
                shape_args,
                policy_args,
            },
            carrier_sources,
            owner_carriers,
        ))
    }

    /// Transactionally bind one call argument against `expected_ty`, retrying
    /// unequal runtime origins only when the adjacent shape check authorizes
    /// every conflicting parameter.
    pub(super) fn bind_call_argument(
        &mut self,
        index: usize,
        expected_ty: MirType,
        arg: &MirOperand,
        witness: &CallWitness<'_>,
        state: &mut CallBindingContext<'_>,
    ) -> Option<()> {
        let actual = self.operand_ty(arg, witness.scope, witness.span)?;
        let mut trial_bindings = state.bindings.clone();
        let mut trial_shapes = state.shape_bindings.clone();
        let mut trial_policies = state.policy_bindings.clone();
        if bind_generic_type_witness_with_policies(
            self.types(),
            expected_ty,
            actual,
            &mut trial_bindings,
            &mut trial_shapes,
            &mut trial_policies,
        ) {
            *state.bindings = trial_bindings;
            *state.shape_bindings = trial_shapes;
            *state.policy_bindings = trial_policies;
            return Some(());
        }

        if self.retry_parent_resolved_argument_binding(expected_ty, actual, witness.span, state) {
            return Some(());
        }

        if self.retry_authorized_shape_conflicts(
            index,
            expected_ty,
            actual,
            witness.shape_check,
            state,
        ) {
            return Some(());
        }

        let expected_display = self.format_ty(expected_ty);
        let actual_display = self.format_ty(actual);
        self.lowerer.errors.push(MirError {
            message: format!(
                "invalid MIR: call argument type mismatch (arg {index}: expected {expected_display}, got {actual_display})"
            ),
            issue: "invalid_mir_call_argument_type_mismatch".to_owned(),
            span: witness.span,
            definition_span: None,
        });
        None
    }

    /// Retry argument witness binding after resolving unfinalized parent shape
    /// or projection parameters inside `actual` through `parent_shape_bindings`.
    pub(super) fn retry_parent_resolved_argument_binding(
        &self,
        expected_ty: MirType,
        actual: MirType,
        span: Span,
        state: &mut CallBindingContext<'_>,
    ) -> bool {
        if state.parent_shape_bindings.is_empty() {
            return false;
        }
        let empty_types = MirGenericBindings::default();
        let empty_policies = MirPolicyBindings::default();
        if let Ok(resolved_actual) = instantiate_existing_generic_type_with_index(
            self.types(),
            actual,
            &empty_types,
            state.parent_shape_bindings,
            span,
            &self.field_types.type_index,
        ) && resolved_actual != actual
        {
            let mut trial_bindings = state.bindings.clone();
            let mut trial_shapes = state.shape_bindings.clone();
            let mut trial_policies = state.policy_bindings.clone();
            if bind_generic_type_witness_with_policies(
                self.types(),
                expected_ty,
                resolved_actual,
                &mut trial_bindings,
                &mut trial_shapes,
                &mut trial_policies,
            ) {
                *state.bindings = trial_bindings;
                *state.shape_bindings = trial_shapes;
                *state.policy_bindings = trial_policies;
                return true;
            }
            return false;
        }
        let mut scratch = self.types().clone();
        let scratch_index = ExistingTypeIndex::build(&scratch);
        let Ok(resolved_actual) = instantiate_generic_type_with_policies(
            &mut scratch,
            actual,
            &empty_types,
            state.parent_shape_bindings,
            &empty_policies,
            span,
            &scratch_index,
        ) else {
            return false;
        };
        if resolved_actual == actual {
            return false;
        }
        let mut trial_bindings = state.bindings.clone();
        let mut trial_shapes = state.shape_bindings.clone();
        let mut trial_policies = state.policy_bindings.clone();
        if !bind_generic_type_witness_with_policies(
            &scratch,
            expected_ty,
            resolved_actual,
            &mut trial_bindings,
            &mut trial_shapes,
            &mut trial_policies,
        ) {
            return false;
        }
        let type_limit = self.types().type_count();
        let index_limit = self.types().index_count();
        let all_existing = trial_bindings.values().all(|ty| {
            usize::try_from(ty.semantic_id().0).is_ok_and(|ordinal| ordinal < type_limit)
        }) && trial_shapes
            .values()
            .all(|index| usize::try_from(index.0).is_ok_and(|ordinal| ordinal < index_limit));
        if !all_existing {
            return false;
        }
        *state.bindings = trial_bindings;
        *state.shape_bindings = trial_shapes;
        *state.policy_bindings = trial_policies;
        true
    }

    /// Retry argument witness binding when an adjacent shape check proves every
    /// conflicting runtime size origin equal to its formal carrier, preserving
    /// the first origin as the canonical key witness.
    pub(super) fn retry_authorized_shape_conflicts(
        &self,
        index: usize,
        expected_ty: MirType,
        actual: MirType,
        shape_check: Option<&MirShapeCheck>,
        state: &mut CallBindingContext<'_>,
    ) -> bool {
        let mut conflicts = Vec::new();
        collect_runtime_shape_conflicts(
            self.types(),
            expected_ty.semantic_id(),
            actual.semantic_id(),
            state.shape_bindings,
            &mut conflicts,
        );
        if !shape_check_authorizes_runtime_conflicts(
            self.types(),
            shape_check,
            state.params,
            &conflicts,
            u32::try_from(index).unwrap_or(u32::MAX),
        ) {
            return false;
        }
        // The check proves equality without making the two origins the same
        // arena node. Retry type binding without the conflicting origins, then
        // preserve the first origin as the key witness.
        let mut retry_bindings = state.bindings.clone();
        let mut retry_shapes = state.shape_bindings.clone();
        let mut retry_policies = state.policy_bindings.clone();
        for conflict in &conflicts {
            retry_shapes.remove(&conflict.parameter);
        }
        if !bind_generic_type_witness_with_policies(
            self.types(),
            expected_ty,
            actual,
            &mut retry_bindings,
            &mut retry_shapes,
            &mut retry_policies,
        ) {
            return false;
        }
        *state.bindings = retry_bindings;
        *state.policy_bindings = retry_policies;
        for (parameter, witness_index) in retry_shapes {
            state
                .shape_bindings
                .entry(parameter)
                .or_insert(witness_index);
        }
        true
    }

    /// Start inference with explicit arguments only; omitted kinds remain for
    /// operand/result inference. Missing template source/order returns `None`
    /// without adding an error, since local template construction supplies both.
    pub(super) fn prepare_call_bindings(
        &mut self,
        template: &MirFunction,
        explicit_type_args: &[MirType],
        caller_source: Option<DefId>,
        parent_policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Option<(
        DefId,
        Vec<OrderedParam>,
        MirGenericBindings,
        MirShapeBindings,
        MirPolicyBindings,
    )> {
        let source = template.source?;
        let params = self.templates.generic_param_order.get(&source)?.clone();
        let mut bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        let mut policy_bindings = MirPolicyBindings::default();
        self.bind_explicit_type_args(
            caller_source,
            source,
            explicit_type_args,
            parent_policy_bindings,
            &mut bindings,
            &mut shape_bindings,
            &mut policy_bindings,
            span,
        )?;
        Some((source, params, bindings, shape_bindings, policy_bindings))
    }

    /// Use the normal destination as a witness when present. A discarded result
    /// contributes nothing. Already-bound runtime sizes win over the result's
    /// distinct runtime origin. A rejected, parameter-bearing destination is
    /// deferred until specialization; other rejected witnesses append an error.
    /// As with argument inference, acceptance is not assignability proof.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_call_destination(
        &mut self,
        return_ty: MirType,
        destination: Option<&MirPlace>,
        scope: &FunctionTypeScope,
        span: Span,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
    ) -> Option<()> {
        let Some(destination) = destination else {
            return Some(());
        };
        let actual = self.place_ty(destination, scope, span)?;
        // The destination type of a call is the callee's return type with the
        // call's own extents substituted. Extents already bound from the
        // arguments are authoritative: a run-time axis of the destination
        // (the call expression's own result axis) is the same value read back,
        // not a second witness, so it never conflicts with them.
        let mut trial_bindings = bindings.clone();
        let mut trial_shapes = shape_bindings.clone();
        let mut trial_policies = policy_bindings.clone();
        if bind_generic_type_witness_with_policies(
            self.types(),
            return_ty,
            actual,
            &mut trial_bindings,
            &mut trial_shapes,
            &mut trial_policies,
        ) {
            *bindings = trial_bindings;
            *shape_bindings = trial_shapes;
            *policy_bindings = trial_policies;
            return Some(());
        }
        // A template-local result may still carry the caller’s type parameters.
        // It cannot override concrete argument witnesses; validation checks the
        // specialized destination once its types have been finalized.
        if type_contains_param(self.types(), actual.semantic_id()) {
            return Some(());
        }
        let mut conflicts = Vec::new();
        collect_runtime_shape_conflicts(
            self.types(),
            return_ty.semantic_id(),
            actual.semantic_id(),
            shape_bindings,
            &mut conflicts,
        );
        let mut retry_bindings = bindings.clone();
        let mut retry_shapes = shape_bindings.clone();
        let mut retry_policies = policy_bindings.clone();
        for conflict in &conflicts {
            retry_shapes.remove(&conflict.parameter);
        }
        if conflicts.is_empty()
            || !bind_generic_type_witness_with_policies(
                self.types(),
                return_ty,
                actual,
                &mut retry_bindings,
                &mut retry_shapes,
                &mut retry_policies,
            )
        {
            self.lowerer
                .errors
                .push(MirError::validation(span, "destination type mismatch"));
            return None;
        }
        *bindings = retry_bindings;
        *policy_bindings = retry_policies;
        for (parameter, witness) in retry_shapes {
            shape_bindings.entry(parameter).or_insert(witness);
        }
        Some(())
    }

    /// Bind the alternate-result place for a failable call. Unlike the normal
    /// destination, this uses ordinary witness matching without a runtime-origin
    /// retry; a mismatch appends an error and returns `None`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_call_error_place(
        &mut self,
        error_ty: MirType,
        error_place: &MirPlace,
        scope: &FunctionTypeScope,
        span: Span,
        bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
    ) -> Option<()> {
        let actual = self.place_ty(error_place, scope, span)?;
        if !bind_generic_type_witness_with_policies(
            self.types(),
            error_ty,
            actual,
            bindings,
            shape_bindings,
            policy_bindings,
        ) {
            self.lowerer.errors.push(MirError::validation(
                span,
                "error destination type mismatch",
            ));
            return None;
        }
        Some(())
    }
}
