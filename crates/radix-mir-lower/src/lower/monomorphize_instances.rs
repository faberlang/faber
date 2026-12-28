use super::*;

impl<'lowerer, 'unit> MonomorphizationState<'lowerer, 'unit> {
    /// Reuse an exact key or transactionally stage and commit a substituted
    /// clone and its metadata. Fresh instances are pushed onto `self.worklist`
    /// only when commit succeeds. Type-only substitution precedes helper and
    /// edge-policy specialization; shape interning waits until the mutable
    /// finalization pass.
    ///
    /// The per-run key limit, ID-space exhaustion, and specialization failures
    /// append errors and yield `None` without mutating the worklist, function
    /// vector, function index, metadata table, or `next_id`. Missing
    /// source/order/type arguments also yield `None` with zero state changes.
    pub(super) fn ensure_instance(
        &mut self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> Option<MirFunctionId> {
        let allocation = match self.worklist.begin_admission(key) {
            AdmissionPlan::Reuse(existing) => return Some(existing),
            AdmissionPlan::BudgetExceeded { limit } => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    format!("generic monomorphization limit exceeded ({limit})"),
                ));
                return None;
            }
            AdmissionPlan::IdSpaceExhausted => {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, "package MIR function id space is exhausted"));
                return None;
            }
            AdmissionPlan::Stage(allocation) => allocation,
        };
        let staged = self.stage_instance(template, key, allocation, span)?;
        self.commit_staged_instance(staged, span)
    }

    /// Build all artifacts for one candidate instance purely into a
    /// [`StagedInstance`]. Any early return drops the reservation and staged
    /// helper clones with zero mutation to `self.worklist`, `self.function_index`,
    /// `self.lowerer.functions`, or `self.lowerer.device_function_metadata`.
    pub(super) fn stage_instance(
        &mut self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        mut allocation: StagedAllocation<MirMonomorphizationKey>,
        span: Span,
    ) -> Option<StagedInstance> {
        let source = template.source?;
        let params = self.templates.generic_param_order.get(&source)?;
        let bindings = build_typus_bindings(params, &key.type_args)?;
        let policy_bindings = policy_bindings_for_key(params, &key.policy_args);

        let id = allocation.primary_id();
        let mut instance = template.clone();
        instance.id = id;
        let mut helpers = StagedHelpers::default();
        if !self.append_runtime_carrier_params(template, &mut instance, key, span) {
            return None;
        }
        if !self.substitute_function(&mut instance, &bindings, &policy_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees(
            &mut instance,
            &bindings,
            &policy_bindings,
            span,
            &mut allocation,
            &mut helpers,
        ) {
            return None;
        }
        if !self.resolve_deferred_tensor_limes(template.id, key, &mut instance, span) {
            return None;
        }
        if !self.resolve_deferred_sort_directions(template.id, key, &mut instance, span) {
            return None;
        }
        if !self.resolve_deferred_tensor_policies(template.id, key, &mut instance, span) {
            return None;
        }
        let (device_metadata, prelaunch) = self.stage_prelaunch_instance(
            template.id,
            id,
            &bindings,
            &policy_bindings,
            &mut allocation,
            &mut helpers,
            span,
        )?;

        Some(StagedInstance { allocation, instance, helpers, device_metadata, prelaunch })
    }

    pub(super) fn resolve_deferred_sort_directions(
        &mut self,
        template_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending: Vec<super::super::PendingSortDirection> = self
            .lowerer
            .deferred_sort_directions
            .iter()
            .filter(|pending| pending.function == template_id)
            .cloned()
            .collect();
        if pending.is_empty() {
            return true;
        }
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return true;
        };
        for site in pending {
            let Some(ordinal) = via_param_ordinal(params, site.policy_param) else {
                self.lowerer.errors.push(MirError::unsupported(
                    site.span,
                    "deferred list sort direction policy does not name a via parameter",
                ));
                return false;
            };
            let Some(&policy_sym) = key.policy_args.get(ordinal) else {
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!(
                        "forwarded list sort direction policy `{}` is not specialized yet",
                        self.lowerer.interner.resolve(site.policy_param)
                    ),
                ));
                return false;
            };
            let word = self.lowerer.interner.resolve(policy_sym);
            let canonical_word = super::super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            let Some(descending) = super::super::runtime::sort_direction_descending(canonical_word) else {
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!("unknown list sort direction policy `{word}`"),
                ));
                return false;
            };
            if let Err(error) =
                super::super::tensor_edge::apply_deferred_sort_direction(function, site.destination, descending, span)
            {
                self.lowerer.errors.push(error);
                return false;
            }
        }
        true
    }

    pub(super) fn resolve_deferred_tensor_policies(
        &mut self,
        template_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending: Vec<super::super::PendingTensorPolicy> = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .filter(|pending| pending.function == template_id)
            .cloned()
            .collect();
        if pending.is_empty() {
            return true;
        }
        let Some(params) = self.templates.generic_param_order.get(&key.source) else {
            return true;
        };
        for site in pending {
            let Some(ordinal) = via_param_ordinal(params, site.policy_param) else {
                self.lowerer.errors.push(MirError::validation(
                    site.span,
                    "deferred tensor policy does not name a via parameter",
                ));
                return false;
            };
            let Some(&policy_sym) = key.policy_args.get(ordinal) else {
                let kind = match site.op {
                    super::super::MirTensorPolicyOp::RopeLayout => "rope layout",
                    super::super::MirTensorPolicyOp::SoftmaxMask => "softmax mask",
                    super::super::MirTensorPolicyOp::AttentionMask => "attention mask",
                    super::super::MirTensorPolicyOp::Scatter => "scatter",
                };
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!(
                        "forwarded {kind} policy `{}` is not specialized yet",
                        self.lowerer.interner.resolve(site.policy_param)
                    ),
                ));
                return false;
            };
            let word = self.lowerer.interner.resolve(policy_sym);
            let canonical_word = super::super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            if let Err(error) = super::super::tensor_edge::specialize_deferred_tensor_policy(
                function,
                site.destination,
                site.op,
                canonical_word,
                span,
            ) {
                self.lowerer.errors.push(error);
                return false;
            }
        }
        true
    }

    pub(super) fn resolve_deferred_tensor_policies_with_bindings(
        &mut self,
        original_id: MirFunctionId,
        policy_bindings: &MirPolicyBindings,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending: Vec<super::super::PendingTensorPolicy> = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .filter(|pending| pending.function == original_id)
            .cloned()
            .collect();
        for site in pending {
            let Some(&policy_sym) = policy_bindings.get(&site.policy_param) else {
                let kind = match site.op {
                    super::super::MirTensorPolicyOp::RopeLayout => "rope layout",
                    super::super::MirTensorPolicyOp::SoftmaxMask => "softmax mask",
                    super::super::MirTensorPolicyOp::AttentionMask => "attention mask",
                    super::super::MirTensorPolicyOp::Scatter => "scatter",
                };
                self.lowerer.errors.push(MirError::not_yet(
                    site.span,
                    format!(
                        "forwarded {kind} policy `{}` is not specialized yet",
                        self.lowerer.interner.resolve(site.policy_param)
                    ),
                ));
                return false;
            };
            let word = self.lowerer.interner.resolve(policy_sym);
            let canonical_word = super::super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            if let Err(error) = super::super::tensor_edge::specialize_deferred_tensor_policy(
                function,
                site.destination,
                site.op,
                canonical_word,
                span,
            ) {
                self.lowerer.errors.push(error);
                return false;
            }
        }
        true
    }

    /// Stage the device-function metadata copy and optional specialized
    /// prelaunch check for a candidate instance without mutating committed state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_prelaunch_instance(
        &mut self,
        template_id: MirFunctionId,
        instance_id: MirFunctionId,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        helpers: &mut StagedHelpers,
        span: Span,
    ) -> Option<(Option<MirDeviceFunctionMetadata>, Option<MirFunction>)> {
        let Some(mut metadata) = self
            .lowerer
            .device_function_metadata
            .get(&template_id)
            .copied()
        else {
            return Some((None, None));
        };
        metadata.identity.parent = instance_id;
        let Some(prelaunch_tpl_id) = metadata.prelaunch else {
            return Some((Some(metadata), None));
        };
        let Some(mut prelaunch) = self
            .templates
            .prelaunch_templates
            .get(&prelaunch_tpl_id)
            .cloned()
        else {
            metadata.prelaunch = None;
            return Some((Some(metadata), None));
        };
        let Some(prelaunch_id) = allocation.reserve_aux_id() else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "package MIR function id space is exhausted"));
            return None;
        };
        prelaunch.id = prelaunch_id;
        if !self.substitute_function(&mut prelaunch, bindings, policy_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees(&mut prelaunch, bindings, policy_bindings, span, allocation, helpers) {
            return None;
        }
        metadata.prelaunch = Some(prelaunch_id);
        Some((Some(metadata), Some(prelaunch)))
    }

    /// Atomically commit a fully staged instance bundle after validating the
    /// worklist reservation. All appends after `commit_admission` are infallible.
    pub(super) fn commit_staged_instance(&mut self, staged: StagedInstance, span: Span) -> Option<MirFunctionId> {
        let StagedInstance { allocation, instance, helpers, device_metadata, prelaunch } = staged;
        let id = match self.worklist.commit_admission(allocation) {
            Ok(id) => id,
            Err(_) => {
                self.lowerer
                    .errors
                    .push(MirError::validation(span, "monomorphization admission commit rejected"));
                return None;
            }
        };
        for (source, helper) in helpers.sources.into_iter().zip(helpers.functions) {
            self.helper_seed_clones.push((source, helper.id));
            self.function_index
                .insert(helper.id, self.lowerer.functions.len());
            self.lowerer.functions.push(helper);
        }
        self.function_index
            .insert(instance.id, self.lowerer.functions.len());
        self.lowerer.functions.push(instance);
        // Device-role rows are keyed by function id, so a minted instance
        // starts without the template's explicit facts. Copy (not move) the
        // template row with the instance as its parent — package
        // instantiation still reads the original template row.
        if let Some(prelaunch) = prelaunch {
            self.function_index
                .insert(prelaunch.id, self.lowerer.functions.len());
            self.lowerer.functions.push(prelaunch);
        }
        if let Some(metadata) = device_metadata {
            self.lowerer.device_function_metadata.insert(id, metadata);
        }
        Some(id)
    }

    /// Resolve deferred `limes<P>()` selectors in this concrete clone. The
    /// semantic discharge pass owns the checked provider rows; MIR only binds
    /// the actual generic type witness to its already validated dispatch.
    /// The original template ID selects pending sites even though the clone has
    /// a fresh function ID. Missing metadata/placeholders/providers append an
    /// error and return `false`; earlier replacements remain in the clone.
    pub(super) fn resolve_deferred_tensor_limes(
        &mut self,
        template_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let pending = self
            .lowerer
            .deferred_tensor_limes
            .iter()
            .copied()
            .filter(|pending| pending.function == template_id)
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return true;
        }
        let Some(params) = self.templates.generic_param_order.get(&key.source).cloned() else {
            self.lowerer.errors.push(MirError::unsupported(
                span,
                "deferred tensor edge resolution has no generic parameter metadata",
            ));
            return false;
        };
        let callback_ids = self
            .lowerer
            .functions
            .iter()
            .filter_map(|candidate| candidate.source.map(|source| (source, candidate.id)))
            .collect::<FxHashMap<_, _>>();

        for pending in pending {
            let PendingTensorLimesDispatch::Deferred { policy_type } = pending.dispatch else {
                continue;
            };
            let Some(symbol) = tensor_edge_policy_param_symbol(self.types(), policy_type) else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy is not a generic type parameter",
                ));
                return false;
            };
            let Some(actual_policy) = via_param_ordinal(&params, symbol)
                .and_then(|ordinal| key.policy_args.get(ordinal))
                .and_then(|symbol| self.lowerer.tensor_edge_policy_type(*symbol))
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution policy has no concrete specialization argument",
                ));
                return false;
            };

            let Some(dispatch) = self.resolve_deferred_limes_dispatch(function, &pending, actual_policy, &callback_ids)
            else {
                return false;
            };
            let Some(statement) = function
                .blocks
                .iter_mut()
                .flat_map(|block| &mut block.statements)
                .find(|statement| is_deferred_limes_placeholder(statement, pending.destination))
            else {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "deferred tensor edge resolution placeholder changed during specialization",
                ));
                return false;
            };
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind {
                call.intrinsic = MirIntrinsic::TensorEdgePolicy(dispatch);
            }
        }
        true
    }

    /// Select exactly one analyzed provider matching policy identity, element
    /// identity, and tensor rank. Custom callbacks must already have lowered
    /// function IDs; absent optional transforms remain `None`. Missing/ambiguous
    /// providers, callbacks, or unresolved dispatch append an error and fail.
    pub(super) fn resolve_deferred_limes_dispatch(
        &mut self,
        function: &MirFunction,
        pending: &PendingTensorLimes,
        actual_policy: TypeId,
        callback_ids: &FxHashMap<DefId, MirFunctionId>,
    ) -> Option<MirEdgePolicy> {
        let Some(call_return_ty) = deferred_limes_placeholder_return_ty(function, pending.destination) else {
            self.lowerer.errors.push(MirError::unsupported(
                pending.span,
                "deferred tensor edge resolution placeholder is missing from its concrete instance",
            ));
            return None;
        };
        let Some((element_type, rank)) = tensor_element_and_rank(self.types(), call_return_ty.semantic_id()) else {
            self.lowerer.errors.push(MirError::unsupported(
                pending.span,
                "deferred tensor edge resolution result is not a ranked tensor",
            ));
            return None;
        };
        let providers = self
            .lowerer
            .unit
            .tensor_edge_policies
            .provider_impls
            .iter()
            .copied()
            .filter(|provider| {
                same_type_identity(self.types(), provider.policy_type, actual_policy)
                    && same_type_identity(self.types(), provider.element_type, element_type)
                    && provider.rank == rank
            })
            .collect::<Vec<_>>();
        let [provider] = providers.as_slice() else {
            self.lowerer.errors.push(MirError::unsupported(
                pending.span,
                "generic tensor edge resolution specialization has no unique checked policy provider",
            ));
            return None;
        };
        let dispatch = match provider.policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => MirEdgePolicy::Builtin(match policy {
                radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
            }),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => {
                let Some(remap) = callback_ids.get(&remap).copied() else {
                    self.lowerer.errors.push(MirError::unsupported(
                        pending.span,
                        "generic tensor edge resolution remap callback has no lowered function",
                    ));
                    return None;
                };
                let transform = match transform {
                    Some(def_id) => {
                        if let Some(function) = callback_ids.get(&def_id).copied() {
                            Some(function)
                        } else {
                            self.lowerer.errors.push(MirError::unsupported(
                                pending.span,
                                "generic tensor edge resolution transform callback has no lowered function",
                            ));
                            return None;
                        }
                    }
                    None => None,
                };
                MirEdgePolicy::Custom { policy_def, remap, transform }
            }
            radix_hir::ResolvedTensorEdgePolicy::Deferred { .. } => {
                self.lowerer.errors.push(MirError::unsupported(
                    pending.span,
                    "generic tensor edge resolution provider remained deferred after specialization",
                ));
                return None;
            }
        };
        Some(dispatch)
    }

    /// Specialize direct calls to synthetic helpers whose declaration types
    /// still contain parameters (`source == None`). Definition substitution
    /// cannot patch these ID-based callees. Repeated calls in this function
    /// share a clone, while recursive descent starts a separate reuse map for
    /// each helper body; clones are staged into `staged_helpers` and committed
    /// only when the enclosing instance succeeds.
    ///
    /// This walk assumes the param-bearing helper call graph is acyclic: clones
    /// are staged only after their callees have been specialized. Acyclicity is
    /// not verified here. A `false` result propagates a recorded error.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn specialize_synthetic_callees(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        staged_helpers: &mut StagedHelpers,
    ) -> bool {
        let mut specialized: FxHashMap<MirFunctionId, MirFunctionId> = FxHashMap::default();
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if let MirStatementKind::Call { callee, .. } = &mut statement.kind
                    && !self.specialize_synthetic_callee(
                        callee,
                        bindings,
                        policy_bindings,
                        span,
                        &mut specialized,
                        allocation,
                        staged_helpers,
                    )
                {
                    return false;
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.specialize_synthetic_callee(
                    callee,
                    bindings,
                    policy_bindings,
                    span,
                    &mut specialized,
                    allocation,
                    staged_helpers,
                )
            {
                return false;
            }
        }
        true
    }

    /// Patch one eligible helper call into the caller's staged reservation,
    /// leaving definitions, concrete helpers, source-owned functions, and
    /// missing IDs unchanged. A failed clone never mutates committed functions,
    /// `function_index`, or `worklist`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn specialize_synthetic_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        staged_helpers: &mut StagedHelpers,
    ) -> bool {
        let MirCallee::Function(helper) = callee else {
            return true;
        };
        let helper = *helper;
        if let Some(&id) = specialized.get(&helper) {
            *callee = MirCallee::Function(id);
            return true;
        }
        let Some(candidate) = self
            .function_index
            .function(&self.lowerer.functions, helper)
        else {
            return true;
        };
        let has_deferred_tensor_policies = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .any(|pending| pending.function == helper);
        if candidate.source.is_some()
            || (!function_contains_param(self.types(), candidate) && !has_deferred_tensor_policies)
        {
            return true;
        }
        let mut clone = candidate.clone();
        let Some(id) = allocation.reserve_aux_id() else {
            self.lowerer
                .errors
                .push(MirError::validation(span, "package MIR function id space is exhausted"));
            return false;
        };
        clone.id = id;
        if !self.substitute_function(&mut clone, bindings, policy_bindings, span) {
            return false;
        }
        if !self.specialize_synthetic_callees(&mut clone, bindings, policy_bindings, span, allocation, staged_helpers) {
            return false;
        }
        if has_deferred_tensor_policies
            && !self.resolve_deferred_tensor_policies_with_bindings(helper, policy_bindings, &mut clone, span)
        {
            return false;
        }
        staged_helpers.push(helper, clone);
        specialized.insert(helper, id);
        *callee = MirCallee::Function(id);
        true
    }

    /// Apply read-only type substitution to declarations and statement metadata,
    /// including definition callees on ordinary and failable calls. This is a
    /// partial mutation on failure, and missing interned types can remain
    /// deferred even on success; finalization must complete them before use.
    pub(super) fn substitute_function(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        if let Err(error) =
            super::super::bounded_byte_instantiation::preserve_index_results(self.lowerer.types, function, bindings)
        {
            self.lowerer.errors.push(error);
            return false;
        }
        self.substitute_function_declarations(function, bindings, policy_bindings, span)
            && self.substitute_function_blocks(function, bindings, policy_bindings, span)
    }

    /// Substitute declaration-level types on parameters, locals, temps, and exits.
    pub(super) fn substitute_function_declarations(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        for param in &mut function.params {
            if !self.substitute_ty_in_place(&mut param.ty, bindings, policy_bindings, span) {
                return false;
            }
        }
        for local in &mut function.locals {
            if !self.substitute_ty_in_place(&mut local.ty, bindings, policy_bindings, span) {
                return false;
            }
        }
        for temp in &mut function.temps {
            if !self.substitute_ty_in_place(&mut temp.ty, bindings, policy_bindings, span) {
                return false;
            }
        }
        if !self.substitute_ty_in_place(&mut function.return_ty, bindings, policy_bindings, span) {
            return false;
        }
        if let Some(error_ty) = &mut function.error_ty
            && !self.substitute_ty_in_place(error_ty, bindings, policy_bindings, span)
        {
            return false;
        }
        true
    }

    /// Substitute statement and `TryCall` terminator types across all blocks.
    pub(super) fn substitute_function_blocks(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if !self.substitute_statement(statement, bindings, policy_bindings, span) {
                    return false;
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.substitute_callee(callee, bindings, policy_bindings, span)
            {
                return false;
            }
        }
        true
    }

    /// Substitute the type-bearing statement payloads supported here. Built-in
    /// ordering witnesses become the compiler's three-way compare intrinsic;
    /// genus witnesses continue through definition-based contract dispatch.
    pub(super) fn substitute_statement(
        &mut self,
        statement: &mut MirStatement,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        match &mut statement.kind {
            MirStatementKind::Assign { value, .. } => self.substitute_value(value, bindings, policy_bindings, span),
            MirStatementKind::Call { callee, destination, args }
                if self.is_builtin_ordering_call(callee, bindings, policy_bindings, span) =>
            {
                // Built-in and tuple ordering has no genus method to call.
                // Preserve the destination and operand order while replacing
                // the contract call with the compiler-supplied implementation.
                let destination = destination.take();
                let args = std::mem::take(args);
                let return_ty = MirType::semantic(self.types().primitive(Primitive::Int));
                statement.kind = MirStatementKind::RuntimeCall {
                    destination,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Compare),
                        args,
                        return_ty,
                    },
                };
                true
            }
            MirStatementKind::Call { callee, .. } => self.substitute_callee(callee, bindings, policy_bindings, span),
            MirStatementKind::RuntimeCall { call, .. } => {
                self.substitute_runtime_call(call, bindings, policy_bindings, span)
            }
            MirStatementKind::Construct { aggregate, .. } => {
                self.substitute_aggregate(aggregate, bindings, policy_bindings, span)
            }
        }
    }

    /// Substitute explicit type witnesses and resolve concrete contract methods.
    /// ID-based and indirect callees are untouched. A missing contract method
    /// can append an error while this returns `true`; the error list, not this
    /// boolean alone, determines whether the pass succeeded.
    pub(super) fn substitute_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        let MirCallee::Definition { source, type_args } = callee else {
            return true;
        };
        for type_arg in type_args.iter_mut() {
            // Marked size and policy arguments are not type bindings. Keep their
            // symbolic spellings so type substitution does not reject them as
            // unbound type parameters.
            if self.explicit_arg_is_size(*type_arg) || self.explicit_arg_is_policy(*type_arg) {
                continue;
            }
            *type_arg = match self.substitute_ty(*type_arg, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        if let Some(target) = self.bound_call_target(*source, type_args, span) {
            *callee = MirCallee::definition(target);
        }
        true
    }

    /// Whether the ordering contract's first witness substitutes to a concrete
    /// built-in/tuple ordering kind rather than a genus method. Missing or still
    /// generic witnesses return `false`; substitution may also append an error.
    pub(super) fn is_builtin_ordering_call(
        &mut self,
        callee: &MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        let MirCallee::Definition { source, type_args } = callee else {
            return false;
        };
        if self.types().ordering_contract != Some(*source) {
            return false;
        }
        let Some(witness) = type_args.first() else {
            return false;
        };
        let Some(witness) = self.substitute_ty(*witness, bindings, policy_bindings, span) else {
            return false;
        };
        let witness = witness.semantic_id();
        !type_contains_param(self.types(), witness)
            && struct_def_of(self.types(), witness).is_none()
            && radix_types::ordering::builtin_ordering_kind(self.types(), witness).is_some()
    }

    /// Resolve a contract method through the first concrete receiver witness.
    /// This consumes analyzed conformance rather than checking `implet` clauses
    /// again. `None` means unrelated/missing/generic metadata without an error,
    /// or a concrete witness with no matching genus method, which is diagnosed.
    pub(super) fn bound_call_target(&mut self, source: DefId, type_args: &[MirType], span: Span) -> Option<DefId> {
        let method = *self.contracts.contract_methods.get(&source)?;
        let witness = type_args.first()?.semantic_id();
        if type_contains_param(self.types(), witness) {
            return None;
        }
        let genus = struct_def_of(self.types(), witness);
        let target = genus.and_then(|genus| self.contracts.genus_methods.get(&(genus, method)).copied());
        if target.is_none() {
            let witness = self.format_ty(MirType::semantic(witness));
            self.lowerer.errors.push(MirError::validation(
                span,
                format!("bound call witness {witness} declares no method for the contract"),
            ));
        }
        target
    }

    /// Substitute the value's result type only; operands and operation payloads
    /// are not recursively rewritten by this helper.
    pub(super) fn substitute_value(
        &mut self,
        value: &mut MirValue,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        match self.substitute_ty(value.ty, bindings, policy_bindings, span) {
            Some(ty) => {
                value.ty = ty;
                true
            }
            None => false,
        }
    }

    /// Substitute a runtime result type and, for conversions, the independent
    /// source/target types that backends cannot recover from the result alone.
    pub(super) fn substitute_runtime_call(
        &mut self,
        call: &mut MirRuntimeCall,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        call.return_ty = match self.substitute_ty(call.return_ty, bindings, policy_bindings, span) {
            Some(ty) => ty,
            None => return false,
        };
        if let MirIntrinsic::RoutedContraction(contract) = &mut call.intrinsic {
            if !super::super::routed_contract_types(contract, |ty| {
                self.substitute_ty(MirType::semantic(ty), bindings, policy_bindings, span)
                    .map(MirType::semantic_id)
            }) {
                return false;
            }
        }
        if let MirIntrinsic::ScaledContraction(contract) = &mut call.intrinsic {
            if !super::super::scaled_contract_types(contract, |ty| {
                self.substitute_ty(MirType::semantic(ty), bindings, policy_bindings, span)
                    .map(MirType::semantic_id)
            }) {
                return false;
            }
        }
        if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
            conversion.source_ty = match self.substitute_ty(conversion.source_ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
            conversion.target_ty = match self.substitute_ty(conversion.target_ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        true
    }

    /// Substitute an aggregate's nominal/result type, preserving its operands
    /// and field ordering. Operand storage types are handled by declarations.
    pub(super) fn substitute_aggregate(
        &mut self,
        aggregate: &mut MirAggregate,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        aggregate.ty = match self.substitute_ty(aggregate.ty, bindings, policy_bindings, span) {
            Some(ty) => ty,
            None => return false,
        };
        true
    }

    /// Reuse an already-interned substitution without mutating the type arena.
    /// `Some(ty)` can still contain parameters when concrete metadata is absent;
    /// finalization retries with a mutable arena. Other generic errors append a
    /// validation error and return `None`.
    pub(super) fn substitute_ty(
        &mut self,
        ty: MirType,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Option<MirType> {
        if !type_contains_param(self.types(), ty.semantic_id()) {
            return Some(ty);
        }
        match radix_mir::instantiate_existing_generic_type_with_policies(
            self.types(),
            ty,
            bindings,
            &MirShapeBindings::default(),
            policy_bindings,
            span,
            &self.field_types.type_index,
        ) {
            Ok(substituted) => Some(substituted),
            // The concrete instantiation is well formed but not interned yet.
            // Leave the param-bearing type in place: the finalize pass interns
            // the substituted types and re-substitutes this site.
            Err(error) if error.is_missing_metadata() => Some(ty),
            Err(error) => {
                self.lowerer
                    .errors
                    .push(MirError::validation(error.span, error.message));
                None
            }
        }
    }

    /// In-place form of `substitute_ty` for declaration types; a failure is
    /// reported by `substitute_ty` and aborts the instance at the call site.
    pub(super) fn substitute_ty_in_place(
        &mut self,
        ty: &mut MirType,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        match self.substitute_ty(*ty, bindings, policy_bindings, span) {
            Some(substituted) => {
                *ty = substituted;
                true
            }
            None => false,
        }
    }
}
