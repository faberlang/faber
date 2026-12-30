use super::*;

impl<'a> RustCodegen<'a> {
    /// Compute this producer module's private-function ABI for package assembly.
    /// Importers must receive the same plan. Public library exports keep their ABI.
    pub fn infer_package_borrow_plan(&self, types: &TypeTable) -> ParamBorrowPlan {
        self.package_borrow_plan_for(types, false)
    }

    pub(crate) fn package_borrow_plan_for(
        &self,
        types: &TypeTable,
        bootstrap: bool,
    ) -> ParamBorrowPlan {
        let (binding_types, modes) = self.collect_binding_facts(self.hir, types);
        self.binding_types.replace(binding_types);
        self.binding_param_modes.replace(modes);
        let inferred =
            crate::param_borrow::infer_package_borrowed_params(self, self.hir, types, bootstrap);
        ParamBorrowPlan::from_inferred(self.hir, self.names.interner(), &inferred)
    }

    /// Infer only unannotated local functions for an inlined library module.
    /// Exported and internal annotated functions retain their declared ABI.
    pub fn infer_inlined_library_borrow_plan(&self, types: &TypeTable) -> ParamBorrowPlan {
        let (binding_types, modes) = self.collect_binding_facts(self.hir, types);
        self.binding_types.replace(binding_types);
        self.binding_param_modes.replace(modes);
        let inferred = crate::param_borrow::infer_borrowed_params(self, self.hir, types);
        ParamBorrowPlan::from_inferred(self.hir, self.names.interner(), &inferred)
    }

    /// Install a package-coordinated ABI rather than inferring per emitted unit.
    pub fn set_package_borrow_plan(&mut self, plan: ParamBorrowPlan) {
        self.package_borrow_plan = Some(plan);
    }

    /// Whether an unmarked parameter was proven read-only and renders as `&T`.
    pub(crate) fn param_is_inferred_borrow(&self, def_id: DefId, ty: TypeId) -> bool {
        self.inferred_borrowed_params
            .borrow()
            .contains(&(def_id, ty))
    }

    /// Whether a list parameter was proven to use a borrowed slice carrier.
    pub(crate) fn param_is_inferred_slice_borrow(&self, def_id: DefId, ty: TypeId) -> bool {
        self.inferred_borrowed_slices
            .borrow()
            .contains(&(def_id, ty))
    }

    pub(crate) fn binding_is_parameter(&self, def_id: DefId) -> bool {
        self.binding_param_modes
            .borrow()
            .contains_key(&self.emitted_binding_def(def_id))
    }

    /// Whether a module-level const emits as a `LazyLock` static.
    pub(crate) fn const_item_is_lazy(&self, def_id: DefId) -> bool {
        self.lazy_const_defs.contains(&def_id)
    }

    pub(crate) fn uses_shared_collection_handles(&self) -> bool {
        if let Some(enabled) = self.shared_collection_handles.get() {
            return enabled;
        }
        let Some(types) = self.types else {
            return false;
        };
        let alias_needs_shared_storage = self.alias_bind_sources.keys().any(|def_id| {
            self.binding_type(*def_id).is_some_and(|ty| {
                let (_, payload) = types.peel_access_marker(ty);
                crate::type_shape::type_id_is_shared_collection(payload, types)
            })
        });
        let enabled =
            alias_needs_shared_storage || has_read_modify_write_map_store(self.hir, types);
        self.shared_collection_handles.set(Some(enabled));
        enabled
    }

    /// Query the same binding-backed carrier decision used during emission.
    /// A fresh planning codegen has not yet installed these facts.
    pub(crate) fn shared_collection_requirement(&self, hir: &HirModule, types: &TypeTable) -> bool {
        let (binding_types, binding_param_modes) = self.collect_binding_facts(hir, types);
        self.binding_types.replace(binding_types);
        self.binding_param_modes.replace(binding_param_modes);
        self.shared_collection_handles.set(None);
        self.uses_shared_collection_handles()
    }

    /// True when this binding is an explicit `mut` place alias. Its bind
    /// borrows the source mutably even when no later statement writes through
    /// it, so an owned receiver source must be bound with `mut self`.
    pub(crate) fn local_is_explicit_mut_alias(&self, def_id: DefId) -> bool {
        let Some(types) = self.types else {
            return false;
        };
        let Some(ty) = self.binding_type(def_id) else {
            return false;
        };
        self.alias_bind_sources.contains_key(&def_id)
            && types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Mut)
    }

    /// The borrowed source for a place-alias bind (MU-1 aliasing on bind).
    pub(crate) fn local_alias_bind_source(&self, def_id: DefId) -> Option<DefId> {
        if self.alias_emits_as_root(def_id).is_some() {
            return None;
        }
        self.alias_bind_sources.get(&def_id).copied()
    }

    pub(crate) fn indexed_list_alias(
        &self,
        def_id: DefId,
    ) -> Option<&indexed_list_alias::Projection> {
        self.indexed_list_aliases.get(&def_id)
    }

    pub(crate) fn unsupported_indexed_list_alias(&self, def_id: DefId) -> bool {
        self.unsupported_indexed_list_aliases.contains(&def_id)
    }

    /// A same-payload, unprojected alias with no rebind emits no carrier: all
    /// of its uses name the root binding. Shared captures retain their cell
    /// representation and therefore do not use this redirect.
    pub(crate) fn alias_emits_as_root(&self, def_id: DefId) -> Option<DefId> {
        if !self.root_renamed_aliases.contains(&def_id) {
            return None;
        }
        let root = self.alias_bind_root(def_id);
        let captures = self.shared_captures.borrow();
        (!captures.contains_key(&def_id) && !captures.contains_key(&root)).then_some(root)
    }

    /// The binding identity used by Rust emission for an eligible alias.
    pub(crate) fn emitted_binding_def(&self, def_id: DefId) -> DefId {
        self.alias_emits_as_root(def_id).unwrap_or(def_id)
    }

    /// Replace the tensor-loop access binding in the current expression-emission scope.
    pub(crate) fn replace_tensor_loop_access_bindings(
        &self,
        bindings: Option<TensorLoopAccessBindings>,
    ) -> Option<TensorLoopAccessBindings> {
        std::mem::replace(
            &mut *self.tensor_loop_access_bindings.borrow_mut(),
            bindings,
        )
    }

    /// Record a list/index proof for the duration of a range loop body.
    pub(crate) fn push_range_list_index_binding(&self, list: DefId, index: DefId) {
        self.range_list_index_bindings
            .borrow_mut()
            .push((list, index));
    }

    /// Remove the most recently installed range/list proof.
    pub(crate) fn pop_range_list_index_binding(&self) {
        self.range_list_index_bindings.borrow_mut().pop();
    }

    /// Record the interval a range walk may bind for the duration of its body.
    pub(crate) fn push_range_binder_interval(
        &self,
        binder: DefId,
        interval: crate::expr::exact_int_range::Interval,
    ) {
        self.range_binder_intervals
            .borrow_mut()
            .push((binder, interval));
    }

    /// Remove the most recently installed range-binder interval.
    pub(crate) fn pop_range_binder_interval(&self) {
        self.range_binder_intervals.borrow_mut().pop();
    }

    /// The active range-binder intervals, borrowed for one proof.
    pub(crate) fn loop_binder_intervals(
        &self,
    ) -> std::cell::Ref<'_, Vec<(DefId, crate::expr::exact_int_range::Interval)>> {
        self.range_binder_intervals.borrow()
    }

    /// Record the index fact a range walk proves for its body.
    pub(crate) fn push_range_index_fact(&self, fact: crate::expr::RangeIndexFact) {
        self.range_index_facts.borrow_mut().push(fact);
    }

    /// Remove the most recently installed range index fact.
    pub(crate) fn pop_range_index_fact(&self) {
        self.range_index_facts.borrow_mut().pop();
    }

    /// The nearest active range index fact for `binder`.
    pub(crate) fn range_index_fact(&self, binder: DefId) -> Option<crate::expr::RangeIndexFact> {
        self.range_index_facts
            .borrow()
            .iter()
            .rev()
            .find(|fact| fact.binder == binder)
            .copied()
    }

    /// Install the pre-scanned read bases of one loop body.
    pub(crate) fn push_read_base_scope(
        &self,
        bases: FxHashMap<(DefId, Vec<radix_hir::HirId>), String>,
    ) {
        self.read_base_scopes.borrow_mut().push(bases);
    }

    /// Remove the most recently installed read-base scope.
    pub(crate) fn pop_read_base_scope(&self) {
        self.read_base_scopes.borrow_mut().pop();
    }

    /// The base binding for `root` and a read's invariant prefix.
    pub(crate) fn read_base_name(
        &self,
        root: DefId,
        prefix: &[radix_hir::HirId],
    ) -> Option<String> {
        self.read_base_scopes
            .borrow()
            .iter()
            .rev()
            .find_map(|scope| scope.get(&(root, prefix.to_vec())).cloned())
    }

    /// Whether this exact list path and loop-index path are covered by an
    /// active, conservatively admitted list-length range proof.
    pub(crate) fn range_list_index_is_proven(
        &self,
        object: &HirExpression,
        index: &HirExpression,
    ) -> bool {
        let (HirExpressionKind::Path(list), HirExpressionKind::Path(index)) =
            (&object.kind, &index.kind)
        else {
            return false;
        };
        self.range_list_index_bindings
            .borrow()
            .iter()
            .rev()
            .any(|proof| proof == &(*list, *index))
    }

    /// Resolve a direct tensor place through the active loop access binding.
    pub(crate) fn tensor_loop_access_binding(
        &self,
        object: &HirExpression,
    ) -> Option<(TensorLoopAccessRole, String)> {
        let active = self.tensor_loop_access_bindings.borrow();
        let bindings = active.as_ref()?;
        let role = bindings.role_for(self, object)?;
        Some((role, bindings.access_for(self, object)))
    }

    /// The active range body's certificate for this particular index node.
    pub(crate) fn tensor_loop_index_proof(
        &self,
        index: &HirExpression,
    ) -> Option<crate::expr::TensorLoopIndexProof> {
        self.tensor_loop_access_bindings
            .borrow()
            .as_ref()?
            .index_proof(index)
    }

    /// The plain-slice body's per-iteration row-major linear binding, when a
    /// kernel lane-set body installed one (§5.1: proven own-coordinate
    /// accesses address their slot slices through it).
    pub(crate) fn tensor_loop_plain_linear(&self) -> Option<String> {
        self.tensor_loop_access_bindings
            .borrow()
            .as_ref()?
            .plain_linear()
            .map(str::to_owned)
    }

    /// The active range body's per-row plain slices, when an admitted
    /// rank-two range body installed the rows addressing.
    pub(crate) fn tensor_loop_rows(&self) -> Option<RowSlices> {
        self.tensor_loop_access_bindings
            .borrow()
            .as_ref()?
            .rows()
            .cloned()
    }

    /// Whether a bind is an optional-container alias the Rust carrier cannot
    /// represent (see `unsupported_optional_alias_binds`).
    pub(crate) fn unsupported_optional_alias_bind(&self, def_id: DefId) -> bool {
        self.unsupported_optional_alias_binds.contains(&def_id)
    }

    /// Whether a projected or contract alias overlaps a later access to its root.
    pub(crate) fn unsupported_alias_conflict(&self, def_id: DefId) -> bool {
        self.unsupported_alias_conflicts.contains(&def_id)
    }

    /// Why a rebound alias class member has no shared `Rc<RefCell<…>>` carrier.
    pub(crate) fn unsupported_rebound_alias(
        &self,
        def_id: DefId,
    ) -> Option<&mutable_borrowed_locals::ReboundAliasRefusal> {
        self.unsupported_rebound_aliases.get(&def_id)
    }

    /// Whether an alias chain includes a field/index projection, whose
    /// containing root is insufficient to identify the projected place.
    pub(crate) fn alias_bind_has_projected_source(&self, def_id: DefId) -> bool {
        let mut current = def_id;
        for _ in 0..=self.alias_bind_sources.len() {
            if self.projected_alias_binds.contains(&current) {
                return true;
            }
            match self.alias_bind_sources.get(&current) {
                Some(source) if *source != current => current = *source,
                _ => return false,
            }
        }
        false
    }

    /// The binding a place ultimately writes through: an alias-bind local
    /// resolves (transitively) to the root of its source place.
    pub(crate) fn alias_bind_root(&self, def_id: DefId) -> DefId {
        let mut current = def_id;
        for _ in 0..=self.alias_bind_sources.len() {
            match self.alias_bind_sources.get(&current) {
                Some(source) if *source != current => current = *source,
                _ => break,
            }
        }
        current
    }

    /// An unmarked alias path may read through its canonical owner instead of
    /// keeping a Rust alias carrier live. Eligible aliases are handled by the
    /// root-binding representation; other aliases retain this legacy fallback.
    pub(crate) fn local_alias_read_root(&self, def_id: DefId) -> Option<DefId> {
        if self.alias_emits_as_root(def_id).is_some()
            || !self.alias_bind_sources.contains_key(&def_id)
            || self.alias_bind_has_projected_source(def_id)
            || !self.local_requires_mutable_binding(def_id)
        {
            return None;
        }
        let types = self.types?;
        let ty = self.binding_type(def_id)?;
        let (marker, payload) = types.peel_access_marker(ty);
        if marker == Some(radix_types::AccessMarker::Mut)
            || matches!(
                types.get(payload),
                radix_types::Type::Array(_)
                    | radix_types::Type::BoundedArray { .. }
                    | radix_types::Type::RangedArray { .. }
                    | radix_types::Type::Option(_)
                    | radix_types::Type::Map(_, _)
                    | radix_types::Type::Set(_)
                    | radix_types::Type::Tensor(..)
                    | radix_types::Type::Sparse(..)
            )
        {
            return None;
        }
        Some(self.alias_bind_root(def_id))
    }

    pub(crate) fn local_requires_mutable_binding(&self, def_id: DefId) -> bool {
        self.mutable_borrowed_locals
            .contains(&self.emitted_binding_def(def_id))
    }

    pub(crate) fn live_tuus_cursor_payload(&self, def_id: DefId) -> Option<TypeId> {
        self.live_tuus_cursor_locals.borrow().get(&def_id).copied()
    }

    pub(crate) fn live_tuus_cursor_payload_by_generated_name(
        &self,
        def_id: DefId,
    ) -> Option<TypeId> {
        let name = self.resolve_def(def_id);
        self.live_tuus_cursor_by_name.borrow().get(name).copied()
    }

    pub(crate) fn function_param_count(&self, def_id: DefId) -> Option<usize> {
        self.function_params(def_id).map(<[_]>::len)
    }

    pub(crate) fn function_params(&self, def_id: DefId) -> Option<&[FunctionParamInfo<'a>]> {
        self.function_params
            .get(&def_id)
            .or_else(|| self.imported_function_params.get(&def_id))
            .map(Vec::as_slice)
    }

    pub(crate) fn rust_call_generic_map_layout(
        &self,
        callee: Option<DefId>,
        types: &TypeTable,
    ) -> (usize, usize) {
        if let Some(function) = callee.and_then(|def_id| self.hir_function(def_id)) {
            let mut signature_tys: Vec<_> = function.params.iter().map(|param| param.ty).collect();
            signature_tys.extend(function.ret_ty);
            return (
                function
                    .type_params
                    .iter()
                    .filter(|param| param.kind == GenericParamKind::Type)
                    .count(),
                crate::types::generic_map_hasher_keys(&signature_tys, types).len(),
            );
        }

        let Some(params) = callee.and_then(|def_id| self.function_params(def_id)) else {
            return (0, 0);
        };
        Self::imported_call_generic_map_layout(params, types)
    }

    pub(crate) fn imported_call_generic_map_layout(
        params: &[FunctionParamInfo<'_>],
        types: &TypeTable,
    ) -> (usize, usize) {
        let Some(generics) = params.first().map(|param| &param.generics) else {
            return (0, 0);
        };
        let mut signature_tys = params.iter().map(|param| param.ty).collect::<Vec<_>>();
        signature_tys.extend(generics.ret);
        (
            generics.own.len(),
            crate::types::generic_map_hasher_keys(&signature_tys, types).len(),
        )
    }

    /// Type arguments that belong on generated Rust turbofish.
    ///
    /// Size arguments are retained only when their declarations emit Rust
    /// const-generic slots. Tensor-only shape parameters are erased by the
    /// dynamic tensor carrier and must stay absent from the call-site turbofish.
    pub(crate) fn rust_call_type_args(
        &self,
        callee: Option<DefId>,
        type_args: &[TypeId],
        types: &TypeTable,
    ) -> Vec<TypeId> {
        let is_explicit_size = |ty| match types.get(ty) {
            Type::Param(name) => {
                radix_types::parse_explicit_size(self.resolve_symbol(*name)).is_some()
            }
            _ => false,
        };
        let is_explicit_policy = |ty| match types.get(ty) {
            Type::Param(name) => {
                radix_types::parse_explicit_policy(self.resolve_symbol(*name)).is_some()
            }
            _ => false,
        };

        if let Some(function) = callee
            .and_then(|def_id| self.hir_function(def_id))
            .filter(|function| function.type_params.len() == type_args.len())
        {
            let mut signature_tys: Vec<_> = function.params.iter().map(|param| param.ty).collect();
            signature_tys.extend(function.ret_ty);
            let emitted_sizes = crate::decl::emitted_size_params(
                self,
                &function.type_params,
                &signature_tys,
                types,
            )
            .iter()
            .map(|param| param.def_id)
            .collect::<FxHashSet<_>>();
            let mut rust_args = Vec::new();
            for kind in [GenericParamKind::Type, GenericParamKind::Size] {
                for (param, argument) in function.type_params.iter().zip(type_args.iter().copied())
                {
                    if param.kind == kind
                        && (kind == GenericParamKind::Type || emitted_sizes.contains(&param.def_id))
                    {
                        rust_args.push(argument);
                    }
                }
            }
            return rust_args;
        }

        // Imported functions do not have a local HIR item, but their generic
        // declarations and signature types are carried by FunctionParamInfo.
        let Some(params) = callee.and_then(|def_id| self.function_params(def_id)) else {
            return type_args
                .iter()
                .copied()
                .filter(|ty| !is_explicit_size(*ty) && !is_explicit_policy(*ty))
                .collect();
        };
        let Some(generics) = params.first().map(|param| &param.generics) else {
            return type_args
                .iter()
                .copied()
                .filter(|ty| !is_explicit_size(*ty) && !is_explicit_policy(*ty))
                .collect();
        };
        let emitted_sizes = self.imported_emitted_size_names(params, generics, types);
        let mut explicit_size_index = 0;
        type_args
            .iter()
            .copied()
            .filter_map(|ty| {
                if !is_explicit_size(ty) {
                    return Some(ty);
                }
                let index = explicit_size_index;
                explicit_size_index += 1;
                let declared = generics.sizes.get(index)?;
                emitted_sizes.contains(declared).then_some(ty)
            })
            .collect()
    }

    pub(super) fn imported_emitted_size_names(
        &self,
        params: &[FunctionParamInfo<'_>],
        generics: &CallableGenerics,
        types: &TypeTable,
    ) -> FxHashSet<Symbol> {
        let mut signature_tys = params.iter().map(|param| param.ty).collect::<Vec<_>>();
        if let Some(ret) = generics.ret {
            signature_tys.push(ret);
        }
        generics
            .sizes
            .iter()
            .copied()
            .filter(|size| {
                signature_tys.iter().all(|ty| {
                    !crate::vector_width::size_params_in_type_in_module(
                        self,
                        *ty,
                        types,
                        &mut FxHashSet::default(),
                    )
                    .contains(size)
                        || crate::types::plan_preserves_const_generics(self, *ty).unwrap_or(true)
                }) && signature_tys.iter().any(|ty| {
                    crate::vector_width::size_params_in_type_in_module(
                        self,
                        *ty,
                        types,
                        &mut FxHashSet::default(),
                    )
                    .contains(size)
                })
            })
            .collect()
    }

    /// A fixed-capacity list `ref` erases capacity from its Rust slice carrier.
    /// Spell the const arguments from the checked call row instead of counting
    /// on rustc to infer them from the argument type.
    pub(crate) fn rust_fixed_list_view_call_type_args(
        &self,
        callee: DefId,
        call: radix_hir::HirId,
        types: &TypeTable,
    ) -> Option<(Vec<String>, usize)> {
        let params = self.function_params(callee)?;
        let generics = &params.first()?.generics;
        let symbolic_list_view = params.iter().any(|param| {
            let (marker, payload) = types.peel_access_marker(param.ty);
            let borrowed = marker == Some(radix_types::AccessMarker::Ref)
                || marker.is_none() && param.inferred_borrow.unwrap_or_else(|| self.param_is_inferred_borrow(param.def_id, param.ty));
            borrowed && matches!(types.get(payload), Type::BoundedBytes { capacity } | Type::BoundedArray { capacity, .. }
                    if !matches!(types.get_index(*capacity), radix_types::IndexExpr::Literal(_)))
        });
        if !symbolic_list_view || generics.sizes.is_empty() {
            return None;
        }
        let size_names = if let Some(function) = self.hir_function(callee) {
            let mut signature_tys: Vec<_> = params.iter().map(|param| param.ty).collect();
            signature_tys.extend(function.ret_ty);
            crate::decl::emitted_size_params(self, &function.type_params, &signature_tys, types)
                .into_iter()
                .map(|param| param.name)
                .collect()
        } else {
            self.imported_emitted_size_names(params, generics, types)
        };
        if size_names.is_empty() {
            return None;
        }
        let row = radix_types::find_resolved_generic_call(
            &types.resolved_generic_calls,
            Some(callee),
            call,
        )?;
        let witness = |name| {
            row.bindings
                .iter()
                .find(|binding| binding.name == name)
                .map(|binding| binding.witness)
        };
        let mut result = Vec::new();
        for &name in &*generics.own {
            if let radix_types::GenericWitness::Type(ty) = witness(name)? {
                result.push(crate::types::type_arg_to_rust(self, ty, types));
            }
        }
        let type_count = result.len();
        for &name in generics
            .sizes
            .iter()
            .filter(|name| size_names.contains(name))
        {
            let radix_types::GenericWitness::Size(index) = witness(name)? else {
                return None;
            };
            let arg = match types.get_index(index) {
                radix_types::IndexExpr::Param(name) => self.resolve_symbol(*name).to_owned(),
                _ => radix_types::evaluate_index_dimension(index, types)
                    .ok()??
                    .to_string(),
            };
            result.push(arg);
        }
        Some((result, type_count))
    }

    pub fn set_imported_function_params(&mut self, params: ImportedFunctionParams<'a>) {
        self.imported_function_params = params;
        for param in self
            .imported_function_params
            .values()
            .flat_map(|params| params.iter())
        {
            if param.optional && param.default.is_none() && param.default_literal.is_none() {
                self.option_param_defs.insert(param.def_id);
            }
        }
    }

    pub fn set_gpu_builtins(&mut self, gpu_builtins: &[(DefId, GpuBuiltin)]) {
        self.gpu_builtins = gpu_builtins.iter().copied().collect();
    }

    pub fn set_imported_namespace_info(&mut self, info: ImportedNamespaceInfo<'a>) {
        self.imported_specialized_nominals = info.specialized_nominals;
        self.imported_word_policy_params = info.word_policy_params;
        self.imported_namespace_modules = info.modules;
        self.imported_namespace_function_params = info.function_params;
        self.imported_namespace_function_effects = info.function_effects;
        self.imported_namespace_exports = info.exports;
        self.imported_member_canonical = info.canonical_members;
        if let Some(types) = self.types {
            let interner = self.interner();
            self.word_policy_params = radix_hir::module_word_policy_params(
                self.hir,
                types,
                interner,
                |namespace_def, member| {
                    let surface = interner.resolve(member);
                    let canonical = self.imported_member_canonical(namespace_def, surface);
                    self.imported_word_policy_params
                        .get(&(namespace_def, canonical.to_owned()))
                        .or_else(|| {
                            self.imported_word_policy_params
                                .get(&(namespace_def, surface.to_owned()))
                        })
                        .map(Vec::as_slice)
                },
            );
        }
        self.imported_namespace_type_paths = info.type_paths;
        self.imported_nominals = info.imported_nominals;
        self.imported_struct_defaults = info.struct_field_defaults;
        self.imported_struct_methods = info.struct_methods;
        self.imported_interface_methods = info.interface_methods;
        self.imported_failable_method_defs = info.failable_method_defs;
        self.imported_async_method_defs = info.async_method_defs;
        self.imported_mut_self_method_defs = info.mut_self_method_defs;
        self.imported_method_return_types = info.method_return_types;
        self.imported_method_err_types = info.method_err_types;
        self.imported_method_params = info.method_params;
        for (def_id, variant) in info.enum_variants {
            self.shared_fields
                .entry(variant.enum_def)
                .or_insert_with(|| variant.commune_fields.clone());
            self.variant_info.entry(def_id).or_insert(VariantInfo {
                enum_def: variant.enum_def,
                variant_def: def_id,
                fields: variant.fields,
                field_types: variant.field_types,
            });
        }
        self.struct_fields
            .extend(info.struct_fields.into_iter().map(|(def_id, fields)| {
                (
                    def_id,
                    fields
                        .into_iter()
                        .map(|field| StructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            sponte: field.optional,
                            shared: false,
                            type_params: field.type_params,
                            init: field.init.map(Cow::Owned),
                            annotations: &[],
                        })
                        .collect(),
                )
            }));
        for param in self
            .imported_namespace_function_params
            .values()
            .flat_map(|params| params.iter())
        {
            if param.optional && param.default.is_none() && param.default_literal.is_none() {
                self.option_param_defs.insert(param.def_id);
            }
        }
        self.recompute_boxed_fields();
        self.rebuild_namespace_indexes();
    }

    /// Supply imported nominal paths to the package adapter's temporary
    /// tensor-policy identity renderer.
    pub fn set_imported_namespace_type_paths(&mut self, paths: ImportedNamespaceTypePaths) {
        self.imported_namespace_type_paths = paths;
    }

    /// Recompute the recursive-field boxing set over every known struct and
    /// variant (local and imported), so consumers agree with the declaring
    /// module's carrier.
    pub(super) fn recompute_boxed_fields(&mut self) {
        use crate::recursive_fields::FieldEdge;
        let Some(types) = self.types else {
            return;
        };
        let node_of = |owner: DefId| {
            self.variant_info
                .get(&owner)
                .map_or(owner, |variant| variant.enum_def)
        };
        let mut edges = Vec::new();
        for (owner, fields) in &self.struct_fields {
            for field in fields {
                edges.push(FieldEdge {
                    owner: *owner,
                    node: node_of(*owner),
                    name: field.name,
                    ty: field.ty,
                    sponte: field.sponte,
                });
            }
        }
        for (owner, variant) in &self.variant_info {
            if self.struct_fields.contains_key(owner) {
                continue;
            }
            for (name, ty) in variant.fields.iter().zip(&variant.field_types) {
                edges.push(FieldEdge {
                    owner: *owner,
                    node: variant.enum_def,
                    name: *name,
                    ty: *ty,
                    sponte: false,
                });
            }
        }
        self.boxed_fields = crate::recursive_fields::boxed_fields(&edges, types);
    }

    /// Boxed carrier of a field that closes a type cycle (D12.2), keyed by
    /// its storage owner (struct or variant `DefId`).
    pub(crate) fn boxed_field(
        &self,
        owner: DefId,
        field: Symbol,
    ) -> Option<crate::recursive_fields::BoxedField> {
        self.boxed_fields.get(&(owner, field)).copied()
    }

    /// Precompute the library-item reverse index and unique library type paths.
    pub(super) fn rebuild_library_indexes(&mut self) {
        let mut by_identity: FxHashMap<LibraryIdentity, FxHashMap<String, DefId>> =
            FxHashMap::default();
        for (&def_id, item) in &self.libraries.items {
            by_identity
                .entry(item.identity.clone())
                .or_default()
                .insert(item.exported_name.clone(), def_id);
        }
        self.library_item_by_identity_name = by_identity;

        let mut by_module_path: FxHashMap<Vec<String>, FxHashMap<String, DefId>> =
            FxHashMap::default();
        for (&def_id, item) in &self.libraries.items {
            by_module_path
                .entry(item.identity.module_path.clone())
                .or_default()
                .insert(item.exported_name.clone(), def_id);
        }
        self.library_item_by_module_path = by_module_path;

        let mut path_candidates: FxHashMap<String, Option<String>> = FxHashMap::default();
        for item in self.libraries.items.values() {
            if !matches!(
                item.kind,
                LibraryItemKind::Struct | LibraryItemKind::Enum | LibraryItemKind::TypeAlias
            ) {
                continue;
            }
            let mut path = radix_codegen_shared::library_module::rust_library_module_path(
                &item.identity,
                None,
            );
            path.push_str("::");
            path.push_str(&item.exported_name);
            match path_candidates.entry(item.exported_name.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some(path));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = None;
                }
            }
        }
        self.unique_library_type_path_by_name = path_candidates
            .into_iter()
            .filter_map(|(name, path)| path.map(|path| (name, path)))
            .collect();
    }

    /// Precompute namespace unique/name indexes after import info lands.
    pub(super) fn rebuild_namespace_indexes(&mut self) {
        let mut by_generated: FxHashMap<String, FxHashMap<String, Vec<FunctionParamInfo<'a>>>> =
            FxHashMap::default();
        for ((binding_def, member), params) in &self.imported_namespace_function_params {
            if !self.can_resolve_def(*binding_def) {
                continue;
            }
            let ns_name = self.resolve_def(*binding_def).to_owned();
            by_generated
                .entry(ns_name)
                .or_default()
                .entry(member.clone())
                .or_insert_with(|| params.clone());
        }
        self.ns_fn_params_by_generated_name = by_generated;

        let mut member_counts: FxHashMap<&str, usize> = FxHashMap::default();
        for (_, member) in self.imported_namespace_function_params.keys() {
            *member_counts.entry(member.as_str()).or_insert(0) += 1;
        }
        let mut unique_params: FxHashMap<String, Vec<FunctionParamInfo<'a>>> = FxHashMap::default();
        for ((_, member), params) in &self.imported_namespace_function_params {
            if member_counts.get(member.as_str()).copied() == Some(1) {
                unique_params.insert(member.clone(), params.clone());
            }
        }
        self.unique_ns_fn_params_by_name = unique_params;

        let mut type_path_candidates: FxHashMap<String, Option<String>> = FxHashMap::default();
        for path in self.imported_namespace_type_paths.values() {
            let Some(last) = path.rsplit("::").next() else {
                continue;
            };
            match type_path_candidates.entry(last.to_owned()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some(path.clone()));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = None;
                }
            }
        }
        self.unique_ns_type_path_by_name = type_path_candidates
            .into_iter()
            .filter_map(|(name, path)| path.map(|path| (name, path)))
            .collect();

        let mut module_path_candidates: FxHashMap<String, Option<String>> = FxHashMap::default();
        for (namespace_def_id, module) in &self.imported_namespace_modules {
            let Some(members) = self.imported_namespace_exports.get(namespace_def_id) else {
                continue;
            };
            for name in members {
                let mut path = String::from("crate");
                for segment in module {
                    path.push_str("::");
                    path.push_str(segment);
                }
                path.push_str("::");
                path.push_str(name);
                match module_path_candidates.entry(name.clone()) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(Some(path));
                    }
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        *entry.get_mut() = None;
                    }
                }
            }
        }
        self.unique_ns_module_type_path_by_name = module_path_candidates
            .into_iter()
            .filter_map(|(name, path)| path.map(|path| (name, path)))
            .collect();

        let mut ns_def_candidates: FxHashMap<String, Option<DefId>> = FxHashMap::default();
        for &namespace_def_id in self.imported_namespace_modules.keys() {
            if !self.can_resolve_def(namespace_def_id) {
                continue;
            }
            let ns_name = self.resolve_def(namespace_def_id).to_owned();
            match ns_def_candidates.entry(ns_name) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some(namespace_def_id));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = None;
                }
            }
        }
        self.unique_ns_def_by_generated_name = ns_def_candidates
            .into_iter()
            .filter_map(|(name, def_id)| def_id.map(|def_id| (name, def_id)))
            .collect();
    }

    pub(crate) fn imported_namespace_module(&self, def_id: DefId) -> Option<&[String]> {
        self.imported_namespace_modules
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Install the `norma:console` sink constants this unit writes through by
    /// module path, so their sink writes spell a raw stdout/stderr write.
    pub fn set_console_sinks(&mut self, sinks: FxHashMap<(DefId, Symbol), ConsoleSink>) {
        self.console_sinks = sinks;
    }

    /// The console sink a `console.out`/`console.err` reference names, when
    /// the module dispatch seam installed one for it.
    pub(crate) fn console_sink(&self, expr: &radix_hir::HirExpression) -> Option<ConsoleSink> {
        let radix_hir::HirExpressionKind::Field(object, member) = &expr.kind else {
            return None;
        };
        let radix_hir::HirExpressionKind::Path(module) = &object.kind else {
            return None;
        };
        self.console_sinks.get(&(*module, *member)).copied()
    }

    /// Resolve the imported namespace binding for a method-call receiver.
    ///
    /// The HIR Path `DefId` is the nearest value binding. A local parameter can
    /// therefore shadow the import while typecheck still treats `name.member`
    /// as a namespace call (it looks up the namespace by source spelling).
    /// Namespace facts stay keyed by the import `DefId`; recover that identity
    /// when the member is an export of the uniquely named imported namespace.
    pub(crate) fn imported_namespace_identity(
        &self,
        receiver_def: DefId,
        member: &str,
    ) -> Option<DefId> {
        if self.imported_namespace_modules.contains_key(&receiver_def) {
            return Some(receiver_def);
        }
        let ns_def = self.imported_namespace_def_by_generated_name(receiver_def)?;
        self.namespace_exports_function(ns_def, member)
            .then_some(ns_def)
    }

    pub(super) fn imported_namespace_def_by_generated_name(
        &self,
        receiver_def: DefId,
    ) -> Option<DefId> {
        if !self.can_resolve_def(receiver_def) {
            return None;
        }
        // A binding receiver emits under its prefixed name (`p_shape`), while
        // the namespace table is keyed by the source spelling of the import.
        // Look the receiver up by its source name so a shadowing parameter or
        // local does not hide the imported namespace identity.
        if let Ok(name) = self.names.resolve_def(receiver_def) {
            let key = crate::ident::rust_ident(name);
            return self
                .unique_ns_def_by_generated_name
                .get(key.as_ref())
                .copied();
        }
        // Library and imported-type defs are not catalog bindings; the
        // generated-name path is their only spelling.
        let name = self.resolve_def(receiver_def);
        self.unique_ns_def_by_generated_name.get(name).copied()
    }

    pub(super) fn namespace_exports_function(&self, ns_def: DefId, member: &str) -> bool {
        self.namespace_member_has_function_facts(ns_def, member)
            || self
                .imported_namespace_exports
                .get(&ns_def)
                .is_some_and(|members| {
                    let canonical = self.imported_member_canonical(ns_def, member);
                    members.contains(member) || members.contains(canonical)
                })
    }

    /// Whether an imported namespace member is a function (not a const or type).
    pub(crate) fn imported_namespace_member_is_function(
        &self,
        ns_def: DefId,
        member: &str,
    ) -> bool {
        self.namespace_member_has_function_facts(ns_def, member)
    }

    pub(super) fn namespace_member_has_function_facts(&self, ns_def: DefId, member: &str) -> bool {
        let canonical = self.imported_member_canonical(ns_def, member);
        self.imported_namespace_function_params
            .contains_key(&(ns_def, member.to_owned()))
            || (canonical != member
                && self
                    .imported_namespace_function_params
                    .contains_key(&(ns_def, canonical.to_owned())))
            || self
                .imported_namespace_function_effects
                .contains_key(&(ns_def, member.to_owned()))
            || (canonical != member
                && self
                    .imported_namespace_function_effects
                    .contains_key(&(ns_def, canonical.to_owned())))
    }

    pub(crate) fn imported_namespace_function_params(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        self.imported_namespace_function_params
            .get(&(namespace_def_id, member_path.to_owned()))
            .map(Vec::as_slice)
    }

    pub(crate) fn imported_namespace_function_effects(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> Option<ImportedNamespaceFunctionEffects> {
        self.imported_namespace_function_effects
            .get(&(namespace_def_id, member_path.to_owned()))
            .copied()
    }

    pub(crate) fn imported_namespace_function_params_by_generated_name(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        let namespace_name = self.resolve_def(namespace_def_id);
        self.ns_fn_params_by_generated_name
            .get(namespace_name)?
            .get(member_path)
            .map(Vec::as_slice)
    }

    pub(crate) fn unique_imported_namespace_function_params(
        &self,
        member_path: &str,
    ) -> Option<&[FunctionParamInfo<'a>]> {
        self.unique_ns_fn_params_by_name
            .get(member_path)
            .map(Vec::as_slice)
    }

    pub(crate) fn imported_member_canonical<'s>(
        &'s self,
        namespace_def_id: DefId,
        surface: &'s str,
    ) -> &'s str {
        self.imported_member_canonical
            .get(&namespace_def_id)
            .and_then(|map| map.get(surface))
            .map_or(surface, String::as_str)
    }

    pub(crate) fn imported_namespace_exports_member(
        &self,
        namespace_def_id: DefId,
        member_path: &str,
    ) -> bool {
        let member = member_path.split('.').next().unwrap_or(member_path);
        let canonical = self.imported_member_canonical(namespace_def_id, member);
        self.imported_namespace_exports
            .get(&namespace_def_id)
            .is_none_or(|members| {
                members.contains(member)
                    || members.contains(canonical)
                    || self.canonical_member_installed(namespace_def_id, member)
            })
    }

    pub(crate) fn imported_namespace_type_path(&self, def_id: DefId) -> Option<&str> {
        self.imported_namespace_type_paths
            .get(&def_id)
            .map(String::as_str)
    }

    pub(crate) fn rust_type_path_for_def(&self, def_id: DefId) -> String {
        // Check the cross-file side-channel before resolve_def. For imported
        // nominal types (structs/enums/interfaces from sibling files), the
        // DefId is importer-local and was registered in type_paths during
        // build_local_import_namespaces. resolve_def would fail on these
        // because the NameCatalog only walks the current file's HIR.
        if let Some(path) = self.imported_namespace_type_path(def_id) {
            return path.to_owned();
        }
        // A declaration in this HIR owns its DefId. A similarly named import
        // (including an enum variant) cannot supply that declaration's path.
        if let Some(name) = self.local_nominal_rust_name(def_id) {
            return name;
        }
        let name = self.resolve_def(def_id);
        self.unique_imported_namespace_type_path_by_name(name)
            .or_else(|| self.unique_imported_namespace_module_type_path_by_name(name))
            .or_else(|| self.unique_library_type_path_by_name(name))
            .map_or_else(|| name.to_owned(), str::to_owned)
    }

    pub(super) fn unique_imported_namespace_type_path_by_name(&self, name: &str) -> Option<&str> {
        self.unique_ns_type_path_by_name
            .get(name)
            .map(String::as_str)
    }

    pub(super) fn unique_imported_namespace_module_type_path_by_name(
        &self,
        name: &str,
    ) -> Option<&str> {
        self.unique_ns_module_type_path_by_name
            .get(name)
            .map(String::as_str)
    }

    pub(crate) fn unique_library_type_path_by_name(&self, name: &str) -> Option<&str> {
        self.unique_library_type_path_by_name
            .get(name)
            .map(String::as_str)
    }

    pub(crate) fn library_reexport_namespace(
        &self,
        parent_def_id: DefId,
        child_name: &str,
    ) -> Result<Option<String>, CodegenError> {
        let Some(raw_identity) = self
            .libraries
            .reexports
            .get(&(parent_def_id, child_name.to_owned()))
        else {
            return Ok(None);
        };
        let Some(path) =
            radix_codegen_shared::library_module::rust_library_reexport_path(raw_identity, None)
        else {
            return Err(CodegenError {
                message: format!(
                    "malformed library re-export identity `{raw_identity}` for member `{child_name}`"
                ),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "identity",
                    raw_identity.as_str(),
                )],
            });
        };
        Ok(Some(path))
    }

    pub(crate) fn is_library_binding(&self, def_id: DefId) -> bool {
        self.libraries.bindings.contains_key(&def_id)
    }

    pub(crate) fn library_exports_member(&self, def_id: DefId, member_path: &str) -> bool {
        let member = member_path.split('.').next().unwrap_or(member_path);
        let canonical = self.imported_member_canonical(def_id, member);
        self.libraries.exports.get(&def_id).is_none_or(|members| {
            members.contains(member)
                || members.contains(canonical)
                || self.canonical_member_installed(def_id, member)
        })
    }

    pub(super) fn canonical_member_installed(&self, def_id: DefId, member: &str) -> bool {
        self.imported_member_canonical
            .get(&def_id)
            .is_some_and(|map| map.values().any(|canonical| canonical == member))
    }

    pub(crate) fn library_item_def_id(
        &self,
        binding_def_id: DefId,
        member_path: &str,
    ) -> Option<DefId> {
        let binding = self.libraries.bindings.get(&binding_def_id)?;
        let by_name = self.library_item_by_identity_name.get(&binding.identity)?;
        by_name.get(member_path).copied().or_else(|| {
            let canonical = self.imported_member_canonical(binding_def_id, member_path);
            (canonical != member_path)
                .then(|| by_name.get(canonical).copied())
                .flatten()
        })
    }

    /// Resolve an in-crate library item by its emitted module path and member
    /// name; `None` when no item matches. The corpus single-file emission
    /// registers items without a binding `DefId`, so namespace call sites fall
    /// back to this index to learn the callee's codegen facts.
    pub(crate) fn library_item_def_by_module_path(
        &self,
        module_path: &[String],
        member_path: &str,
    ) -> Option<DefId> {
        let by_name = self.library_item_by_module_path.get(module_path)?;
        by_name.get(member_path).copied()
    }

    pub(crate) fn library_item_call_path(
        &self,
        binding_def_id: DefId,
        member_path: &str,
    ) -> Option<String> {
        let def_id = self.library_item_def_id(binding_def_id, member_path)?;
        let item = self.libraries.items.get(&def_id)?;
        radix_codegen_shared::library_module::rust_library_item_path(item, None)
    }

    pub(crate) fn is_option_param_def(&self, def_id: DefId) -> bool {
        let def_id = self.emitted_binding_def(def_id);
        self.option_param_defs.contains(&def_id)
    }

    pub(crate) fn binding_stores_option(&self, def_id: DefId) -> bool {
        let def_id = self.emitted_binding_def(def_id);
        self.option_param_defs.contains(&def_id)
            || self.types.is_some_and(|types| {
                self.binding_type(def_id).is_some_and(|ty| {
                    let (_, payload) = types.peel_access_marker(ty);
                    matches!(types.get(payload), Type::Option(_))
                })
            })
    }
}
