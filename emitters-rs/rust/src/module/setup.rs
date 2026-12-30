use super::*;

impl<'a> RustCodegen<'a> {
    #[must_use]
    pub fn new(hir: &'a HirModule, interner: &'a Interner) -> Self {
        Self::new_with_test_selection(hir, interner, None)
    }

    #[must_use]
    pub fn new_with_types(
        hir: &'a HirModule,
        interner: &'a Interner,
        types: &'a TypeTable,
    ) -> Self {
        Self::new_with_library_registry_test_selection_and_types(
            hir,
            interner,
            &LibraryRegistry::default(),
            None,
            Some(types),
        )
    }

    #[must_use]
    pub fn new_with_test_selection(
        hir: &'a HirModule,
        interner: &'a Interner,
        test_selection: Option<TestSelection>,
    ) -> Self {
        Self::new_with_library_registry_test_selection_and_types(
            hir,
            interner,
            &LibraryRegistry::default(),
            test_selection,
            None,
        )
    }

    #[must_use]
    pub fn new_with_library_registry_and_test_selection(
        hir: &'a HirModule,
        interner: &'a Interner,
        libraries: &LibraryRegistry,
        test_selection: Option<TestSelection>,
    ) -> Self {
        Self::new_with_library_registry_test_selection_and_types(
            hir,
            interner,
            libraries,
            test_selection,
            None,
        )
    }

    #[must_use]
    pub fn new_with_library_registry_test_selection_and_types(
        hir: &'a HirModule,
        interner: &'a Interner,
        libraries: &LibraryRegistry,
        test_selection: Option<TestSelection>,
        types: Option<&'a TypeTable>,
    ) -> Self {
        let mut hir_functions = FxHashMap::default();
        #[cfg(test)]
        let mut function_item_visits = 0;
        for item in &hir.items {
            #[cfg(test)]
            {
                function_item_visits += 1;
            }
            if let HirItemKind::Function(function) = &item.kind {
                hir_functions.entry(item.def_id).or_insert(&**function);
            }
        }
        let names = NameCatalog::new(hir, interner);
        let frame_builtins = collect_frame_builtin_def_ids(hir, interner);
        let mut codegen = Self {
            names,
            representation_plan: None,
            returned_borrow_origins: FxHashMap::default(),
            failable_defs: FxHashSet::default(),
            async_defs: collect_async_defs(hir),
            local_function_defs: collect_local_function_defs(hir),
            size_param_defs: collect_size_param_defs(hir),
            #[cfg(test)]
            linear_size_param_lookup: Cell::new(false),
            #[cfg(test)]
            size_param_item_visits: Cell::new(0),
            hir_functions,
            #[cfg(test)]
            linear_function_lookup: Cell::new(false),
            #[cfg(test)]
            function_item_visits: Cell::new(function_item_visits),
            async_stream_defs: collect_async_stream_defs(hir),
            function_err_types: FxHashMap::default(),
            function_return_types: FxHashMap::default(),
            current_err_ty: Cell::new(None),
            current_kernel: Cell::new(false),
            host_worker_count: radix_codegen_shared::HostWorkerCount::RuntimeDefault,
            temps: RefCell::new(TempScope::new(std::iter::empty::<&str>())),
            current_generic_bounds: std::cell::RefCell::new(FxHashMap::default()),
            current_generic_map_hashers: std::cell::RefCell::new(FxHashMap::default()),
            test_selection: TestSelectionState {
                query: test_selection.unwrap_or_default(),
                has_solum_tests: hir
                    .items
                    .iter()
                    .any(|item| matches!(&item.kind, HirItemKind::Function(func) if func.test.as_ref().is_some_and(|test| test.modifiers.iter().any(|modifier| matches!(modifier, HirTestModifier::Only))))),
            },
            struct_fields: FxHashMap::default(),
            imported_nominals: FxHashMap::default(),
            imported_struct_defaults: FxHashMap::default(),
            json_structs: FxHashSet::default(),
            struct_creo_hooks: FxHashSet::default(),
            current_return_ty: Cell::new(None),
            cursor_lifetime: Cell::new("'static"),
            current_generator_yield_ty: Cell::new(None),
            current_async_stream_generator: Cell::new(false),
            imported_specialized_nominals: FxHashSet::default(),
            current_policy_bindings: RefCell::new(Vec::new()),
            current_shape_function: RefCell::new(None),
            word_policy_params: FxHashMap::default(),
            imported_word_policy_params: FxHashMap::default(),
            current_return_shape: RefCell::new(None),
            sync_generator_defs: FxHashSet::default(),
            generator_methods: FxHashMap::default(),
            lazy_generator_callee: Cell::new(None),
            borrowed_loop_binders: RefCell::new(FxHashSet::default()),
            movable_loop_args: RefCell::new(FxHashSet::default()),
            mutable_item_binders: RefCell::new(FxHashSet::default()),
            stable_closure_captures: RefCell::new(Vec::new()),
            current_self_def: Cell::new(None),
            current_self_receiver: Cell::new(SelfReceiverForm::None),
            current_self_return_borrowed: Cell::new(false),
            instance_sharing_methods: collect_instance_sharing_methods(hir, interner, types),
            current_self_carrier: Cell::new(false),
            perge_routes: radix_codegen_shared::breakable::PergeRoutes::default(),
            carried_step: RefCell::new(None),
            carried_counter: Cell::new(0),
            thread_return: RefCell::new(None),
            thread_return_counter: Cell::new(0),
            binding_types: RefCell::new(FxHashMap::default()),
            binding_types_by_name: RefCell::new(FxHashMap::default()),
            scalar_char_binders: OnceCell::new(),
            reused_path_defs: OnceCell::new(),
            local_inits: crate::expr::LocalInits::collect(hir, types),
            read_region_bindings: RefCell::new(FxHashMap::default()),
            read_region_variants: RefCell::new(Vec::new()),
            read_region_variant_names: RefCell::new(FxHashMap::default()),
            read_region_active_callees: RefCell::new(FxHashMap::default()),
            shared_captures: RefCell::new(FxHashMap::default()),
            closure_private_cells: RefCell::new(Vec::new()),
            captured_values: radix_hir::capture::CaptureFacts::for_module(hir).captured,
            narrow_shadows: RefCell::new(Vec::new()),
            guard_shadow_uses: RefCell::new(FxHashMap::default()),
            guard_shadow_violations: RefCell::new(FxHashSet::default()),
            guard_shadow_banned: RefCell::new(FxHashSet::default()),
            body_depth: Cell::new(0),
            callee_position: Cell::new(false),
            binding_param_modes: RefCell::new(FxHashMap::default()),
            inferred_borrowed_params: RefCell::new(FxHashSet::default()),
            package_borrow_plan: None,
            inferred_borrowed_slices: RefCell::new(FxHashSet::default()),
            live_tuus_cursor_locals: RefCell::new(FxHashMap::default()),
            live_tuus_cursor_by_name: RefCell::new(FxHashMap::default()),
            function_params: FxHashMap::default(),
            mutable_borrowed_locals: FxHashSet::default(),
            alias_type_params: FxHashMap::default(),
            imported_function_params: FxHashMap::default(),
            imported_namespace_modules: FxHashMap::default(),
            console_sinks: FxHashMap::default(),
            imported_namespace_function_params: FxHashMap::default(),
            imported_namespace_function_effects: FxHashMap::default(),
            imported_namespace_exports: FxHashMap::default(),
            imported_member_canonical: FxHashMap::default(),
            imported_namespace_type_paths: FxHashMap::default(),
            imported_struct_methods: FxHashMap::default(),
            imported_interface_methods: FxHashMap::default(),
            imported_failable_method_defs: FxHashSet::default(),
            imported_async_method_defs: FxHashSet::default(),
            imported_mut_self_method_defs: FxHashSet::default(),
            imported_method_return_types: FxHashMap::default(),
            imported_method_err_types: FxHashMap::default(),
            imported_method_params: FxHashMap::default(),
            gpu_builtins: FxHashMap::default(),
            option_param_defs: FxHashSet::default(),
            variant_info: FxHashMap::default(),
            shared_fields: FxHashMap::default(),
            class_state: RefCell::default(),
            boxed_fields: FxHashMap::default(),
            runtime_interfaces: FxHashMap::default(),
            libraries: libraries.clone(),
            library_item_by_identity_name: FxHashMap::default(),
            library_item_by_module_path: FxHashMap::default(),
            shared_collection_handles: Cell::new(None),
            alias_bind_sources: FxHashMap::default(),
            root_renamed_aliases: FxHashSet::default(),
            rebound_alias_cells: FxHashSet::default(),
            unsupported_rebound_aliases: FxHashMap::default(),
            projected_alias_binds: FxHashSet::default(),
            unsupported_optional_alias_binds: FxHashSet::default(),
            unsupported_alias_conflicts: FxHashSet::default(),
            lazy_const_defs: FxHashSet::default(),
            ns_fn_params_by_generated_name: FxHashMap::default(),
            unique_ns_fn_params_by_name: FxHashMap::default(),
            unique_ns_type_path_by_name: FxHashMap::default(),
            unique_ns_module_type_path_by_name: FxHashMap::default(),
            unique_ns_def_by_generated_name: FxHashMap::default(),
            unique_library_type_path_by_name: FxHashMap::default(),
            struct_method_defs: crate::method_calls::collect_struct_method_defs(hir),
            heritage: crate::heritage::HeritageGraph::new(hir, types.and_then(|types| types.ordering_contract)),
            composed_trait_names: RefCell::new(FxHashMap::default()),
            union_wrapper_names: RefCell::new(FxHashMap::default()),
            hir,
            types,
            record_type_names: RefCell::new(FxHashMap::default()),
            module_export_depth: Cell::new(0),
            frame_builtins,
            field_name_policy: RustFieldNamePolicy::Preserve,
            static_route_table: None,
            shape_obligations: crate::shape_boundary::RustShapeObligations::default(),
            indexed_list_aliases: FxHashMap::default(),
            unsupported_indexed_list_aliases: FxHashSet::default(),
            tensor_edge_policy_plan: crate::policy_plan::TensorEdgePolicyPlan::default(),
            tensor_edge_policy_callback_identities: FxHashMap::default(),
            resolved_uses: None,
            deferred_errors: RefCell::new(Vec::new()),
            tensor_loop_access_bindings: RefCell::new(None),
            range_list_index_bindings: RefCell::new(Vec::new()),
            range_binder_intervals: RefCell::new(Vec::new()),
            range_index_facts: RefCell::new(Vec::new()),
            read_base_scopes: RefCell::new(Vec::new()),
            escaped_defs: OnceCell::new(),
            generic_bounds: OnceCell::new(),
        };
        codegen.failable_defs = radix_hir::failable::derive_failable_defs(hir, codegen.types);
        if codegen.types.is_some() {
            codegen.sync_generator_defs = collect_sync_generator_defs(hir);
            codegen.generator_methods = codegen.collect_generator_methods(hir);
        }
        if let Some(types) = codegen.types {
            codegen.word_policy_params =
                radix_hir::module_word_policy_params(hir, types, interner, |_, _| None);
        }
        codegen.extend_library_failable();
        codegen.function_err_types = codegen.collect_function_err_types(hir);
        codegen.function_return_types = codegen.collect_function_return_types(hir);
        codegen.struct_fields = codegen.collect_struct_fields(hir);
        codegen.json_structs = codegen.collect_json_structs(hir);
        codegen.struct_creo_hooks = codegen.collect_struct_creo_hooks(hir);
        codegen.function_params = codegen.collect_function_params(hir);
        if let Some(types) = codegen.types {
            (
                codegen.indexed_list_aliases,
                codegen.unsupported_indexed_list_aliases,
            ) = indexed_list_alias::collect(hir, types, interner);
        }
        codegen.lazy_const_defs = collect_lazy_const_defs(hir);
        let (
            mutable_borrowed_locals,
            alias_bind_sources,
            root_renamed_aliases,
            rebound_alias_cells,
            projected_alias_binds,
            unsupported_optional_alias_binds,
            unsupported_alias_conflicts,
            unsupported_rebound_aliases,
        ) = collect_mutable_borrowed_locals(&codegen, hir, interner);
        codegen.mutable_borrowed_locals = mutable_borrowed_locals;
        codegen.alias_bind_sources = alias_bind_sources;
        codegen.root_renamed_aliases = root_renamed_aliases;
        codegen.rebound_alias_cells = rebound_alias_cells;
        codegen.projected_alias_binds = projected_alias_binds;
        codegen.unsupported_optional_alias_binds = unsupported_optional_alias_binds;
        codegen.unsupported_alias_conflicts = unsupported_alias_conflicts;
        codegen.unsupported_rebound_aliases = unsupported_rebound_aliases;
        codegen.install_rebound_alias_cells();
        codegen.alias_type_params = codegen.collect_type_alias_params(hir);
        codegen.option_param_defs = codegen.collect_option_param_defs();
        codegen.variant_info = codegen.collect_variant_info(hir);
        codegen.shared_fields = codegen.collect_shared_fields(hir);
        codegen.recompute_boxed_fields();
        codegen.runtime_interfaces = codegen.collect_runtime_interfaces(hir);
        codegen.rebuild_library_indexes();
        codegen
    }

    pub fn set_field_name_policy(&mut self, policy: RustFieldNamePolicy) {
        self.field_name_policy = policy;
    }

    /// Install the module's output tokens (one module is one locale).
    pub fn set_display_tokens(&mut self, tokens: radix_codegen_shared::names::DisplayTokens) {
        self.names.set_display_tokens(tokens);
    }

    /// The module's output tokens, read by emitters through the name catalog.
    #[must_use]
    pub fn display_tokens(&self) -> &radix_codegen_shared::names::DisplayTokens {
        self.names.display_tokens()
    }

    /// Supply typed runtime shape obligations from the parent semantic adapter.
    pub fn set_shape_obligations(
        &mut self,
        obligations: crate::shape_boundary::RustShapeObligations,
    ) {
        self.shape_obligations = obligations;
    }

    /// Supply same-stamp policy obligations and checked custom callback facts.
    pub fn set_tensor_edge_policy_table(&mut self, table: Option<&TensorEdgePolicyTable>) {
        self.tensor_edge_policy_plan = crate::policy_plan::TensorEdgePolicyPlan::from_table(table);
    }

    /// Supply imported callback identities resolved from the same file
    /// interfaces that supplied their checked signatures.
    pub fn set_tensor_edge_policy_callback_identities(
        &mut self,
        rows: impl IntoIterator<Item = (DefId, DefId, String, String)>,
    ) {
        self.tensor_edge_policy_callback_identities = rows
            .into_iter()
            .map(|(callback, owner, route, name)| (callback, (owner, route, name)))
            .collect();
    }

    pub(crate) fn tensor_edge_policy_callback_identity(
        &self,
        callback: DefId,
    ) -> Option<(DefId, &str, &str)> {
        self.tensor_edge_policy_callback_identities
            .get(&callback)
            .map(|(owner, route, name)| (*owner, route.as_str(), name.as_str()))
    }

    /// Restrict which validated policy impl rows this unit emits while
    /// retaining the complete table for call-site validation.
    pub fn set_tensor_edge_policy_provider_impls_to_emit(
        &mut self,
        rows: Option<&[TensorEdgePolicyProviderImpl]>,
    ) {
        self.tensor_edge_policy_plan
            .set_provider_impls_to_emit(rows);
    }

    /// Stable key for one custom provider row across analyzed module arenas.
    ///
    /// Local nominal paths include the generated provider module path. Imported
    /// paths come from this unit's own namespace map, so callers never move
    /// semantic arena IDs between units.
    ///
    /// # Errors
    ///
    /// Returns [`CodegenError`] when the resolved policy is not owned by the
    /// generated Rust crate, when the provider's identity does not match its
    /// policy type, or when nominal-path rendering for either key fails.
    pub fn tensor_edge_policy_provider_key(
        &self,
        provider: &TensorEdgePolicyProviderImpl,
        types: &TypeTable,
        generated_module: Option<&str>,
    ) -> Result<Option<String>, CodegenError> {
        let TensorEdgePolicyProviderImpl {
            policy_type,
            element_type,
            rank,
            policy,
        } = provider;
        let radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, .. } = policy else {
            return Ok(None);
        };
        if tensor_edge_policy_nominal_def(*policy_type, types) != Some(*policy_def) {
            return Err(CodegenError {
                message: "checked tensor edge policy provider identity does not match its type"
                    .into(),
                args: Vec::new(),
            });
        }
        let policy_key =
            self.tensor_edge_policy_type_identity(*policy_type, types, generated_module, true)?;
        if !policy_key.starts_with("crate::") {
            return Err(CodegenError {
                message: "custom tensor edge policy is not owned by the generated Rust crate"
                    .into(),
                args: Vec::new(),
            });
        }
        let element_key =
            self.tensor_edge_policy_type_identity(*element_type, types, generated_module, false)?;
        Ok(Some(format!("{policy_key}|{element_key}|{rank}")))
    }

    pub(super) fn tensor_edge_policy_type_identity(
        &self,
        type_id: TypeId,
        types: &TypeTable,
        generated_module: Option<&str>,
        policy_position: bool,
    ) -> Result<String, CodegenError> {
        let ty = types.get(type_id);
        let rust_type = |type_id| crate::types::type_to_rust(self, type_id, types);
        let nested = |type_id| {
            self.tensor_edge_policy_type_identity(type_id, types, generated_module, false)
        };
        Ok(match ty {
            Type::Struct(def_id) | Type::Enum(def_id) => {
                self.tensor_edge_policy_nominal_path(*def_id, generated_module)?
            }
            Type::Interface(def_id) => format!(
                "dyn {}",
                self.tensor_edge_policy_nominal_path(*def_id, generated_module)?
            ),
            Type::Alias(_, inner) => self.tensor_edge_policy_type_identity(
                *inner,
                types,
                generated_module,
                policy_position,
            )?,
            Type::Applied(base, args) => {
                let base = self.tensor_edge_policy_type_identity(
                    *base,
                    types,
                    generated_module,
                    policy_position,
                )?;
                let mut rendered = Vec::with_capacity(args.len());
                for arg in args {
                    rendered.push(match arg {
                        radix_types::AppliedArg::Type(type_id) => self
                            .tensor_edge_policy_type_identity(
                                *type_id,
                                types,
                                generated_module,
                                policy_position,
                            )?,
                        radix_types::AppliedArg::Size(index) => {
                            crate::figura::format_figura(*index, types, self.interner())
                        }
                        radix_types::AppliedArg::Policy(
                            radix_types::GenericPolicyArg::Policy(sym)
                            | radix_types::GenericPolicyArg::Param(sym),
                        ) => format!("via {}", self.resolve_symbol(*sym)),
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(
                            _,
                        )) => "via _".to_owned(),
                    });
                }
                if rendered.is_empty() {
                    base
                } else {
                    format!("{base}<{}>", rendered.join(", "))
                }
            }
            Type::Param(_) if !policy_position => {
                radix_codegen_shared::hygiene::RUST_TENSOR_ELEMENT_PARAM.to_owned()
            }
            Type::Param(symbol) => format!("type-parameter:{}", self.resolve_symbol(*symbol)),
            Type::Array(element) | Type::Cursor(element) => {
                format!("Vec<{}>", nested(*element)?)
            }
            Type::Queue(element) => format!("faber::Queue<{}>", nested(*element)?),
            Type::Stack(element) => format!("faber::Stack<{}>", nested(*element)?),
            Type::Map(key, value) => format!(
                "std::collections::HashMap<{}, {}>",
                nested(*key)?,
                nested(*value)?
            ),
            Type::Set(element) => {
                format!("std::collections::HashSet<{}>", nested(*element)?)
            }
            Type::Option(inner) => format!("Option<{}>", nested(*inner)?),
            Type::Ref(mutability, inner) => match mutability {
                radix_types::SemanticMutability::Immutable => format!("&{}", nested(*inner)?),
                radix_types::SemanticMutability::Mutable => {
                    format!("&mut {}", nested(*inner)?)
                }
                radix_types::SemanticMutability::Own | radix_types::SemanticMutability::Copy => {
                    nested(*inner)?
                }
            },
            Type::Tensor(element, _) => format!("faber::Tensor<{}>", nested(*element)?),
            Type::Sparse(element, _) => format!("faber::Sparsa<{}>", nested(*element)?),
            Type::Vector(element, width) => {
                let element = nested(*element)?;
                if let Some(width) = crate::vector_width::literal_vector_width(*width, types) {
                    format!("[{element}; {width}]")
                } else if let radix_types::IndexExpr::Param(symbol) = types.get_index(*width) {
                    format!("[{element}; {}]", self.resolve_symbol(*symbol))
                } else {
                    format!("Vec<{element}>")
                }
            }
            Type::Matrix(element, shape) => {
                let element = nested(*element)?;
                if let Some((rows, columns)) =
                    crate::matrix_shape::literal_matrix_shape(*shape, types)
                {
                    format!("[[{element}; {columns}]; {rows}]")
                } else if let radix_types::IndexExpr::Tuple(dims) = types.get_index(*shape)
                    && let [rows, columns] = dims.as_slice()
                    && let (Some(rows), Some(columns)) = (
                        tensor_edge_policy_index_dimension(*rows, types, self.interner()),
                        tensor_edge_policy_index_dimension(*columns, types, self.interner()),
                    )
                {
                    format!("[[{element}; {columns}]; {rows}]")
                } else {
                    format!("Vec<Vec<{element}>>")
                }
            }
            Type::Tuple(elements) => {
                let mut rendered = elements
                    .iter()
                    .map(|element| nested(*element))
                    .collect::<Result<Vec<_>, _>>()?;
                if rendered.len() == 1 {
                    rendered[0].push(',');
                }
                format!("({})", rendered.join(", "))
            }
            Type::Record(fields) => {
                let mut fields = fields
                    .iter()
                    .map(|(name, ty)| Ok((self.resolve_symbol(*name).to_owned(), nested(*ty)?)))
                    .collect::<Result<Vec<_>, CodegenError>>()?;
                fields.sort_by(|left, right| left.0.cmp(&right.0));
                let module = generated_module.unwrap_or("root");
                format!(
                    "record@crate::{module}{{{}}}",
                    fields
                        .into_iter()
                        .map(|(name, ty)| format!("{name}:{ty}"))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
            Type::Union(members) | Type::Intersection(members) => {
                let mut members = members
                    .iter()
                    .map(|member| nested(*member))
                    .collect::<Result<Vec<_>, _>>()?;
                members.sort();
                let kind = if matches!(ty, Type::Union(_)) {
                    "union"
                } else {
                    "intersection"
                };
                let module = generated_module.unwrap_or("root");
                format!("{kind}@crate::{module}{{{}}}", members.join(","))
            }
            _ => strip_rust_type_comments(&rust_type(type_id)),
        })
    }

    pub(super) fn tensor_edge_policy_nominal_path(
        &self,
        def_id: DefId,
        generated_module: Option<&str>,
    ) -> Result<String, CodegenError> {
        if let Some(path) = self.imported_namespace_type_paths.get(&def_id) {
            return Ok(path.clone());
        }
        if let Some(local_name) = self.local_nominal_rust_name(def_id) {
            return Ok(match generated_module {
                Some(module_path) => format!("crate::{module_path}::{local_name}"),
                None => format!("crate::{local_name}"),
            });
        }
        let path = self.rust_type_path_for_def(def_id);
        if path.starts_with("crate::") || path.contains("::") {
            return Ok(path);
        }
        Err(CodegenError {
            message: "tensor edge provider type has no stable generated Rust path".into(),
            args: Vec::new(),
        })
    }

    pub(super) fn local_nominal_rust_name(&self, def_id: DefId) -> Option<String> {
        for item in &self.hir.items {
            let name = match &item.kind {
                HirItemKind::Struct(strukt) if item.def_id == def_id => Some(strukt.name),
                HirItemKind::Enum(enumeration) if item.def_id == def_id => Some(enumeration.name),
                HirItemKind::Interface(interface) if item.def_id == def_id => Some(interface.name),
                HirItemKind::TypeAlias(alias) if item.def_id == def_id => Some(alias.name),
                _ => None,
            };
            if let Some(name) = name {
                return Some(self.rust_ident(name).into_owned());
            }
        }
        None
    }

    /// The module's HIR.
    pub(crate) fn hir(&self) -> &'a HirModule {
        self.hir
    }

    pub(crate) fn is_scalar_char_binder(&self, def: DefId, types: &TypeTable) -> bool {
        self.scalar_char_binders
            .get_or_init(|| {
                struct Find<'a> {
                    types: &'a TypeTable,
                    binders: FxHashSet<DefId>,
                }
                impl radix_hir::visit::HirVisitor for Find<'_> {
                    fn visit_expr(&mut self, expr: &HirExpression) {
                        if let HirExpressionKind::For {
                            mode: radix_hir::HirForMode::From,
                            binding,
                            iter,
                            ..
                        } = &expr.kind
                            && iter.ty.is_some_and(|ty| {
                                let source = crate::type_shape::type_from_id(ty, self.types);
                                let source = match source {
                                    Type::Ref(_, inner) => {
                                        crate::type_shape::type_from_id(inner, self.types)
                                    }
                                    other => other,
                                };
                                matches!(
                                    source,
                                    Type::Primitive(
                                        radix_types::Primitive::String
                                            | radix_types::Primitive::Ascii
                                    ) | Type::BoundedString { .. }
                                        | Type::BoundedAscii { .. }
                                )
                            })
                        {
                            self.binders.insert(*binding);
                        }
                        radix_hir::visit::walk_expr(self, expr);
                    }
                }
                let mut finder = Find {
                    types,
                    binders: FxHashSet::default(),
                };
                finder.visit_program(self.hir);
                finder.binders
            })
            .contains(&def)
    }

    pub(crate) fn binding_reused_or_in_loop(&self, def: DefId) -> bool {
        self.reused_path_defs
            .get_or_init(|| {
                struct ReusedFinder {
                    counts: FxHashMap<DefId, usize>,
                    loop_depth: u32,
                    in_loop: FxHashSet<DefId>,
                }
                impl radix_hir::visit::HirVisitor for ReusedFinder {
                    fn visit_expr(&mut self, expr: &HirExpression) {
                        match &expr.kind {
                            HirExpressionKind::Path(def_id) => {
                                *self.counts.entry(*def_id).or_insert(0) += 1;
                                if self.loop_depth > 0 {
                                    self.in_loop.insert(*def_id);
                                }
                            }
                            HirExpressionKind::Assign(target, value) => {
                                if !matches!(target.kind, HirExpressionKind::Path(_)) {
                                    self.visit_expr(target);
                                }
                                self.visit_expr(value);
                            }
                            HirExpressionKind::ConversionAssign {
                                target,
                                source,
                                recovery,
                                ..
                            } => {
                                if !matches!(target.kind, HirExpressionKind::Path(_)) {
                                    self.visit_expr(target);
                                }
                                self.visit_expr(source);
                                if let Some(recovery) = recovery {
                                    self.visit_expr(recovery);
                                }
                            }
                            HirExpressionKind::ShapedConversionAssign(assignment) => {
                                if !matches!(assignment.target.kind, HirExpressionKind::Path(_)) {
                                    self.visit_expr(&assignment.target);
                                }
                                self.visit_expr(&assignment.source);
                                if let Some(recovery) = &assignment.recovery {
                                    self.visit_expr(recovery);
                                }
                            }
                            HirExpressionKind::For { .. } | HirExpressionKind::ForRange { .. } => {
                                self.loop_depth += 1;
                                radix_hir::visit::walk_expr(self, expr);
                                self.loop_depth -= 1;
                            }
                            _ => radix_hir::visit::walk_expr(self, expr),
                        }
                    }
                }
                let mut finder = ReusedFinder {
                    counts: FxHashMap::default(),
                    loop_depth: 0,
                    in_loop: FxHashSet::default(),
                };
                radix_hir::visit::HirVisitor::visit_program(&mut finder, self.hir);
                let mut reused = finder.in_loop;
                for (def_id, count) in finder.counts {
                    if count > 1 {
                        reused.insert(def_id);
                    }
                }
                reused
            })
            .contains(&def)
    }

    /// Whether the top-level item owning `def_id` carries an explicit
    /// `@ public` / `@ publica` annotation.
    pub(crate) fn is_public_item(&self, def_id: DefId) -> bool {
        self.hir.items.iter().any(|item| {
            item.def_id == def_id
                && item.annotations.iter().any(|ann| {
                    radix_syntax::AnnotationFamily::from_symbol(ann.family, self.interner())
                        == Some(radix_syntax::AnnotationFamily::Public)
                })
        })
    }

    pub(crate) fn tensor_edge_policy_requirements(
        &self,
        function: DefId,
    ) -> &[TensorEdgePolicyRequirement] {
        self.tensor_edge_policy_plan.requirements_for(function)
    }

    pub(crate) fn word_route(&self, site: radix_hir::HirId) -> Option<radix_hir::WordRouteFact> {
        self.tensor_edge_policy_plan.word_route(site)
    }

    pub(crate) fn order_comparison_rows(&self, lhs: radix_hir::HirId) -> Option<&[(DefId, i64)]> {
        self.tensor_edge_policy_plan.order_comparison_rows(lhs)
    }

    pub(crate) fn tensor_edge_policy_provider_rows(&self) -> &[TensorEdgePolicyProviderImpl] {
        self.tensor_edge_policy_plan.provider_rows()
    }

    pub(crate) fn tensor_edge_policy_provider_impls_to_emit(
        &self,
    ) -> &[TensorEdgePolicyProviderImpl] {
        self.tensor_edge_policy_plan.provider_impls_to_emit()
    }

    pub(crate) fn tensor_edge_call_policy(
        &self,
        call_id: radix_hir::HirId,
    ) -> Option<radix_hir::ResolvedTensorEdgePolicy> {
        self.tensor_edge_policy_plan.call_policy(call_id)
    }

    pub(crate) fn tensor_edge_custom_provider_type(
        &self,
        policy_def: DefId,
        element_type: TypeId,
        rank: usize,
        types: &TypeTable,
    ) -> Option<TypeId> {
        self.tensor_edge_policy_plan
            .custom_provider_type(policy_def, element_type, rank, types)
    }

    pub(crate) fn has_tensor_edge_policy_provider(
        &self,
        policy_type: TypeId,
        element_type: TypeId,
        rank: usize,
        types: &TypeTable,
    ) -> bool {
        self.tensor_edge_policy_plan
            .has_provider(policy_type, element_type, rank, types)
    }

    /// Forwarded word-policy parameters on a local named function.
    pub fn word_policy_params(
        &self,
        function: DefId,
    ) -> &[(usize, Symbol, radix_hir::WordPolicySlot)] {
        self.word_policy_params
            .get(&function)
            .map_or(&[], Vec::as_slice)
    }

    /// Forwarded word-policy parameters on an imported namespace member.
    pub fn imported_word_policy_params(
        &self,
        namespace: DefId,
        member: &str,
    ) -> &[(usize, Symbol, radix_hir::WordPolicySlot)] {
        self.imported_word_policy_params
            .get(&(namespace, member.to_owned()))
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn shape_call_relations(
        &self,
        call: radix_hir::HirId,
    ) -> &[crate::shape_boundary::ShapeRelation] {
        self.shape_obligations.call_relations(call)
    }

    pub(crate) fn shape_function_relations(
        &self,
        function: DefId,
    ) -> &[crate::shape_boundary::ShapeRelation] {
        self.shape_obligations.function_relations(function)
    }

    pub(crate) fn shape_call_size_binding(
        &self,
        call: radix_hir::HirId,
        parameter: u32,
    ) -> Option<radix_types::IndexId> {
        self.shape_obligations.call_size_binding(call, parameter)
    }

    pub(crate) fn shape_call_size_bindings(
        &self,
        call: radix_hir::HirId,
    ) -> &[crate::shape_boundary::RuntimeSizeBinding] {
        self.shape_obligations.call_size_bindings(call)
    }

    pub(crate) fn shape_function_size_binding(
        &self,
        function: DefId,
        parameter: u32,
    ) -> Option<radix_types::IndexId> {
        self.shape_obligations
            .function_size_binding(function, parameter)
    }

    pub(crate) fn replace_current_shape_function(
        &self,
        function: Option<(DefId, Vec<HirParam>)>,
    ) -> Option<(DefId, Vec<HirParam>)> {
        std::mem::replace(&mut *self.current_shape_function.borrow_mut(), function)
    }

    pub(crate) fn current_shape_function(&self) -> Option<(DefId, Vec<HirParam>)> {
        self.current_shape_function.borrow().clone()
    }

    pub(crate) fn replace_current_return_shape(
        &self,
        shape: Option<(String, Symbol)>,
    ) -> Option<(String, Symbol)> {
        std::mem::replace(&mut *self.current_return_shape.borrow_mut(), shape)
    }

    /// The current function's result-shape argument: its Rust identifier and
    /// the size parameter it stands for.
    pub(crate) fn current_return_shape(&self) -> Option<(String, Symbol)> {
        self.current_return_shape.borrow().clone()
    }

    pub(crate) fn function_size_parameter_ordinal(
        &self,
        function_id: DefId,
        name: Symbol,
    ) -> Option<u32> {
        let function = self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Function(function) if item.def_id == function_id => {
                Some(function.as_ref())
            }
            HirItemKind::Struct(strukt) => strukt
                .methods
                .iter()
                .find(|method| method.def_id == function_id)
                .map(|method| &method.func),
            _ => None,
        })?;
        function
            .type_params
            .iter()
            .position(|parameter| parameter.name == name)
            .and_then(|ordinal| u32::try_from(ordinal).ok())
    }

    pub(crate) fn function_has_size_parameter(
        &self,
        function_id: DefId,
        name: Symbol,
    ) -> Option<bool> {
        self.hir.items.iter().find_map(|item| {
            let function = match &item.kind {
                HirItemKind::Function(function) if item.def_id == function_id => {
                    Some(function.as_ref())
                }
                HirItemKind::Struct(strukt) => strukt
                    .methods
                    .iter()
                    .find(|method| method.def_id == function_id)
                    .map(|method| &method.func),
                _ => None,
            }?;
            Some(function.type_params.iter().any(|parameter| {
                parameter.name == name && parameter.kind == GenericParamKind::Size
            }))
        })
    }

    /// Whether `def_id` is a `size` generic parameter of any function or
    /// method: its value use emits through the i64 runtime witness binding
    /// (or a const generic), never the use-site's painted integer width.
    pub(crate) fn def_is_size_param(&self, def_id: DefId) -> bool {
        #[cfg(test)]
        if self.linear_size_param_lookup.get() {
            let matches = |function: &HirFunction| {
                function
                    .type_params
                    .iter()
                    .any(|param| param.def_id == def_id && param.kind == GenericParamKind::Size)
            };
            return self.hir.items.iter().any(|item| {
                self.size_param_item_visits
                    .set(self.size_param_item_visits.get() + 1);
                match &item.kind {
                    HirItemKind::Function(function) => matches(function),
                    HirItemKind::Struct(strukt) => {
                        strukt.methods.iter().any(|method| matches(&method.func))
                    }
                    _ => false,
                }
            });
        }
        self.size_param_defs.contains(&def_id)
    }

    pub(crate) fn method_receiver_mode(&self, function_id: DefId) -> Option<HirReceiver> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Struct(strukt) => strukt
                .methods
                .iter()
                .find(|method| method.def_id == function_id)
                .map(|method| {
                    let siblings: Vec<_> = strukt.methods.iter().collect();
                    // Call captures must use the same inferred receiver ABI as
                    // the emitted method, not the source marker alone.
                    match crate::decl::trait_method_receiver(self, item.def_id, method, &siblings) {
                        "&mut self" => HirReceiver::MutRef,
                        "self" | "mut self" => HirReceiver::Owned,
                        _ => HirReceiver::Ref,
                    }
                }),
            _ => None,
        })
    }
}
