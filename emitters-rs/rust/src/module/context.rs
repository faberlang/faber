use super::*;

impl<'a> RustCodegen<'a> {
    /// Program-wide tier-1 table the entry installs (package emission).
    pub fn set_static_route_table(&mut self, entries: Vec<crate::ad_serve::StaticRouteEntry>) {
        self.static_route_table = Some(entries);
    }

    /// Rust spelling for the dynamic `valor` carrier in type position (not variant constructors).
    ///
    /// Always qualified `faber::Valor` — no import alias rewrite (`valor_emit` policy).
    pub(crate) fn value_rust_ident(&self) -> &'static str {
        "faber::Valor"
    }

    pub(crate) fn interner(&self) -> &Interner {
        self.names.interner()
    }

    /// Prepare stable named carriers for user record types.
    ///
    /// CLI records keep their dedicated parser-owned declarations, while ratio
    /// records receive declarations emitted ahead of the HIR items that use them.
    pub(crate) fn prepare_record_type_names(&self, hir: &HirModule, types: &TypeTable) {
        let cli_records = collect_cli_record_types(hir);
        let mut names = self.record_type_names.borrow_mut();
        names.clear();
        let mut next = 0u32;
        for index in 0..types.type_count() {
            let type_id = TypeId(index as u32);
            if !matches!(types.get(type_id), Type::Record(_))
                || cli_records.contains(&type_id)
                || type_contains_unresolved_hole(type_id, types)
            {
                continue;
            }
            names.insert(type_id, format!("__FaberRecord{next}"));
            next += 1;
        }
    }

    pub(crate) fn record_type_name(&self, type_id: TypeId) -> Option<String> {
        self.record_type_names.borrow().get(&type_id).cloned()
    }

    pub(crate) fn record_type_declarations(&self) -> Vec<(TypeId, String)> {
        let mut declarations = self
            .record_type_names
            .borrow()
            .iter()
            .map(|(type_id, name)| (*type_id, name.clone()))
            .collect::<Vec<_>>();
        declarations.sort_by_key(|(type_id, _)| type_id.0);
        declarations
    }

    pub(crate) fn resolve_symbol(&self, sym: Symbol) -> &str {
        self.names.resolve_symbol(sym)
    }

    /// The spelling of a declared name in an identifier position: a Rust
    /// keyword becomes a raw identifier (see [`crate::ident`]).
    pub(crate) fn rust_ident(&self, sym: Symbol) -> Cow<'_, str> {
        crate::ident::rust_ident(self.resolve_symbol(sym))
    }

    /// Qualified `std::boxed::Box` when a top-level item in the module shadows
    /// Rust's prelude `Box` type.
    pub(crate) fn rust_box_path(&self) -> &'static str {
        if self.frame_builtins.shadows_box {
            "std::boxed::Box"
        } else {
            "Box"
        }
    }

    /// The spelling of a lexical binding (parameter or local) in an identifier
    /// position: the kind prefix followed by the original name (see
    /// [`radix_codegen_shared::names::prefixed_binding_name`]).
    pub(crate) fn rust_binding_ident(&self, def_id: DefId, sym: Symbol) -> Cow<'_, str> {
        let emitted_def = self.emitted_binding_def(def_id);
        if emitted_def != def_id
            && let Some(escaped) = self.escaped_def_name(emitted_def)
        {
            return Cow::Borrowed(escaped);
        }
        if let Some(escaped) = self.escaped_def_name(def_id)
            && self.names.binding_kind(def_id).is_some()
        {
            return Cow::Borrowed(escaped);
        }
        self.rust_ident(sym)
    }

    pub(crate) fn rust_field_ident(&self, sym: Symbol) -> String {
        self.rust_field_ident_str(self.resolve_symbol(sym))
    }

    pub(crate) fn rust_field_ident_str(&self, name: &str) -> String {
        match self.field_name_policy {
            RustFieldNamePolicy::Preserve => crate::ident::rust_ident(name).into_owned(),
            RustFieldNamePolicy::SnakeCase => {
                crate::ident::rust_ident(&rust_snake_case_ident(name)).into_owned()
            }
        }
    }

    pub(super) fn escaped_def_name(&self, def_id: DefId) -> Option<&str> {
        let escaped = self.escaped_defs.get_or_init(|| {
            self.names
                .registered_defs()
                .filter_map(|def| {
                    let name = self.names.resolve_def(def).ok()?;
                    if let Some(kind) = self.names.binding_kind(def) {
                        // Keep an internal name for a positional discard so generated
                        // adapters can forward its value. Unlike `p_?` or `_`, this is a valid
                        // Rust binding that preserves the discarded slot's value. Other names
                        // pass through `rust_ident`, so a Faber name that is a Rust keyword
                        // still emits a valid binding.
                        if name == "?" {
                            return Some((def, format!("_discarded_arg_{}", def.0)));
                        }
                        let prefixed = prefixed_binding_name(kind, name);
                        return Some((def, crate::ident::rust_ident(&prefixed).into_owned()));
                    }
                    match crate::ident::rust_ident(name) {
                        Cow::Owned(escaped) => Some((def, escaped)),
                        Cow::Borrowed(_) => None,
                    }
                })
                .collect()
        });
        escaped.get(&def_id).map(String::as_str)
    }

    pub(crate) fn resolve_def(&self, def_id: DefId) -> &str {
        if self.current_self_carrier.get() && self.self_alias_matches(def_id) {
            return "__faber_self";
        }
        let def_id = self.emitted_binding_def(def_id);
        if let Some(escaped) = self.escaped_def_name(def_id) {
            return escaped;
        }
        match self.names.resolve_def(def_id) {
            Ok(name) => name,
            Err(err) => self
                .libraries
                .items
                .get(&def_id)
                .map_or_else(
                    || {
                        // A compiler-owned namespace can have an emitted module
                        // path without a source item in the name catalog.
                        if let Some(name) = self.imported_namespace_modules.get(&def_id).and_then(|path| path.last()) {
                            return name.as_str();
                        }
                        // Third fallback: cross-file nominal types and their
                        // imported enum/union variants. The importer-local
                        // DefId was registered in type_paths during
                        // build_local_import_namespaces / library-namespace
                        // extension. Extract the last path segment as the
                        // source name.
                        if let Some(path) = self.imported_namespace_type_paths.get(&def_id) {
                            return path.rsplit("::").next().unwrap_or(path);
                        }
                        // Badly formed source must never panic codegen. Record
                        // the unresolved DefId as a deferred error and return a
                        // deterministic placeholder so emission can continue and
                        // collect further diagnostics in the same pass.
                        self.deferred_errors.borrow_mut().push(CodegenError {
                            message: format!(
                                "internal: definition id {} could not be resolved during code generation",
                                err.def_id.0
                            ),
                            args: vec![],
                        });
                        "__faber_unresolved_def"
                    },
                    |item| item.exported_name.as_str(),
                ),
        }
    }

    /// Record a deferred codegen error for collection at the generation boundary.
    pub(crate) fn record_deferred_error(&self, error: CodegenError) {
        self.deferred_errors.borrow_mut().push(error);
    }

    /// Drain deferred codegen errors collected during emission.
    /// Called by generation entrypoints after the main walk completes.
    pub(crate) fn take_deferred_errors(&self) -> Vec<CodegenError> {
        self.deferred_errors.borrow_mut().drain(..).collect()
    }

    pub(crate) fn can_resolve_def(&self, def_id: DefId) -> bool {
        self.names.catalog_contains_def(def_id)
            || self.libraries.items.contains_key(&def_id)
            || self.imported_namespace_type_paths.contains_key(&def_id)
            || self
                .imported_namespace_modules
                .get(&def_id)
                .is_some_and(|path| !path.is_empty())
    }

    /// Declared generic type-parameter names for a type alias, when generic.
    pub(crate) fn alias_type_params(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.alias_type_params.get(&def_id).map(Vec::as_slice)
    }

    pub(crate) fn gpu_builtin(&self, def_id: DefId) -> Option<GpuBuiltin> {
        self.gpu_builtins.get(&def_id).copied()
    }

    pub(crate) fn is_frame_stream_def(&self, def_id: DefId) -> bool {
        self.frame_builtins.stream == Some(def_id)
    }

    /// The registered `@ conversio` row for the ordered pair
    /// `(source, destination)`, when this module declares one. The row may be
    /// infallible or failable (`⇥ E`); [`Self::conversion_row_is_failable`]
    /// tells the two apart.
    ///
    /// A bare failable `sermo ↦ T` that propagates into a non-text `⇥ E`
    /// channel maps its `FrameError` through this row, so the declared fault
    /// is built from the `{kind, path}` record instead of platform text. The
    /// row is an ordinary declaration; this lookup recovers the function the
    /// semantic registry selected without a second resolution pass.
    #[must_use]
    pub(crate) fn conversion_row_for(
        &self,
        types: &TypeTable,
        source: TypeId,
        destination: TypeId,
    ) -> Option<DefId> {
        self.hir.items.iter().find_map(|item| {
            let HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            if func.params.len() != 1
                || !item
                    .annotations
                    .iter()
                    .any(|annotation| self.names.resolve_symbol(annotation.family) == "conversio")
            {
                return None;
            }
            let row_source = func.params[0].ty;
            let row_destination = func.ret_ty?;
            (types.equals(row_source, source) && types.equals(row_destination, destination))
                .then_some(item.def_id)
        })
    }

    /// Whether the registered conversion row `def_id` declares its own `⇥`
    /// error channel, so its call yields a `Result` rather than the fault.
    #[must_use]
    pub(crate) fn conversion_row_is_failable(&self, def_id: DefId) -> bool {
        self.hir.items.iter().any(|item| {
            item.def_id == def_id
                && matches!(&item.kind, HirItemKind::Function(func) if func.err_ty.is_some())
        })
    }

    pub(crate) fn frame_directional_view_kind(&self, struct_def_id: DefId) -> Option<&'static str> {
        if self.frame_builtins.meus == Some(struct_def_id) {
            Some("meus")
        } else if self.frame_builtins.tuus == Some(struct_def_id) {
            Some("tuus")
        } else {
            None
        }
    }

    pub(crate) fn is_runtime_frame_carrier_def(&self, def_id: DefId) -> bool {
        self.frame_builtins.meus == Some(def_id) || self.frame_builtins.tuus == Some(def_id)
    }

    pub(crate) fn variant_info(&self, def_id: DefId) -> Option<&VariantInfo> {
        self.variant_info.get(&def_id)
    }

    pub(crate) fn shared_field_field(&self, enum_def: DefId, field: Symbol) -> bool {
        self.shared_fields
            .get(&enum_def)
            .is_some_and(|fields| fields.contains(&field))
    }

    pub(crate) fn enum_variant_infos(&self, enum_def: DefId) -> Vec<&VariantInfo> {
        let mut variants = self
            .variant_info
            .values()
            .filter(|variant| variant.enum_def == enum_def)
            .collect::<Vec<_>>();
        variants.sort_by_key(|variant| self.resolve_def(variant.variant_def).to_owned());
        variants
    }

    pub(crate) fn runtime_interface_type(&self, def_id: DefId) -> Option<&str> {
        self.runtime_interfaces
            .get(&def_id)
            .and_then(|info| info.rust_type.as_deref())
    }

    pub(crate) fn library_runtime_type(&self, def_id: DefId) -> Option<&str> {
        self.libraries
            .items
            .get(&def_id)?
            .rust_runtime_type
            .as_deref()
    }

    pub(crate) fn should_elide_runtime_interface_decl(&self, def_id: DefId) -> bool {
        self.runtime_interfaces.contains_key(&def_id)
    }

    pub(crate) fn should_elide_library_decl(&self, def_id: DefId) -> bool {
        self.libraries
            .items
            .get(&def_id)
            .is_some_and(|item| item.elide_rust_decl)
    }

    /// Live directional views are runtime carriers in `faber::frame`, not generated structs.
    pub(crate) fn should_elide_runtime_frame_carrier(&self, def_id: DefId) -> bool {
        self.is_runtime_frame_carrier_def(def_id)
    }

    /// Omit compiler-owned frame type shells only when their Rust representation
    /// is supplied by the runtime. `status` and `scrinium` remain local types
    /// even when no `ad` shim is needed: finish/get lowering refers to them.
    pub(crate) fn should_elide_frame_builtin(&self, def_id: DefId) -> bool {
        self.is_frame_stream_def(def_id) || self.is_runtime_frame_carrier_def(def_id)
    }

    /// Whether a call of this definition returns a `Result` to unwrap. An async
    /// generator's `⇥` is its cursor's error channel: the call returns the
    /// cursor itself.
    pub(crate) fn is_failable_def(&self, def_id: DefId) -> bool {
        self.failable_defs.contains(&def_id) && !self.async_stream_defs.contains(&def_id)
    }

    pub(crate) fn is_async_def(&self, def_id: DefId) -> bool {
        (self.async_defs.contains(&def_id) && !self.async_stream_defs.contains(&def_id))
            || (!self.local_function_defs.contains(&def_id)
                && self
                    .libraries
                    .items
                    .get(&def_id)
                    .is_some_and(|item| item.is_async))
    }

    /// Install upstream function facts from the analyzed-application contract.
    pub fn set_function_facts(&mut self, facts: &crate::RustFailableFacts) {
        self.failable_defs.clone_from(&facts.failable);
        self.async_defs.extend(facts.async_defs.iter().copied());
        self.extend_library_failable();
    }

    /// Install returned-borrow provenance from the same analyzed HIR snapshot.
    pub fn set_returned_borrow_origins(
        &mut self,
        origins: &FxHashMap<DefId, radix_types::ReturnedBorrowProvenance>,
    ) {
        self.returned_borrow_origins.clone_from(origins);
    }

    pub(crate) fn returned_borrow_origin(
        &self,
        def_id: DefId,
    ) -> Option<&radix_types::ReturnedBorrowProvenance> {
        self.returned_borrow_origins.get(&def_id)
    }

    /// Install resolved-use facts for structured emission needs.
    pub fn set_used_import_defs(&mut self, defs: &'a FxHashSet<DefId>) {
        self.resolved_uses = Some(defs);
    }

    /// Install the SCR-05 representation plan (parent adapter builds it from
    /// the coherent analyzed snapshot; this leaf never derives it).
    pub fn set_representation_plan(
        &mut self,
        plan: crate::representation_plan::RustRepresentationPlan,
    ) {
        self.representation_plan = Some(plan);
    }

    /// The installed representation plan, when the parent adapter supplied one.
    #[must_use]
    pub fn representation_plan(
        &self,
    ) -> Option<&crate::representation_plan::RustRepresentationPlan> {
        self.representation_plan.as_ref()
    }

    pub(super) fn extend_library_failable(&mut self) {
        // A library item sharing a def id with a function this module declares
        // is a provider-unit id aliasing the local definition (the facade
        // `session` over the client's failable `session`): the local
        // derivation decides, not the provider's interface row.
        self.failable_defs.extend(
            self.libraries
                .items
                .values()
                .filter(|item| item.is_failable && !self.local_function_defs.contains(&item.def_id))
                .map(|item| item.def_id),
        );
    }

    /// Method a genus union member declares under `method` (D9.2).
    pub(crate) fn member_method_def(&self, member_ty: TypeId, method: Symbol) -> Option<DefId> {
        crate::method_calls::resolve_member_method_def(
            &self.struct_method_defs,
            member_ty,
            method,
            self.types?,
        )
    }

    /// The method of a genus this module declares that `receiver.method(..)`
    /// calls. An imported genus's method ids belong to the sibling unit and
    /// are not answered here.
    pub(crate) fn local_method_call_def(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<DefId> {
        crate::method_calls::resolve_method_call_def(
            &self.struct_method_defs,
            receiver,
            method,
            self.types,
        )
    }

    /// Whether a method call names a local lazy generator item. Imported
    /// method `DefId`s belong to sibling units, so they must not be tested in
    /// this module's lazy-method index even if their numeric ids collide.
    pub(crate) fn is_lazy_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        self.local_method_call_def(receiver, method)
            .is_some_and(|def_id| self.is_lazy_generator_method(def_id))
    }

    /// The method of a genus this module declares that an optional-chain call
    /// (`object?.method(..)`) invokes, keyed by the option's payload type: the
    /// object expression carries `Option<T>`, so the receiver-expression
    /// lookups above cannot answer it. Imported genus methods are not
    /// resolved here either.
    pub(crate) fn payload_method_call_def(
        &self,
        payload_ty: TypeId,
        method: Symbol,
    ) -> Option<DefId> {
        crate::method_calls::resolve_method_def_on_type(
            &self.struct_method_defs,
            payload_ty,
            method,
            self.types?,
        )
    }

    pub(crate) fn resolve_method_call_def(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<DefId> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return Some(def_id);
        }
        let key = self.imported_method_key(receiver, method)?;
        self.imported_struct_methods.get(&key).copied()
    }

    pub(super) fn imported_method_key(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<(DefId, String)> {
        // Cross-unit package imports: the receiver type DefId belongs to this
        // unit, while sibling method DefIds are only unique inside their own
        // unit. Keep imported facts qualified by receiver plus method name.
        let types = self.types?;
        let receiver_ty = receiver.ty?;
        let struct_def = match crate::type_shape::type_from_id(receiver_ty, types) {
            radix_types::Type::Struct(def) => def,
            radix_types::Type::Ref(_, inner) | radix_types::Type::Applied(inner, _) => {
                match crate::type_shape::type_from_id(inner, types) {
                    radix_types::Type::Struct(def) => def,
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some((struct_def, self.resolve_symbol(method).to_owned()))
    }

    pub(crate) fn method_call_params(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<(DefId, &[FunctionParamInfo<'a>])> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.function_params(def_id).map(|params| (def_id, params));
        }
        if let Some(def_id) = self.bound_method_def(receiver, method) {
            return self.function_params(def_id).map(|params| (def_id, params));
        }
        let key = self.imported_method_key(receiver, method)?;
        let def_id = *self.imported_struct_methods.get(&key)?;
        self.imported_method_params
            .get(&key)
            .map(Vec::as_slice)
            .map(|params| (def_id, params))
    }

    /// Signature-only local interface methods carry their own error channel.
    pub(super) fn local_interface_method(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<&radix_hir::HirInterfaceMethod> {
        let types = self.types?;
        let mut ty = receiver.ty?;
        loop {
            match types.get(ty) {
                Type::Ref(_, inner) | Type::Alias(_, inner) | Type::Applied(inner, _) => {
                    ty = *inner
                }
                Type::Interface(def) => {
                    return self
                        .hir_interface(*def)?
                        .methods
                        .iter()
                        .find(|m| m.name == method);
                }
                _ => return None,
            }
        }
    }

    pub(crate) fn method_call_err_ty(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<TypeId> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.function_err_ty(def_id);
        }
        if let Some(signature) = self.local_interface_method(receiver, method) {
            return signature.err_ty;
        }
        let key = self.imported_method_key(receiver, method)?;
        self.imported_method_err_types.get(&key).copied()
    }

    pub(crate) fn method_call_return_ty(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<TypeId> {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.function_return_ty(def_id);
        }
        let key = self.imported_method_key(receiver, method)?;
        self.imported_method_return_types.get(&key).copied()
    }

    pub(crate) fn is_failable_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.is_failable_def(def_id);
        }
        if let Some(signature) = self.local_interface_method(receiver, method) {
            return signature.err_ty.is_some();
        }
        self.imported_method_key(receiver, method)
            .is_some_and(|key| self.imported_failable_method_defs.contains(&key))
    }

    /// Whether a method call awaits: a local method by its def, an imported
    /// genus method by its receiver-qualified key (sibling `DefId`s are only
    /// unique inside their own unit, so the raw def never names an async set).
    pub(crate) fn is_awaited_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        if let Some(def_id) = self.local_method_call_def(receiver, method) {
            return self.is_async_def(def_id);
        }
        self.imported_method_key(receiver, method)
            .is_some_and(|key| self.imported_async_method_defs.contains(&key))
    }

    pub(crate) fn imported_method_takes_mut_self(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> bool {
        self.imported_method_key(receiver, method)
            .is_some_and(|key| self.imported_mut_self_method_defs.contains(&key))
    }

    pub(crate) fn types_table(&self) -> Option<&'a TypeTable> {
        self.types
    }

    pub(crate) fn is_async_method_call(&self, receiver: &HirExpression, method: Symbol) -> bool {
        let HirExpressionKind::Path(receiver_def) = receiver.kind else {
            return self
                .resolve_method_call_def(receiver, method)
                .is_some_and(|def_id| self.is_async_def(def_id));
        };
        let method_name = self.resolve_symbol(method);
        if let Some(effects) = self.imported_namespace_function_effects(receiver_def, method_name) {
            return effects.is_async;
        }
        self.library_item_def_id(receiver_def, method_name)
            .or_else(|| self.resolve_method_call_def(receiver, method))
            .is_some_and(|def_id| self.is_async_def(def_id))
    }

    /// The compiler temporary `<kind><n>` for `(kind, key)` in the function
    /// being emitted; one key always yields one name.
    pub(crate) fn temp_name(&self, kind: char, key: u32) -> String {
        self.temps.borrow_mut().name(kind, key)
    }

    /// Starts a fresh temporary scope and returns the one it replaces; hand the
    /// result to [`Self::end_temp_scope`] when the function is done.
    pub(crate) fn begin_temp_scope(&self, scope: TempScope) -> TempScope {
        self.temps.replace(scope)
    }

    /// Restores the scope [`Self::begin_temp_scope`] replaced.
    pub(crate) fn end_temp_scope(&self, previous: TempScope) {
        self.temps.replace(previous);
    }

    /// A temporary scope clash-free against every name `function` uses.
    pub(crate) fn function_temp_scope(&self, function: &HirFunction) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_function(function);
        TempScope::new(names.names)
    }

    /// A temporary scope clash-free against every name `block` uses.
    pub(crate) fn block_temp_scope(&self, block: &HirBlock) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_block(block);
        TempScope::new(names.names)
    }

    /// A temporary scope clash-free against every name `item` uses.
    pub(super) fn item_temp_scope(&self, item: &HirItem) -> TempScope {
        let mut names = UserNames::new(self);
        names.visit_item(item);
        TempScope::new(names.names)
    }

    /// The emitted spelling of a definition id, or `None` when it is unknown;
    /// unlike [`Self::resolve_def`] it never records a deferred error.
    pub(super) fn known_def_name(&self, def_id: DefId) -> Option<String> {
        self.can_resolve_def(def_id)
            .then(|| self.resolve_def(def_id).to_owned())
    }

    pub(crate) fn current_return_ty(&self) -> Option<TypeId> {
        self.current_return_ty.get()
    }

    pub(crate) fn emitting_nested_module(&self) -> bool {
        self.module_export_depth.get() > 0
    }

    pub(crate) fn replace_current_return_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_return_ty.replace(ty)
    }

    pub(crate) fn current_err_ty(&self) -> Option<TypeId> {
        self.current_err_ty.get()
    }

    pub(crate) fn replace_current_err_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_err_ty.replace(ty)
    }

    /// Select the worker count baked into generated lane launches.
    pub fn set_host_worker_count(&mut self, count: radix_codegen_shared::HostWorkerCount) {
        self.host_worker_count = count;
    }

    pub(crate) fn host_worker_count_expr(&self) -> String {
        match self.host_worker_count {
            radix_codegen_shared::HostWorkerCount::RuntimeDefault => {
                "std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))"
                    .to_owned()
            }
            radix_codegen_shared::HostWorkerCount::Fixed(count) => format!("{}usize", count.get()),
        }
    }

    /// Whether the body being emitted is a `@ kernel` function.
    pub(crate) fn current_kernel(&self) -> bool {
        self.current_kernel.get()
    }

    pub(crate) fn replace_current_kernel(&self, is_kernel: bool) -> bool {
        self.current_kernel.replace(is_kernel)
    }

    /// Install the bounds of the callable whose body is emitted next.
    pub(crate) fn replace_current_generic_bounds(
        &self,
        type_params: &[HirTypeParam],
    ) -> FxHashMap<Symbol, Vec<radix_types::ContractRef>> {
        let bounds = type_params
            .iter()
            .filter_map(|param| match &param.constraint {
                radix_hir::HirTypeParamConstraint::Implements(bounds) => {
                    Some((param.name, bounds.clone()))
                }
                _ => None,
            })
            .collect();
        self.current_generic_bounds.replace(bounds)
    }

    pub(crate) fn restore_current_generic_bounds(
        &self,
        bounds: FxHashMap<Symbol, Vec<radix_types::ContractRef>>,
    ) {
        self.current_generic_bounds.replace(bounds);
    }

    pub(crate) fn replace_current_generic_map_hashers(
        &self,
        hashers: FxHashMap<TypeId, String>,
    ) -> FxHashMap<TypeId, String> {
        self.current_generic_map_hashers.replace(hashers)
    }

    pub(crate) fn restore_current_generic_map_hashers(&self, hashers: FxHashMap<TypeId, String>) {
        self.current_generic_map_hashers.replace(hashers);
    }

    pub(crate) fn generic_map_hasher(&self, key: TypeId) -> Option<String> {
        self.current_generic_map_hashers.borrow().get(&key).cloned()
    }

    /// Contract method a call on a bounded type-parameter receiver reaches.
    pub(super) fn bound_method_def(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<DefId> {
        let types = self.types?;
        let receiver_ty = receiver.ty?;
        let (_, payload) = types.peel_access_marker(receiver_ty);
        // A contract-typed value dispatches dynamically to the contract's own
        // declared signature.
        if let radix_types::Type::Interface(contract) = types.get(payload) {
            return self
                .hir_interface(*contract)?
                .methods
                .iter()
                .find(|candidate| candidate.name == method)
                .map(|candidate| candidate.def_id);
        }
        let radix_types::Type::Param(param) = types.get(payload) else {
            return None;
        };
        let bounds = self.current_generic_bounds.borrow();
        bounds.get(param)?.iter().find_map(|bound| {
            self.hir_interface(bound.contract)?
                .methods
                .iter()
                .find(|candidate| candidate.name == method)
                .map(|candidate| candidate.def_id)
        })
    }

    pub(crate) fn function_err_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_err_types.get(&def_id).copied()
    }

    pub(crate) fn function_return_ty(&self, def_id: DefId) -> Option<TypeId> {
        self.function_return_types.get(&def_id).copied()
    }

    pub(crate) fn cursor_lifetime(&self) -> &'static str {
        self.cursor_lifetime.get()
    }

    pub(crate) fn replace_cursor_lifetime(&self, lifetime: &'static str) -> &'static str {
        self.cursor_lifetime.replace(lifetime)
    }

    pub(crate) fn current_generator_yield_ty(&self) -> Option<TypeId> {
        self.current_generator_yield_ty.get()
    }

    pub(crate) fn replace_current_generator_yield_ty(&self, ty: Option<TypeId>) -> Option<TypeId> {
        self.current_generator_yield_ty.replace(ty)
    }

    pub(crate) fn is_sync_generator_def(&self, def_id: DefId) -> bool {
        self.sync_generator_defs.contains(&def_id)
    }

    pub(crate) fn lazy_generator_callee(&self) -> Option<radix_hir::HirId> {
        self.lazy_generator_callee.get()
    }

    pub(crate) fn replace_lazy_generator_callee(
        &self,
        id: Option<radix_hir::HirId>,
    ) -> Option<radix_hir::HirId> {
        self.lazy_generator_callee.replace(id)
    }

    pub(crate) fn loop_binder_is_borrowed(&self, binding: DefId) -> bool {
        self.borrowed_loop_binders.borrow().contains(&binding)
    }

    /// Set or clear a loop's borrowed-binder marker, returning its previous
    /// state so nested emission can restore the surrounding scope.
    pub(crate) fn replace_loop_binder_borrowed(&self, binding: DefId, borrowed: bool) -> bool {
        let mut binders = self.borrowed_loop_binders.borrow_mut();
        let previous = binders.contains(&binding);
        if borrowed {
            binders.insert(binding);
        } else {
            binders.remove(&binding);
        }
        previous
    }

    pub(crate) fn current_async_stream_generator(&self) -> bool {
        self.current_async_stream_generator.get()
    }

    pub(crate) fn replace_current_async_stream_generator(&self, value: bool) -> bool {
        self.current_async_stream_generator.replace(value)
    }

    pub(crate) fn perge_routes(&self) -> &radix_codegen_shared::breakable::PergeRoutes {
        &self.perge_routes
    }

    pub(crate) fn current_self_def(&self) -> Option<DefId> {
        self.current_self_def.get()
    }

    pub(crate) fn replace_current_self_def(&self, def_id: Option<DefId>) -> Option<DefId> {
        self.current_self_def.replace(def_id)
    }

    pub(crate) fn current_self_receiver(&self) -> SelfReceiverForm {
        self.current_self_receiver.get()
    }

    pub(crate) fn replace_current_self_receiver(&self, form: SelfReceiverForm) -> SelfReceiverForm {
        self.current_self_receiver.replace(form)
    }

    pub(crate) fn current_self_return_borrowed(&self) -> bool {
        self.current_self_return_borrowed.get()
    }

    pub(crate) fn replace_current_self_return_borrowed(&self, borrowed: bool) -> bool {
        self.current_self_return_borrowed.replace(borrowed)
    }

    /// Open a null-check rebinding region for `def_id`.
    pub(crate) fn begin_narrow_shadow(&self, def_id: DefId) {
        self.narrow_shadows.borrow_mut().push(NarrowShadow {
            def_id,
            violated: false,
            used: false,
        });
    }

    /// Close the innermost null-check rebinding region.
    pub(crate) fn end_narrow_shadow(&self) -> NarrowShadowOutcome {
        let closed = self.narrow_shadows.borrow_mut().pop();
        closed.map_or(
            NarrowShadowOutcome {
                violated: true,
                used: false,
            },
            |shadow| NarrowShadowOutcome {
                violated: shadow.violated,
                used: shadow.used,
            },
        )
    }

    pub(crate) fn narrow_shadow_active(&self, def_id: DefId) -> bool {
        self.narrow_shadows
            .borrow()
            .iter()
            .any(|shadow| shadow.def_id == def_id)
    }

    /// Rebind `def_id` for the narrowed occurrences `uses` (a guard whose
    /// block continues past the rebinding).
    pub(crate) fn begin_guard_shadow(&self, def_id: DefId, uses: &[radix_hir::HirId]) {
        let mut map = self.guard_shadow_uses.borrow_mut();
        for id in uses {
            map.insert(*id, def_id);
        }
    }

    /// The binding a guard rebinding serves at occurrence `id`.
    pub(crate) fn guard_shadow_def(&self, id: radix_hir::HirId) -> Option<DefId> {
        self.guard_shadow_uses.borrow().get(&id).copied()
    }

    pub(crate) fn guard_shadow_banned(&self, def_id: DefId) -> bool {
        self.guard_shadow_banned.borrow().contains(&def_id)
    }

    /// Record a use at occurrence `id` that needs the original `Option`.
    pub(crate) fn note_guard_shadow_violation(&self, id: radix_hir::HirId) {
        if let Some(def_id) = self.guard_shadow_def(id) {
            self.guard_shadow_violations.borrow_mut().insert(def_id);
        }
    }

    /// Enter a function body. `true` when it is the outermost one (the body
    /// that owns guard rebindings and may re-emit itself).
    pub(crate) fn enter_body(&self) -> bool {
        let depth = self.body_depth.get();
        self.body_depth.set(depth + 1);
        depth == 0
    }

    /// Whether a function body is being emitted (guard rebindings need one to
    /// re-emit on a violation).
    pub(crate) fn in_body(&self) -> bool {
        self.body_depth.get() > 0
    }

    pub(crate) fn leave_body(&self) {
        self.body_depth.set(self.body_depth.get().saturating_sub(1));
    }

    /// Close an outermost body pass. Returns `true` when a guard rebinding
    /// was violated: those bindings are banned and the body must be emitted
    /// again. Otherwise the per-body state is cleared.
    pub(crate) fn finish_body_pass(&self) -> bool {
        let violated: Vec<DefId> = self.guard_shadow_violations.borrow_mut().drain().collect();
        self.guard_shadow_uses.borrow_mut().clear();
        if violated.is_empty() {
            self.guard_shadow_banned.borrow_mut().clear();
            return false;
        }
        self.guard_shadow_banned.borrow_mut().extend(violated);
        true
    }

    /// Record a narrowed read served by the rebinding of `def_id`.
    pub(crate) fn note_narrow_shadow_read(&self, def_id: DefId) {
        for shadow in self.narrow_shadows.borrow_mut().iter_mut() {
            if shadow.def_id == def_id {
                shadow.used = true;
            }
        }
    }

    /// Record a use of `def_id` that needs the original `Option` binding:
    /// every active region for it must fall back to the unwrap form.
    pub(crate) fn note_narrow_shadow_violation(&self, def_id: DefId) {
        if self.narrow_shadows.borrow().is_empty() {
            return;
        }
        for shadow in self.narrow_shadows.borrow_mut().iter_mut() {
            if shadow.def_id == def_id {
                shadow.violated = true;
            }
        }
    }

    /// A closure may outlive the rebinding it would capture: every active
    /// region falls back to the unwrap form.
    pub(crate) fn note_all_narrow_shadows_violated(&self) {
        for shadow in self.narrow_shadows.borrow_mut().iter_mut() {
            shadow.violated = true;
        }
        let guarded: Vec<DefId> = self.guard_shadow_uses.borrow().values().copied().collect();
        self.guard_shadow_violations.borrow_mut().extend(guarded);
    }

    /// Shared-cell storage of a captured binding, when sharing is observable.
    pub(crate) fn shared_capture(&self, def_id: DefId) -> Option<SharedCellKind> {
        if self.current_self_carrier.get() && self.self_alias_matches(def_id) {
            return Some(SharedCellKind::RefCell);
        }
        self.shared_captures.borrow().get(&def_id).copied()
    }

    /// Closure-private cell for a mut loop binder rebound inside the current
    /// value-closure nest, when the store must not touch the enclosing binder.
    pub(crate) fn closure_private_cell(&self, def_id: DefId) -> Option<SharedCellKind> {
        self.closure_private_cells
            .borrow()
            .iter()
            .rev()
            .find_map(|frame| frame.get(&def_id).copied())
    }

    /// Push a value-closure's private-cell frame for the duration of its body.
    pub(crate) fn push_closure_private_cells(&self, cells: FxHashMap<DefId, SharedCellKind>) {
        self.closure_private_cells.borrow_mut().push(cells);
    }

    /// Pop the innermost value-closure private-cell frame.
    pub(crate) fn pop_closure_private_cells(&self) {
        self.closure_private_cells.borrow_mut().pop();
    }

    /// Whether a binding is a member of a rebound alias class.
    pub(crate) fn is_rebound_alias_cell(&self, def_id: DefId) -> bool {
        self.rebound_alias_cells.contains(&def_id)
    }

    /// Give every rebound alias class member a shared `RefCell` carrier.
    pub(crate) fn install_rebound_alias_cells(&self) {
        let mut captures = self.shared_captures.borrow_mut();
        for member in &self.rebound_alias_cells {
            captures.entry(*member).or_insert(SharedCellKind::RefCell);
        }
    }

    /// The immutable-local initializers the range prover reads through
    /// (fusion receipts perf-2026-11-04, increment 1c).
    pub(crate) fn local_inits(&self) -> &crate::expr::LocalInits {
        &self.local_inits
    }

    /// A function item's payload by definition, for local callees.
    pub(crate) fn hir_function(&self, def: DefId) -> Option<&'a HirFunction> {
        #[cfg(test)]
        if self.linear_function_lookup.get() {
            return self.hir.items.iter().find_map(|item| {
                self.function_item_visits
                    .set(self.function_item_visits.get() + 1);
                if item.def_id == def {
                    if let HirItemKind::Function(function) = &item.kind {
                        return Some(&**function);
                    }
                }
                None
            });
        }
        self.hir_functions.get(&def).copied()
    }

    /// A function payload containing the declared generic parameter identity.
    pub(crate) fn function_for_type_param(&self, parameter: DefId) -> Option<&'a HirFunction> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Function(function)
                if function
                    .type_params
                    .iter()
                    .any(|param| param.def_id == parameter) =>
            {
                Some(&**function)
            }
            HirItemKind::Struct(strukt) => strukt.methods.iter().find_map(|method| {
                method
                    .func
                    .type_params
                    .iter()
                    .any(|param| param.def_id == parameter)
                    .then_some(&method.func)
            }),
            _ => None,
        })
    }

    /// The Rust identifier for an in-scope size const generic used as a value.
    /// Generic size names have Faber's read-only `int` type, so expression
    /// emission widens the target `usize` carrier before use.
    pub(crate) fn const_generic_size_value_name(
        &self,
        parameter: DefId,
        types: &TypeTable,
    ) -> Option<String> {
        let function = self.function_for_type_param(parameter)?;
        let generic = function.type_params.iter().find(|generic| {
            generic.def_id == parameter && generic.kind == GenericParamKind::Size
        })?;
        let mut signature_tys: Vec<_> = function.params.iter().map(|param| param.ty).collect();
        signature_tys.extend(function.ret_ty);
        crate::decl::emitted_size_params(self, &function.type_params, &signature_tys, types)
            .iter()
            .any(|emitted| emitted.def_id == generic.def_id)
            .then(|| self.resolve_def(parameter).to_owned())
    }

    /// Whether `def` names a function this module declares.
    pub(crate) fn is_local_function_def(&self, def: DefId) -> bool {
        self.local_function_defs.contains(&def)
    }

    /// Install or clear a read-region binding for `root`.
    pub(crate) fn set_read_region_binding(
        &self,
        root: DefId,
        flat: &str,
        dims: &[crate::expr::RegionDim],
        access: crate::expr::RegionAccess,
    ) {
        self.read_region_bindings
            .borrow_mut()
            .insert(root, (flat.to_owned(), dims.to_vec(), access));
    }

    pub(crate) fn clear_read_region_binding(&self, root: DefId) {
        self.read_region_bindings.borrow_mut().remove(&root);
    }

    /// The active binding for `root`, if any.
    pub(crate) fn read_region_binding(
        &self,
        root: DefId,
    ) -> Option<(
        String,
        Vec<crate::expr::RegionDim>,
        crate::expr::RegionAccess,
    )> {
        self.read_region_bindings.borrow().get(&root).cloned()
    }

    /// Point the call rewrite at the active plan's admitted callees.
    pub(crate) fn set_read_region_callees(&self, callees: &FxHashMap<DefId, usize>) {
        self.read_region_active_callees
            .borrow_mut()
            .extend(callees.iter().map(|(k, v)| (*k, *v)));
    }

    pub(crate) fn clear_read_region_callees(&self) {
        self.read_region_active_callees.borrow_mut().clear();
    }

    /// The admitted parameter position for a call to `def` in the active
    /// region, when any.
    pub(crate) fn read_region_callee_position(&self, def: DefId) -> Option<usize> {
        self.read_region_active_callees.borrow().get(&def).copied()
    }

    /// Queue (or return the existing name of) the fast variant of `def`.
    pub(crate) fn queue_read_region_variant(&self, def: DefId, position: usize) -> String {
        if let Some(name) = self
            .read_region_variant_names
            .borrow()
            .get(&(def, position))
        {
            return name.clone();
        }
        let base = self.hir_function(def).map_or_else(
            || format!("fn{def:?}"),
            |f| self.rust_ident(f.name).into_owned(),
        );
        let mut names = self.read_region_variant_names.borrow_mut();
        let mut index = 0usize;
        let name = loop {
            index += 1;
            let candidate = format!("{base}__faber_region{index}");
            if !names.values().any(|issued| *issued == candidate) {
                break candidate;
            }
        };
        names.insert((def, position), name.clone());
        self.read_region_variants
            .borrow_mut()
            .push((def, position, name.clone()));
        name
    }

    /// Take one queued fast variant, if any remain.
    pub(crate) fn pop_read_region_variant(&self) -> Option<(DefId, usize, String)> {
        self.read_region_variants.borrow_mut().pop()
    }

    /// Mark the next expression as a call's callee (see `callee_position`).
    pub(crate) fn set_callee_position(&self, value: bool) -> bool {
        self.callee_position.replace(value)
    }

    /// Consume the one-shot callee marker.
    pub(crate) fn take_callee_position(&self) -> bool {
        self.callee_position.replace(false)
    }

    pub(crate) fn binding_type(&self, def_id: DefId) -> Option<TypeId> {
        self.binding_types
            .borrow()
            .get(&self.emitted_binding_def(def_id))
            .copied()
    }

    pub(crate) fn binding_type_by_generated_name(&self, def_id: DefId) -> Option<TypeId> {
        let name = self.resolve_def(def_id);
        self.binding_types_by_name.borrow().get(name).copied()
    }

    /// Temporarily replace a binding's emitted type; returns the previous entry.
    ///
    /// A handled body that cannot fail leaves its catch binding typed `ignotum`,
    /// while Rust's `Err` slot still carries the enclosing error type. Emission
    /// installs that concrete type for the catch body and restores it afterwards.
    pub(crate) fn replace_binding_type(&self, def_id: DefId, ty: TypeId) -> Option<TypeId> {
        self.binding_types
            .borrow_mut()
            .insert(self.emitted_binding_def(def_id), ty)
    }

    /// Restore an entry replaced by [`Self::replace_binding_type`].
    pub(crate) fn restore_binding_type(&self, def_id: DefId, ty: Option<TypeId>) {
        let key = self.emitted_binding_def(def_id);
        let mut bindings = self.binding_types.borrow_mut();
        match ty {
            Some(ty) => {
                bindings.insert(key, ty);
            }
            None => {
                bindings.remove(&key);
            }
        }
    }

    /// True when the binding is a `de`/`in` parameter emitted as Rust `&T`/`&mut T`.
    pub(crate) fn binding_is_borrowed_param(&self, def_id: DefId) -> bool {
        matches!(
            self.binding_param_mode(def_id),
            Some(HirParamMode::Ref | HirParamMode::Mut)
        )
    }

    /// The Faber parameter mode of a binding, when it is a function/method parameter.
    pub(crate) fn binding_param_mode(&self, def_id: DefId) -> Option<HirParamMode> {
        self.binding_param_modes
            .borrow()
            .get(&self.emitted_binding_def(def_id))
            .copied()
    }
}
