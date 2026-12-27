use super::*;

impl<'a> RustCodegen<'a> {
    pub(crate) fn test_ignore_reason(&self, func: &HirFunction) -> Option<String> {
        let test = func.test.as_ref()?;
        if let Some(reason) = self.selection_ignore_reason(
            test,
            &self.test_selection.query,
            self.test_selection.has_solum_tests,
        ) {
            return Some(reason);
        }
        self.source_ignore_reason(test)
    }

    pub(super) fn selection_ignore_reason(
        &self,
        test: &HirTestMetadata,
        query: &TestSelection,
        has_solum_tests: bool,
    ) -> Option<String> {
        if has_solum_tests
            && !test
                .modifiers
                .iter()
                .any(|modifier| matches!(modifier, HirTestModifier::Only))
        {
            return Some("faber: not selected by solum".to_owned());
        }

        if let Some(name) = query.name.as_deref()
            && self.resolve_symbol(test.name) != name
        {
            return Some(format!("faber: not selected by name {name}"));
        }

        if let Some(suite) = query.suite.as_deref()
            && self.test_suite_path(test) != suite
        {
            return Some(format!("faber: not selected by suite {suite}"));
        }

        if let Some(tag) = query.tag.as_deref()
            && !self.test_has_tag(test, tag)
        {
            return Some(format!("faber: not selected by tag {tag}"));
        }

        None
    }

    pub(super) fn source_ignore_reason(&self, test: &HirTestMetadata) -> Option<String> {
        for modifier in &test.modifiers {
            match modifier {
                HirTestModifier::Skip(reason) => {
                    return Some(format!("faber: omitte - {}", self.resolve_symbol(*reason)));
                }
                HirTestModifier::Future(reason) => {
                    return Some(format!("faber: futurum - {}", self.resolve_symbol(*reason)));
                }
                _ => {}
            }
        }
        None
    }

    pub(super) fn test_suite_path(&self, test: &HirTestMetadata) -> String {
        test.suite_path
            .iter()
            .map(|sym| self.resolve_symbol(*sym))
            .collect::<Vec<_>>()
            .join("/")
    }

    pub(super) fn test_has_tag(&self, test: &HirTestMetadata, tag: &str) -> bool {
        test.modifiers
            .iter()
            .any(|modifier| matches!(modifier, HirTestModifier::Tag(value) if self.resolve_symbol(*value) == tag))
    }

    pub(super) fn generate_item(
        &self,
        item: &HirItem,
        types: &TypeTable,
        writer: &mut CodeWriter,
        cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
        cli_args_type_prefix: &str,
        module_mode: bool,
    ) -> Result<(), CodegenError> {
        // Functions and methods start their own scope in `decl`; every other
        // item (field initialisers, constants) gets one here.
        let previous = self.begin_temp_scope(self.item_temp_scope(item));
        let result = self.generate_item_kind(
            item,
            types,
            writer,
            cli_program,
            cli_args_type_prefix,
            module_mode,
        );
        self.end_temp_scope(previous);
        result
    }

    pub(super) fn generate_item_kind(
        &self,
        item: &HirItem,
        types: &TypeTable,
        writer: &mut CodeWriter,
        cli_program: Option<&radix_codegen_shared::cli_ir::CliProgram>,
        cli_args_type_prefix: &str,
        module_mode: bool,
    ) -> Result<(), CodegenError> {
        match &item.kind {
            HirItemKind::Space(_) => {}
            HirItemKind::Function(func) => {
                if func.field_walk_template || self.should_elide_library_decl(item.def_id) {
                    return Ok(());
                }
                if let Some(command) = cli_program.and_then(|program| {
                    program.commands.iter().find(|command| {
                        command.module_path.is_none() && command.function_symbol == func.name
                    })
                }) {
                    let args_type = format!(
                        "{cli_args_type_prefix}{}",
                        crate::cli::command_args_struct_name(command)
                    );
                    crate::decl::generate_function_with_cli_args_type(
                        self,
                        item.def_id,
                        func,
                        types,
                        writer,
                        Some(&args_type),
                    )?;
                } else if module_mode {
                    crate::decl::generate_module_function(self, item.def_id, func, types, writer)?;
                } else {
                    crate::decl::generate_function(self, item.def_id, func, types, writer)?;
                }
            }
            HirItemKind::Struct(s) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                if !self.should_elide_frame_builtin(item.def_id) {
                    crate::decl::generate_struct(self, item.def_id, s, types, writer)?;
                }
            }
            HirItemKind::Enum(e) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                if !self.should_elide_frame_builtin(item.def_id) {
                    crate::decl::generate_enum(self, e, types, writer)?;
                }
            }
            HirItemKind::Interface(i) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                if !self.should_elide_runtime_interface_decl(item.def_id) {
                    crate::decl::generate_trait(self, item.def_id, i, types, writer)?;
                }
            }
            HirItemKind::TypeAlias(a) => {
                if self.imported_namespace_type_path(item.def_id).is_some() {
                    return Ok(());
                }
                crate::decl::generate_type_alias(self, a, types, writer)?;
            }
            HirItemKind::Constant(c) => {
                crate::decl::generate_const(self, item.def_id, c, types, writer)?;
            }
            HirItemKind::Import(import) => {
                if let Some(target) = import.target {
                    return Err(CodegenError {
                        message: format!(
                            "Rust target-native import `{}` from `{}` is deferred",
                            self.resolve_symbol(target),
                            self.resolve_symbol(import.path)
                        ),
                        args: vec![
                            radix_diagnostics::DiagnosticArg::new(
                                "issue",
                                "rust_target_import_deferred",
                            ),
                            radix_diagnostics::DiagnosticArg::new(
                                "specifier",
                                self.resolve_symbol(import.path),
                            ),
                        ],
                    });
                }
                // EOT-2W: selective bindings lower to ordinary imported-value
                // `use` lines in the prelude. Fail closed when no Rust module
                // path can represent the import — a binding must never be
                // silently dropped from the output.
                if import.selective
                    && selective_use_path(self.resolve_symbol(import.path)).is_none()
                {
                    return Err(CodegenError {
                        message: format!(
                            "selective import `{}` has no Rust module path",
                            self.resolve_symbol(import.path)
                        ),
                        args: vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "rust_selective_import_unresolved",
                        )],
                    });
                }
                // Handled in prelude or use statements
            }
            HirItemKind::Schema(_) => {
                // Schema decls are type-level relational metadata with no
                // runtime representation; they never emit a Rust type.
            }
        }
        Ok(())
    }

    /// Library-backed interfaces whose Rust declarations are elided in favor of
    /// a concrete runtime type.
    pub(super) fn collect_runtime_interfaces(
        &self,
        hir: &HirModule,
    ) -> FxHashMap<DefId, RuntimeInterfaceInfo> {
        let mut interfaces = FxHashMap::default();

        for item in &hir.items {
            let HirItemKind::Interface(_) = &item.kind else {
                continue;
            };

            let Some(info) = self.library_runtime_interface_info(item.def_id) else {
                continue;
            };

            interfaces.insert(item.def_id, info);
        }

        interfaces
    }

    pub(super) fn library_runtime_interface_info(
        &self,
        def_id: DefId,
    ) -> Option<RuntimeInterfaceInfo> {
        let item = self.libraries.items.get(&def_id)?;
        if item.kind != LibraryItemKind::Interface || !item.elide_rust_decl {
            return None;
        }

        Some(RuntimeInterfaceInfo {
            rust_type: item.rust_runtime_type.clone(),
        })
    }

    /// The Rust spelling of the `block_on` the entry and route adapters call: the
    /// Tokio form when a library binding brings a Tokio runtime type, else the
    /// std form. Both live in the `faber` crate (`block_on_tokio` behind its
    /// `tokio` feature).
    pub(crate) fn block_on_spelling(&self) -> String {
        runtime_helper(if self.needs_tokio_block_on() {
            &GEN_BLOCK_ON_TOKIO
        } else {
            &GEN_BLOCK_ON
        })
    }

    pub(crate) fn needs_tokio_block_on(&self) -> bool {
        self.libraries
            .bindings
            .values()
            .any(|binding| binding.rust_runtime_module.is_some())
            || self
                .libraries
                .items
                .values()
                .any(|item| item.rust_runtime_type.is_some())
    }

    /// Precompute struct field metadata needed by Rust declaration and literal emission.
    ///
    /// WHY: Rust struct literals require all fields. Faber fields with `sponte` or genus
    /// defaults may be omitted at construction, so codegen must fill them explicitly.
    ///
    /// Union variant fields are registered under their variant `DefId` too:
    /// variant construction lowers to a constructor call whose field values are
    /// wrapped against this registry (`struct_field_stores_option`), so a
    /// `T ∪ nihil` variant field must emit `Some(…)`. Struct-literal
    /// emission (`HirExpressionKind::Struct`) and omitted-field filling read
    /// the same registry, keeping one storage-type policy across both shapes.
    /// Variant fields carry no `sponte`/default metadata.
    pub(super) fn collect_struct_fields(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<StructFieldInfo<'a>>> {
        let windowed_structs = self
            .types
            .map(|types| struct_defs_with_list_windows(hir, types))
            .unwrap_or_default();
        let mut fields = FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Struct(strukt) = &item.kind {
                fields.insert(
                    item.def_id,
                    strukt
                        .fields
                        .iter()
                        .filter(|field| !field.is_static())
                        .map(|field| StructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            sponte: field.sponte,
                            shared: windowed_structs.contains(&item.def_id)
                                && field.modifier == Some(radix_syntax::FieldModifier::Mut),
                            type_params: strukt
                                .type_params
                                .iter()
                                .map(|param| param.name)
                                .collect(),
                            init: field.init.as_ref().map(Cow::Borrowed),
                            annotations: &field.annotations,
                        })
                        .collect(),
                );
            }
            if let HirItemKind::Enum(enum_item) = &item.kind {
                for variant in &enum_item.variants {
                    let variant_fields = enum_item
                        .commune_fields
                        .iter()
                        .chain(variant.fields.iter())
                        .map(|field| StructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            sponte: false,
                            shared: false,
                            type_params: enum_item
                                .type_params
                                .iter()
                                .map(|param| param.name)
                                .collect(),
                            init: None,
                            annotations: &[],
                        })
                        .collect::<Vec<_>>();
                    if variant_fields.is_empty() {
                        continue;
                    }
                    fields.insert(variant.def_id, variant_fields);
                }
            }
        }
        fields
    }

    pub(super) fn collect_json_structs(&self, hir: &'a HirModule) -> FxHashSet<DefId> {
        hir.items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Struct(_)
                    if annotations_contain_family(&item.annotations, self, "json") =>
                {
                    Some(item.def_id)
                }
                _ => None,
            })
            .collect()
    }

    pub(crate) fn struct_field_value_key(
        &self,
        def_id: DefId,
        field: &StructFieldInfo<'a>,
    ) -> &str {
        if !self.json_structs.contains(&def_id) {
            return self.resolve_symbol(field.name);
        }
        field
            .annotations
            .iter()
            .find(|annotation| {
                annotations_contain_family(std::slice::from_ref(annotation), self, "json")
            })
            .and_then(json_annotation_nomen)
            .map_or_else(
                || self.resolve_symbol(field.name),
                |symbol| self.resolve_symbol(symbol),
            )
    }

    pub(super) fn collect_struct_creo_hooks(&self, hir: &'a HirModule) -> FxHashSet<DefId> {
        hir.items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Struct(strukt) = &item.kind else {
                    return None;
                };
                strukt
                    .methods
                    .iter()
                    .any(|method| {
                        self.resolve_symbol(method.func.name) == "creo"
                            && method.func.params.is_empty()
                            && method.func.body.is_some()
                    })
                    .then_some(item.def_id)
            })
            .collect()
    }

    pub(super) fn collect_function_params(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<FunctionParamInfo<'a>>> {
        let mut params = FxHashMap::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) => {
                    params.insert(item.def_id, function_param_info(func, Arc::from([])));
                }
                HirItemKind::Struct(strukt) => {
                    // A method's signature may name the genus's parameters;
                    // the receiver's type arguments bind them at a call.
                    let genus: Arc<[Symbol]> =
                        strukt.type_params.iter().map(|param| param.name).collect();
                    for method in &strukt.methods {
                        params.insert(
                            method.def_id,
                            function_param_info(&method.func, genus.clone()),
                        );
                    }
                }
                // Contract methods carry parameter modes for bound calls (D1.1).
                HirItemKind::Interface(interface) => {
                    for method in &interface.methods {
                        params.insert(
                            method.def_id,
                            method
                                .params
                                .iter()
                                .map(|param| param_info(param, &CallableGenerics::default()))
                                .collect(),
                        );
                    }
                }
                _ => {}
            }
        }
        params
    }

    pub(super) fn collect_type_alias_params(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, Vec<Symbol>> {
        let mut type_params = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::TypeAlias(alias) = &item.kind else {
                continue;
            };
            let names: Vec<Symbol> = HirTypeParam::typus_params(&alias.type_params)
                .map(|param| param.name)
                .collect();
            if !names.is_empty() {
                type_params.insert(item.def_id, names);
            }
        }
        type_params
    }

    pub(super) fn collect_function_err_types(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, TypeId> {
        let mut err_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if let Some(err_ty) = func.err_ty {
                err_types.insert(def_id, err_ty);
            }
        });
        err_types
    }

    pub(super) fn collect_function_return_types(
        &self,
        hir: &'a HirModule,
    ) -> FxHashMap<DefId, TypeId> {
        let mut return_types = FxHashMap::default();
        for_each_hir_function(hir, |def_id, func| {
            if let Some(ret_ty) = func.ret_ty {
                return_types.insert(def_id, ret_ty);
            }
        });
        return_types
    }

    pub(super) fn collect_option_param_defs(&self) -> FxHashSet<DefId> {
        self.function_params
            .values()
            .flat_map(|params| params.iter())
            .filter(|param| {
                param.optional && param.default.is_none() && param.default_literal.is_none()
            })
            .map(|param| param.def_id)
            .collect()
    }

    pub(super) fn collect_shared_fields(&self, hir: &HirModule) -> FxHashMap<DefId, Vec<Symbol>> {
        hir.items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Enum(enum_item) = &item.kind else {
                    return None;
                };
                if enum_item.commune_fields.is_empty() {
                    return None;
                }
                Some((
                    item.def_id,
                    enum_item
                        .commune_fields
                        .iter()
                        .map(|field| field.name)
                        .collect(),
                ))
            })
            .collect()
    }

    pub(super) fn collect_variant_info(&self, hir: &HirModule) -> FxHashMap<DefId, VariantInfo> {
        let mut info = FxHashMap::default();
        for item in &hir.items {
            let HirItemKind::Enum(enum_item) = &item.kind else {
                continue;
            };
            for variant in &enum_item.variants {
                let fields = enum_item
                    .commune_fields
                    .iter()
                    .chain(variant.fields.iter())
                    .collect::<Vec<_>>();
                info.insert(
                    variant.def_id,
                    VariantInfo {
                        enum_def: item.def_id,
                        variant_def: variant.def_id,
                        fields: fields.iter().map(|field| field.name).collect(),
                        field_types: fields.iter().map(|field| field.ty).collect(),
                    },
                );
            }
        }
        info
    }

    pub(super) fn collect_binding_facts(
        &self,
        hir: &HirModule,
        types: &TypeTable,
    ) -> (FxHashMap<DefId, TypeId>, FxHashMap<DefId, HirParamMode>) {
        struct BindingFactCollector<'a> {
            types: &'a TypeTable,
            variants: &'a FxHashMap<DefId, VariantInfo>,
            bindings: FxHashMap<DefId, TypeId>,
            param_modes: FxHashMap<DefId, HirParamMode>,
        }

        impl BindingFactCollector<'_> {
            fn pattern(&mut self, pattern: &radix_hir::HirPattern, ty: Option<TypeId>) {
                use radix_hir::HirPattern;
                match pattern {
                    HirPattern::Binding(def, _) => {
                        if let Some(ty) = ty {
                            self.bindings.insert(*def, ty);
                        }
                    }
                    HirPattern::Alias(def, _, inner) => {
                        if let Some(ty) = ty {
                            self.bindings.insert(*def, ty);
                        }
                        self.pattern(inner, ty);
                    }
                    HirPattern::Variant(def, fields) => {
                        if let Some(field_types) =
                            self.variants.get(def).map(|v| v.field_types.clone())
                        {
                            for (field, field_ty) in fields.iter().zip(field_types) {
                                self.pattern(field, Some(field_ty));
                            }
                        }
                    }
                    HirPattern::Or(alternatives) => {
                        for alternative in alternatives {
                            self.pattern(alternative, ty);
                        }
                    }
                    _ => {}
                }
            }
        }

        impl radix_hir::visit::HirVisitor for BindingFactCollector<'_> {
            fn visit_param(&mut self, param: &radix_hir::HirParam) {
                self.bindings.insert(param.def_id, param.ty);
                self.param_modes.insert(param.def_id, param.mode);
                // A closure written as a default carries its own params.
                if let Some(default) = &param.default {
                    self.visit_expr(default);
                }
            }

            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if let Some(ty) = local.ty {
                    self.bindings.insert(local.def_id, ty);
                }
                radix_hir::visit::walk_local(self, local);
            }

            fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
                if let Some(ty) = cape.binding_ty {
                    self.bindings.insert(cape.binding_def_id, ty);
                }
                radix_hir::visit::walk_cape(self, cape);
            }

            fn visit_expr(&mut self, expr: &HirExpression) {
                if let radix_hir::HirExpressionKind::Match { arms, .. } = &expr.kind {
                    for arm in arms {
                        for pattern in &arm.patterns {
                            self.pattern(pattern, None);
                        }
                    }
                }
                if let radix_hir::HirExpressionKind::CarriedReduce {
                    carry: (def_id, _),
                    state_ty: Some(state_ty),
                    ..
                } = &expr.kind
                {
                    self.bindings.insert(*def_id, *state_ty);
                }
                if let radix_hir::HirExpressionKind::For {
                    mode,
                    iter,
                    coordinates,
                    body,
                    binding: def_id,
                    binding_ty,
                    ..
                } = &expr.kind
                {
                    if let Some(binding_ty) = binding_ty {
                        let resolved_ty = if *mode == radix_hir::HirForMode::From
                            && let HirExpressionKind::Array(elements) = &iter.kind
                            && !elements.is_empty()
                            && elements.iter().all(|element| {
                                matches!(
                                    element,
                                    radix_hir::HirArrayElement::Expr(HirExpression {
                                        kind: HirExpressionKind::Literal(
                                            radix_hir::HirLiteral::String(_),
                                        ),
                                        ..
                                    })
                                )
                            })
                            && matches!(
                                crate::type_shape::type_from_id(*binding_ty, self.types),
                                Type::BoundedString { .. }
                            ) {
                            self.types.primitive(radix_types::Primitive::String)
                        } else {
                            *binding_ty
                        };
                        self.bindings.insert(*def_id, resolved_ty);
                    }
                    for (coordinate, _) in coordinates {
                        if let Some(ty) = binding_use_type(*coordinate, body) {
                            // A use in an optional store can inherit the destination's
                            // type, but coordinate carriers are always plain integers.
                            let ty = self.types.nullable_inner(ty).unwrap_or(ty);
                            self.bindings.insert(*coordinate, ty);
                        }
                    }
                }
                if let radix_hir::HirExpressionKind::Sort {
                    source,
                    binding: Some((def_id, _)),
                    ..
                } = &expr.kind
                    && let Some(source_ty) = source.ty
                {
                    let (_, payload) = self.types.peel_access_marker(source_ty);
                    let elem_ty = match crate::type_shape::type_from_id(payload, self.types) {
                        Type::Array(elem)
                        | Type::BoundedArray { element: elem, .. }
                        | Type::RangedArray { element: elem, .. } => Some(elem),
                        _ => None,
                    };
                    if let Some(elem_ty) = elem_ty {
                        self.bindings.insert(*def_id, elem_ty);
                    }
                }
                // NR-4 range products still need body-use refinement: unlike
                // the N=1 `Itera` node, `IteraRange` carries no checked binder
                // type field. Their default storage cursor is `numerus`.
                if let radix_hir::HirExpressionKind::ForRange { bindings, body, .. } = &expr.kind {
                    let number = self.types.primitive(radix_types::Primitive::Int);
                    for (def_id, _) in bindings {
                        let binder = binder_use_type(self.types, *def_id, body).unwrap_or(number);
                        self.bindings.insert(*def_id, binder);
                    }
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }

        let mut collector = BindingFactCollector {
            types,
            variants: &self.variant_info,
            bindings: FxHashMap::default(),
            param_modes: FxHashMap::default(),
        };
        radix_hir::visit::HirVisitor::visit_program(&mut collector, hir);
        (collector.bindings, collector.param_modes)
    }

    pub(crate) fn struct_field_info(
        &self,
        def_id: DefId,
        field: Symbol,
    ) -> Option<StructFieldInfo<'a>> {
        let mut info = self
            .struct_fields
            .get(&def_id)?
            .iter()
            .find(|info| info.name == field)
            .cloned()?;
        info.shared |= self.class_state.borrow().field_is_cell(def_id, field);
        Some(info)
    }

    /// Returns true when the Rust storage type for this field is `Option<_>`.
    ///
    /// Must stay aligned with `generate_struct` and `type_to_rust`: spontaneous
    /// non-nullable fields lower to `Option<T>`, and semantic `T ∪ nihil` fields
    /// lower to `Option<T>` when analysis represents them as `Option<T>`.
    pub(crate) fn struct_field_stores_option(
        &self,
        def_id: DefId,
        field: Symbol,
        types: &TypeTable,
    ) -> bool {
        self.struct_field_info(def_id, field).is_some_and(|info| {
            if info.sponte && !crate::type_shape::type_id_is_option(info.ty, types) {
                return true;
            }
            matches!(
                crate::type_shape::type_from_id(info.ty, types),
                Type::Option(_)
            )
        })
    }

    pub(crate) fn struct_instance_fields(&self, def_id: DefId) -> Vec<StructFieldInfo<'a>> {
        let mut fields = self.struct_fields.get(&def_id).cloned().unwrap_or_default();
        let class_state = self.class_state.borrow();
        for field in &mut fields {
            field.shared |= class_state.field_is_cell(def_id, field.name);
        }
        fields
    }

    pub(crate) fn class_state(&self) -> Ref<'_, crate::class_state::ClassState> {
        self.class_state.borrow()
    }

    pub(crate) fn carried_field_ty(&self, def_id: DefId, field_name: &str) -> Option<TypeId> {
        self.imported_struct_defaults
            .get(&def_id)?
            .iter()
            .find(|carried| carried.name == field_name)
            .map(|carried| carried.ty)
    }

    pub(crate) fn sorted_struct_omittable_entries(
        &self,
        def_id: DefId,
    ) -> Vec<OmittedStructField<'a>> {
        let carried = self.imported_struct_defaults.get(&def_id);
        let mut seen = FxHashSet::default();
        let mut entries = Vec::new();
        for field in self.struct_instance_fields(def_id) {
            let name = self.resolve_symbol(field.name);
            seen.insert(name.to_owned());
            let carried_match = carried.and_then(|list| list.iter().find(|c| c.name == name));
            let has_carried_default = carried_match.is_some_and(|c| c.sponte || c.init.is_some());
            if field.sponte || field.init.is_some() || has_carried_default {
                entries.push((
                    name.to_owned(),
                    OmittedStructField::Indexed {
                        info: field,
                        carried_init: carried_match.and_then(|c| c.init.clone()),
                    },
                ));
            }
        }
        if let Some(list) = carried {
            for item in list {
                if !seen.contains(&item.name) && (item.sponte || item.init.is_some()) {
                    entries.push((item.name.clone(), OmittedStructField::Extra(item.clone())));
                }
            }
        }
        entries.sort_by(|(a, _), (b, _)| a.cmp(b));
        entries.into_iter().map(|(_, entry)| entry).collect()
    }

    pub(crate) fn struct_has_creo_hook(&self, def_id: DefId) -> bool {
        self.struct_creo_hooks.contains(&def_id)
    }

    /// Whether `def_id` is the compiler-recognized sinking contract.
    pub(crate) fn is_sinking_contract(&self, def_id: DefId) -> bool {
        self.types
            .is_some_and(|types| types.sinking_contract == Some(def_id))
    }

    /// Whether a selective import binding names a compiler-supplied contract
    /// (ordering D1.4, sinking 0c4d3dc1).
    pub(crate) fn is_compiler_contract_binding(&self, def_id: DefId) -> bool {
        self.types.is_some_and(|types| {
            types.ordering_contract_bindings.contains(&def_id)
                || types.sinking_contract_bindings.contains(&def_id)
        })
    }

    /// Heritage trait-graph facts for this module.
    pub(crate) fn heritage(&self) -> &crate::heritage::HeritageGraph<'a> {
        &self.heritage
    }

    /// The local enum declaration for a definition, when one exists.
    pub(crate) fn enum_item(&self, def_id: DefId) -> Option<&'a HirEnum> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Enum(enum_item) if item.def_id == def_id => Some(enum_item),
            _ => None,
        })
    }

    /// Carried producer-side field types for an imported struct whose every
    /// field remapped faithfully into this unit's `TypeTable`.
    pub(crate) fn imported_struct_decl_fields(&self, def_id: DefId) -> Option<&[TypeId]> {
        match self.imported_nominals.get(&def_id) {
            Some(ImportedNominalDeclaration::Struct { fields }) => Some(fields.as_slice()),
            _ => None,
        }
    }

    /// Carried producer-side field types for an imported enum/union whose every
    /// commune and variant payload field remapped faithfully into this unit's `TypeTable`.
    pub(crate) fn imported_enum_decl_fields(&self, def_id: DefId) -> Option<&[TypeId]> {
        match self.imported_nominals.get(&def_id) {
            Some(ImportedNominalDeclaration::Enum { fields }) => Some(fields.as_slice()),
            _ => None,
        }
    }

    /// The claimed ∩ composed-trait names (canonical member set → name).
    pub(crate) fn composed_trait_registry(&self) -> &RefCell<FxHashMap<Vec<TypeId>, String>> {
        &self.composed_trait_names
    }

    /// The claimed sealed ∪ wrapper names (canonical member set → name).
    pub(crate) fn union_wrapper_registry(&self) -> &RefCell<FxHashMap<Vec<TypeId>, String>> {
        &self.union_wrapper_names
    }

    /// Claim a composed-trait name for an ∩ member set. The first claim wins
    /// (alias items claim before anonymous `__I_` synthesis), keeping one
    /// name per canonical shape.
    pub(crate) fn claim_composed_trait(&self, members: &[TypeId], name: &str) {
        let mut registry = self.composed_trait_names.borrow_mut();
        registry
            .entry(members.to_vec())
            .or_insert_with(|| name.to_owned());
    }

    /// The composed-trait name for an ∩ member set, claiming an anonymous
    /// `__I_…` name on first use.
    pub(crate) fn composed_trait_name_for(&self, members: &[TypeId], types: &TypeTable) -> String {
        if let Some(name) = self.composed_trait_names.borrow().get(members) {
            return name.clone();
        }
        let name = crate::heritage::anonymous_composed_trait_name(self, members, types);
        self.composed_trait_names
            .borrow_mut()
            .insert(members.to_vec(), name.clone());
        name
    }

    /// The sealed wrapper name for a nominal union, claiming `__U_…` on first
    /// use. All-primitive unions never claim (they stay on dynamic value).
    pub(crate) fn union_wrapper_name_for(&self, members: &[TypeId], types: &TypeTable) -> String {
        if let Some(name) = self.union_wrapper_names.borrow().get(members) {
            return name.clone();
        }
        let name = crate::heritage::union_wrapper_name(self, members, types);
        self.union_wrapper_names
            .borrow_mut()
            .insert(members.to_vec(), name.clone());
        name
    }

    /// Whether this `DefId` spells `self` right now (the active receiver).
    pub(crate) fn self_alias_matches(&self, def_id: DefId) -> bool {
        self.current_self_def.get() == Some(def_id)
    }

    /// Whether the active receiver is emitted through its shared carrier.
    pub(crate) fn current_self_carrier(&self) -> bool {
        self.current_self_carrier.get()
    }

    /// Open or close the receiver-carrier context; returns the previous value.
    pub(crate) fn replace_current_self_carrier(&self, value: bool) -> bool {
        self.current_self_carrier.replace(value)
    }

    /// The genus owning an instance-sharing method, unless the method is part
    /// of a contract surface (those stay fail-closed on the trait impl copy).
    pub(crate) fn instance_sharing_method_owner(&self, def_id: DefId) -> Option<DefId> {
        let (owner, name) = *self.instance_sharing_methods.get(&def_id)?;
        let contract_method = crate::heritage::contract_surface_names(self, owner)
            .is_some_and(|names| names.contains(self.resolve_symbol(name)));
        (!contract_method).then_some(owner)
    }

    /// The local interface item for a `DefId`, if this module declares it.
    pub(crate) fn hir_interface(&self, def_id: DefId) -> Option<&radix_hir::HirInterface> {
        self.hir.items.iter().find_map(|item| match &item.kind {
            HirItemKind::Interface(interface) if item.def_id == def_id => Some(interface),
            _ => None,
        })
    }

    /// The installed surface of an imported contract `DefId`, if a library
    /// import supplied it. `None` means this module knows no such surface.
    pub(crate) fn imported_interface_methods(&self, def_id: DefId) -> Option<&[Symbol]> {
        self.imported_interface_methods
            .get(&def_id)
            .map(Vec::as_slice)
    }
}
