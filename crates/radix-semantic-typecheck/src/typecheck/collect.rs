//! Declaration metadata for HIR body checking and nullable-carrier completion.
//!
//! Reads resolved, lowered HIR without mutating it. Definition IDs, type handles,
//! and symbols must belong to the checker's resolver, type table, and optional
//! interner. The coordinator in `mod.rs` seeds imported aggregate/interface and
//! companion-signature rows before calling `collect_items` once for local HIR.
//! Collection is not an incremental update: maps may replace rows, while pending
//! clauses and auxiliary sets are retained rather than cleared.
//!
//! Builtins and local declarations populate callable, field, variant, generic,
//! availability, import-trust, and kernel metadata. Signatures expose call-site
//! carriers for async/generator results rather than body return channels. Nullable
//! field carriers and variant-parent mappings are also installed in the shared
//! type table. Only annotated constants enter the initial constant-type table;
//! unannotated constant types are left for body checking.
//!
//! After all local rows exist, collection folds eligible integer constants to a
//! fixed point for `axis` arguments and validates declared `implet` references and
//! method conformance via `contract_bound.rs`. These folds do not typecheck whole
//! initializers or run user calls. `item.rs` and `call.rs` consume the collected
//! tables under their local scopes and return/error contexts. After body checking
//! and HIR type finalization, `finalize_applied_nullable_fields` interns carriers
//! for the applied struct types then present, without repeating body analysis.
//!
//! Diagnostics accumulate without rolling back tables; populated rows are not a
//! success certificate. This module performs no file access or tool execution.
//! Malformed arena handles can panic in accessors; the integer pre-fold also
//! inherits the wrapping-store overflow limitation described on `collect_items`.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::passes::thread_independence::is_inlinable_kernel;

/// A struct contract with no fields, methods, or member-visibility overrides.
/// Builtin nominal receivers start from this; a builtin with field contracts
/// fills in `fields` only.
fn empty_struct_info() -> StructInfo {
    StructInfo {
        fields: FxHashMap::default(),
        methods: FxHashMap::default(),
        method_visibility: FxHashMap::default(),
    }
}

impl TypeChecker<'_> {
    /// Convert body result channels into the return and alternate exit seen by a call.
    ///
    /// `ret` and any `err` must be unwrapped body-channel types in this checker's
    /// type table; applying this twice would wrap an already wrapped result.
    /// Ordinary functions retain both inputs. Async functions return a
    /// `Promissum` or `PromissumFailable` and clear the call's alternate exit.
    /// Synchronous generators return a `Cursor` but keep their alternate exit.
    /// Async generators return an `AsyncCursor` with both channels inside it,
    /// using `numquam` for its error element when `err` is `None`.
    ///
    /// Interns the required carriers without emitting diagnostics or checking
    /// bodies. In the result, `None` means no separate call-time alternate exit,
    /// not necessarily that consuming the returned carrier cannot fail.
    pub fn callable_boundary_return(
        &mut self,
        ret: TypeId,
        err: Option<TypeId>,
        is_async: bool,
        is_generator: bool,
    ) -> (TypeId, Option<TypeId>) {
        if is_async && is_generator {
            let alternate = err.unwrap_or_else(|| self.types.primitive(Primitive::Never));
            return (self.types.async_cursor(ret, alternate), None);
        }

        let mut ret = ret;
        let mut err = err;
        if is_async {
            ret = if let Some(err_ty) = err.take() {
                self.types.promissum_failable(ret, err_ty)
            } else {
                self.types.promissum(ret)
            };
        }
        if is_generator {
            ret = self.types.cursor(ret);
        }
        (ret, err)
    }

    /// Preserve parameter order and call-boundary flags without checking defaults.
    ///
    /// `axis` becomes the owned semantic mode; its distinct call-site restrictions
    /// are retained separately by `record_axis_params` or the interface axis row.
    /// `optional` permits omission (for example, a default); `sponte` separately
    /// permits an optional value. Neither flag is inferred from the parameter's
    /// payload type. An empty iterator produces an empty signature parameter list.
    fn param_types<'b>(params: impl IntoIterator<Item = &'b HirParam>) -> Vec<ParamType> {
        params
            .into_iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: param_mode_from_hir(param.mode),
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect()
    }

    /// Record an axis-marker bitmap aligned with `func.params` under its definition.
    ///
    /// Axis is not a semantic access mode, so signatures alone cannot preserve it.
    /// Even a zero-parameter function gets an empty row; existing rows are replaced.
    /// This does not validate the declared types or defaults of axis parameters.
    fn record_axis_params(&mut self, def_id: radix_hir::DefId, func: &HirFunction) {
        self.callables.axis_params.insert(
            def_id,
            func.params
                .iter()
                .map(|param| param.mode == radix_hir::HirParamMode::Axis)
                .collect(),
        );
    }

    /// Build a call-site signature for a lowered function or method without checking it.
    ///
    /// Parameter types and generic descriptors must already be lowered into this
    /// analysis's arenas. Preserves parameter order, access modes, optionality,
    /// `sponte`, and async/generator flags; wraps result channels using
    /// `callable_boundary_return`. A missing normal return annotation means
    /// `vacuum` here, not a fresh inference hole. `None` in the resulting `err`
    /// means there is no separate call-time alternate exit.
    ///
    /// May intern result carriers but neither records the signature in a lookup
    /// table nor validates bodies, defaults, generic bounds, or annotations.
    /// Axis-marker metadata must be recorded separately.
    pub fn function_signature(&mut self, func: &HirFunction) -> FuncSig {
        let params = Self::param_types(&func.params);
        let ret = func.ret_ty.unwrap_or_else(|| self.vacuum_type());
        let (ret, err) =
            self.callable_boundary_return(ret, func.err_ty, func.is_async, func.is_generator);
        let mut type_params = HirTypeParam::descriptors(&func.type_params);
        if let Some(interner) = self.interner {
            for (descriptor, param) in type_params.iter_mut().zip(&func.type_params) {
                // Scoped policy domains (inline `[...]` lists and named `enum`s) keep
                // their authored literal spellings; only unrestricted defaults canonicalize
                // direction words.
                if param.domain.is_some() {
                    continue;
                }
                if let Some(radix_types::SemanticGenericParamDefault::PolicyName(member)) =
                    &mut descriptor.default
                {
                    let word = interner.resolve(*member);
                    if let Some(canonical) =
                        crate::lower::policy_domain::canonical_direction_policy_word(
                            word,
                            self.config.locale_pack,
                        )
                        && let Some(sym) = interner.lookup(canonical)
                    {
                        *member = sym;
                    }
                }
            }
        }
        FuncSig {
            type_params,
            params,
            ret,
            err,
            is_async: func.is_async,
            is_generator: func.is_generator,
            is_capturing: func.is_capturing,
            is_pure: func.is_pure,
            is_readonly: func.is_readonly,
            is_static: func.is_static,
        }
    }

    /// Register a lowered struct's fields, method signatures, and related metadata.
    ///
    /// `def_id`, `struct_item`, `annotations`, and `span` must describe the same
    /// declaration using this analysis's arenas. Replaces its `structs` row and
    /// records method identities, instance receivers, visibility overrides,
    /// availability gates, generic parameter names, instance-field count, JSON
    /// marking, and kernel roles. Missing method-visibility overrides mean public.
    /// An absent interner leaves spelling-based JSON/visibility/availability
    /// probes inactive.
    /// Fields keep their declared payload types: `sponte` makes a field optional,
    /// while a nonoptional field is required only if it has no initializer.
    /// Constant (`is_static`) fields remain in the field map; the separate
    /// instance count excludes them. Duplicate member names replace earlier rows;
    /// this helper is not the declaration-uniqueness check.
    ///
    /// Interns optional carriers even for unread fields. Queues the `implet`
    /// clause for validation after all local interfaces exist; it does not check
    /// conformance, field initializers, or method bodies itself. Call once per
    /// declaration: the pending clause list is appended, not deduplicated.
    ///
    /// # Panics
    ///
    /// Spelling-based annotation probes panic on out-of-range symbols in the
    /// supplied interner. In-range foreign symbols are not detected here.
    pub fn collect_struct(
        &mut self,
        def_id: DefId,
        annotations: &[radix_hir::HirAnnotation],
        struct_item: &HirStruct,
        span: radix_lexer::Span,
    ) {
        let mut fields = FxHashMap::default();
        let mut methods = FxHashMap::default();

        if self.annotations_contain_json(annotations) {
            self.nominals.json_structs.insert(def_id);
        }

        for field in &struct_item.fields {
            // Field access exposes `Option<T>` for a `sponte` field, while this
            // row retains the declared payload `T`. Intern the same carrier now
            // so read-only downstream consumers can find it even if no body ever
            // accesses the field; emission must not depend on such a read.
            if field.sponte {
                self.types.option(field.ty);
            }
            fields.insert(
                field.name,
                StructFieldInfo {
                    ty: field.ty,
                    optional: field.sponte,
                    required: !field.sponte && field.init.is_none(),
                    span: field.span,
                    modifier: field.modifier,
                    visibility: self.hir_member_visibility(&field.annotations),
                },
            );
        }

        let mut method_visibility = FxHashMap::default();
        for method in &struct_item.methods {
            let sig = self.function_signature(&method.func);
            self.record_axis_params(method.def_id, &method.func);
            methods.insert(method.func.name, sig);
            self.callables
                .method_defs
                .insert((def_id, method.func.name), method.def_id);
            if method.func.body.is_some() {
                self.callables.local_body_methods.insert(method.def_id);
            }
            self.record_method_availability(def_id, method.func.name, &method.annotations);
            if method.receiver != radix_hir::HirReceiver::None {
                self.callables
                    .instance_method_defs
                    .insert((def_id, method.func.name));
            }
            let visibility = self.hir_member_visibility(&method.annotations);
            if visibility != radix_syntax::MemberVisibility::Public {
                method_visibility.insert(method.func.name, visibility);
            }
            if method.func.is_kernel {
                self.callables.kernel_defs.insert(method.def_id);
                self.callables
                    .kernel_methods
                    .insert((def_id, method.func.name));
                if is_inlinable_kernel(&method.func) {
                    self.callables.inlinable_kernels.insert(method.def_id);
                }
            }
        }

        self.nominals.type_params_by_def.insert(
            def_id,
            struct_item
                .type_params
                .iter()
                .map(|param| param.name)
                .collect(),
        );
        self.nominals.instance_field_counts.insert(
            def_id,
            struct_item
                .fields
                .iter()
                .filter(|field| !field.is_static())
                .count(),
        );
        // A concrete field walk unrolls in declaration source order, skipping
        // the static type-level constants. Order is for determinism only.
        self.nominals.struct_field_order.insert(
            def_id,
            struct_item
                .fields
                .iter()
                .filter(|field| !field.is_static())
                .map(|field| field.name)
                .collect(),
        );

        self.contracts
            .struct_implements
            .push((def_id, span, struct_item.implements.clone()));

        self.nominals.structs.insert(
            def_id,
            StructInfo {
                fields,
                methods,
                method_visibility,
            },
        );
    }

    /// Materialize nullable carriers for every observed applied struct instance.
    ///
    /// Declaration collection can only intern `Option<T>` for an optional
    /// generic field. Complete the shared type arena so downstream consumers can
    /// find the concrete carrier even if no expression accesses that field. The
    /// coordinator runs this after body checking and HIR type finalization, when
    /// local and imported applications have been discovered. Only direct
    /// `Applied(Struct, ...)` arena entries present at entry are selected, with
    /// fields from `structs` and owner parameters from `type_params_by_def`;
    /// missing struct rows add no carriers.
    ///
    /// Substitution may intern types, but newly created applications are not
    /// revisited in this invocation. This is a bounded snapshot pass, unlike the
    /// integer-constant fixed point in `collect_items`. It changes only type and
    /// inference state, not the declared field rows, and emits no diagnostics.
    ///
    /// # Panics
    ///
    /// Panics if an arena index cannot fit in `u32`, or if a collected field or
    /// applied base contains an out-of-range type handle.
    pub fn finalize_applied_nullable_fields(&mut self) {
        // Freeze the work list before substitution grows the arena. Iterating a
        // live type count could recursively discover an unbounded sequence of
        // generic applications from fields whose types reapply their own owner.
        let application_count = self.types.type_count();
        let applications = (0..application_count)
            .filter_map(|index| {
                let applied = TypeId(u32::try_from(index).expect("type table fits TypeId"));
                let Type::Applied(base, _) = self.types.get(applied) else {
                    return None;
                };
                let Type::Struct(def_id) = self.types.get(*base) else {
                    return None;
                };
                Some((applied, *def_id))
            })
            .collect::<Vec<_>>();

        for (applied, def_id) in applications {
            let optional_fields = self
                .nominals
                .structs
                .get(&def_id)
                .map(|info| {
                    info.fields
                        .values()
                        .filter(|field| field.optional)
                        .map(|field| field.ty)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            for field_ty in optional_fields {
                let payload = self.applied_field_type(applied, def_id, field_ty);
                self.types.option(payload);
            }
        }
    }

    /// Collect an interface's call-site method contracts and ordered type parameters.
    ///
    /// Interface parameters belong to the owner row, not each method signature's
    /// generic descriptors. Axis bitmaps, availability, and method spans accompany
    /// signatures so calls and conformance checks need not rediscover HIR details.
    /// Only the signature and span participate in conformance; axis/availability
    /// metadata is for call paths that explicitly consult it. Method-name maps
    /// replace duplicate names rather than diagnosing them. Role recognition is
    /// a separate step after this row has been installed.
    fn collect_interface(&mut self, def_id: DefId, interface_item: &radix_hir::HirInterface) {
        let mut methods = FxHashMap::default();

        for method in &interface_item.methods {
            let params = Self::param_types(&method.params);
            let ret = method.ret_ty.unwrap_or_else(|| self.vacuum_type());
            let (ret, err) = self.callable_boundary_return(
                ret,
                method.err_ty,
                method.posture.is_async(),
                method.posture.is_stream(),
            );
            methods.insert(
                method.name,
                InterfaceMethodInfo {
                    sig: FuncSig {
                        type_params: Vec::new(),
                        params,
                        ret,
                        err,
                        is_async: method.posture.is_async(),
                        is_generator: method.posture.is_stream(),
                        is_capturing: method.is_capturing,
                        is_pure: method.is_pure,
                        is_readonly: method.is_readonly,
                        is_static: method.is_static,
                    },
                    axis: method
                        .params
                        .iter()
                        .map(|param| param.mode == radix_hir::HirParamMode::Axis)
                        .collect(),
                    availability: method.availability.clone(),
                    span: method.span,
                },
            );
        }

        self.contracts.interfaces.insert(def_id, methods);
        let mut seen = FxHashSet::default();
        self.contracts.interface_sizes.insert(
            def_id,
            interface_item
                .sizes
                .iter()
                .map(|size| size.name)
                .filter(|name| seen.insert(*name))
                .collect(),
        );
        // Keep declaration order: contract arity uses this row's length, and
        // argument substitution zips these names with a contract reference's args.
        self.nominals.type_params_by_def.insert(
            def_id,
            interface_item
                .type_params
                .iter()
                .map(|param| param.name)
                .collect(),
        );
    }

    /// Install compiler-owned frame fields when the resolver supplies `scrinium`.
    ///
    /// Field symbols must follow the builtin frame catalog's order; the zip does
    /// not validate its length. Fields have synthetic spans and public visibility.
    /// A missing builtin is skipped; a missing status type falls back to `vacuum`.
    fn collect_builtin_scrinium(&mut self) {
        let Some(def_id) = self.resolver.builtin_scrinium_def_id() else {
            return;
        };
        let span = radix_lexer::Span::default();
        let text = self.types.primitive(Primitive::String);
        let ascii = self.types.primitive(Primitive::Ascii);
        let value = self.types.primitive(Primitive::Value);
        let number = self.types.primitive(Primitive::Int);
        let status_ty = crate::builtins::frame_types::status_type_id(self.types, self.resolver)
            .unwrap_or_else(|| self.vacuum_type());
        let nihil = self.types.primitive(Primitive::None);
        let text_nihil = self.types.intern(Type::Union(vec![text, nihil]));
        let value_nihil = self.types.intern(Type::Union(vec![value, nihil]));

        let mut fields = FxHashMap::default();
        let field_tys = [
            text,
            text_nihil,
            ascii,
            status_ty,
            value,
            number,
            text_nihil,
            value_nihil,
        ];
        let field_names = [
            "id",
            "parent_id",
            "call",
            "status",
            "data",
            "created_ms",
            "from",
            "trace",
        ];
        for ((name, ty), field_name) in self
            .resolver
            .builtin_scrinium_field_symbols()
            .iter()
            .zip(field_tys)
            .zip(field_names)
        {
            let sponte = crate::builtins::frame_types::scrinium_field_sponte(field_name);
            // Builtin nullable fields need the same pre-interned access carrier
            // as user fields, including ones that no body reads.
            if sponte {
                self.types.option(ty);
            }
            fields.insert(
                *name,
                StructFieldInfo {
                    ty,
                    optional: sponte,
                    required: !sponte,
                    span,
                    modifier: None,
                    visibility: radix_syntax::MemberVisibility::Public,
                },
            );
        }
        self.nominals.structs.insert(
            def_id,
            StructInfo {
                fields,
                ..empty_struct_info()
            },
        );
    }

    /// Install zero-payload status variants and parent mappings in both lookup tables.
    ///
    /// Empty field/name vectors mean nullary constructors, not unknown payloads.
    /// Does nothing if the resolver did not register the builtin enum.
    fn collect_builtin_status(&mut self) {
        let Some(def_id) = self.resolver.builtin_status_def_id() else {
            return;
        };
        for (variant_def, _name) in self.resolver.builtin_status_variants(def_id) {
            self.variants.variant_fields.insert(variant_def, Vec::new());
            self.variants
                .variant_field_names
                .insert(variant_def, Vec::new());
            self.variants.variant_parent.insert(variant_def, def_id);
            self.types.variant_parent.insert(variant_def, def_id);
        }
    }

    /// Register the builtin conversation's nominal row, if available.
    ///
    /// Its empty method map is intentional: specialized conversation checks,
    /// rather than ordinary struct method declarations, own its callable surface.
    fn collect_builtin_sermo(&mut self) {
        let Some(def_id) = self.resolver.builtin_sermo_def_id() else {
            return;
        };
        self.nominals.structs.insert(def_id, empty_struct_info());
    }

    /// Register an empty nominal row for the directional view selected by `lookup`.
    ///
    /// A missing resolver identity is skipped. Directional-view call checks own
    /// the builtin methods, so no signatures are added to this struct row.
    fn collect_builtin_directional_view(&mut self, lookup: fn(&Resolver) -> Option<DefId>) {
        let Some(def_id) = lookup(self.resolver) else {
            return;
        };
        self.nominals.structs.insert(def_id, empty_struct_info());
    }

    /// Register the builtin format value's required template and parameter fields.
    ///
    /// Both field symbols must be present before any row is installed. The
    /// template is `textus`, parameters are an array of `valor`, and synthetic
    /// fields have public visibility and default spans. A missing builtin or
    /// either missing field symbol leaves the struct lookup table unchanged.
    fn collect_builtin_forma(&mut self) {
        let Some(def_id) = self.resolver.builtin_forma_def_id() else {
            return;
        };

        let text = self.types.primitive(Primitive::String);
        let value = self.types.primitive(Primitive::Value);
        let params_ty = self.types.array(value);
        let span = radix_lexer::Span::default();

        let mut fields = FxHashMap::default();
        if let (Some(template), Some(params)) = (
            self.resolver.builtin_forma_template_field(),
            self.resolver.builtin_forma_params_field(),
        ) {
            fields.insert(
                template,
                StructFieldInfo {
                    ty: text,
                    optional: false,
                    required: true,
                    span,
                    modifier: None,
                    visibility: radix_syntax::MemberVisibility::Public,
                },
            );
            fields.insert(
                params,
                StructFieldInfo {
                    ty: params_ty,
                    optional: false,
                    required: true,
                    span,
                    modifier: None,
                    visibility: radix_syntax::MemberVisibility::Public,
                },
            );
        }

        if !fields.is_empty() {
            self.nominals.structs.insert(
                def_id,
                StructInfo {
                    fields,
                    ..empty_struct_info()
                },
            );
        }
    }

    /// Collect constructor payloads and parent identities for every enum variant.
    ///
    /// Resolver-provided common fields precede variant-local fields in both the
    /// type and name vectors; call/constructor checking relies on that alignment.
    /// Parent mappings are copied to the shared type table, and owner generic
    /// names retain declaration order for later substitution. Bodies and defaults
    /// are not inspected.
    fn collect_enum(&mut self, enum_item: &radix_hir::HirEnum, enum_def: DefId) {
        let commune = self.resolver.commune_fields(enum_def);
        for variant in &enum_item.variants {
            let mut fields: Vec<TypeId> = commune.iter().map(|field| field.ty).collect();
            fields.extend(variant.fields.iter().map(|f| f.ty));
            let mut field_names: Vec<Symbol> = commune.iter().map(|field| field.name).collect();
            field_names.extend(variant.fields.iter().map(|f| f.name));
            self.variants.variant_fields.insert(variant.def_id, fields);
            self.variants
                .variant_field_names
                .insert(variant.def_id, field_names);
            self.variants
                .variant_parent
                .insert(variant.def_id, enum_def);
            self.types.variant_parent.insert(variant.def_id, enum_def);
        }
        self.nominals.type_params_by_def.insert(
            enum_def,
            enum_item
                .type_params
                .iter()
                .map(|param| param.name)
                .collect(),
        );
    }

    /// Populate local declaration metadata before any expression body is checked.
    ///
    /// The resolver and type table must match this resolved HIR. The coordinator
    /// must first seed imported structs, variants, interfaces, and any companion
    /// signatures; this method adds builtins and locals without clearing them.
    /// Call once per module on a fresh checker rather than using it as an
    /// incremental update: pending clauses and auxiliary sets are retained.
    ///
    /// After collecting all declarations, folds eligible immutable integer
    /// constants for axis use, then kind/arity-checks `implet` clauses and checks
    /// method conformance. Errors append to the checker's diagnostic buffer and
    /// collection continues with partial metadata. It may intern types and update
    /// shared variant-parent/contract-role tables, but does not mutate `hir` or
    /// validate initializer expressions, function bodies, or method bodies.
    ///
    /// An absent constant-type entry can mean an unannotated declaration, not
    /// failed analysis. An absent integer-value entry can mean an unsupported
    /// initializer, a cycle, or an ineligible/noninteger store; it is not zero.
    /// Integer pre-folding can populate a value before later initializer checking
    /// reports errors, so presence in the value map is not proof of validity.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range type/symbol handles inspected by collection. With
    /// overflow checks enabled, `stored_const_int` can also panic when shaping
    /// a wrapping store whose `i128` intermediate overflows; that limitation is
    /// not converted into a semantic diagnostic here.
    pub fn collect_items(&mut self, hir: &HirModule) {
        self.collect_builtin_scrinium();
        self.collect_builtin_status();
        self.collect_builtin_sermo();
        self.collect_builtin_directional_view(crate::scope::Resolver::builtin_meus_def_id);
        self.collect_builtin_directional_view(crate::scope::Resolver::builtin_tuus_def_id);
        self.collect_builtin_forma();

        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) => {
                    let sig = self.function_signature(func);
                    self.record_axis_params(item.def_id, func);
                    let space_defs: FxHashMap<DefId, Symbol> = func
                        .type_params
                        .iter()
                        .filter(|param| self.resolver.is_space_witness_param(param.def_id))
                        .map(|param| (param.def_id, param.name))
                        .collect();
                    if !space_defs.is_empty() {
                        self.callables
                            .space_witness_params
                            .insert(item.def_id, space_defs);
                    }
                    let point_names: Vec<Symbol> = func
                        .type_params
                        .iter()
                        .filter(|param| self.resolver.is_point_type_param(param.def_id))
                        .map(|param| param.name)
                        .collect();
                    if !point_names.is_empty() {
                        self.callables
                            .point_witness_params
                            .insert(item.def_id, point_names);
                    }
                    self.callables.functions.insert(item.def_id, sig);
                    if func.body.is_some() {
                        self.callables.local_body_functions.insert(item.def_id);
                    }
                    self.record_function_availability(item.def_id, &item.annotations);
                    if func.is_kernel {
                        self.callables.kernel_defs.insert(item.def_id);
                        if is_inlinable_kernel(func) {
                            self.callables.inlinable_kernels.insert(item.def_id);
                        }
                    }
                }
                HirItemKind::Import(import) if import.target.is_some() => {
                    self.collect_target_import(import, item.span);
                }
                HirItemKind::Import(import) => {
                    // Selective imports are caller-owned value locals with
                    // interface-supplied types, not namespace receivers. Keeping
                    // them out of `import_receivers` lets their actual function
                    // or constant types govern call and use sites.
                    if import.selective {
                        self.record_ordering_contract_bindings(import);
                    } else {
                        for import_item in &import.items {
                            self.imports.import_receivers.insert(import_item.def_id);
                            if self.interner.is_some_and(|interner| {
                                matches!(
                                    interner.resolve(import.path),
                                    "norma:tensor" | "faber:tensor"
                                )
                            }) {
                                self.imports.tensor_namespaces.insert(import_item.def_id);
                            }
                        }
                    }
                }
                HirItemKind::Struct(struct_item) => {
                    self.collect_struct(item.def_id, &item.annotations, struct_item, item.span);
                }
                HirItemKind::Interface(interface_item) => {
                    self.collect_interface(item.def_id, interface_item);
                    self.register_local_contract_role(
                        item.def_id,
                        &item.annotations,
                        interface_item,
                        item.span,
                    );
                }
                HirItemKind::Enum(enum_item) => self.collect_enum(enum_item, item.def_id),
                HirItemKind::Constant(const_item) => {
                    if let Some(ty) = const_item.ty {
                        self.const_values.consts.insert(item.def_id, ty);
                    }
                }
                HirItemKind::TypeAlias(alias) => {
                    self.nominals.alias_type_params.insert(
                        item.def_id,
                        alias.type_params.iter().map(|param| param.name).collect(),
                    );
                }
                HirItemKind::Schema(_) | HirItemKind::Space(_) => {
                    // Schema and space declarations contribute metadata during
                    // resolution, not callable or value rows here.
                }
            }
        }

        // Named module constants supply store facts and `axis` arguments before the later
        // `statica` pass folds their values. Iterate to a fixed point so forward
        // references and chains work regardless of declaration order. Record the
        // stored value, not the raw initializer: width and cell policies apply
        // at the declared cell. Each productive scan adds at least one previously
        // absent definition, so this loop terminates even when cyclic or
        // unsupported initializers never acquire values.
        loop {
            let mut progressed = false;
            for item in &hir.items {
                // Only a legal module constant (`const ... = ...`) qualifies;
                // a top-level `var` or arrow binding is rejected elsewhere.
                let HirItemKind::Constant(const_item) = &item.kind else {
                    continue;
                };
                if const_item.statica.is_none() || const_item.mutable {
                    continue;
                }
                if !self
                    .const_values
                    .const_float_values
                    .contains_key(&item.def_id)
                    && let Some(value) = self.stored_const_float(const_item.ty, &const_item.value)
                {
                    self.const_values
                        .const_float_values
                        .insert(item.def_id, value);
                    progressed = true;
                }
                if !self
                    .const_values
                    .float_store_int_values
                    .contains_key(&item.def_id)
                    && let Some(value) =
                        self.float_store_integer_value(const_item.ty, &const_item.value)
                {
                    self.const_values
                        .float_store_int_values
                        .insert(item.def_id, value);
                    progressed = true;
                }
                if !self
                    .const_values
                    .const_bool_values
                    .contains_key(&item.def_id)
                {
                    let bool_val = match &const_item.value.kind {
                        HirExpressionKind::Literal(HirLiteral::Bool(b)) => Some(*b),
                        HirExpressionKind::Unary(radix_hir::HirUnOp::Not, inner) => {
                            if let HirExpressionKind::Literal(HirLiteral::Bool(b)) = &inner.kind {
                                Some(!*b)
                            } else if let HirExpressionKind::Path(target) = &inner.kind {
                                self.const_values.const_bool_values.get(target).map(|b| !*b)
                            } else {
                                None
                            }
                        }
                        HirExpressionKind::Path(target) => {
                            self.const_values.const_bool_values.get(target).copied()
                        }
                        _ => None,
                    };
                    if let Some(value) = bool_val {
                        self.const_values
                            .const_bool_values
                            .insert(item.def_id, value);
                        progressed = true;
                    }
                }
                if !self
                    .const_values
                    .const_text_values
                    .contains_key(&item.def_id)
                {
                    let text_val = match &const_item.value.kind {
                        HirExpressionKind::Literal(
                            HirLiteral::String(sym) | HirLiteral::Ascii(sym),
                        ) => Some(*sym),
                        HirExpressionKind::Path(target) => {
                            self.const_values.const_text_values.get(target).copied()
                        }
                        _ => None,
                    };
                    if let Some(value) = text_val {
                        self.const_values
                            .const_text_values
                            .insert(item.def_id, value);
                        progressed = true;
                    }
                }
                if self
                    .const_values
                    .const_int_values
                    .contains_key(&item.def_id)
                {
                    continue;
                }
                let value = super::integer_range::const_int_value_resolved(
                    &const_item.value,
                    &self.const_values.const_int_values,
                );
                if let Some(value) = value
                    && let Some(stored) = self.stored_const_int(const_item.ty, value)
                {
                    self.const_values
                        .const_int_values
                        .insert(item.def_id, stored);
                    self.const_values.module_const_ints.insert(item.def_id);
                    if const_item.statica.as_ref().is_some_and(|s| s.size_decl)
                        && let Ok(value) = u64::try_from(stored)
                    {
                        self.const_values
                            .static_size_values
                            .insert(item.def_id, value);
                    }
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }

        // Contract kind checks run after every local genus and implendum is
        // collected so they are declaration-order independent.
        self.resolve_struct_implements();
    }

    /// Record the `@ nondum` gates of a local free function so its uses can be
    /// refused. A function without the annotation records nothing.
    fn record_function_availability(
        &mut self,
        def_id: DefId,
        annotations: &[radix_hir::HirAnnotation],
    ) {
        if let Some(gates) = self.nondum_gates(annotations) {
            self.callables.unavailable_functions.insert(def_id, gates);
        }
    }

    /// Record the `@ nondum` gates of a local `genus` method so its calls can
    /// be refused. A method without the annotation records nothing.
    fn record_method_availability(
        &mut self,
        owner: DefId,
        name: Symbol,
        annotations: &[radix_hir::HirAnnotation],
    ) {
        if let Some(gates) = self.nondum_gates(annotations) {
            self.callables
                .unavailable_methods
                .insert((owner, name), gates);
        }
    }

    /// Parse portable `@ nondum` availability gates, if any can be read.
    ///
    /// Returns `None` without an interner or without any recognized annotations;
    /// unrecognized annotations are ignored rather than diagnosed here. A present
    /// vector carries the converted gates for later use-site checks.
    fn nondum_gates(
        &self,
        annotations: &[radix_hir::HirAnnotation],
    ) -> Option<Vec<crate::file_interface::InterfaceUnavailable>> {
        let interner = self.interner?;
        let availability: Vec<radix_hir::HirAvailability> = annotations
            .iter()
            .filter_map(|annotation| crate::try_parse_nondum_annotation(annotation, interner))
            .collect();
        (!availability.is_empty()).then(|| {
            crate::file_interface::InterfaceUnavailable::from_availability(&availability, interner)
        })
    }

    /// Validate pending `implet` references and record declared nominal membership.
    ///
    /// Requires all local/imported struct and interface rows to exist. Each bad
    /// kind or arity emits a diagnostic and is excluded. Valid references populate
    /// both the identity-only and argument-bearing maps; method conformance
    /// errors are reported but do not remove a declaration from those maps.
    /// Membership is declared, not inherited or inferred from matching methods.
    /// The pending clause list is restored, so this helper is not a draining API.
    fn resolve_struct_implements(&mut self) {
        let declared = std::mem::take(&mut self.contracts.struct_implements);
        for (def_id, span, implements) in &declared {
            let contracts: Vec<radix_types::ContractRef> = implements
                .iter()
                .filter(|contract| self.validate_contract_ref(contract, *span))
                .cloned()
                .collect();
            self.contracts.implemented_interfaces.insert(
                *def_id,
                contracts.iter().map(|contract| contract.contract).collect(),
            );
            self.check_impled_conformance(*def_id, *span, &contracts);
            self.contracts
                .implemented_contracts
                .insert(*def_id, contracts);
        }
        self.contracts.struct_implements = declared;
    }
}

impl TypeChecker<'_> {
    /// Mark every binding of a target-native import as a trusted namespace receiver.
    ///
    /// The caller supplies an import with a target. Its bindings enter both the
    /// namespace and trust sets before target checking, allowing later interop
    /// checks to admit unchecked member use. A conflicting build target appends
    /// the import-target diagnostic without undoing those entries.
    /// Common checking and FHIR analysis defer target binding; without an
    /// interner, the mismatch check is also skipped. Authored-form emission
    /// (`HirFhir`, `HirFaber`) keeps the import's target word, so the mismatch
    /// check is skipped there too. No imported module is loaded
    /// or executed here; `import_target.rs` owns target-spelling comparison.
    fn collect_target_import(&mut self, import: &radix_hir::HirImport, span: radix_lexer::Span) {
        for import_item in &import.items {
            self.imports.import_receivers.insert(import_item.def_id);
            self.imports.trusted_imports.insert(import_item.def_id);
        }
        // Neither common checking nor artifact production selects a build target, and
        // authored-form emission keeps the import's target word instead of binding it.
        if !self.config.check_backend
            || matches!(
                self.config.target,
                radix_target::Target::HirFhir | radix_target::Target::HirFaber
            )
        {
            return;
        }
        let Some(interner) = self.interner else {
            return;
        };
        if let Some(error) =
            crate::passes::import_target::mismatch(import, span, interner, self.config.target)
        {
            self.errors.push(error);
        }
    }
}
