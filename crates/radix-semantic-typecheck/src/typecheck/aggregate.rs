//! Context-sensitive typing for struct construction, closures, tuples, and array literals.
//!
//! `expr` dispatches lowered HIR here; `convert` also supplies object-field entries for nominal
//! construction. Inputs must use the same checker's HIR identities, resolver, type/index tables,
//! and interner. Handles must be in range and alias/substitution chains acyclic; invalid handles
//! can panic in arena lookup rather than produce a source diagnostic. Collection has populated
//! struct fields and generic parameter order, and lowering has resolved names. An expected type
//! is optional context, not evidence of compatibility.
//!
//! These routines check children in place, may insert store conversions through `store`, bind
//! inference variables, and intern synthesized types. Returned `TypeId`s belong to the checker's
//! table and may still contain inference variables. The enclosing expression dispatcher records
//! the aggregate node's type and checks its expected context; `finalize` later resolves holes.
//! Exact literal lengths can become bounded-list capacities: that type witness is not a promise
//! that the list's live length remains fixed after construction. Closure bodies are checked now,
//! but their deferred execution requires separate exit/await state and conservative range facts.
//!
//! This file owns struct copy sources and required-field accounting, not declaration collection,
//! generic application validation, general assignment compatibility, or target layout. Field,
//! tuple-position, element, and expression-body return stores share the policy in `store` rather
//! than implementing their own numeric narrowing or optional-slot rules here.
//!
//! Invalid source appends diagnostics and usually preserves a nominal or synthesized recovery
//! type; some refusals return `error_type` or stop before visiting children. Mutations are not
//! rolled back on diagnostics, and a returned type is not proof of successful analysis. Effects
//! are limited to HIR and checker state: no files are read or written and no tools are launched.
//! Subsequent semantic analyses consume typed HIR before source emission or HIR-to-MIR lowering.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

/// Context extracted from one list slot: element type, optional capacity index,
/// and optional ranged-list type. The last two entries are mutually exclusive;
/// both are `None` for a dynamic list. All handles belong to the checker's tables.
type ExpectedListShape = (TypeId, Option<radix_types::IndexId>, Option<TypeId>);

impl TypeChecker<'_> {
    /// Checks object-field entries against a collected struct and its applied arguments.
    ///
    /// `def_id` must identify the struct underlying `target`. `args` is its ordered argument
    /// list: type witnesses substitute type parameters, and size witnesses substitute shape
    /// parameters before checking field stores. An empty list supplies no explicit witnesses.
    /// Parameters and arguments are zipped here without independent arity/sort validation;
    /// callers in `convert` provide the coherent bare or applied target and construction span.
    /// This validates entries only and does not install the enclosing expression's type.
    ///
    /// Named values are checked in place with each field's optional-slot policy. A `Spread`
    /// key represents the lowered copy-with-changes source, not arbitrary object spreading;
    /// its presence suppresses missing-required-field checks even if the source is invalid.
    /// Computed key expressions are checked but refused. Unknown named fields are diagnosed
    /// without visiting their values; computed-key value slots are not visited either.
    ///
    /// # Diagnostics
    ///
    /// Appends errors for an unknown struct, invalid field keys, missing values or required
    /// fields, incompatible field stores, and incompatible copy sources. An unknown struct
    /// returns immediately without checking children. Other errors allow later entries to be
    /// checked; the caller retains responsibility for the enclosing expression's result type.
    pub fn check_struct_fields(
        &mut self,
        def_id: DefId,
        fields: &mut [HirObjectField],
        args: &[radix_types::AppliedArg],
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let Some(info) = self.nominals.structs.get(&def_id) else {
            self.error_id(
                SemanticErrorKind::TypeUndefined,
                radix_diagnostics::DiagnosticId::UnknownStruct,
                fields
                    .first()
                    .and_then(|field| field.value.as_ref().map(|expr| expr.span))
                    .unwrap_or(span),
            );
            return;
        };
        // Work on per-construction field types: substitution may introduce fresh witnesses,
        // while declaration metadata must remain reusable by later constructions.
        let field_types = info.fields.clone();
        self.validate_applied_policy_args(target, span);
        self.check_struct_construction_visibility(def_id, span);
        let field_types: FxHashMap<Symbol, StructFieldInfo> = {
            let mut vars = FxHashMap::default();
            let mut shape_vars = FxHashMap::default();
            let mut policy_vars = FxHashMap::default();
            if let Some(params) = self.nominals.type_params_by_def.get(&def_id) {
                for (param, arg) in params.iter().zip(args.iter()) {
                    match arg {
                        radix_types::AppliedArg::Type(witness) => {
                            vars.insert(*param, *witness);
                        }
                        radix_types::AppliedArg::Size(witness) => {
                            shape_vars.insert(*param, *witness);
                        }
                        radix_types::AppliedArg::Policy(policy) => {
                            policy_vars.insert(*param, self.resolve_policy(*policy));
                        }
                    }
                }
            }
            field_types
                .into_iter()
                .map(|(name, mut info)| {
                    info.ty = self.substitute_type_params_with_policies(
                        info.ty,
                        &mut vars,
                        Some(&mut shape_vars),
                        Some(&policy_vars),
                    );
                    (name, info)
                })
                .collect()
        };
        let mut supplied = FxHashSet::default();
        let mut has_source = false;

        for field in fields.iter_mut() {
            match &mut field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    let Some(field_info) = field_types.get(name).copied() else {
                        let error_span = field.value.as_ref().map_or(span, |expr| expr.span);
                        self.undefined_member(
                            radix_diagnostics::DiagnosticId::UnknownField,
                            error_span,
                        );
                        continue;
                    };
                    // Count a known name even when its value is missing or ill-typed.
                    // The entry's own error is more useful than a second "missing" error.
                    supplied.insert(*name);
                    let Some(value) = &mut field.value else {
                        self.undefined_member(
                            radix_diagnostics::DiagnosticId::StructFieldRequiresValue,
                            span,
                        );
                        continue;
                    };
                    let site = StoreSite::new(HirStoreKind::Field)
                        .named(*name)
                        .optional_slot(field_info.optional);
                    let site = if self.field_equals.contains(&value.id) {
                        site.construction_fact()
                    } else {
                        site
                    };
                    let value_ty = self.check_store_expr(value, field_info.ty, site);
                    self.reject_explicit_named_construction_field(
                        value,
                        value_ty,
                        Some(field_info.ty),
                        radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace,
                    );
                    self.unify_carrier_assign(
                        value_ty,
                        field_info.ty,
                        value.span,
                        radix_diagnostics::DiagnosticId::FieldInitializerTypeMismatch,
                    );
                }
                HirObjectKey::Computed(expr) => {
                    self.check_expr(expr);
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::StructComputedKeyForbidden,
                        expr.span,
                    );
                }
                // Lowering encodes the copy-with-changes suffix as a spread key;
                // it supplies omitted fields rather than an additional named field.
                HirObjectKey::Spread(expr) => {
                    has_source = true;
                    self.check_construction_source(def_id, expr, target);
                }
            }
        }

        // A source is responsible for omitted fields; its own mismatch diagnostic
        // suffices even when it cannot actually satisfy that responsibility.
        if has_source {
            return;
        }
        for (name, info) in field_types {
            if info.required
                && !supplied.contains(&name)
                && self.member_reachable(def_id, info.visibility)
            {
                self.undefined_member(
                    radix_diagnostics::DiagnosticId::MissingRequiredStructField,
                    info.span,
                );
            }
        }
    }
    /// Checks a copy source against the constructed nominal type, binding applied arguments.
    ///
    /// `def_id` must be the struct underlying `target`. The source is checked in place with
    /// `target` as context; one reference layer is then peeled before inspecting the struct
    /// identity or the base of an applied type. Only that same definition reaches assignment
    /// unification, which compares or binds its arguments. Other structs, scalars, and nullable
    /// carriers emit `construction_source_type_mismatch` rather than supplying missing fields
    /// through structural compatibility.
    fn check_construction_source(
        &mut self,
        def_id: DefId,
        source: &mut HirExpression,
        target: TypeId,
    ) {
        let source_ty = self.check_expr_with_expected(source, Some(target));
        let resolved = self.resolve_inferred_type(source_ty);
        let resolved = match self.types.get(resolved) {
            Type::Ref(_, inner) => self.resolve_inferred_type(*inner),
            _ => resolved,
        };
        let source_def = match self.types.get(resolved) {
            Type::Struct(source_def) => Some(*source_def),
            Type::Applied(base, _) => match self.types.get(self.resolve_inferred_type(*base)) {
                Type::Struct(source_def) => Some(*source_def),
                _ => None,
            },
            _ => None,
        };
        if source_def == Some(def_id) {
            self.unify_assign_issue(
                resolved,
                target,
                source.span,
                radix_diagnostics::DiagnosticId::ConstructionSourceTypeMismatch,
            );
        } else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ConstructionSourceTypeMismatch,
                source.span,
            );
        }
    }

    /// Checks a record copy-with-changes source against the constructed record type.
    ///
    /// Records are structural, so the source must resolve to exactly the target
    /// field set and field types. A source of another record type, a genus, or a
    /// scalar emits `construction_source_type_mismatch` rather than supplying
    /// missing labels.
    pub(super) fn check_record_construction_source(
        &mut self,
        source: &mut HirExpression,
        target: TypeId,
    ) {
        let source_ty = self.check_expr_with_expected(source, Some(target));
        let resolved = self.resolve_inferred_type(source_ty);
        if matches!(self.types.get(resolved), Type::Record(_))
            && self.types.equals(resolved, target)
        {
            return;
        }
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ConstructionSourceTypeMismatch,
            source.span,
        );
    }

    /// Checks closure parameters and body, returning an interned function type.
    ///
    /// Parameter definitions, annotation types, and body must belong to this checker. `ret`
    /// and `err` are authored exit-channel annotations; `None` means no such annotation.
    /// `expected` supplies context only when outer alias/inference resolution yields a
    /// function signature; access and optional wrappers are not peeled. Matching parameter
    /// positions are assignment-checked against that signature; this routine does not
    /// independently check its parameter count. An explicit return annotation takes precedence
    /// over the contextual return type. Annotation slots are read here, not rewritten.
    ///
    /// Block, handled, and loop bodies use statement exits: only an authored return channel
    /// enables `redde`, and only an authored error channel enables escaping `iace`. Expected
    /// function types do not create those channels. Other bodies are checked as return-slot
    /// stores when a return type is available, or synthesize their result otherwise.
    ///
    /// The body gets a fresh lexical scope but can still resolve enclosing bindings. It cannot
    /// use mutable-source range facts or the enclosing main/await context. The outer range
    /// snapshot and exit/await state are restored on normal return, including after diagnostics;
    /// this restoration is not unwind-safe. Body typing and inference bindings persist.
    /// The returned signature has no generic parameters, retains parameter modes and
    /// optional/default flags, and is neither async nor a generator. Its error channel comes
    /// only from `err`, never from `expected`.
    ///
    /// An armed `mark_chorda_scalar_closure_param` flag marks the first parameter as scalar
    /// text when binding it, then is cleared before the body. It is one-shot call-site context,
    /// not part of the enclosing state restored after checking the closure.
    ///
    /// # Diagnostics
    ///
    /// Appends parameter, return, and body errors but still constructs a function type for
    /// recovery. That type can contain unresolved inference variables or error types; the
    /// enclosing dispatcher checks the complete signature against `expected`.
    #[allow(clippy::ptr_arg)]
    // WHY: the optional error slot is a caller-owned out-parameter; taking it by
    // value keeps the existing `Option<&mut TypeId>` shape at every call site.
    #[allow(clippy::needless_pass_by_value)]
    pub fn check_closure(
        &mut self,
        hir_id: radix_hir::HirId,
        params: &mut Vec<HirParam>,
        ret: Option<&mut TypeId>,
        err: Option<&mut TypeId>,
        body: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let mapping = expected.and_then(|ty| {
            let ty = self.peel_nominal_aliases(self.resolve_inferred_type(ty));
            let Type::Point(space) = self.types.get(ty) else {
                return None;
            };
            radix_hir::mapping_closure::mapping_operands(space, self.types)
                .map(|(domain, codomain)| (ty, domain, codomain))
        });
        let expected_sig = if let Some((_, domain, codomain)) = &mapping {
            let arg = self.types.point(domain.clone());
            let result = self.types.point(codomain.clone());
            Some(FuncSig {
                type_params: Vec::new(),
                params: vec![ParamType {
                    ty: arg,
                    mode: radix_types::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                }],
                ret: result,
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            })
        } else {
            expected.and_then(|ty| self.signature_from_type(ty))
        };

        // The body runs when the closure is called, so mutable-source facts and list-length
        // facts may already be stale. Keep only facts that the range invalidation policy treats
        // as stable (such as immutable scalar bindings and tensor extents), then restore the
        // outer snapshot after checking the deferred body.
        let ranges_outside = self.flow.range_flow.snapshot();
        // The body runs when the closure is called, not here: a persistent
        // field fact proven at the definition site may already be dead then,
        // so the deferred body is checked without them and they return for
        // the continuation, like the interval snapshot above.
        let field_outside = self.flow.field_facts.clone();
        let persistent_outside = self.flow.persistent_field_facts.clone();
        self.kill_mutable_source_ranges();
        self.flow.field_facts.clear();
        self.flow.persistent_field_facts.clear();

        self.push_scope();
        for (idx, param) in params.iter().enumerate() {
            if let Some(sig) = &expected_sig
                && let Some(expected_param) = sig.params.get(idx)
            {
                self.unify_assign_issue(
                    param.ty,
                    expected_param.ty,
                    param.span,
                    radix_diagnostics::DiagnosticId::ClosureParameterTypeMismatch,
                );
            }
            let scalar_text = self.expr_handoff.mark_chorda_scalar_closure_param && idx == 0;
            let mutable =
                matches!(param.mode, HirParamMode::Mut) || self.types.is_exclusive_value(param.ty);
            if !mutable {
                self.read_only_param_roots.insert(param.def_id);
            }
            self.insert_binding_with_scalar(param.def_id, param.ty, scalar_text, mutable);
        }
        self.expr_handoff.mark_chorda_scalar_closure_param = false;

        let explicit_ret = ret.as_ref().map(|ty| **ty);
        let explicit_err = err.as_ref().map(|ty| **ty);
        if let (Some(actual), Some(sig)) = (explicit_ret, expected_sig.as_ref())
            && mapping.is_some()
        {
            self.unify_assign_issue(
                actual,
                sig.ret,
                body.span,
                radix_diagnostics::DiagnosticId::ClosureReturnTypeMismatch,
            );
        }
        // A sibling argument (or a closure parameter above) may already have
        // solved this generic result. Body stores need the resolved slot, not
        // the original inference handle, for type-directed arithmetic.
        let expected_ret = explicit_ret.or_else(|| {
            expected_sig
                .as_ref()
                .map(|sig| self.resolve_inferred_type(sig.ret))
        });

        // A closure must not inherit the enclosing function's exit, generator,
        // trap, or suspension permissions. Its result is inferred or supplied by
        // its own signature/context; only its authored error clause opens an
        // error channel. It keeps the enclosing device and shader context.
        let body_uses_statement_returns = matches!(
            body.kind,
            HirExpressionKind::Block(_) | HirExpressionKind::Handled { .. }
        );
        let return_channel = match expected_ret {
            Some(ty) => ReturnChannel::Expected(ty),
            None => ReturnChannel::Infer(None),
        };
        self.control_stack.push(super::expr::ControlFrame::Boundary);
        let (body_ty, inferred_return) = self.with_query_predicate_context(false, |tc| {
            tc.with_body_frame(
                tc.nested_body_frame(return_channel, explicit_err.map(ErrorSink::Function)),
                |tc| match (body_uses_statement_returns, expected_ret) {
                    (true, _) => tc.check_expr(body),
                    (false, Some(ret_slot)) => {
                        tc.check_store_expr(body, ret_slot, StoreSite::new(HirStoreKind::Return))
                    }
                    (false, None) => tc.check_expr_with_expected(body, None),
                },
            )
        });
        self.control_stack.pop();

        let ret_ty = match ret {
            Some(ty) => {
                if !body_uses_statement_returns {
                    self.unify_carrier_assign(
                        body_ty,
                        *ty,
                        body.span,
                        radix_diagnostics::DiagnosticId::ClosureReturnTypeMismatch,
                    );
                }
                *ty
            }
            None => expected_ret.or(inferred_return).unwrap_or(body_ty),
        };

        self.pop_scope();
        self.flow.range_flow.restore(&ranges_outside);
        self.flow.field_facts = field_outside;
        self.flow.persistent_field_facts = persistent_outside;

        if let Some((mapping_ty, domain, codomain)) = mapping {
            // `capture` opts into an environment even when the current body
            // happens not to reference one. Admission is intentionally closed.
            let return_exact = explicit_ret.is_none_or(|ret| {
                expected_sig
                    .as_ref()
                    .is_some_and(|sig| self.types.equals(self.resolve_inferred_type(ret), sig.ret))
            });
            if !return_exact
                || self.resolver.clausura_qualifiers(hir_id).is_capturing
                || explicit_err.is_some()
                || !radix_hir::mapping_closure::admits(params, body, &domain, &codomain, self.types)
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SpaceMappingClosureUnproven,
                    body.span,
                );
                return self.error_type;
            }
            return mapping_ty;
        }

        let qualifiers = self.resolver.clausura_qualifiers(hir_id);
        let sig = FuncSig {
            type_params: Vec::new(),
            params: params
                .iter()
                .map(|param| ParamType {
                    ty: param.ty,
                    mode: param_mode_from_hir(param.mode),
                    optional: param.optional,
                    sponte: param.sponte,
                })
                .collect(),
            ret: ret_ty,
            err: explicit_err,
            is_async: false,
            is_generator: false,
            is_capturing: qualifiers.is_capturing,
            is_pure: qualifiers.is_pure,
            is_readonly: qualifiers.is_readonly,
            is_static: qualifiers.is_static,
        };
        self.types.function(sig)
    }

    /// Checks positional tuple items and interns the tuple of their resulting types.
    ///
    /// A resolved tuple in `expected` takes precedence over `explicit_type_args`; otherwise
    /// `Some` supplies authored per-position types, including an empty list for zero positions.
    /// Only outer aliases/inference are resolved: an optional or access-wrapped tuple does not
    /// supply element context here. All item nodes and type handles must belong to this checker.
    /// With neither source of element types, all items synthesize independently. Provided
    /// element types are checked as tuple-position stores, so children may be rewritten with
    /// implicit conversions. Item order is preserved, and no list-style common-type join occurs.
    ///
    /// # Diagnostics
    ///
    /// A contextual or explicit element count different from `items.len()` emits
    /// `iuncta_construction_arity_mismatch`. Checking still visits every item, using no expected
    /// type for excess positions, and returns a tuple with the actual item count. Empty items
    /// use the default span for an arity diagnostic. Item errors remain in checker diagnostics.
    pub fn check_tuple(
        &mut self,
        items: &mut [HirExpression],
        explicit_type_args: Option<&Vec<TypeId>>,
        expected: Option<TypeId>,
    ) -> TypeId {
        let expected_elements: Option<Vec<TypeId>> = expected.and_then(|ty| {
            let resolved = self.resolve_inferred_type(ty);
            match self.types.get(resolved) {
                Type::Tuple(elems) => Some(elems.clone()),
                _ => None,
            }
        });

        // Context wins over authored arguments here; the enclosing expression check still
        // compares the synthesized tuple as a whole with its expected slot.
        let element_types: Option<Vec<TypeId>> =
            expected_elements.or_else(|| explicit_type_args.cloned());

        if let Some(elems) = &element_types
            && elems.len() != items.len()
        {
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::TupleConstructionArityMismatch,
                    SemanticErrorKind::ArityMismatch,
                    items
                        .first()
                        .map_or(radix_lexer::Span::default(), |e| e.span),
                )
                .with_arg("actual", items.len().to_string())
                .with_arg("expected", elems.len().to_string()),
            );
        }

        let mut types = Vec::new();
        for (i, item) in items.iter_mut().enumerate() {
            let expected_elem = element_types.as_ref().and_then(|e| e.get(i).copied());
            types.push(if let Some(elem) = expected_elem {
                let ty =
                    self.check_store_expr(item, elem, StoreSite::new(HirStoreKind::TuplePosition));
                // A tuple position is a construction slot: an unmarked bounded
                // explicit value from a named place is refused like a field store,
                // after the position is checked, without rechecking the item.
                self.reject_explicit_named_store(item, ty, Some(elem));
                ty
            } else {
                self.check_expr(item)
            });
        }

        self.types.intern(Type::Tuple(types))
    }
    /// Checks the named-field `Struct` HIR form and returns its nominal construction type.
    ///
    /// `def_id` selects collected field metadata; field symbols and initializer types must use
    /// the checker's interner and type table. Unlike object-entry construction in `convert`,
    /// this form has no expected target or applied arguments. Generic parameters receive fresh
    /// type witnesses, substituted into fields and returned in an applied struct type; this
    /// path does not supply size witnesses. Witness selection uses `constructor_witnesses`
    /// without explicit or contextual arguments, so it also does not apply generic defaults.
    /// Non-generic structs return their bare nominal type. This routine checks supplied entries
    /// and required-field presence; it does not evaluate defaults for omitted fields.
    ///
    /// # Diagnostics
    ///
    /// An absent definition emits `unknown_struct` and returns `error_type` without visiting
    /// initializers. Unknown fields are diagnosed and their values skipped; known values are
    /// checked in place as field stores. Missing required fields use their declaration spans.
    /// Field errors do not change the nominal result to `error_type`, allowing later checks
    /// to retain the intended construction shape while diagnostics prevent successful analysis.
    #[allow(clippy::ptr_arg)]
    pub fn check_struct_literal(
        &mut self,
        def_id: DefId,
        fields: &mut Vec<(Symbol, HirExpression)>,
    ) -> TypeId {
        let Some(info) = self.nominals.structs.get(&def_id) else {
            self.error_id(
                SemanticErrorKind::TypeUndefined,
                radix_diagnostics::DiagnosticId::UnknownStruct,
                fields
                    .first()
                    .map(|(_, expr)| expr.span)
                    .unwrap_or_default(),
            );
            return self.error_type;
        };
        // Fresh witnesses and substituted field types belong to this construction,
        // not to the shared declaration that future literals will instantiate.
        let field_types = info.fields.clone();
        let construction_span = fields
            .first()
            .map(|(_, expr)| expr.span)
            .unwrap_or_default();
        self.check_struct_construction_visibility(def_id, construction_span);
        let witnesses = self.constructor_witnesses(def_id, &[], None, radix_lexer::Span::default());
        let applied_args: Vec<radix_types::AppliedArg> = witnesses
            .iter()
            .copied()
            .map(radix_types::AppliedArg::Type)
            .collect();
        let field_types: FxHashMap<Symbol, StructFieldInfo> = {
            let mut vars = FxHashMap::default();
            if let Some(params) = self.nominals.type_params_by_def.get(&def_id) {
                for (param, arg) in params.iter().zip(applied_args.iter()) {
                    if let radix_types::AppliedArg::Type(witness) = arg {
                        vars.insert(*param, *witness);
                    }
                }
            }
            field_types
                .into_iter()
                .map(|(name, mut info)| {
                    info.ty = self.substitute_type_params(info.ty, &mut vars, None);
                    (name, info)
                })
                .collect()
        };

        let mut supplied = FxHashSet::default();
        for (name, value) in fields.iter_mut() {
            let Some(field_info) = field_types.get(name).copied() else {
                self.undefined_member(radix_diagnostics::DiagnosticId::UnknownField, value.span);
                continue;
            };
            supplied.insert(*name);
            let site = StoreSite::new(HirStoreKind::Field)
                .named(*name)
                .optional_slot(field_info.optional);
            let site = if self.field_equals.contains(&value.id) {
                site.construction_fact()
            } else {
                site
            };
            let value_ty = self.check_store_expr(value, field_info.ty, site);
            self.reject_explicit_named_construction_field(
                value,
                value_ty,
                Some(field_info.ty),
                radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace,
            );
            self.unify_assign_issue(
                value_ty,
                field_info.ty,
                value.span,
                radix_diagnostics::DiagnosticId::FieldInitializerTypeMismatch,
            );
        }

        for (name, info) in field_types {
            if info.required
                && !supplied.contains(&name)
                && self.member_reachable(def_id, info.visibility)
            {
                self.undefined_member(
                    radix_diagnostics::DiagnosticId::MissingRequiredStructField,
                    info.span,
                );
            }
        }

        if self.nominal_is_generic(def_id) {
            let base = self.types.intern(Type::Struct(def_id));
            let witnesses = witnesses
                .into_iter()
                .map(radix_types::AppliedArg::Type)
                .collect();
            return self.types.intern(Type::Applied(base, witnesses));
        }
        self.types.intern(Type::Struct(def_id))
    }
    /// Joins two table-local types using the array-specific common-type rules.
    ///
    /// Union inference holes accumulate members through `unify_join` before list handling.
    /// Dynamic lists joined with dynamic, bounded, or ranged lists join their elements and
    /// return a dynamic list. Two bounded lists retain a shared capacity only when their
    /// indices compare equal; differing capacities produce a dynamic list.
    ///
    /// A dynamic list paired with a non-dynamic-list type outside those cases contributes
    /// its element to `common_type`. This is a type-shape rule, not a test that either input
    /// came from a spread: callers also use it for ordinary array and tensor-index items.
    /// Remaining pairs use the general common-type rules unchanged.
    ///
    /// `span` anchors a join failure, normally at the later item in source order. Callers must
    /// extract a spread's element type themselves; this method sees types only. Empty-array
    /// element inference is handled by `check_array`, not by a distinguished input here.
    ///
    /// # Diagnostics
    ///
    /// Incompatible joins append diagnostics at `span`. Recovery may return `error_type` or
    /// a list whose element is `error_type`; successful joins may still hold inference holes.
    /// This method binds inference state and interns types, but does not mutate HIR.
    pub fn array_common_type(&mut self, a: TypeId, b: TypeId, span: radix_lexer::Span) -> TypeId {
        let a_resolved = self.resolve_inferred_type(a);
        let b_resolved = self.resolve_inferred_type(b);

        // A union hole accumulates heterogeneous members instead of choosing one common
        // element type. Preserve that open join before list-shape normalization could strip
        // a carrier or force the members through ordinary compatibility checks.
        if self.infer_union_var_of(a_resolved).is_some()
            || self.infer_union_var_of(b_resolved).is_some()
        {
            return self.unify_join(
                a,
                b,
                span,
                radix_diagnostics::DiagnosticId::CommonTypeMismatch,
            );
        }

        match (
            self.types.get(a_resolved).clone(),
            self.types.get(b_resolved).clone(),
        ) {
            (
                Type::Array(a_inner),
                Type::Array(b_inner)
                | Type::BoundedArray {
                    element: b_inner, ..
                }
                | Type::RangedArray {
                    element: b_inner, ..
                },
            )
            | (
                Type::BoundedArray {
                    element: a_inner, ..
                }
                | Type::RangedArray {
                    element: a_inner, ..
                },
                Type::Array(b_inner),
            ) => {
                let element = self.common_type(a_inner, b_inner, span);
                return self.types.array(element);
            }
            (
                Type::BoundedArray {
                    element: a_inner,
                    capacity: a_capacity,
                },
                Type::BoundedArray {
                    element: b_inner,
                    capacity: b_capacity,
                },
            ) => {
                let element = self.common_type(a_inner, b_inner, span);
                if self.types.index_equals(a_capacity, b_capacity) {
                    return self.types.bounded_array(element, a_capacity);
                }
                return self.types.array(element);
            }
            _ => {}
        }

        if let Type::Array(a_inner) = self.types.get(a_resolved).clone()
            && !matches!(self.types.get(b_resolved), Type::Array(_))
        {
            return self.common_type(a_inner, b, span);
        }

        if let Type::Array(b_inner) = self.types.get(b_resolved).clone()
            && !matches!(self.types.get(a_resolved), Type::Array(_))
        {
            return self.common_type(a, b_inner, span);
        }

        self.common_type(a, b, span)
    }
    /// Extracts one unambiguous list shape from an expected slot, without binding inference.
    ///
    /// Resolves inference and aliases and peels at most one access marker, then accepts dynamic,
    /// bounded, or ranged lists directly or through optional/union carriers. A union contributes
    /// a shape only when exactly one member recursively supplies one; no list member or several
    /// candidates returns `None`. This counts successful recursive projections, not distinct
    /// element types: even equal shapes from two contributing members remain ambiguous.
    /// Resolving representatives may path-compress substitutions but does not bind a new hole.
    fn expected_list_shape(&self, expected: TypeId) -> Option<ExpectedListShape> {
        let payload = self
            .types
            .peel_access_marker(self.resolve_inferred_type(expected))
            .1;
        match self.types.get(payload) {
            Type::Array(inner) => Some((*inner, None, None)),
            Type::BoundedArray { element, capacity } => Some((*element, Some(*capacity), None)),
            // Keep the ranged type itself so a known literal length can be checked at
            // construction, rather than being lost with the extracted element type.
            Type::RangedArray { element, .. } => Some((*element, None, Some(payload))),
            Type::Option(inner) => self.expected_list_shape(*inner),
            Type::Union(members) => {
                let mut shapes = members.iter().filter_map(|m| self.expected_list_shape(*m));
                let only = shapes.next()?;
                shapes.next().is_none().then_some(only)
            }
            _ => None,
        }
    }

    /// Checks a known element count against a ranged list's inclusive length bounds.
    ///
    /// `ranged` must be a valid type-table handle. The type is returned unchanged if it is
    /// not a `RangedArray`, or if `length` meets its minimum and optional maximum (`None`
    /// means unbounded above). Otherwise appends `ranged_list_length_out_of_range` and
    /// returns `error_type`. Does not check element types, bind inference, or mutate HIR;
    /// callers must already have checked the elements whose count they supply.
    pub(super) fn check_ranged_literal_length(
        &mut self,
        ranged: TypeId,
        length: usize,
        span: radix_lexer::Span,
    ) -> TypeId {
        let Type::RangedArray { min, max, .. } = *self.types.get(ranged) else {
            return ranged;
        };
        let length = length as u64;
        if length >= min && max.is_none_or(|max| length <= max) {
            return ranged;
        }
        self.invalid_operand_types(
            radix_diagnostics::DiagnosticId::RangedListLengthOutOfRange,
            span,
        );
        self.error_type
    }

    /// Checks array elements in place and returns a dynamic, bounded, or ranged list type.
    ///
    /// `expected` is an optional slot type in the checker's table. An unambiguous list shape
    /// supplies an element store contract, including through an optional or union carrier.
    /// Without one, items synthesize a common type; an empty literal retains a fresh element
    /// inference variable for later context or finalization.
    ///
    /// Non-spread literals acquire an exact length index when context is absent or a still-open
    /// monomorphic inference variable. Bounded context keeps its capacity when the literal fits,
    /// is empty, or the capacity is an unresolved hole. Otherwise the exact length witness is
    /// retained for enclosing assignment checks; this includes a symbolic capacity for which
    /// fit cannot be established here. Dynamic context produces a dynamic list. Ranged context
    /// checks a known literal length and returns that ranged type on success.
    ///
    /// A spread contributes its list element type. With an expected element type, array literals
    /// used as spread operands receive dynamic-list context; existing lists are checked
    /// independently, avoiding invariant list assignment when only their copied elements must
    /// fit. Any spread makes the literal's total length unknown here, even if its operand has
    /// a static bound. Bounded context retains its capacity without checking that total here;
    /// ranged context yields a dynamic list for the enclosing check, rather than claiming a
    /// verified static length.
    ///
    /// # Diagnostics
    ///
    /// Shape-hole elements emit `tensor_shape_hole_requires_shape_argument` and return
    /// `error_type` before any children are visited. Non-list spreads, incompatible elements,
    /// and out-of-range known lengths also append diagnostics. Other errors generally allow
    /// later elements to be checked; a returned list type is not a success certificate.
    pub fn check_array(
        &mut self,
        elements: &mut [HirArrayElement],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        if let Some(span) = elements.iter().find_map(|element| match element {
            HirArrayElement::Infer(span) => Some(*span),
            _ => None,
        }) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                span,
            );
            return self.error_type;
        }
        let expected_is_open =
            expected.is_some_and(|ty| self.is_infer(self.resolve_inferred_type(ty)));
        let expected_shape = expected.and_then(|ty| self.expected_list_shape(ty));
        let expected_elem = expected_shape.map_or_else(|| self.fresh_infer(), |(elem, _, _)| elem);
        let expected_capacity = expected_shape.and_then(|(_, capacity, _)| capacity);
        let expected_ranged = expected_shape.and_then(|(_, _, ranged)| ranged);
        // A literal's length is static only when nothing is spread into it.
        let literal_length = elements
            .iter()
            .all(|element| matches!(element, HirArrayElement::Expr(_)))
            .then_some(elements.len());
        let has_expected_element = expected_shape.is_some();
        let literal_capacity =
            (expected.is_none() || expected_is_open || expected_capacity.is_some())
                && elements
                    .iter()
                    .all(|element| matches!(element, HirArrayElement::Expr(_)));
        let literal_capacity = literal_capacity.then(|| {
            self.types
                .intern_index(IndexExpr::Literal(elements.len() as u64))
        });
        let result_capacity = match expected_capacity {
            Some(capacity) if self.is_unresolved_index_hole(capacity) => Some(capacity),
            // An empty literal in a bounded slot keeps the declared capacity; an exact
            // zero witness would lose the slot's construction contract.
            Some(capacity) if elements.is_empty() => Some(capacity),
            Some(capacity) => {
                // A bounded list's number is its maximum length, not a
                // required literal length. Preserve the declared capacity for
                // a statically known literal that fits; an oversized literal
                // keeps its exact witness so the ordinary assignment check
                // refuses it by name.
                let literal_fits = literal_length.is_some_and(|length| {
                    let capacity = self.resolve_index(capacity);
                    matches!(
                        self.types.get_index(capacity),
                        IndexExpr::Literal(maximum) if length as u64 <= *maximum
                    )
                });
                if literal_fits {
                    Some(capacity)
                } else {
                    literal_capacity.or(Some(capacity))
                }
            }
            None => literal_capacity,
        };

        if elements.is_empty() && !has_expected_element {
            // An unannotated `[]` is still an exact zero-length witness, while
            // `lista<T>` keeps its dynamic carrier when context supplies T.
            if let Some(capacity) = result_capacity {
                return self.types.bounded_array(expected_elem, capacity);
            }
            return self.types.array(expected_elem);
        }

        let mut element_ty = None;
        let mut elements_const = None;
        for element in &mut *elements {
            let (expr, spread) = match element {
                HirArrayElement::Expr(expr) => (expr, false),
                HirArrayElement::Spread(expr) => (expr, true),
                HirArrayElement::Infer(span) => {
                    // Rejected before the loop; keep the same diagnostic if reached.
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                        *span,
                    );
                    return self.error_type;
                }
            };
            let ty = if spread {
                // Only a literal operand is built for the slot. Any other
                // operand is an existing list: its elements are copied into
                // this literal as stores, so the list itself is not assigned
                // to `lista<expected>` (type arguments are invariant).
                if has_expected_element && matches!(expr.kind, HirExpressionKind::Array(_)) {
                    let expected_array = self.types.array(expected_elem);
                    self.check_expr_with_expected(expr, Some(expected_array))
                } else {
                    self.check_expr(expr)
                }
            } else if has_expected_element {
                // A declared element type makes each element a store; an open
                // element type is bound by the elements (range rule) instead.
                self.check_store_expr(expr, expected_elem, StoreSite::new(HirStoreKind::Element))
            } else {
                self.check_expr(expr)
            };
            let ty = if spread {
                // Exact-bound literals intern as `BoundedArray`; spreading
                // one extracts its element just like an unbounded list
                // (mirrors `check_verte_array_target`).
                let spread_element =
                    if let Type::Array(inner) = self.types.get(self.resolve_inferred_type(ty)) {
                        *inner
                    } else if let Type::BoundedArray { element, .. }
                    | Type::RangedArray { element, .. } =
                        self.types.get(self.resolve_inferred_type(ty))
                    {
                        *element
                    } else {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ArraySpreadRequiresList,
                            expr.span,
                        );
                        self.error_type
                    };
                // The enclosing list's marker does not mark its spread operands.
                // Check the acquired element before promotion to the expected type.
                self.reject_explicit_named_store(expr, spread_element, None);
                // Promote an assignable copied element to the expected element type before
                // joining. This is a type-level fit test, not insertion of per-element
                // implicit store conversions into an existing spread operand.
                if has_expected_element
                    && spread_element != self.error_type
                    && self.types.is_assignable(spread_element, expected_elem)
                {
                    expected_elem
                } else {
                    spread_element
                }
            } else {
                ty
            };
            if !spread {
                // An ordinary element acquires a bounded explicit value from a
                // named place into the literal exactly as a spread does; check
                // it after the element store, without rechecking the expression.
                self.reject_explicit_named_store(expr, ty, Some(expected_elem));
            }
            let element_range = if spread {
                None
            } else {
                Self::const_join_range(expr)
            };
            element_ty = Some(match element_ty {
                None => {
                    elements_const = element_range;
                    ty
                }
                Some(existing) => {
                    // Keep constant-range evidence only while every ordinary element has
                    // it. A mixed constant/non-constant join needs the range-aware path so
                    // constants can fit a peer type without prematurely fixing their width.
                    let joined = match (elements_const, element_range) {
                        (Some(_), None) | (None, Some(_)) => self.common_type_with_consts(
                            (existing, elements_const),
                            (ty, element_range),
                            expr.span,
                        ),
                        _ => self.array_common_type(existing, ty, expr.span),
                    };
                    elements_const = match (elements_const, element_range) {
                        (Some(a), Some(b)) => Some(radix_types::numeric_range::hull(a, b)),
                        _ => None,
                    };
                    joined
                }
            });
        }

        // A ranged result keeps the slot's element type after checking all items.
        // Do not let the synthesized join erase its length contract; element errors
        // already remain in diagnostics even when the returned type is the slot.
        let elem_ty = element_ty.unwrap_or(expected_elem);
        if self.is_rational_type(elem_ty) {
            for element in elements {
                match element {
                    HirArrayElement::Expr(expr) => {
                        if let Some(ty) = expr.ty {
                            self.widen_into_rational(expr, ty, elem_ty);
                        }
                    }
                    HirArrayElement::Spread(expr) => {
                        let source = expr.ty.map(|ty| self.resolve_inferred_type(ty));
                        let source_element = source.and_then(|ty| match self.types.get(ty) {
                            Type::Array(inner)
                            | Type::BoundedArray { element: inner, .. }
                            | Type::RangedArray { element: inner, .. } => Some(*inner),
                            _ => None,
                        });
                        if source_element.is_some_and(|ty| self.rational_widening(ty, elem_ty)) {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::ArraySpreadElementTypeMismatch,
                                expr.span,
                            );
                        }
                    }
                    HirArrayElement::Infer(_) => {}
                }
            }
        }

        if let (Some(ranged), Some(length)) = (expected_ranged, literal_length) {
            return self.check_ranged_literal_length(ranged, length, span);
        }

        if let Some(capacity) = result_capacity {
            self.types.bounded_array(elem_ty, capacity)
        } else {
            self.types.array(elem_ty)
        }
    }
}
