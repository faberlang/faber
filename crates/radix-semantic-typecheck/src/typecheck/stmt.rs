//! Lexical statements, local acquisition, and normal-return constraints in HIR bodies.
//!
//! `item.rs` and expression/control checking supply mutable lowered HIR with resolved definition
//! identities and the matching checker arenas. Callers establish the current return/error/await
//! context; `check_block` opens a lexical scope, while direct `check_local` callers must provide
//! one. Local annotations and initializer types may still contain inference holes. This module
//! types children, fills absent local types, applies stores (including `await_store` metadata),
//! and records binding, constant-value, range, namespace, shape, and shifted-view facts.
//!
//! The statement layer owns deep-const sharing checks and read-only iteration provenance because
//! declarations and loop binders introduce new names for existing state. Expression typing is in
//! `expr.rs`; slot policy and conversion-node construction are in `store.rs`; broader control-flow
//! and access legality are checked elsewhere. A statement visit is not a reachability proof:
//! even statements after a return are visited, and a block with no tail has type `vacuum`.
//!
//! Ordinary locals are installed after initializer checking, except that conversion-directed
//! initialization exposes the destination early for lvalue resolution. Refused locals still
//! acquire a recovery type and binding. Explicit returns use the active declared slot or the
//! caller-enabled inferred-return accumulator; named function bodies do not infer from `redde`.
//! Blocks restore lexical visibility and assert-refinement frames, not all checker side tables.
//!
//! Source failures append diagnostics and checking continues; some paths retain an annotated
//! type rather than substituting `error_type`, so returned types do not certify success. Inputs
//! must use valid arena IDs and the synthetic-ID counters seeded by `check_program`. This module
//! mutates only HIR and analysis state, never files or processes. `finalize.rs` later resolves
//! accumulated constraints; post-typecheck analyses and HIR/MIR consumers require the enclosing
//! analysis to have succeeded.

// Named issues raised here. Diagnostics are identified by `code` + `issue`;
// their message text lives in the locale packs.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

/// Whether `expr` is a bare integer literal (optionally unary-negated) that
/// has no surrounding typed operand to fix its width.
fn is_untyped_int_literal_expr(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_)) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            matches!(
                inner.kind,
                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_))
            )
        }
        _ => false,
    }
}

/// Unwrap transparent wrappers (`NonNull`, `Deref`, `Ref`, entry-less `Verte`) to find the
/// binding an initializer aliases for lockstep storage-independence tracking.
fn lockstep_alias_source(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def) => Some(*def),
        HirExpressionKind::NonNull(inner, _)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Ascribe {
            source: inner,
            entries: None,
            ..
        } => lockstep_alias_source(inner),
        _ => None,
    }
}

impl TypeChecker<'_> {
    pub(super) fn check_static_size_initializer(
        &mut self,
        init: &HirExpression,
        ty: TypeId,
    ) -> Option<u64> {
        let ty = self.resolve_inferred_type(ty);
        let (_, mut ty) = self.types.peel_access_marker(ty);
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        let unsigned = match self.types.get(ty) {
            Type::Primitive(Primitive::Unsigned) | Type::SymbolicUnsigned { .. } => true,
            Type::SizedNumeric(_, width) => width.is_unsigned_int(),
            _ => false,
        };
        fn size_expression(expr: &HirExpression, sizes: &handroll::FxHashMap<DefId, u64>) -> bool {
            match &expr.kind {
                HirExpressionKind::Path(id) => sizes.contains_key(id),
                HirExpressionKind::Literal(
                    radix_hir::HirLiteral::Int(_) | radix_hir::HirLiteral::BigInt(_),
                ) => true,
                HirExpressionKind::Unary(_, inner) => size_expression(inner, sizes),
                HirExpressionKind::Binary(_, a, b) => {
                    size_expression(a, sizes) && size_expression(b, sizes)
                }
                _ => false,
            }
        }
        let literal = size_expression(init, &self.const_values.static_size_values);
        let value = self.static_size_value(init);
        if (unsigned || literal)
            && let Some(value) = value.and_then(|v| u64::try_from(v).ok())
        {
            return Some(value);
        }
        let size_param = self
            .config
            .locale_pack
            .and_then(|pack| pack.keyword_surface(radix_lexer::TokenKind::Magnitudo))
            .unwrap_or(radix_lexer::KeywordId::Magnitudo.canonical_key());
        self.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SizeStaticRequiresLiteral,
                SemanticErrorKind::ConversionInvalid,
                init.span,
            )
            .with_arg("size_param", size_param),
        );
        None
    }

    fn static_size_value(&self, init: &HirExpression) -> Option<i128> {
        match &init.kind {
            HirExpressionKind::Conversion {
                source,
                target: radix_hir::HirConversionTarget::Type(target),
                recovery: None,
                params,
                route: None,
                ..
            } if params.is_empty() => {
                let value = self.static_size_value(source)?;
                if value < 0 {
                    return None;
                }
                self.stored_const_int(Some(*target), value)
            }
            _ if super::integer_range::names_only_compile_time_values(self, init) => {
                super::integer_range::const_int_value_resolved(
                    init,
                    &self.const_values.const_int_values,
                )
            }
            _ => None,
        }
    }

    fn warn_nucleum_untyped_int_literal(&mut self, span: radix_lexer::Span) {
        self.errors.push(crate::SemanticError::from_id(
            radix_diagnostics::DiagnosticId::KernelUntypedIntLiteral,
            crate::SemanticErrorKind::Warning(crate::WarningKind::NucleumUntypedIntLiteral),
            span,
        ));
    }

    /// Validate a `redde` statement against the current normal return contract.
    ///
    /// Annotated functions use their declared return type as an expected type
    /// so nested expressions can benefit from top-down information, and the
    /// value is checked as a store into the return slot. Bodyful named
    /// functions and statement-bodied closures without `→` are effect-only
    /// and reject `redde` (`redde_requires_return_type`); expression surfaces
    /// that opt into inferred returns still collect the first observed return
    /// type and unify later returns against it
    /// (`incompatible_return_types`).
    ///
    /// `None` is a bare return and contributes `vacuum`. The caller must install the
    /// current function or selector return context first; this method does not enter one.
    /// It types or rewrites the value and appends diagnostics, including on an absent return
    /// contract, rather than returning a status. An already marked unresolved shifted view
    /// is refused by name; this check snapshots the mark before typing the return value.
    ///
    /// During checking, `current_shape_return_expr` identifies the value for shape obligations
    /// and is restored afterwards. Annotated returns do not update `inferred_return`; inferred
    /// returns retain the first type and join subsequent ones, rather than replacing it with
    /// the newest branch's type. No control-flow termination fact is recorded here.
    ///
    /// # Panics
    ///
    /// Panics if a type ID inspected while checking belongs outside this checker's type table.
    pub fn check_return(&mut self, value: Option<&mut HirExpression>, span: radix_lexer::Span) {
        if !self.body.return_channel.allows_return() {
            if let Some(expr) = value {
                self.check_expr(expr);
            }
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ReturnRequiresReturnType,
                    SemanticErrorKind::ReturnAbsent,
                    span,
                )
                .with_arg("keyword", "redde"),
            );
            return;
        }

        let value_span = value
            .as_deref()
            .map_or(radix_lexer::Span::default(), |expr| expr.span);
        let unresolved_edge_value = value.as_deref().is_some_and(|expr| {
            self.tensor_policy
                .tensor_edge_policies
                .shifted_expressions
                .contains(&expr.id)
        });
        let value_id = value.as_deref().map(|expr| expr.id);
        let expected_return = self.body.return_channel.expected();
        let errors_before_value = self.errors.len();
        let inferred_value_ty = self.with_shape_return_expr(value_id, |tc| {
            let (value_ty, escape_ty) = match value {
                Some(expr) => {
                    let ty = if let Some(expected) = expected_return {
                        tc.check_store_expr(expr, expected, StoreSite::new(HirStoreKind::Return))
                    } else {
                        tc.check_expr(expr)
                    };
                    let esc = tc.witness_escape_source_ty(expr, ty);
                    (ty, esc)
                }
                None => {
                    let ty = tc.vacuum_type();
                    (ty, ty)
                }
            };

            if unresolved_edge_value {
                tc.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                    value_span,
                );
                return None;
            }

            // A named value refusal returns the error sentinel after adding its
            // specific diagnostic. Do not assign that failed value to the return
            // slot, which would turn the original refusal into a second mismatch.
            // Other expression failures retain the existing return-check behavior;
            // concrete, mismatched values always reach the check below.
            if tc.resolve_inferred_type(value_ty) == tc.error_type
                && tc.errors[errors_before_value..]
                    .iter()
                    .any(|error| error.is_error() && is_store_value_refusal(error.diagnostic_id))
            {
                return None;
            }

            if let Some(expected) = expected_return {
                tc.check_family_witness_escape_at_return(escape_ty, span);
                tc.unify_carrier_assign(
                    value_ty,
                    expected,
                    span,
                    radix_diagnostics::DiagnosticId::ReturnTypeMismatch,
                );
                return None;
            }
            tc.check_family_witness_escape_at_return(escape_ty, span);
            Some(value_ty)
        });

        if let Some(value_ty) = inferred_value_ty
            && let Some(existing) = self.body.return_channel.record_inferred(value_ty)
        {
            // Neither branch is a receiving slot, so use a symmetric join rather than
            // letting source order choose the direction of assignment compatibility.
            self.unify_join(
                value_ty,
                existing,
                span,
                radix_diagnostics::DiagnosticId::IncompatibleReturnTypes,
            );
            if self.is_bottom(existing) && !self.is_bottom(value_ty) {
                self.body.return_channel = super::state::ReturnChannel::Infer(Some(value_ty));
            }
        }
    }

    /// Use the initializer's span, or the default empty span when no initializer exists.
    /// A `HirLocal` carries no declaration span to use as a fallback.
    fn local_init_span(local: &HirLocal) -> radix_lexer::Span {
        local
            .init
            .as_ref()
            .map_or(radix_lexer::Span::default(), |init| init.span)
    }

    /// Widen an inferred mutable local initialized from a bare 1-scalar text/ASCII
    /// literal (`mut _ x ← "a"` / `mut _ x ← 'a'`) so subsequent reassignments
    /// (`x ← "hello"`) use the unbounded family rather than `string[1]`/`ascii[1]`.
    pub(super) fn widen_mutable_inferred_scalar_literal(
        &mut self,
        init: &HirExpression,
        ty: TypeId,
    ) -> TypeId {
        match &init.kind {
            HirExpressionKind::Literal(HirLiteral::String(_)) if self.is_string_one(ty) => {
                self.text_type()
            }
            HirExpressionKind::Literal(HirLiteral::Ascii(_)) if self.is_bounded_ascii_one(ty) => {
                self.ascii_type()
            }
            _ => ty,
        }
    }

    /// Whether `expr` is a scalar bracket read from one of the text carriers.
    /// The base and result types are checked after expression typing has filled
    /// their HIR annotations; a range index is not a scalar read.
    fn is_text_scalar_index(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Index(object, _) = &expr.kind else {
            return false;
        };
        let Some(object_ty) = object.ty else {
            return false;
        };
        let Some(result_ty) = expr.ty else {
            return false;
        };
        let object_ty = self.peel_nominal_aliases(object_ty);
        let (_, object_ty) = self.types.peel_access_marker(object_ty);
        let object_ty = self.peel_nominal_aliases(object_ty);
        let result_ty = self.peel_nominal_aliases(result_ty);
        let (_, result_ty) = self.types.peel_access_marker(result_ty);
        matches!(
            self.types.get(object_ty),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        ) && (self.is_string_one(result_ty) || self.is_bounded_ascii_one(result_ty))
    }

    /// Establish a local declaration's type and install its binding.
    ///
    /// The four local shapes deliberately map to different inference policies:
    /// annotated initializers are checked bidirectionally (the annotation is
    /// the store's expected type), bare annotations are accepted as-is,
    /// initializer-only locals synthesize from the expression and apply inferred-slot policy,
    /// and declarations without either side receive a fresh inference variable to resolve
    /// during subsequent checking. Finalization diagnoses any hole that remains unsolved.
    /// Existing annotations are retained; `local.ty == None` is filled with the selected type.
    /// An uninitialized annotated local is not given a fabricated initializer.
    ///
    /// Beyond typing, the declaration records what later statements rely on:
    /// the literal value of a static `const size`, the exact value of an
    /// immutable compile-time integer binding, the `=`-position policy of a
    /// `fixum` declaration, shifted-view provenance when the initializer is
    /// an unresolved edge view, namespace identity for a direct alias of a
    /// module binding, and the deep-`const` refusal when a writable name
    /// would alias read-only state. Await declarations run the same
    /// namespace/static-value/type pre-checks and then delegate to `check_await_local`,
    /// bypassing the rest of ordinary-local acquisition (including deep-const sharing checks).
    ///
    /// Provide a live lexical scope, module-local definition/name identities, coherent type
    /// annotations, and an initializer lowered for this checker. Without a scope the binding
    /// insertion is a no-op even though HIR and side-table changes still occur. Diagnostics do
    /// not roll back the declaration; later statements can inspect its recovered type.
    ///
    /// # Panics
    ///
    /// Panics if a type ID inspected while checking belongs outside this checker's type table.
    pub fn check_local(&mut self, local: &mut HirLocal) {
        // A `let size`/`const size` declaration is a dimension witness whatever
        // carrier its initializer synthesizes (bare `unsigned` included), so
        // shape boundaries can recognize it after this binding is installed.
        if local.size != radix_hir::HirLocalSize::None {
            self.size_witness_locals.insert(local.def_id);
        }
        // A value-side `copy` is represented on the declared slot. Permit its
        // scalar form to reach this boundary only when lowering saw an index;
        // after checking the initializer, distinguish text reads from ordinary
        // scalar collection reads and reject the latter with E0739.
        let scalar_copy_marker = if let Some(slot_ty) = local.ty {
            let resolved = self.resolve_inferred_type(slot_ty);
            let (marker, payload) = self.types.peel_access_marker(resolved);
            if marker == Some(radix_types::AccessMarker::Copy)
                && self.types.is_scalar_for_access_marker(payload)
            {
                local.ty = Some(payload);
                true
            } else {
                false
            }
        } else {
            false
        };
        let loop_alias_source = local
            .init
            .as_ref()
            .and_then(super::loop_shape::direct_alias_source);
        if let Some(init) = &local.init
            && let Some(source) = lockstep_alias_source(init)
        {
            if local.mutable {
                self.loop_facts.lockstep_alias_unknown.insert(local.def_id);
            } else {
                self.loop_facts
                    .lockstep_path_aliases
                    .insert(local.def_id, source);
            }
        }

        // Preserve namespace identity across a direct local alias. Namespace
        // paths intentionally type as `ignotum`, which would otherwise let an
        // alias reach the dynamic-call hatch after its source name is gone.
        let namespace_alias = local.init.as_ref().is_some_and(|init| {
            matches!(&init.kind, HirExpressionKind::Path(def_id) if self.is_namespace_binding(*def_id))
        });

        // An immutable compile-time integer binding is a valid `axis`
        // argument. Record its exact value; a `var` binding is not
        // recorded, so a named mutable axis stays the named refusal. The
        // recorded value is what the declared cell holds after the store, not
        // the raw initializer (`fixum modulus<u8> k ← 256` holds 0), and a
        // cell that is not an integer is not recorded: `fractus k ← 1` must
        // not become a constant axis just because its initializer folds.
        if !local.mutable {
            let stored = local
                .init
                .as_ref()
                .and_then(|init| {
                    super::integer_range::const_int_value_resolved(
                        init,
                        &self.const_values.const_int_values,
                    )
                })
                .and_then(|value| self.stored_const_int(local.ty, value));
            if let Some(value) = stored {
                self.const_values
                    .const_int_values
                    .insert(local.def_id, value);
            }
        }
        if !local.mutable
            && self
                .const_values
                .compile_time_locals
                .contains(&local.def_id)
            && let Some(init) = local.init.as_ref()
            && let Some(value) = self.float_store_integer_value(local.ty, init)
        {
            self.const_values
                .float_store_int_values
                .insert(local.def_id, value);
        }
        if let Some(ty) = local.ty {
            let span = Self::local_init_span(local);
            self.reject_tensor_edge_policy_value_type(ty, span);
            self.validate_applied_policy_args(ty, span);
        }
        if local
            .init
            .as_ref()
            .is_some_and(|init| self.is_external_sermo_source(init))
        {
            self.external_sermo_locals.insert(local.def_id);
        }
        if local.is_await {
            self.check_await_local(local);
            return;
        }
        if let Some(init) = &local.init {
            self.reject_copy_into_value(init);
        }

        // Typechecking can wrap an initializer in an implicit store conversion.
        // Capture its policy-adjusted constant value before that rewrite.
        let authored_float = if !local.mutable
            && self
                .const_values
                .compile_time_locals
                .contains(&local.def_id)
        {
            local
                .init
                .as_ref()
                .and_then(|init| self.stored_const_float(local.ty, init))
        } else {
            None
        };
        let hole_slot = local
            .ty
            .is_none_or(|ty| self.is_infer(self.resolve_inferred_type(ty)));
        let mut inferred = match (&local.ty, &mut local.init) {
            (Some(ty), Some(init)) => {
                // A conversion-directed initializer (`sit T x ↤ value`) has
                // the binding itself as its assignment target; the written type
                // is the conversion destination. Make the binding visible to
                // lvalue resolution while the initializer is checked.
                if matches!(
                    init.kind,
                    HirExpressionKind::ConversionAssign { .. }
                        | HirExpressionKind::ShapedConversionAssign(_)
                ) {
                    self.insert_binding_with_scalar(local.def_id, *ty, false, local.mutable);
                }
                let inferred_slot = self.is_infer(self.resolve_inferred_type(*ty));
                let site = StoreSite::new(HirStoreKind::Declaration).named(local.name);
                let site = if inferred_slot {
                    site.hole_decl(local.mutable).inferred_from(Some(init.span))
                } else {
                    site
                };
                // `fixum T x = e` states a compile-time fact (an `=` position).
                let site = if self
                    .const_values
                    .compile_time_locals
                    .contains(&local.def_id)
                {
                    site.compile_time()
                } else {
                    site
                };
                // A declaration store is a pin boundary — opaque
                // initializer axes record runtime obligations against the
                // annotation's named size terms instead of failing the check.
                let init_id = init.id;
                let init_span = init.span;
                self.with_store_expr(init_id, |tc| {
                    let errors_before_init = tc.errors.len();
                    let init_ty = tc.check_store_expr(init, *ty, site);
                    if tc.tensor_policy.tensor_edge_policies
                        .shifted_expressions
                        .contains(&init_id)
                    {
                        let resolved_ty = tc.resolve_inferred_type(*ty);
                        if let Type::Tensor(element, _) = tc.types.get(resolved_ty) {
                            let element = *element;
                            let resolved_element = tc.resolve_inferred_type(element);
                            if !matches!(tc.types.get(resolved_element), Type::Option(_)) {
                                tc.invalid_operand_types(
                                    radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                                    init_span,
                                );
                            }
                        }
                    }
                    // An annotated declaration store folds static `const size`
                    // values into its affine extents; a provably negative extent
                    // fails the size lift at this store.
                    if let Type::Tensor(_, shape) = tc.types.get(*ty) {
                        let shape = *shape;
                        tc.reject_negative_static_affine_extents(shape, init_span);
                    }
                    if inferred_slot {
                        tc.store_state
                            .inferred_slot_sources
                            .insert(local.def_id, init_span);
                        if tc.body.posture.is_device_function() && is_untyped_int_literal_expr(init)
                        {
                            tc.warn_nucleum_untyped_int_literal(init_span);
                        }
                    }
                    let refused_value = tc.resolve_inferred_type(init_ty) == tc.error_type
                        && tc.errors[errors_before_init..].iter().any(|error| {
                            error.is_error() && is_store_value_refusal(error.diagnostic_id)
                        });
                    if !refused_value {
                        tc.unify_carrier_assign(
                            init_ty,
                            *ty,
                            init_span,
                            radix_diagnostics::DiagnosticId::InitializerAnnotationMismatch,
                        );
                    }
                    if scalar_copy_marker && !tc.is_text_scalar_index(init) {
                        tc.error_id_with_args(
                            SemanticErrorKind::LoweringError,
                            radix_diagnostics::DiagnosticId::ScalarAccessMarker,
                            init_span,
                            &[],
                        );
                    }
                });
                if self.types.is_own_view(*ty) {
                    self.check_own_bind_rhs(init);
                }
                // A `copy`-marked slot duplicates its source at acquisition;
                // refuse a value that holds a member with identity.
                self.refuse_copy_slot_of_nonduplicable(*ty, init.span);
                super::tensor_index::record_shape_witness_from_init(self, local.def_id, init);
                self.warn_union_annotation_guardrails(*ty, init.span);
                *ty
            }
            (Some(ty), None) => {
                // Bare-annotation locals carry neither an initializer span nor their own
                // declaration span, so this warning can only use the default empty span.
                self.warn_union_annotation_guardrails(*ty, radix_lexer::Span::default());
                // The same refusal for a declared-but-uninitialized `copy`
                // slot: the acquisition happens at its first store.
                self.refuse_copy_slot_of_nonduplicable(*ty, radix_lexer::Span::default());
                *ty
            }
            (None, Some(init)) => {
                let inferred = self.check_expr(init);
                if self.body.posture.is_device_function() && is_untyped_int_literal_expr(init) {
                    self.warn_nucleum_untyped_int_literal(init.span);
                }
                let site = StoreSite::new(HirStoreKind::Declaration).named(local.name);
                let inferred = self.word_inferred_slot(init, inferred, site);
                let inferred = self.strip_inferred_policy_int(init, inferred, local.mutable, site);
                let inferred = if local.mutable {
                    self.widen_mutable_inferred_scalar_literal(init, inferred)
                } else {
                    inferred
                };
                self.store_state
                    .inferred_slot_sources
                    .insert(local.def_id, init.span);
                super::tensor_index::record_shape_witness_from_init(self, local.def_id, init);
                inferred
            }
            (None, None) => self.fresh_infer(),
        };
        if !local.mutable
            && let Some(init) = local.init.as_ref()
            && let Some(coords) = self.known_point_coords(init)
        {
            self.flow.point_coords.insert(local.def_id, coords);
        }
        if local.size.is_static()
            && let Some(init) = local.init.as_mut()
            && let Some(value) =
                self.check_static_size_initializer(init, init.ty.unwrap_or(inferred))
        {
            self.const_values
                .static_size_values
                .insert(local.def_id, value);
            self.const_values
                .const_int_values
                .insert(local.def_id, i128::from(value));
            init.kind = HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value));
        }
        if !local.mutable
            && self
                .const_values
                .compile_time_locals
                .contains(&local.def_id)
            && let Some(init) = local.init.as_ref()
            && let Some(value) = authored_float
                .or_else(|| self.stored_const_float(local.ty.or(Some(inferred)), init))
        {
            self.const_values
                .const_float_values
                .insert(local.def_id, value);
        }
        if let Some(init) = local.init.as_ref() {
            let source_ty = self.resolve_inferred_type(init.ty.unwrap_or(inferred));
            // Hole unification peels access markers. Preserve the checked source
            // type so lowering and borrow analysis see a view, not a value.
            if hole_slot
                && !local.mutable
                && !self
                    .const_values
                    .compile_time_locals
                    .contains(&local.def_id)
                && matches!(init.kind, HirExpressionKind::Path(_))
                && self.types.is_ref_view(source_ty)
                && (self.types.is_bounded_buffer(source_ty)
                    || self.types.is_bounded_text(source_ty))
            {
                inferred = source_ty;
                local.ty = Some(source_ty);
            } else {
                self.reject_explicit_named_store(init, init.ty.unwrap_or(inferred), local.ty);
            }
            self.invalidate_assignments_in_expr(init);
        }

        if hole_slot
            && !local.mutable
            && let Some(init) = &local.init
        {
            self.record_exact_host_local(local.def_id, init, inferred);
        }
        if local.ty.is_none() {
            local.ty = Some(inferred);
        }
        super::tensor_index::record_kernel_slice_binding(
            self,
            local.def_id,
            local.mutable,
            local.init.as_ref(),
        );

        // An initializer that is an unresolved shifted view carries that mark
        // onto the binding, so a later use of the local is still refused until
        // the view is resolved.
        if let Some(init) = local.init.as_ref() {
            if self
                .tensor_policy
                .tensor_edge_policies
                .shifted_expressions
                .contains(&init.id)
            {
                self.tensor_policy
                    .tensor_edge_policies
                    .shifted_bindings
                    .insert(local.def_id);
            }
            if let Some(context) = self
                .tensor_policy
                .tensor_edge_policies
                .shifted_view_expressions
                .get(&init.id)
                .copied()
            {
                self.tensor_policy
                    .tensor_edge_policies
                    .shifted_view_bindings
                    .insert(local.def_id, context);
            }
        }

        // Whether the initializer is provably one scalar text; a later text
        // read of the binding may rely on it.
        let scalar_text = local
            .init
            .as_ref()
            .is_some_and(|init| self.is_provably_single_scalar_text(init));
        self.reject_read_only_share_into_var(local, inferred);
        self.record_binding_name(local.def_id, local.name);
        self.insert_binding_with_scalar(local.def_id, inferred, scalar_text, local.mutable);
        self.record_loop_local_alias(local.def_id, inferred, loop_alias_source);
        if namespace_alias {
            self.imports.namespace_aliases.insert(local.def_id);
        }
        if let Some(init) = local.init.as_ref() {
            self.promote_pending_when_degradation(local.def_id, init);
        }
        self.seed_let_range(local);
        if !local.mutable {
            self.const_locals.insert(local.def_id);
        }
    }

    /// `const` is deep: a plain `mut T y ← x` of a shareable (container or
    /// genus) value read through a `const` local or a module-level constant
    /// would make `y` a writable name for state `x` promises not to change.
    /// The legal spellings are `← copy x` (an independent value) and
    /// `← own x` (take it over); scalars copy by value and stay legal.
    ///
    /// Parameter sources are accepted here; the borrow pass prevents writes
    /// through their aliases. Reports SEM065 for constant sources.
    fn reject_read_only_share_into_var(&mut self, local: &HirLocal, slot_ty: TypeId) {
        if !local.mutable {
            return;
        }
        let Some(init) = local.init.as_ref() else {
            return;
        };
        let resolved = self.resolve_inferred_type(slot_ty);
        let (marker, payload) = self.types.peel_access_marker(resolved);
        // `copy`/`own` are the legal spellings; `mut`/`ref` views are the
        // borrow pass's rules.
        if marker.is_some() || !self.is_shareable_payload(payload) {
            return;
        }
        // A window `xs[lo ‥ hi]` is a copy, never a view, and the copy is
        // shallow: value elements share nothing with the source, so the
        // window owns every slot it holds and needs no `copy`. Reference
        // elements still alias their state and keep SEM065.
        if self.is_value_element_window(init) {
            return;
        }
        // A wrapper passes its value's state through unchanged, so any
        // read-only root among the value branches is enough to reject; when
        // the initializer is a bare call (no place roots at all), a
        // `de`-declared returned borrow (`→ de T`) may hand back the state of
        // any of the callee's matching `de` arguments or, for a method, its
        // receiver. A plain (`→ T`) call result is a fresh owned value and
        // stays legal.
        let Some(root) = Self::place_roots(init)
            .into_iter()
            .chain(self.call_result_alias_roots(init))
            .find(|root| {
                self.is_read_only_root(*root) && !self.read_only_param_roots.contains(root)
            })
        else {
            return;
        };
        let name_of = |checker: &Self, symbol: Option<Symbol>| {
            symbol
                .and_then(|symbol| checker.interner.map(|interner| interner.resolve(symbol)))
                .unwrap_or("value")
                .to_owned()
        };
        let binding_symbol = self
            .binding_names
            .get(&root)
            .copied()
            .or_else(|| self.resolver.get_symbol(root).map(|symbol| symbol.name));
        let binding = name_of(self, binding_symbol);
        let name = name_of(self, Some(local.name));
        self.error_id_with_args(
            SemanticErrorKind::ConstSharedIntoVar,
            radix_diagnostics::DiagnosticId::ConstSharedIntoVar,
            init.span,
            &[
                ("binding", binding),
                ("name", name),
                ("source", "constant".to_owned()),
            ],
        );
    }

    /// A `const` local, a module-level constant (an item with no local binding,
    /// the same test `check_lvalue` uses for `assignment_to_constant`), or a
    /// read-only (`unmarked`/`de`) parameter.
    fn is_read_only_root(&self, root: radix_hir::DefId) -> bool {
        self.const_locals.contains(&root)
            || self.read_only_param_roots.contains(&root)
            || (self.lookup_binding(root).is_none() && self.const_values.consts.contains_key(&root))
    }

    /// Every place a `de`-returning call can hand back.
    ///
    /// The result type must be a `ref` view (`→ de T`) of a shareable payload;
    /// a plain (owned) call result is a fresh value, not an alias, and
    /// contributes no root. For a free function the candidates are the
    /// arguments at the callee's `de` parameters of the returned payload type.
    /// A method is not in `self.callables.functions` (methods live in the struct and
    /// interface tables), so its signature is resolved from the receiver type;
    /// its `de` parameters are candidates too, and so is the receiver, whose
    /// state a method result can hand back.
    fn call_result_alias_roots(&self, init: &HirExpression) -> Vec<radix_hir::DefId> {
        let Some(result_ty) = init.ty else {
            return Vec::new();
        };
        let result_ty = self.resolve_inferred_type(result_ty);
        let (marker, payload) = self.types.peel_access_marker(result_ty);
        if !matches!(marker, Some(crate::AccessMarker::Ref)) || !self.is_shareable_payload(payload)
        {
            return Vec::new();
        }
        match &init.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                let HirExpressionKind::Path(callee_def) = &callee.kind else {
                    return Vec::new();
                };
                let Some(sig) = self.callables.functions.get(callee_def) else {
                    return Vec::new();
                };
                self.de_param_alias_roots(&sig.params, args, payload)
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let Some(receiver_ty) = receiver.ty else {
                    return Vec::new();
                };
                let receiver_ty = self.resolve_inferred_type(receiver_ty);
                let Some(sig) = self.lookup_method_signature(receiver_ty, *method) else {
                    return Vec::new();
                };
                let mut roots = self.de_param_alias_roots(&sig.params, args, payload);
                if let Some(root) = Self::place_root(receiver) {
                    roots.push(root);
                }
                roots
            }
            _ => Vec::new(),
        }
    }

    /// The argument places at a callee's `de` parameters whose type matches
    /// the returned payload. Arguments are matched by their current positional index; a
    /// missing, spread, or non-place argument contributes no root. The returned vector is a
    /// conservative list of candidates, not an exact alias set, and is not deduplicated.
    fn de_param_alias_roots(
        &self,
        params: &[ParamType],
        args: &[radix_hir::HirCallArg],
        payload: TypeId,
    ) -> Vec<radix_hir::DefId> {
        params
            .iter()
            .enumerate()
            .filter(|(_, param)| {
                param.mode == SemanticParamMode::Ref
                    && self.types.equals(
                        self.types
                            .peel_access_marker(self.resolve_inferred_type(param.ty))
                            .1,
                        payload,
                    )
            })
            .filter_map(|(index, _)| {
                let arg = args.get(index)?;
                if arg.spread {
                    return None;
                }
                Self::place_root(&arg.expr)
            })
            .collect()
    }

    /// A loop binder aliases its iterated source: when the source reads a
    /// read-only place, the binder is read-only too, so a later `varia y ← r`
    /// shares const state and is SEM065.
    ///
    /// A method-call source can alias its receiver the same way: the map
    /// `valores` view yields an array over the receiver's own value slots, so
    /// a binder over `p.valores()` aliases `p` exactly as a binder over a
    /// place rooted in `p` does.
    fn mark_read_only_itera_binder(&mut self, expr: &HirExpression) {
        let HirExpressionKind::For { binding, iter, .. } = &expr.kind else {
            return;
        };
        let Some(root) = self.itera_source_alias_root(iter) else {
            return;
        };
        if self.is_read_only_root(root) {
            self.const_locals.insert(*binding);
        }
    }

    /// The root of the place an `itera` source aliases, when it aliases one.
    ///
    /// A bare place chain is the place itself. A promoted collection method
    /// whose registry row is the `Values` view (`tabula.valores`) on a map or
    /// ledger receiver returns an array over the receiver's own values, so the
    /// receiver's root is the aliased place too.
    fn itera_source_alias_root(&self, iter: &HirExpression) -> Option<radix_hir::DefId> {
        if let Some(root) = Self::place_root(iter) {
            return Some(root);
        }
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &iter.kind else {
            return None;
        };
        if !self.is_receiver_values_view(receiver, *method, args.len()) {
            return None;
        }
        Self::place_root(receiver)
    }

    /// The registry classifies a promoted method on `receiver` as the
    /// collection `Values` view: its result is an array over the receiver's
    /// own values, not a fresh copy. The catalog is the authority; the lookup
    /// is pack-first, as in `check_intrinsic_method_call`: under a non-`la`
    /// pack only the active pack's surface spelling resolves (the canonical
    /// Latin name is not a legal method), while the `la` pack or no pack
    /// matches the canonical registry name.
    ///
    /// A spelling match alone is not the view: a user method that happens to
    /// share the name is an ordinary call. The receiver's type is read before
    /// `check_expr` has run, from the stamped expression type or the bound
    /// local's type, and a registry row counts only when its receiver family
    /// is one the type hosts (map and ledger both route to `Tabula`). With no
    /// type yet (a field-chain receiver) the spelling-and-arity match stands.
    fn is_receiver_values_view(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arg_count: usize,
    ) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        let name = interner.resolve(method);
        let families = self
            .values_view_receiver_type(receiver)
            .map(|ty| super::intrinsics::receiver_families(self.types.get(ty)));
        radix_intrinsics::INTRINSICS.iter().any(|entry| {
            entry.arg_count == arg_count
                && families.is_none_or(|families| families.contains(&entry.receiver))
                && radix_intrinsics::mir_collection_op(entry)
                    == Some(radix_types::MirCollectionOp::Values)
                && match self.config.locale_pack {
                    Some(pack) if pack.metadata.id != "la" => {
                        pack.intrinsic_surface(entry.faber_name) == name
                    }
                    _ => entry.faber_name == name,
                }
        })
    }

    /// The receiver's peeled type before `check_expr` has typed it: the
    /// stamped expression type, else the bound local's type for a bare path.
    fn values_view_receiver_type(&self, receiver: &HirExpression) -> Option<TypeId> {
        let ty = match (receiver.ty, &receiver.kind) {
            (Some(ty), _) => ty,
            (None, HirExpressionKind::Path(def_id)) => self.lookup_binding(*def_id)?.ty,
            (None, _) => return None,
        };
        let resolved = self.resolve_inferred_type(ty);
        Some(self.types.peel_access_marker(resolved).1)
    }

    /// A container or genus instance: a value a plain bind shares rather than
    /// copies.
    fn is_shareable_payload(&self, ty: TypeId) -> bool {
        let ty = self.resolve_inferred_type(ty);
        // A register-class `vector`/`matrix` copies on a plain bind, so it
        // is never a shared payload.
        if self.types.binds_by_sharing_through_option(ty) {
            return true;
        }
        match self.types.get(ty) {
            Type::Struct(_) | Type::Interface(_) => true,
            Type::Option(inner) | Type::Alias(_, inner) => self.is_shareable_payload(*inner),
            Type::Param(sym)
                if self.numeric_param_family(*sym)
                    == Some(radix_syntax::NumericParamKind::Page) =>
            {
                true
            }
            // A tuple or union holding a shareable member aliases that
            // member's state; a scalar-only aggregate still copies.
            Type::Tuple(members) | Type::Union(members) => members
                .iter()
                .any(|member| self.is_shareable_payload(*member)),
            // A bare generic parameter may instantiate to a scalar, so it is
            // not shareable on its own; its container members are caught once
            // the instantiation is resolved.
            _ => false,
        }
    }

    /// Whether `expr` is a window over a list whose elements are values, so
    /// the window's own slots share nothing with the source.
    ///
    /// A window is `xs[lo ‥ hi]`: the object is a list or bounded list and the
    /// index is an `Intervallum`, not a scalar element read. A bounded list
    /// keeps its size, so `BoundedArray` counts too.
    fn is_value_element_window(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Index(object, index) = &expr.kind else {
            return false;
        };
        let Some(index_ty) = index.ty else {
            return false;
        };
        if !matches!(
            self.types.get(self.resolve_inferred_type(index_ty)),
            Type::Range(..)
        ) {
            return false;
        }
        let Some(object_ty) = self.place_type(object) else {
            return false;
        };
        let object_ty = self.types.peel_access_marker(object_ty).1;
        let element = match self.types.get(object_ty) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => *element,
            _ => return false,
        };
        !self.is_shareable_payload(element)
    }

    /// The resolved type of a place expression: its stamped type, else the
    /// bound local's type for a bare path.
    fn place_type(&self, expr: &HirExpression) -> Option<TypeId> {
        let ty = match (expr.ty, &expr.kind) {
            (Some(ty), _) => ty,
            (None, HirExpressionKind::Path(def_id)) => self.lookup_binding(*def_id)?.ty,
            (None, _) => return None,
        };
        Some(self.resolve_inferred_type(ty))
    }

    /// Definition at the root of a path/field/index/deref chain, or `None` for non-places.
    /// The identity may name a local, parameter, or module item; this structural probe does
    /// not consult bindings, mutability, or the index expression's own roots.
    fn place_root(expr: &HirExpression) -> Option<radix_hir::DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => Self::place_root(object),
            _ => None,
        }
    }

    /// The local roots of every branch that can supply the value of `expr`.
    ///
    /// A wrapper does not copy the state its branches alias: both `Si` branch
    /// tails (the `c ✓ a ✗ b` conditional expression and `sin` chains), both
    /// coalesce operands, the inner of a `∷` ascription, and the tail
    /// expression of a block hand their value through unchanged, so every
    /// root is a candidate source for the binding. Calls and other unhandled value forms
    /// contribute no roots here; call-result borrows have a separate probe. The vector may
    /// contain duplicates and does not claim to be a complete alias analysis.
    fn place_roots(expr: &HirExpression) -> Vec<radix_hir::DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => vec![*def_id],
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => Self::place_roots(object),
            HirExpressionKind::If {
                then_block,
                else_block,
                ..
            } => {
                let mut roots = Self::block_tail_roots(then_block);
                if let Some(else_block) = else_block {
                    roots.extend(Self::block_tail_roots(else_block));
                }
                roots
            }
            HirExpressionKind::Binary(HirBinOp::Coalesce, left, right) => {
                let mut roots = Self::place_roots(left);
                roots.extend(Self::place_roots(right));
                roots
            }
            HirExpressionKind::Ascribe { source, .. } => Self::place_roots(source),
            HirExpressionKind::Block(block) => Self::block_tail_roots(block),
            _ => Vec::new(),
        }
    }

    /// The place roots of a block's value, when the tail supplies one.
    fn block_tail_roots(block: &HirBlock) -> Vec<radix_hir::DefId> {
        block
            .expr
            .as_deref()
            .map_or_else(Vec::new, Self::place_roots)
    }

    /// Check an await binding (`sit T x ↢ future`): the initializer is a
    /// promissum whose success payload lands in the slot.
    ///
    /// Requires an await-capable context (`current_await_context`); outside
    /// one the binding is refused by name. The initializer is checked as an
    /// ordinary expression and its success type taken, so a failable
    /// promissum's alternate channel must be handled here too. A declared
    /// annotation is either a store the awaited value narrows into — recorded
    /// on the local as `await_store`, because the awaited value has no
    /// expression node of its own — or an ordinary assignment check. The
    /// selected type and name are installed even after a diagnostic. With no initializer,
    /// the awaited payload is `error_type`; an authored annotation is still retained as the
    /// local's type. Only the integer/container narrowing probe sets `await_store`; this path
    /// does not run all the ordinary expression-store rules, but immutable await bindings still
    /// participate in deep-const alias checks.
    fn check_await_local(&mut self, local: &mut HirLocal) {
        if !self.body.posture.allows_await() {
            let span = Self::local_init_span(local);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AwaitBindRequiresAsyncContext,
                span,
            );
        }

        let awaited = if let Some(init) = &mut local.init {
            let future_ty = self.check_expr(init);
            let awaited = self.await_success_type(
                future_ty,
                init.span,
                radix_diagnostics::DiagnosticId::AwaitBindRequiresPromise,
            );
            super::tensor_index::record_shape_witness_from_init(self, local.def_id, init);
            self.invalidate_assignments_in_expr(init);
            awaited
        } else {
            self.error_type
        };

        let local_ty = if let Some(ty) = local.ty {
            // The awaited value is a store into the slot. A compatible
            // optional policy store needs no scalar conversion node.
            if self.optional_int_policy_store(awaited, ty).is_some() {
                ty
            } else if self.store_narrowing_target(awaited, ty).is_some() {
                // A narrowing integer result is checked under the slot's
                // policy after the await; the store rides the local.
                let site = StoreSite::new(HirStoreKind::AwaitBinding).named(local.name);
                local.await_store = Some(self.hir_store_site(site));
                ty
            } else {
                self.unify_assign_issue(
                    awaited,
                    ty,
                    Self::local_init_span(local),
                    radix_diagnostics::DiagnosticId::InitializerAnnotationMismatch,
                );
                ty
            }
        } else {
            local.ty = Some(awaited);
            awaited
        };

        let scalar_text = local
            .init
            .as_ref()
            .is_some_and(|init| self.is_provably_single_scalar_text(init));
        self.record_binding_name(local.def_id, local.name);
        self.insert_binding_with_scalar(local.def_id, local_ty, scalar_text, local.mutable);
        if !local.mutable {
            self.const_locals.insert(local.def_id);
        }
    }

    /// Check an await-spelled discard binding (`figendum T ? ← future`).
    ///
    /// The declaration keeps no local, so its initializer is an expression
    /// statement. Check the future as an ordinary expression, take its success
    /// payload through the same alternate-channel rules as a named await
    /// binding, and compare only that payload with the authored annotation.
    /// The discarded value is never stored, so no `await_store` witness is
    /// recorded.
    fn check_await_discard(&mut self, expr: &mut HirExpression) -> TypeId {
        if !self.body.posture.allows_await() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AwaitBindRequiresAsyncContext,
                expr.span,
            );
        }
        let expr_id = expr.id;
        let future_ty = match &mut expr.kind {
            HirExpressionKind::Await(inner) => {
                expr.ty = Some(self.vacuum_type());
                self.check_expr(inner)
            }
            _ => self.check_expr(expr),
        };
        let awaited = self.await_success_type(
            future_ty,
            expr.span,
            radix_diagnostics::DiagnosticId::AwaitBindRequiresPromise,
        );
        if let Some(slot_ty) = self
            .presentation
            .discard_binding_types
            .get(&expr_id)
            .copied()
        {
            self.unify_assign_issue(
                awaited,
                slot_ty,
                expr.span,
                radix_diagnostics::DiagnosticId::InitializerAnnotationMismatch,
            );
        }
        awaited
    }

    /// The success payload of a promissum type, reporting `issue` when the
    /// type awaits nothing.
    ///
    /// `promissum T` yields `T`. A failable promissum yields the success
    /// channel and routes the alternate channel through
    /// `check_await_alternate_channel`, which checks an active error sink or applies the
    /// unhandled-failure exemption for the main frame. Any other type is the named
    /// refusal and yields the error type, so checking continues. `issue` is the caller's
    /// diagnostic key for that refusal, and `span` identifies the await site. The type ID must
    /// belong to this checker's table. A failable promissum still returns its success type
    /// when the alternate-channel check reports an error; the diagnostic list is authoritative.
    /// This helper does not itself check whether the current context permits awaiting.
    ///
    /// # Panics
    ///
    /// Panics if an inspected type ID is outside the checker's type table.
    pub fn await_success_type(
        &mut self,
        future_ty: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        match self.types.get(self.resolve_inferred_type(future_ty)) {
            Type::Promise(inner) => *inner,
            Type::PromiseFailable(success, alternate) => {
                let success = *success;
                let alternate = *alternate;
                self.check_await_alternate_channel(alternate, span);
                success
            }
            _ => {
                self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                self.error_type
            }
        }
    }

    /// Route an awaited failable's alternate channel into the active error
    /// sink.
    ///
    /// A function or local `⇥` sink receives the channel by assignment; a
    /// trap sink accumulates into its hole. With no sink the failure is
    /// unhandled: the `main` frame is exempt (an unhandled failure there
    /// panics at run time, the same exemption a bare failable call gets),
    /// everything else is refused by name.
    fn check_await_alternate_channel(&mut self, alternate: TypeId, span: radix_lexer::Span) {
        let Some(error_ty) = self.body.error_sink.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            // A trap sink must accumulate this failure just like an ordinary failable
            // call; checking it against a fixed type would lose the trap's inferred union.
            ErrorSink::Trap { hole, .. } => self.trap_sink_type(hole),
        }) else {
            // An unhandled failure directly in `main {}` / `main async {}`
            // panics — the same main-frame exemption `reject_failable_call`
            // applies to a bare failable call. Helpers and closures clear the
            // frame and stay errors.
            if self.body.posture.in_main_frame() {
                return;
            }
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AwaitFailableRequiresAlternateExit,
                span,
            );
            return;
        };
        self.unify_assign_issue(
            alternate,
            error_ty,
            span,
            radix_diagnostics::DiagnosticId::AwaitFailableAlternateTypeMismatch,
        );
    }

    /// Check one statement for side effects on type state and lexical scope.
    ///
    /// Most expression-like constructs delegate to expression checking. The
    /// statement layer mainly enforces that discarded values are resolved and
    /// that `redde` is routed through the function-return accumulator instead of
    /// being treated as an ordinary expression result. The enclosing body context and any
    /// required lexical scope must already be active. Locals update binding and provenance
    /// tables, expression statements apply assertion refinements then invalidate facts affected
    /// by writes, and increment/decrement statements invalidate the target's facts too.
    ///
    /// Break/continue record loop alias exits but require no typing; thread returns only have their
    /// optional payload checked. Placement and whole-body control legality are not established
    /// by this method. It returns no status: consult the accumulated diagnostics after checking.
    ///
    /// # Panics
    ///
    /// Panics if a type ID inspected while checking belongs outside this checker's type table.
    pub fn check_stmt(&mut self, stmt: &mut HirStatement) {
        self.record_loop_alias_exit(stmt);
        match &mut stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(ty) = local.ty {
                    self.check_hashable_keys(ty, stmt.span);
                    self.validate_point_types_in_type(ty, stmt.span);
                }
                self.check_local(local);
            }
            HirStatementKind::Expr(expr) => {
                self.mark_read_only_itera_binder(expr);
                let original_expr_id = expr.id;
                let expr_ty = if self
                    .presentation
                    .discard_binding_awaits
                    .contains(&original_expr_id)
                {
                    self.check_await_discard(expr)
                } else if let Some(slot_ty) = self
                    .presentation
                    .discard_binding_types
                    .get(&original_expr_id)
                    .copied()
                {
                    self.with_store_expr(original_expr_id, |tc| {
                        let init_ty = tc.check_store_expr(
                            expr,
                            slot_ty,
                            StoreSite::new(HirStoreKind::Declaration),
                        );
                        tc.unify_carrier_assign(
                            init_ty,
                            slot_ty,
                            expr.span,
                            radix_diagnostics::DiagnosticId::InitializerAnnotationMismatch,
                        );
                    });
                    slot_ty
                } else {
                    self.check_expr(expr)
                };
                if expr.id != original_expr_id
                    && self
                        .presentation
                        .discard_binding_ids
                        .contains(&original_expr_id)
                {
                    self.presentation
                        .discard_binding_remaps
                        .insert(original_expr_id, expr.id);
                }
                if matches!(
                    self.types.get(self.resolve_inferred_type(expr_ty)),
                    Type::PromiseFailable(..)
                ) {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::FailablePromiseDropped,
                        expr.span,
                    );
                }
                // An `adfirma` whose condition narrows a binding holds
                // for the rest of the block (failure aborts before control
                // continues), so register the override after checking it.
                self.apply_assert_refinement(expr);
                self.invalidate_assignments_in_expr(expr);
                // A discarded value must still be resolvable: an inference
                // variable surviving to statement level has nothing left that
                // could constrain it.
                if self.is_infer(self.resolve_inferred_type(expr_ty)) {
                    let vacuum = self.vacuum_type();
                    self.unify_assign_issue(
                        expr_ty,
                        vacuum,
                        expr.span,
                        radix_diagnostics::DiagnosticId::IgnoredExpressionResultMustResolve,
                    );
                }
            }
            HirStatementKind::Return(value) => self.check_return(value.as_mut(), stmt.span),
            HirStatementKind::ReturnThread(value) => {
                if let Some(value) = value {
                    self.check_expr(value);
                }
            }
            HirStatementKind::ReduceNext(value) => {
                super::reduction::check_reduce_next(self, value, stmt.span);
            }
            HirStatementKind::Break(target) => {
                if let Some(target) = target {
                    self.check_targeted_control(true, target, stmt.span);
                }
            }
            HirStatementKind::Continue(target) => {
                if let Some(target) = target {
                    self.check_targeted_control(false, target, stmt.span);
                }
            }
            HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Pass => {}
            HirStatementKind::IncDec(inc_dec) => {
                self.check_inc_dec(inc_dec.op, &mut inc_dec.target, stmt.span);
                self.invalidate_assignments_in_expr(&inc_dec.target);
            }
            HirStatementKind::Guard(custodi) => {
                for clause in &mut custodi.clauses {
                    self.check_condition(&mut clause.cond);
                    self.check_block(&mut clause.body, None);
                }
            }
        }
    }

    /// Check a lexical block and return its value type.
    ///
    /// Blocks are expression-compatible in Faber, so callers can pass an
    /// expected type that guides only the trailing expression (`None` requests synthesis).
    /// The expectation does not establish a return contract or constrain explicit `redde`.
    /// A block without a tail produces `vacuum` only if it can complete normally.
    /// The block opens a
    /// lexical scope and an assert-refinement frame, both popped after the
    /// tail expression is checked, so refinements earned inside do not leak
    /// past the block; persistent field facts armed inside are dropped at
    /// the same boundary, while ones killed inside (a call or store in the
    /// block) stay dead for the continuation. All statements are visited in order, including those after a return.
    /// The returned type belongs to this checker's arena and can coexist with diagnostics;
    /// the block itself has no type field to populate. Child HIR IDs and types must belong to
    /// this analysis, and scope exit does not erase definition-keyed provenance side tables.
    ///
    /// # Panics
    ///
    /// Panics if a type ID inspected while checking belongs outside this checker's type table.
    pub fn check_block(&mut self, block: &mut HirBlock, expected: Option<TypeId>) -> TypeId {
        self.check_test_block(block, expected, None)
    }

    pub(super) fn check_test_block(
        &mut self,
        block: &mut HirBlock,
        expected: Option<TypeId>,
        test: Option<&radix_hir::HirTestMetadata>,
    ) -> TypeId {
        let field_at_entry = self.flow.field_facts.clone();
        let persistent_at_entry = self.flow.persistent_field_facts.clone();
        self.push_scope();
        self.push_assert_refinement_frame();
        let posture = self.body.posture;
        for (index, stmt) in block.statements.iter_mut().enumerate() {
            if let Some(test) = test {
                let index = u32::try_from(index).unwrap_or(u32::MAX);
                let is_async = test
                    .hook_bodies
                    .iter()
                    .find(|(range, _)| range.start <= index && index < range.end)
                    .map_or(test.is_async, |(_, async_)| *async_);
                self.body.posture = super::state::BodyPosture::for_function(
                    false,
                    false,
                    super::state::CallableSuspension::from_flags(is_async, false),
                    false,
                );
            }
            self.check_stmt(stmt);
        }
        if let Some(test) = test {
            self.body.posture = super::state::BodyPosture::for_function(
                false,
                false,
                super::state::CallableSuspension::from_flags(test.is_async, false),
                false,
            );
        }
        let ty = if let Some(expr) = &mut block.expr {
            self.check_expr_with_expected(expr, expected)
        } else {
            self.vacuum_type()
        };
        self.body.posture = posture;
        self.pop_assert_refinement_frame();
        self.pop_scope();
        self.restore_field_facts_at_block_exit(&field_at_entry, &persistent_at_entry);
        self.normal_block_type(block, ty)
    }

    pub(super) fn normal_block_type(&self, block: &HirBlock, ty: TypeId) -> TypeId {
        use crate::passes::normal_exit::Exits;
        if self.exit_analysis().block(block).has(Exits::NORMAL) || ty == self.error_type {
            ty
        } else {
            self.types.primitive(Primitive::Never)
        }
    }
}

/// Whether `id` already explains why an expression cannot supply a value to a store.
pub(super) const fn is_store_value_refusal(id: Option<radix_diagnostics::DiagnosticId>) -> bool {
    use radix_diagnostics::DiagnosticId;
    matches!(
        id,
        Some(
            DiagnosticId::IntegerToFloatRequiresConversion
                | DiagnosticId::AxisReductionExtentUnknown
                | DiagnosticId::AxisReductionMeanRequiresFloat
                | DiagnosticId::AxisReductionNotConstant
                | DiagnosticId::AxisReductionOutOfRange
                | DiagnosticId::AxisReductionRankUnsupported
                | DiagnosticId::AxisReductionRepeated
                | DiagnosticId::PositionalVariantConstructor
                | DiagnosticId::SpacePointExcludedByPredicate
        )
    )
}
