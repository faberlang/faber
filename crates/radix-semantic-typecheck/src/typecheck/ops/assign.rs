//! Assignment (`←`), conversion assignment (`↤`), and postfix update (`↑`/`↓`) checking.
//!
//! `expr.rs` delegates `Assign` and `ConversionAssign` here; `stmt.rs` delegates postfix
//! increment/decrement. Place validation lives in `access.rs`, store policy in `store.rs`,
//! and conversion routing in `convert.rs`.
//!
//! Checking invalidates target flow facts, validates lvalues, updates binding-level
//! shifted-view and namespace-alias facts on ordinary assignment, and verifies that
//! conversion assignment destinations contain no unresolved monomorphic inference holes.
//! Invalid source appends diagnostics without rolling back partial metadata updates.

use crate::passes::typecheck::TypeChecker;
use crate::passes::typecheck::store::StoreSite;
use crate::{Primitive, SemanticErrorKind, Type, TypeId};
use handroll::FxHashSet;
use radix_hir::{HirConversionTarget, HirExpression, HirExpressionKind};
use radix_lexer::{Span, Symbol};

impl TypeChecker<'_> {
    /// Check the writable place and integer category for postfix `↑`/`↓`.
    ///
    /// Both directions use the same check; `_op` is intentionally unused. Invalidates
    /// the target's flow facts and annotates it through `check_lvalue`. This does not
    /// calculate an updated value or prove absence of runtime overflow, and has no
    /// return type because it checks a statement. Write-once local legality is left
    /// to definite assignment rather than established by this check.
    ///
    /// # Errors
    ///
    /// Non-integers and decimal widths append an operand diagnostic at `span`;
    /// lvalue errors may also be recorded. Diagnostics do not undo target annotations
    /// or restore invalidated facts.
    pub fn check_inc_dec(
        &mut self,
        _op: radix_hir::HirIncDecOp,
        target: &mut HirExpression,
        span: Span,
    ) {
        self.invalidate_assignment_target(target);
        let target_ty = self.check_lvalue(target);
        if !self.is_integer(target_ty) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::PostfixIncDecIntOperand,
                span,
            );
        }
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(target_ty));
        if matches!(
            self.types.get(payload),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::PostfixIncDecIntOperand,
                span,
            );
        }
    }

    /// Check `target ← value` using the receiving place's type as store context.
    ///
    /// The resolved HIR operands and checker facts must describe the same analysis.
    /// Place validation belongs to `check_lvalue`; range and acquisition checks use
    /// `check_store_expr`. The ordinary path restores a saved bare-binding flow fact
    /// while checking the value, then records the store-index proof and invalidates
    /// the target again. Only binding type refinements are reinstated: invalidated range
    /// and field facts are not restored. A shader path accepts an `f32` three-vector
    /// into a bare-path four-vector target without normal carrier unification.
    ///
    /// Tracks unresolved shifted tensor views on bare bindings, clears stale view
    /// facts for other values, and rejects storing unresolved views into projections.
    /// A bare binding also gains or loses namespace-alias status according to whether
    /// its source is a direct namespace path. Own-view destinations check acquisition
    /// of the right-hand side. These metadata updates follow the ordinary store path;
    /// invalid-target, copy-refusal, and shader early returns do not perform them.
    /// This checks a store but does not execute one or enforce write-once local legality.
    ///
    /// # Errors
    ///
    /// Returns the destination type even after many store/type diagnostics, including
    /// lvalue diagnostics that retain a place type. A target typed as `error_type` or
    /// an unresolved projected edge view returns `error_type`. The value is still
    /// checked when the target has the error type or copy acquisition is refused.
    /// A failed check can leave inference and assignment metadata changed.
    pub fn check_assign(
        &mut self,
        target: &mut HirExpression,
        value: &mut HirExpression,
    ) -> TypeId {
        // The value is evaluated before the store takes effect, so a flow
        // fact on the target still holds for the value expression. Save it,
        // type the lvalue from the declared cell, re-arm the fact for the
        // value check, and drop it again once the store is checked.
        let saved_target_fact = match &target.kind {
            HirExpressionKind::Path(def_id) => {
                self.lookup_binding(*def_id).map(|info| (*def_id, info))
            }
            _ => None,
        };
        let saved_target_range = match &target.kind {
            HirExpressionKind::Path(def_id)
                if self
                    .lookup_binding(*def_id)
                    .is_some_and(|info| self.is_plain_integer(info.ty)) =>
            {
                self.flow.range_flow.get(*def_id).cloned()
            }
            _ => None,
        };
        if let HirExpressionKind::Path(def_id) = &target.kind
            && self.is_external_sermo_source(value)
        {
            // Keep this as a may-origin fact: a store in one branch must not
            // erase an external origin from another control-flow path.
            self.external_sermo_locals.insert(*def_id);
        }
        let loop_alias_source = super::super::loop_shape::direct_alias_source(value);
        let saved_field_fact = super::super::control::field_path_key(target)
            .filter(|(_, path)| !path.is_empty())
            .and_then(|key| {
                self.flow
                    .field_facts
                    .get(&key)
                    .or_else(|| self.flow.persistent_field_facts.get(&key))
                    .copied()
                    .map(|ty| (key, ty))
            });
        // A projected store cannot invalidate ranges until after its operands and
        // value are evaluated. Effects encountered while checking them still kill facts.
        if !matches!(target.kind, HirExpressionKind::Index(..)) {
            self.invalidate_assignment_target(target);
        }
        let target_ty = self.check_lvalue(target);
        if target_ty == self.error_type {
            self.check_expr(value);
            self.invalidate_assignment_target(target);
            return self.error_type;
        }
        self.check_loop_shape_map_store(target, target.span, "[] ←");
        if self.reject_copy_into_value(value) {
            self.check_expr(value);
            self.invalidate_assignment_target(target);
            return target_ty;
        }
        let site = self.assignment_store_site(target);
        if let Some((def_id, info)) = saved_target_fact {
            self.reinstate_flow_fact(def_id, info);
            // WHY: the RHS is evaluated before the store overwrites `def_id`, so plain
            // integer reads in `value` (e.g. `acc ← acc + 1`) observe the pre-store interval.
            if let Some(range) = saved_target_range.as_ref() {
                self.flow.range_flow.assume(def_id, range);
            }
        }
        if let Some((key, ty)) = saved_field_fact {
            self.flow.field_facts.insert(key, ty);
        }
        let errors_before_value = self.errors.len();
        let value_ty = self.check_store_expr(value, target_ty, site);
        // A value the store check already refused keeps its primary
        // diagnostic; repeating it as an assignment mismatch would only
        // restate the same violation on the same expression.
        let refused_value = self.resolve_inferred_type(value_ty) == self.error_type
            && self.errors[errors_before_value..].iter().any(|error| {
                error.is_error() && super::super::stmt::is_store_value_refusal(error.diagnostic_id)
            });
        // The borrow pass diagnoses stores of bounded ref views. Keep the
        // marker refusal for all other named values and construction sites.
        let source_ty = self.resolve_inferred_type(value_ty);
        if !(matches!(value.kind, HirExpressionKind::Path(_))
            && self.types.is_ref_view(source_ty)
            && (self.types.is_bounded_buffer(source_ty) || self.types.is_bounded_text(source_ty)))
        {
            self.reject_explicit_named_store(value, value_ty, Some(target_ty));
        }
        // Compute the post-evaluation RHS range before invalidating `target` so
        // self-updates (`acc ← acc + 1`) see pre-store bounds, while any call/mutation
        // inside `value` has already taken effect on `range_flow`.
        let assigned_range = (!refused_value).then(|| self.range_of_expr(value));
        let pre_store_snap = self.flow.range_flow.snapshot();
        // The store happens after its right-hand side: prove an indexed target
        // against the facts that survive it.
        self.record_store_index_proof(target);
        self.invalidate_assignment_target(target);
        if let Some(range) = assigned_range {
            if let HirExpressionKind::Path(def_id) = target.kind {
                self.promote_pending_when_degradation(def_id, value);
            }
            self.record_mut_store_fact_degradation(
                target,
                saved_target_range.as_ref(),
                &pre_store_snap,
                &range,
                target.span,
            );
            self.seed_assigned_integer_range(target, range);
        }
        if let HirExpressionKind::Path(def_id) = &target.kind {
            self.seed_text_binding_facts(*def_id, value);
        }
        if !self.update_assigned_edge_view_facts(target, value) {
            return self.error_type;
        }
        if !refused_value {
            if let HirExpressionKind::Path(def_id) = target.kind {
                let escape_ty = self.witness_escape_source_ty(value, value_ty);
                self.check_family_witness_escape_at_assign(def_id, escape_ty, value.span);
            }
            self.unify_carrier_assign(
                value_ty,
                target_ty,
                value.span,
                radix_diagnostics::DiagnosticId::AssignmentTypeMismatch,
            );
        }
        self.update_assigned_namespace_alias(target, value);
        self.update_loop_assigned_alias(target, loop_alias_source);
        if self.types.is_own_view(target_ty) {
            self.check_own_bind_rhs(value);
        }
        target_ty
    }

    /// Track unresolved shifted tensor views on bare bindings and reject projected targets.
    fn update_assigned_edge_view_facts(
        &mut self,
        target: &HirExpression,
        value: &HirExpression,
    ) -> bool {
        let unresolved_edge_view = self
            .tensor_policy
            .tensor_edge_policies
            .shifted_expressions
            .contains(&value.id);
        let edge_view_context = self
            .tensor_policy
            .tensor_edge_policies
            .shifted_view_expressions
            .get(&value.id)
            .copied();
        if unresolved_edge_view {
            let HirExpressionKind::Path(binding) = &target.kind else {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                    value.span,
                );
                return false;
            };
            self.tensor_policy
                .tensor_edge_policies
                .shifted_bindings
                .insert(*binding);
            if let Some(context) = edge_view_context {
                self.tensor_policy
                    .tensor_edge_policies
                    .shifted_view_bindings
                    .insert(*binding, context);
            }
            return true;
        }
        if let HirExpressionKind::Path(binding) = &target.kind {
            self.tensor_policy
                .tensor_edge_policies
                .shifted_bindings
                .remove(binding);
            self.tensor_policy
                .tensor_edge_policies
                .shifted_view_bindings
                .remove(binding);
        }
        true
    }

    /// Update whether a bare assigned binding aliases a namespace binding.
    fn update_assigned_namespace_alias(&mut self, target: &HirExpression, value: &HirExpression) {
        let HirExpressionKind::Path(binding) = &target.kind else {
            return;
        };
        if self.lookup_binding(*binding).is_none() {
            return;
        }
        let namespace_alias = matches!(
            &value.kind,
            HirExpressionKind::Path(source) if self.is_namespace_binding(*source)
        );
        if namespace_alias {
            self.imports.namespace_aliases.insert(*binding);
        } else {
            self.imports.namespace_aliases.remove(binding);
        }
    }

    /// Build assignment diagnostic context from the receiving place.
    ///
    /// Bare bindings contribute their name and optional inferred-type source;
    /// fields contribute their field name. Missing metadata and other projections
    /// leave those details absent rather than inventing a source or display name.
    fn assignment_store_site(&self, target: &HirExpression) -> StoreSite {
        let site = StoreSite::new(radix_hir::HirStoreKind::Assignment);
        match &target.kind {
            HirExpressionKind::Path(def_id) => {
                let site =
                    site.inferred_from(self.store_state.inferred_slot_sources.get(def_id).copied());
                match self.binding_names.get(def_id) {
                    Some(name) => site.named(*name),
                    None => site,
                }
            }
            HirExpressionKind::Field(_, name) => site.named(*name),
            _ => site,
        }
    }

    /// Check conversion-directed assignment (`target ↤ source`) against a place type.
    ///
    /// Validate the place and invalidate its flow facts before checking the source.
    /// The destination must have no hole detected by `destination_type_has_inference_hole`;
    /// it is not inferred from the source. Delegate conversion admission to `check_conversion`
    /// using that destination. `params` are conversion-policy symbols from this
    /// analysis's interner; an empty slice supplies no policy arguments. `recovery`
    /// is an inline conversion-failure fallback, or `None` when absent, and is passed
    /// through to the conversion checker. Unlike `check_assign`, this path neither
    /// reinstates a saved binding refinement for the source nor records a post-source
    /// store-index proof or updates shifted-view/namespace-alias binding metadata.
    ///
    /// # Errors
    ///
    /// Returns `error_type` for a target with the error type, a detected destination
    /// hole, or an otherwise successful enum (`Ordo`) conversion route, since assignment
    /// HIR cannot carry that route. Other lvalue/conversion diagnostics can accompany
    /// the returned destination type. Invalid-target/copy-refusal paths still check the
    /// source but do not visit recovery here. Registered conversion-function routes
    /// are not rejected by this local gate, but the local `route` is not retained on
    /// assignment HIR; a destination type alone does not certify a preserved route.
    pub fn check_conversion_assign(
        &mut self,
        expr_id: radix_hir::HirId,
        target: &mut HirExpression,
        source: &mut HirExpression,
        mut recovery: Option<&mut HirExpression>,
        params: &[Symbol],
        span: Span,
    ) -> TypeId {
        let saved_target_fact = match &target.kind {
            HirExpressionKind::Path(def_id) => {
                self.lookup_binding(*def_id).map(|info| (*def_id, info))
            }
            _ => None,
        };
        let saved_target_range = match &target.kind {
            HirExpressionKind::Path(def_id)
                if self
                    .lookup_binding(*def_id)
                    .is_some_and(|info| self.is_plain_integer(info.ty)) =>
            {
                self.flow.range_flow.get(*def_id).cloned()
            }
            _ => None,
        };
        self.invalidate_assignment_target(target);
        let target_ty = self.check_lvalue(target);
        if target_ty == self.error_type {
            self.check_expr(source);
            self.invalidate_assignment_target(target);
            return self.error_type;
        }
        self.check_loop_shape_map_store(target, span, "[] ↤");
        if self.reject_copy_into_value(source) {
            self.check_expr(source);
            self.invalidate_assignment_target(target);
            return target_ty;
        }
        // The destination type must resolve before conversion checking: an
        // inference-hole destination (e.g. `sit xs ← []`) cannot name a
        // conversion target.
        let target_resolved = self.resolve_inferred_type(target_ty);
        if self.destination_type_has_inference_hole(target_resolved) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ConversionAssignInferenceHoleDestination,
                target.span,
            );
            self.check_expr(source);
            self.invalidate_assignment_target(target);
            return self.error_type;
        }
        if let Some((def_id, info)) = saved_target_fact {
            self.reinstate_flow_fact(def_id, info);
            // WHY: source and fallback evaluate before the store overwrites `def_id`,
            // so self-referential `v ↤ v + 1` observes pre-store intervals.
            if let Some(range) = saved_target_range.as_ref() {
                self.flow.range_flow.assume(def_id, range);
            }
        }
        let mut conversion_target = HirConversionTarget::Type(target_ty);
        let mut route = None;
        let admit_slice = self.body.posture.is_nucleum_entry()
            && recovery.is_none()
            && params.is_empty()
            && matches!(
                self.types
                    .get(self.types.peel_access_marker(target_resolved).1),
                Type::Vector(_, _)
            );
        let saved_admit = self.expr_handoff.admit_kernel_vector_slice_expr;
        if admit_slice {
            self.expr_handoff.admit_kernel_vector_slice_expr = Some(source.id);
        }
        let result_ty = self.check_conversion_with_id(
            expr_id,
            source,
            &mut conversion_target,
            params,
            recovery.as_deref_mut(),
            &mut route,
            true,
            span,
        );
        self.expr_handoff.admit_kernel_vector_slice_expr = saved_admit;
        // `↤` carries no conversion row to its backends yet: an `ordo` row
        // fails closed here instead of reaching emission unrouted. Write
        // `target ← source ↦ T` instead.
        // This route gate does not reject registered conversion functions.
        if matches!(route, Some(radix_hir::HirConversionRoute::Enum { .. }))
            && result_ty != self.error_type
        {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ConversionAssignRouteUnsupported,
                span,
            );
            self.invalidate_assignment_target(target);
            return self.error_type;
        }
        let assigned_range = (result_ty != self.error_type).then(|| {
            self.integer_conversion_assign_range(
                target_resolved,
                source,
                recovery.as_deref(),
                params,
                route.is_none(),
            )
        });
        let pre_store_snap = self.flow.range_flow.snapshot();
        self.invalidate_assignment_target(target);
        if let Some(range) = assigned_range {
            self.record_mut_store_fact_degradation(
                target,
                saved_target_range.as_ref(),
                &pre_store_snap,
                &range,
                span,
            );
            self.seed_assigned_integer_range(target, range);
        }
        self.invalidate_loop_alias_binding(target);
        target_ty
    }

    /// Probe conversion destinations for unresolved monomorphic type variables.
    ///
    /// Walks the explicitly handled containers, references, aliases, tuples, unions,
    /// and applied type arguments with a visited set. It does not inspect size/index
    /// arguments, union inference holes, marker holes, or unlisted type variants;
    /// queue/stack elements and function signatures are among the unvisited edges.
    /// Thus `false` is this probe's result, not proof that every kind of inference
    /// state in an arbitrary type graph is resolved.
    pub(in super::super) fn destination_type_has_inference_hole(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.destination_type_has_inference_hole_inner(ty, &mut seen)
    }

    /// Walk supported type edges once per resolved `TypeId` to avoid revisiting cycles.
    ///
    /// `seen` belongs to one destination probe. Revisiting an ID contributes no new
    /// hole; only an encountered `Type::Infer` returns `true` directly.
    fn destination_type_has_inference_hole_inner(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert(resolved) {
            return false;
        }
        match self.types.get(resolved) {
            Type::Infer(_) => true,
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparse(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Option(inner) => self.destination_type_has_inference_hole_inner(*inner, seen),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.destination_type_has_inference_hole_inner(*key, seen)
                    || self.destination_type_has_inference_hole_inner(*value, seen)
            }
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.destination_type_has_inference_hole_inner(*inner, seen)
            }
            Type::Union(types) => types
                .iter()
                .any(|member| self.destination_type_has_inference_hole_inner(*member, seen)),
            Type::Tuple(types) => types
                .iter()
                .any(|member| self.destination_type_has_inference_hole_inner(*member, seen)),
            Type::Applied(base, args) => {
                self.destination_type_has_inference_hole_inner(*base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.destination_type_has_inference_hole_inner(*id, seen)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            _ => false,
        }
    }
}
