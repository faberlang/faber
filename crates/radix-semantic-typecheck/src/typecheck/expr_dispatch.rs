//! Whole-expression kind dispatch for `TypeChecker::check_expr_with_expected`.
//!
//! One match arm per HIR expression kind, between the caller's desugar/preflight
//! stage and its store/expected-type funnel. The arms mutate the node in place:
//! inferred targets, comma-head coordinates, conversion routes, and tensor edge
//! facts are written onto the same HIR. Two arms refuse with an early return
//! that skips the caller's common tail; `KindCheck::Refused` carries that result
//! so the caller can return it before annotating or coercing the node. A
//! concrete field walk is unrolled by the caller after this borrow is released.
//!
//! The dispatch owns no state of its own: it reads and mutates only the
//! checker, the node, and the expected/store context the caller hands it.
//! Diagnostics accumulate as in the rest of typechecking, and recovery uses
//! `error_type` or a context-specific type, never a backend fallback.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

/// Result of the whole-expression kind dispatch.
pub(super) enum KindCheck {
    /// An arm returned early; the caller returns this type without its tail.
    Refused(TypeId),
    /// The node was checked; the caller applies the in-place rewrites the
    /// match prepared and then runs its store/expected-type funnel.
    Checked {
        ty: TypeId,
        field_walk: Option<super::for_fields::FieldWalk>,
        rewrite_copy_into_to_sink: bool,
        rewrite_shaped_compare: Option<super::ops::shaped_compare::ShapedCompareRewrite>,
    },
}

impl TypeChecker<'_> {
    /// Check one node by kind and return its synthesized type.
    ///
    /// `expected` is the constructor context the preflight stage selected and
    /// `store` is this node's own store site. `empty_refused` marks an `empty`
    /// whose dense refusal was already named, so the node takes its slot type.
    /// Arms that refuse return `KindCheck::Refused`; every other arm mutates the
    /// node and returns its type with the field walk and copy-into rewrite the
    /// caller applies once the borrow on `expr.kind` ends.
    pub(super) fn dispatch_expr_kind(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
        store: Option<StoreSite>,
        empty_refused: bool,
    ) -> KindCheck {
        let mut rewrite_copy_into_to_sink = false;
        let mut rewrite_shaped_compare: Option<super::ops::shaped_compare::ShapedCompareRewrite> =
            None;
        let mut width_rewrite = None;
        // A concrete field walk is unrolled at typecheck; the checked pieces
        // replace the authored `Itera` node after the caller releases the borrow.
        let mut field_walk: Option<super::for_fields::FieldWalk> = None;

        // Direct `call '<route>' [(opener)] [⊥ default]` on a declared non-generator
        // `answer` evaluates directly to its reply type `R` without authored `↦ R`.
        if let HirExpressionKind::CallDefault { body, default, .. } = &mut expr.kind
            && body.statements.is_empty()
            && body
                .expr
                .as_deref()
                .is_some_and(|inner| !self.glyph_ids.contains(&inner.id))
            && let Some(route_types) = body.expr.as_deref().and_then(|inner| match &inner.kind {
                HirExpressionKind::Route { route, .. } => {
                    self.imports.ad_routes.get(route).copied()
                }
                _ => None,
            })
            && !matches!(
                route_types.kind,
                crate::file_interface::RouteHandlerKind::Cursor
                    | crate::file_interface::RouteHandlerKind::AsyncCursor
            )
            && let Some(inner_route) = body.expr.take()
        {
            let recovery = std::mem::replace(
                default,
                Box::new(HirExpression {
                    id: expr.id,
                    kind: HirExpressionKind::Error,
                    ty: None,
                    span: expr.span,
                }),
            );
            self.presentation.direct_route_call_ids.push(expr.id);
            expr.kind = HirExpressionKind::Conversion {
                source: inner_route,
                target: radix_hir::HirConversionTarget::Type(route_types.reply),
                params: Vec::new(),
                recovery: Some(recovery),
                route: None,
                implicit: None,
            };
        } else if let HirExpressionKind::Route { route, opener } = &mut expr.kind
            && !self.glyph_ids.contains(&expr.id)
            && let Some(route_types) = self.imports.ad_routes.get(route).copied()
        {
            if matches!(
                route_types.kind,
                crate::file_interface::RouteHandlerKind::Cursor
                    | crate::file_interface::RouteHandlerKind::AsyncCursor
            ) {
                let route_sym = *route;
                self.check_ad_expr(route_sym, opener.as_deref_mut(), expr.span);
                self.ad_route_error(
                    radix_diagnostics::DiagnosticId::CallGeneratorRouteRequiresOpen,
                    route_sym,
                    expr.span,
                );
                return KindCheck::Refused(self.error_type);
            }
            let conv_id = self.fresh_hir_id();
            let inner_route = HirExpression {
                id: expr.id,
                kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
                ty: None,
                span: expr.span,
            };
            expr.id = conv_id;
            self.presentation.direct_route_call_ids.push(conv_id);
            expr.kind = HirExpressionKind::Conversion {
                source: Box::new(inner_route),
                target: radix_hir::HirConversionTarget::Type(route_types.reply),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            };
        }

        let ty = match &mut expr.kind {
            HirExpressionKind::Path(def_id) => self.check_path(*def_id, expr.span),
            // A math atom is an exact real: a decimal slot rounds its digits
            // half-even at the store (`decimal_text_to_carrier`), where a
            // written literal with excess digits is a precision error.
            HirExpressionKind::Literal(HirLiteral::FloatText { .. })
                if self.glyph_ids.contains(&expr.id)
                    && let Some(decimal_ty) = self.expected_decimal_slot_type(expected) =>
            {
                decimal_ty
            }
            HirExpressionKind::Literal(lit) => {
                let ty = self.literal_type(lit, expr.span, expected);
                self.retype_integer_constant_as_float(lit, ty);
                ty
            }
            // The refusal is already named; typing the node as its slot keeps
            // the follow-on store checks from piling mismatches on top of it.
            HirExpressionKind::Empty if empty_refused => expected.unwrap_or(self.error_type),
            HirExpressionKind::Empty => self.check_vacua(expected, expr.span),
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(
                    *op,
                    HirBinOp::Between
                        | HirBinOp::NotBetween
                        | HirBinOp::InRange
                        | HirBinOp::NotInRange
                ) =>
            {
                // The right operand's type picks range or collection, including
                // when a previously resolved range-membership node is rechecked.
                self.check_membership(expr.id, op, lhs, rhs)
            }
            HirExpressionKind::Binary(
                op @ (HirBinOp::Contains | HirBinOp::NotContains),
                lhs,
                rhs,
            ) => {
                // Reverse membership preserves written operand order and negation
                // across collections, ranges, spaces, and text carriers.
                self.check_reverse_membership(expr.id, *op, lhs, rhs, expr.span)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let ty = if *op == HirBinOp::Coalesce && self.coalesce_each_ids.contains(&expr.id) {
                    self.check_coalesce_each(lhs, rhs)
                } else {
                    self.check_binary(expr.id, *op, lhs, rhs, expected)
                };
                self.tensor_policy
                    .tensor_edge_policies
                    .word_routes
                    .remove(&expr.id);
                if let Some(route) =
                    radix_hir::word_route_for_binary(*op, lhs.ty, rhs.ty, self.types)
                {
                    self.tensor_policy
                        .tensor_edge_policies
                        .word_routes
                        .insert(expr.id, route);
                }
                ty
            }
            HirExpressionKind::Unary(op, operand) => {
                self.check_unary(expr.id, *op, operand, expected)
            }
            HirExpressionKind::Call(callee, type_args, args, conversion) => {
                if self.parenthesized_calls.contains(&expr.id)
                    && let HirExpressionKind::Path(def) = callee.kind
                    && self.variants.variant_parent.contains_key(&def)
                {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::PositionalVariantConstructor,
                        callee.span,
                    );
                    self.typecheck_call_arg_exprs(args);
                    return KindCheck::Refused(self.error_type);
                }
                // Nested calls each own their argument contracts; the id is
                // the diagnostic anchor while the arguments are checked.
                let ty = self.with_shape_call(expr.id, |tc| {
                    let result = tc.check_call(callee, type_args, args, expected);
                    if tc.config.target == radix_target::Target::HirFaber
                        && let HirExpressionKind::Path(def) = callee.kind
                        && let Some(sig) = tc.callables.functions.get(&def).cloned()
                    {
                        tc.canonicalize_call_policy_args(&sig, type_args);
                    }
                    result
                });
                // A conversion-function route resolved while checking the
                // callee or arguments is attached to the node here.
                *conversion = self.expr_handoff.pending_conversion.take();
                // A call may write any mutable source it can reach unless its
                // callable summary proves it is pure and grants no write access;
                // arguments were evaluated first.
                if !self.is_read_only_call(callee, args) {
                    self.kill_mutable_source_ranges();
                }
                self.kill_persistent_field_facts();
                ty
            }
            HirExpressionKind::Gradient { .. } => {
                // Fail closed: this dispatcher has no implemented operand,
                // selector, or result typing for gradients. Do not let the
                // represented HIR form reach a consumer as an accepted value.
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SemanticGradientExpressionUnsupported,
                    expr.span,
                );
                self.error_type
            }
            HirExpressionKind::CopyInto { target, value } => {
                let decision = self.check_copy_into(target, value, expr.span);
                let ty = match decision {
                    super::call::CopyIntoDecision::Checked(ty) => ty,
                    super::call::CopyIntoDecision::Sink(resolved) => {
                        rewrite_copy_into_to_sink = true;
                        self.check_sink_pair(target, value, resolved, expr.span)
                    }
                };
                self.kill_mutable_source_ranges();
                self.kill_persistent_field_facts();
                ty
            }
            HirExpressionKind::SinkInto { sink, item } => {
                let ty = self.check_sink_into(sink, item, expr.span);
                self.kill_mutable_source_ranges();
                self.kill_persistent_field_facts();
                ty
            }
            HirExpressionKind::Format { value, spec } => {
                super::format::check_format_expr(self, value, *spec, expr.span)
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) => {
                let saved_shaped_compare = self.expr_handoff.pending_shaped_compare.take();
                let ty = self.with_shape_call(expr.id, |tc| {
                    tc.check_method_call(receiver, name, type_args, args, expected)
                });
                rewrite_shaped_compare = self.expr_handoff.pending_shaped_compare.take();
                self.expr_handoff.pending_shaped_compare = saved_shaped_compare;
                *conversion = self.expr_handoff.pending_conversion.take();
                self.record_inferred_sermo_view_type_arg(receiver, *name, type_args, ty);
                // Mutating intrinsic, closure call or ordinary method: any of
                // them may write a reachable mutable source. The exemptions are
                // a registry intrinsic that only reads (`longitudo`, `apud`,
                // `sectio`, ...), a pure imported namespace function, a pure
                // readonly nominal method, or a pure callable field.
                // `check_method_call` has canonicalized intrinsic and imported
                // method names; do not translate them as reader surfaces again
                // when classifying the outer call's effect.
                if !self.is_read_only_method_call(receiver, *name, args) {
                    self.kill_mutable_source_ranges();
                    self.kill_persistent_field_facts();
                }
                ty
            }
            HirExpressionKind::Field(object, name) => {
                if let HirExpressionKind::Path(def) = object.kind
                    && let Some(member) = self.interner.map(|i| i.resolve(*name).to_owned())
                    && (self.resolver.width_marker(def).is_some()
                        || self.fn_scope.generics.width_params.contains_key(&def))
                {
                    let width = self.resolver.width_marker(def);
                    let param = self.fn_scope.generics.width_params.get(&def).copied();
                    let allowed = if let Some(width) = width {
                        radix_types::numeric_width::width_constant(width, &member).is_some()
                    } else {
                        use radix_syntax::NumericParamKind as N;
                        use radix_types::TypeParamConstraint as C;
                        let constraint = match param.and_then(|(_, family)| family) {
                            Some(N::Signed) => C::Signed,
                            Some(N::Unsigned) => C::Unsigned,
                            Some(N::Float) => C::Float,
                            _ => C::Any,
                        };
                        constraint.supports_width_constant(&member)
                    };
                    if !allowed {
                        let span = radix_lexer::Span::new(
                            expr.span.end.saturating_sub(member.len() as u32),
                            expr.span.end,
                        );
                        self.error_id_with_args(
                            SemanticErrorKind::MemberUndefined,
                            radix_diagnostics::DiagnosticId::WidthConstantUnknown,
                            span,
                            &[("member", member)],
                        );
                        self.error_type
                    } else if let Some(width) = width {
                        let ty = self
                            .resolver
                            .get_symbol(def)
                            .and_then(|s| s.ty)
                            .unwrap_or_else(|| {
                                let prim = if width.float_format().is_some() {
                                    Primitive::Float
                                } else {
                                    Primitive::Int
                                };
                                self.types.sized_numeric(prim, width)
                            });
                        width_rewrite = Some((width, member));
                        ty
                    } else {
                        self.types.intern(Type::Param(param.expect("parameter").0))
                    }
                } else {
                    self.check_field(object, *name)
                }
            }
            HirExpressionKind::Index(object, index) => {
                let ty = self.check_index(object, index);
                super::tensor_index::check_kernel_slice_access(self, object, index);
                // An index read whose components are all proven records its
                // proof, keyed by node id, for the shape-obligation discharge.
                self.record_index_proof(expr.id, object, index);
                self.record_field_access_fact(expr.id, object, index, false);
                ty
            }
            HirExpressionKind::OptionalChain(object, chain) => {
                self.check_optional_chain(object, chain, expr.span)
            }
            HirExpressionKind::NonNull(object, chain) => {
                self.check_non_null(object, chain, expr.span)
            }
            HirExpressionKind::Block(block) => {
                if block.breakable.is_some() {
                    self.presentation.control_destinations.push((
                        expr.id,
                        radix_hir::ControlDestinations::Targetable(vec![
                            radix_hir::TargetDescriptor {
                                target_id: radix_hir::ControlTargetId::Breakable(expr.id),
                                coordinates: Vec::new(),
                                operations: radix_hir::ControlOperations::BreakOnly,
                                boundary: radix_hir::ControlBoundary::Sequential,
                            },
                        ]),
                    ));
                }
                self.check_block(block, expected)
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.check_if(
                expr.id,
                cond,
                then_block,
                then_catch.as_deref_mut(),
                else_block.as_mut(),
                expected,
            ),
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => self.check_match(scrutinees, arms, expected),
            HirExpressionKind::PolicyDispatch {
                param,
                param_span,
                arms,
                ..
            } => self.check_policy_dispatch(*param, *param_span, arms, expected),
            HirExpressionKind::PolicyTest {
                param,
                member,
                member_span,
                ..
            } => self.check_policy_test(*param, *member, *member_span, expr.span),
            HirExpressionKind::For {
                mode,
                coordinates: coordinate_bindings,
                binding,
                binding_name,
                binding_ty,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body: block,
                mutable,
                filum,
            } => self.check_itera_expr(
                expr.id,
                *mode,
                coordinate_bindings,
                (*binding, *binding_name),
                *mutable,
                filum.is_some(),
                filum.is_some_and(|filum| filum.mode == radix_hir::HirFilumMode::Group),
                *filum,
                binding_ty,
                iter,
                guard_prelude_len,
                guard.as_mut(),
                filter.as_deref_mut(),
                block,
                &mut field_walk,
            ),
            HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                thread,
            } => {
                let in_comma_head = self.is_active_comma_head_clause(expr.id);
                if in_comma_head {
                    for source in sources.iter_mut() {
                        self.rewrite_unclaimed_comma_head_coords(source);
                    }
                }
                let unclaimed = if in_comma_head {
                    let (claimed, unclaimed) = self.claim_comma_head_coordinates(1, false);
                    *coordinates = claimed;
                    unclaimed
                } else {
                    Vec::new()
                };
                if in_comma_head && self.has_more_comma_head_clauses() {
                    let prefix_len = body.statements.len().saturating_sub(1);
                    for stmt in &mut body.statements[..prefix_len] {
                        self.rewrite_unclaimed_comma_head_coords_in_stmt(stmt);
                    }
                }
                self.record_control_destinations(expr.id, coordinates, *thread, false, 1);
                let pushed_control = self.push_control_destinations(expr.id);
                let lockstep_ty = if unclaimed.is_empty() {
                    super::lockstep::check_lockstep_expr(
                        self,
                        sources,
                        coordinates,
                        bindings,
                        *mutable,
                        *guard_prelude_len,
                        self.loop_facts
                            .carried_reduce_stack
                            .last()
                            .is_some_and(|(_, ids)| ids.contains(&expr.id)),
                        thread.is_some(),
                        guard.as_mut(),
                        filter.as_deref_mut(),
                        body,
                        expr.span,
                    )
                } else {
                    let number = self.number_type();
                    self.push_scope();
                    for (def_id, _) in &unclaimed {
                        self.insert_binding(*def_id, number);
                    }
                    let ty = super::lockstep::check_lockstep_expr(
                        self,
                        sources,
                        coordinates,
                        bindings,
                        *mutable,
                        *guard_prelude_len,
                        self.loop_facts
                            .carried_reduce_stack
                            .last()
                            .is_some_and(|(_, ids)| ids.contains(&expr.id)),
                        thread.is_some(),
                        guard.as_mut(),
                        filter.as_deref_mut(),
                        body,
                        expr.span,
                    );
                    self.pop_scope();
                    ty
                };
                self.pop_control_frame(pushed_control);
                lockstep_ty
            }
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                mutable,
            } => {
                self.record_control_destinations(expr.id, &[], None, false, bindings.len());
                let in_comma_head = self.is_active_comma_head_clause(expr.id);
                if in_comma_head {
                    for range in ranges.iter_mut() {
                        self.rewrite_unclaimed_comma_head_coords(range);
                    }
                }
                let unclaimed = if in_comma_head {
                    self.claim_comma_head_coordinates(0, true).1
                } else {
                    Vec::new()
                };
                let pushed_control = self.push_control_destinations(expr.id);
                let range_ty = if unclaimed.is_empty() {
                    super::range::check_range_product_expr(
                        self, ranges, bindings, *mutable, body, expr.span,
                    )
                } else {
                    let number = self.number_type();
                    self.push_scope();
                    for (def_id, _) in &unclaimed {
                        self.insert_binding(*def_id, number);
                    }
                    let ty = super::range::check_range_product_expr(
                        self, ranges, bindings, *mutable, body, expr.span,
                    );
                    self.pop_scope();
                    ty
                };
                self.pop_control_frame(pushed_control);
                range_ty
            }
            HirExpressionKind::ForFields {
                source,
                authored_body,
                steps,
                ..
            } => {
                // No producer unrolls a field walk yet; check the children so
                // independent errors still surface, then recover as vacuum.
                self.check_expr(source);
                self.check_block(authored_body, None);
                for step in steps.iter_mut() {
                    self.check_block(&mut step.body, None);
                }
                self.vacuum_type()
            }
            HirExpressionKind::MapFields {
                source,
                binder,
                binder_name,
                additional,
                name_binding,
                coordinates,
                space_map,
                conversion,
                authored_body,
                steps,
            } => {
                let source_ty = if let Some(ty) = self.space_iteration_source_type(source) {
                    source.ty = Some(ty);
                    ty
                } else {
                    self.check_expr(source)
                };
                let source_dispatch = self
                    .types
                    .peel_access_marker(self.resolve_inferred_type(source_ty))
                    .1;
                if let Type::Space(def) = self.types.get(source_dispatch) {
                    let def = *def;
                    *space_map = true;
                    super::map_fields::check_space_map_expr(
                        self,
                        expr.id,
                        def,
                        *binder,
                        *binder_name,
                        additional,
                        *name_binding,
                        coordinates,
                        *conversion,
                        authored_body,
                        expr.span,
                    )
                } else {
                    let mut prelude_len = 0usize;
                    let coord_count = usize::from(name_binding.is_some()) + coordinates.len();
                    self.validate_labeled_apud_coordinates(
                        expr.id,
                        source_dispatch,
                        source.span,
                        radix_hir::HirForMode::From,
                        coord_count,
                        &mut prelude_len,
                        authored_body,
                        false,
                    );
                    if !coordinates.is_empty() {
                        self.error_id(
                            SemanticErrorKind::PraefixumInvalid,
                            radix_diagnostics::DiagnosticId::MapFieldsCoordinatesUnsupported,
                            expr.span,
                        );
                    }
                    super::map_fields::check_map_fields_expr(
                        self,
                        source,
                        source_ty,
                        *binder,
                        *binder_name,
                        additional,
                        *name_binding,
                        *conversion,
                        authored_body,
                        steps,
                        expr.span,
                    )
                }
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                filum: thread,
                binding,
                filter,
                body,
                identity,
                prelude,
                raw_binding,
                ..
            } => {
                self.presentation
                    .control_destinations
                    .push((expr.id, radix_hir::ControlDestinations::NonTargetable));
                // An axis expansion supplies its own bucket shape.
                let expected = self.axis_reduction_results.remove(&expr.id).or(expected);
                let expected_rank = self.axis_reduction_ranks.remove(&expr.id);
                super::reduction::check_reduction_expr(
                    self,
                    expr.id,
                    *op,
                    source,
                    lockstep,
                    coordinates,
                    walk_coordinates,
                    group.as_mut(),
                    *thread,
                    *binding,
                    filter.as_deref_mut(),
                    body.as_mut(),
                    identity.as_mut(),
                    prelude,
                    *raw_binding,
                    expected,
                    expected_rank,
                    expr.span,
                )
            }
            HirExpressionKind::CarriedReduction { init, carry, walk } => {
                self.presentation
                    .control_destinations
                    .push((expr.id, radix_hir::ControlDestinations::NonTargetable));
                super::reduction::check_carried_reduction_expr(
                    self,
                    init.as_mut(),
                    *carry,
                    walk.as_mut(),
                    expr.span,
                )
            }
            HirExpressionKind::CarriedReduce {
                init,
                carry,
                state_ty,
                nest,
                levels,
            } => {
                self.presentation
                    .control_destinations
                    .push((expr.id, radix_hir::ControlDestinations::NonTargetable));
                super::reduction::check_carried_reduce_expr(
                    self,
                    init,
                    *carry,
                    state_ty,
                    (nest, *levels),
                    expected,
                    expr.span,
                )
            }
            HirExpressionKind::Scan {
                op,
                total,
                source,
                coordinates,
                group,
                group_domain,
                directive,
                binding,
                body,
                ..
            } => {
                self.presentation
                    .control_destinations
                    .push((expr.id, radix_hir::ControlDestinations::NonTargetable));
                super::scan::check_scan_expr(
                    self,
                    *op,
                    *total,
                    source,
                    coordinates,
                    group.as_mut(),
                    group_domain,
                    *directive,
                    *binding,
                    body,
                    expected,
                    expr.span,
                )
            }
            HirExpressionKind::Range {
                start,
                end,
                step,
                step_fact,
                implied_start,
                kind,
                ..
            } => self.check_range_expr(
                start,
                end,
                step,
                step_fact,
                *implied_start,
                *kind,
                expected,
                expr.span,
            ),
            HirExpressionKind::Assign(target, value) => self.check_assign(target, value),
            HirExpressionKind::Marked {
                marker,
                expr: inner,
            } => {
                // Value-side `copy` (`b ← copy c`): the value has the owned payload
                // type of its operand; a scalar carrier takes no access marker, the
                // same refusal the binding-side form gets at the type.
                let inner_span = inner.span;
                let ty = self.check_expr_with_expected(inner, expected);
                let mut result_ty = ty;
                if matches!(marker, radix_hir::HirArgMarker::Copy) && ty != self.error_type {
                    let resolved = self.resolve_inferred_type(ty);
                    if self.types.is_scalar_for_access_marker(resolved) {
                        self.error_id_with_args(
                            SemanticErrorKind::LoweringError,
                            radix_diagnostics::DiagnosticId::ScalarAccessMarker,
                            inner_span,
                            &[],
                        );
                    } else {
                        // A deep duplicate must never silently share a member
                        // with identity, nor remain wrapped as a borrowed `ref`
                        // view after copying.
                        let (access, payload) = self.types.peel_access_marker(resolved);
                        self.refuse_copy_of_nonduplicable(payload, inner_span);
                        if access.is_some() {
                            result_ty = payload;
                        }
                    }
                }
                result_ty
            }
            HirExpressionKind::ShapedConversion(conversion) => {
                let source_ty = self.check_expr(&mut conversion.source);
                let parts = self.validate_shaped_operands(
                    source_ty,
                    None,
                    conversion.target_element,
                    conversion.operator_span,
                );
                if let Some((source_element, target_element, _)) = parts {
                    self.check_shaped_elements(
                        expr.id,
                        &mut conversion.source,
                        source_element,
                        target_element,
                        &conversion.params,
                        conversion.recovery.as_deref_mut(),
                        false,
                        conversion.operator_span,
                    );
                }
                if let Some(recovery) = &mut conversion.recovery
                    && recovery.ty.is_none()
                {
                    self.check_expr(recovery);
                }
                if parts.is_some()
                    && (Self::shaped_default_is_not_a_read(&conversion.recovery)
                        || self.unsupported_shaped_device_cast(
                            source_ty,
                            conversion.target_element,
                            &conversion.params,
                            conversion.recovery.is_some(),
                        ))
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ShapedConversionExecutionUnsupported,
                        conversion.operator_span,
                    );
                }
                parts.map_or(self.error_type, |(_, _, result)| result)
            }
            HirExpressionKind::ShapedConversionAssign(assignment) => {
                self.invalidate_assignment_target(&assignment.target);
                let target_ty = self.check_lvalue(&mut assignment.target);
                let rejected_copy = self.reject_copy_into_value(&assignment.source);
                let source_ty = self.check_expr(&mut assignment.source);
                let parts =
                    if rejected_copy {
                        None
                    } else if target_ty != self.error_type
                        && self.destination_type_has_inference_hole(target_ty)
                    {
                        self.error_id(SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ConversionAssignInferenceHoleDestination,
                        assignment.target.span);
                        None
                    } else {
                        self.validate_shaped_operands(
                            source_ty,
                            Some(target_ty),
                            target_ty,
                            assignment.operator_span,
                        )
                    };
                if let Some((source_element, target_element, _)) = parts {
                    self.check_shaped_elements(
                        expr.id,
                        &mut assignment.source,
                        source_element,
                        target_element,
                        &assignment.params,
                        assignment.recovery.as_deref_mut(),
                        true,
                        assignment.operator_span,
                    );
                }
                if let Some(recovery) = &mut assignment.recovery
                    && recovery.ty.is_none()
                {
                    self.check_expr(recovery);
                }
                if parts.is_some()
                    && (Self::shaped_default_is_not_a_read(&assignment.recovery)
                        || parts.is_some_and(|(_, element, _)| {
                            self.unsupported_shaped_device_cast(
                                source_ty,
                                element,
                                &assignment.params,
                                assignment.recovery.is_some(),
                            )
                        }))
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ShapedConversionExecutionUnsupported,
                        assignment.operator_span,
                    );
                }
                if parts.is_some() {
                    target_ty
                } else {
                    self.error_type
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => self.check_conversion_assign(
                expr.id,
                target,
                source,
                recovery.as_deref_mut(),
                params,
                expr.span,
            ),
            HirExpressionKind::Array(elements) => self.check_array(elements, expr.span, expected),
            HirExpressionKind::Struct(def_id, fields) => self.check_struct_literal(*def_id, fields),
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: None,
            } if matches!(source.kind, HirExpressionKind::Empty)
                && matches!(self.types.get(*target), Type::Heap { .. }) =>
            {
                self.check_expr_with_expected(source, Some(*target))
            }
            HirExpressionKind::PointConstruct {
                space,
                target,
                fields,
            } => self.check_point_construct(expr.id, space, *target, fields, expr.span),
            HirExpressionKind::SpaceSpecialize { space } => {
                self.check_space_specialize_expr(space, expr.span)
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => {
                // `_ /pattern/`: the inferred regex hole takes its type from
                // the expected slot and is a named error without one. The
                // explicit `regex /pattern/` form stays a self-typed literal
                // and never reaches this hole shape.
                if entries.is_none()
                    && self.is_infer(self.resolve_inferred_type(*target))
                    && matches!(
                        &source.kind,
                        HirExpressionKind::Literal(HirLiteral::Regex(..))
                    )
                    && expected.is_none_or(|ty| self.is_infer(self.resolve_inferred_type(ty)))
                {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                        expr.span,
                    );
                    return KindCheck::Refused(self.error_type);
                }
                let default_record = if entries.is_some()
                    && self.is_infer(self.resolve_inferred_type(*target))
                {
                    match expected.map(|ty| self.resolve_inferred_type(ty)) {
                        Some(ty) if !self.is_infer(ty) => {
                            *target = ty;
                            None
                        }
                        _ => {
                            // Bare `{ field = value }` with no typed cell, or
                            // the explicit `record<*>` field-list hole, builds
                            // a record from its own entries. Keep the result in
                            // the ordinary expression flow below so its type
                            // is written onto the HIR node before MIR lowering.
                            let Some(record_ty) = entries.as_deref_mut().and_then(|fields| {
                                self.check_default_record_literal(target, fields, expr.span)
                            }) else {
                                self.invalid_conversion(
                                        radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                                        expr.span,
                                    );
                                return KindCheck::Refused(self.error_type);
                            };
                            Some(record_ty)
                        }
                    }
                } else {
                    None
                };
                if let Some(record_ty) = default_record {
                    record_ty
                } else {
                    let checked =
                        self.check_verte(source, *target, entries.as_mut(), expected, expr.span);
                    // WHY: the authored target of `list<_>[1, 2]` keeps the
                    // unsolved hole id while the element checks bind it in the
                    // substitution table. Lowering reads this field, not the
                    // expression type finalization rewrites, so write the solved
                    // canonical shape back. The memoized cache may hold the
                    // pre-solve shape, so drop it first.
                    if self.verte_type_has_inference_hole(*target) {
                        self.infer.canonical_cache.clear();
                        *target = self.canonicalize_type(*target);
                    }
                    checked
                }
            }
            // An implicit store node is the checker's own output; re-checking
            // it re-derives the slot type and never re-runs `↦` admission.
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(slot),
                implicit: Some(_),
                ..
            } => {
                self.check_expr(source);
                *slot
            }
            HirExpressionKind::Conversion {
                route,
                source,
                target,
                params,
                recovery,
                ..
            } => {
                if self.field_conversion_assigns.contains(&expr.id) {
                    self.check_expr(source);
                    if let Some(fallback) = recovery.as_deref_mut() {
                        self.check_expr(fallback);
                    }
                    self.error_type
                } else {
                    self.check_conversion_with_id(
                        expr.id,
                        source,
                        target,
                        params,
                        recovery.as_deref_mut(),
                        route,
                        false,
                        expr.span,
                    )
                }
            }
            HirExpressionKind::Tuple(items, type_args) => {
                self.check_tuple(items, type_args.as_ref(), expected)
            }
            HirExpressionKind::FormatCall(_template, args) => {
                for arg in args {
                    self.check_expr(arg);
                }
                self.text_type()
            }
            HirExpressionKind::ReadLine => {
                let text = self.text_type();
                self.types.option(text)
            }
            HirExpressionKind::Assert(cond, message) => {
                let cond_ty = self.check_expr(cond);
                let bool_ty = self.bool_type();
                self.unify_assign_issue(
                    cond_ty,
                    bool_ty,
                    cond.span,
                    radix_diagnostics::DiagnosticId::AssertConditionTypeMismatch,
                );
                if let Some(message) = message {
                    self.check_expr(message);
                }
                self.vacuum_type()
            }
            HirExpressionKind::Panic(value) => {
                self.check_expr(value);
                self.types.primitive(Primitive::Never)
            }
            HirExpressionKind::Throw(value) => self.check_throw(value, expr.span),
            HirExpressionKind::Handled { body, catch } => {
                self.check_handled_block(body, catch, expected)
            }
            HirExpressionKind::Trap(body) => self.check_trap(body, expr.span),
            HirExpressionKind::CallDefault {
                body,
                default,
                err_ty,
            } => self.check_call_default(body, default, err_ty, expected, store, expr.span),
            HirExpressionKind::Closure(params, ret, err, body) => {
                self.check_closure(expr.id, params, ret.as_mut(), err.as_mut(), body, expected)
            }
            HirExpressionKind::LegacySuspend(inner) => {
                self.check_expr(inner);
                self.error_id(
                    SemanticErrorKind::LoweringError,
                    radix_diagnostics::DiagnosticId::InvalidLoweredExpression,
                    expr.span,
                );
                self.error_type
            }
            HirExpressionKind::ReturnAwait(inner) => {
                // `reddet future` — await a promissum<T> and produce T.
                if !self.body.posture.allows_await_return() {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ReddetRequiresAsyncFunction,
                        expr.span,
                    );
                }
                let inner_ty = self.check_expr(inner);
                self.await_success_type(
                    inner_ty,
                    inner.span,
                    radix_diagnostics::DiagnosticId::YieldRequiresPromise,
                )
            }
            HirExpressionKind::Await(inner) => {
                // `exspecta future` — await to completion, discard success T.
                if !self.body.posture.allows_await() {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ExspectaRequiresAsyncContext,
                        expr.span,
                    );
                }
                let inner_ty = self.check_expr(inner);
                self.await_success_type(
                    inner_ty,
                    inner.span,
                    radix_diagnostics::DiagnosticId::YieldRequiresPromise,
                );
                self.vacuum_type()
            }
            HirExpressionKind::Yield(inner) => {
                // `cede value` — yield one item. It is no longer an await form.
                if !self.body.posture.is_generator() {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::YieldRequiresGenerator,
                        inner.span,
                    );
                    return KindCheck::Refused(self.error_type);
                }
                // The declared element type is a slot: yielding `cede e` is a
                // store into it.
                match self.body.return_channel.expected() {
                    Some(element) => {
                        let site = StoreSite::new(HirStoreKind::Yield);
                        let ty = self.check_store_by_type(inner, element, site);
                        self.unify_expected(ty, element, inner.span);
                        ty
                    }
                    None => self.check_expr(inner),
                }
            }
            HirExpressionKind::Ref(kind, inner) => {
                let inner_ty = self.check_expr(inner);
                let mutability = match kind {
                    radix_hir::HirRefKind::Shared => crate::SemanticMutability::Immutable,
                    radix_hir::HirRefKind::Mutable => crate::SemanticMutability::Mutable,
                };
                self.types.reference(mutability, inner_ty)
            }
            HirExpressionKind::Deref(inner) => self.check_deref(inner, expr.span),
            HirExpressionKind::Route { route, opener } => {
                self.check_ad_expr(*route, opener.as_deref_mut(), expr.span)
            }
            HirExpressionKind::TypeCheck {
                positive: _,
                expr,
                ty,
                ..
            } => {
                let operand_ty = self.check_expr(expr);
                self.warn_dead_type_test(operand_ty, *ty, expr.span);
                self.bool_type()
            }
            HirExpressionKind::Widen { operand, to, .. } => {
                // Typecheck inserts this node itself; a re-check keeps it.
                self.check_expr(operand);
                *to
            }
            HirExpressionKind::Comptime(inner) => self.check_praefixum(inner, expected),
            HirExpressionKind::Embed(path) => {
                super::embed::check_insere(self, *path, expected, expr.span)
            }
            HirExpressionKind::Sort {
                source_mode,
                source,
                binding,
                body,
                ..
            } => super::sort_expr::check_sort_expr(
                self,
                *source_mode,
                source,
                *binding,
                body.as_mut(),
                expr.span,
            ),
            HirExpressionKind::SortKeys {
                source_mode,
                source,
                keys,
                range,
            } => super::sort_expr::check_sort_keys_expr(
                self,
                *source_mode,
                source,
                keys,
                range.as_mut(),
            ),
            HirExpressionKind::ShapedCompare(compare) => {
                self.check_shaped_compare_expr(compare, expr.span)
            }
            HirExpressionKind::Error => {
                if self.errored_exprs.insert(expr.id) {
                    self.error_id(
                        SemanticErrorKind::LoweringError,
                        radix_diagnostics::DiagnosticId::InvalidLoweredExpression,
                        expr.span,
                    );
                }
                self.error_type
            }
        };
        if let Some((width, member)) = width_rewrite {
            let inner_id = self.fresh_hir_id();
            assert!(expr.rewrite_width_constant(width, &member, ty, inner_id));
        }
        let ty = self.wrap_rounding_result(expr, ty, expected, store);
        KindCheck::Checked {
            ty,
            field_walk,
            rewrite_copy_into_to_sink,
            rewrite_shaped_compare,
        }
    }

    /// Wrap an uncommitted whole-number rounding call in an implicit conversion when its
    /// enclosing context expects a different float width, decimal, or integer carrier.
    fn wrap_rounding_result(
        &mut self,
        expr: &mut HirExpression,
        ty: TypeId,
        expected: Option<TypeId>,
        store: Option<StoreSite>,
    ) -> TypeId {
        let HirExpressionKind::MethodCall(_, name, type_args, args, _) = &expr.kind else {
            return ty;
        };
        if !type_args.is_empty()
            || !args.is_empty()
            || !super::intrinsics::is_rounding_method_symbol(self, *name)
            || ty == self.error_type
        {
            return ty;
        }
        let hint_name = self.interner.and_then(|interner| {
            let raw = interner.resolve(*name);
            let canonical = raw.strip_prefix("__faber_glyph_round:").unwrap_or(raw);
            let hint = match canonical {
                "floor" => "floor",
                "ceiling" => "ceil",
                "round" => "half_even",
                "truncate" => "trunc",
                _ => return None,
            };
            interner.lookup(hint)
        });
        let ty_res = self.resolve_inferred_type(ty);
        let (_, ty_payload) = self.types.peel_access_marker(ty_res);
        if let Some(wrapped) =
            self.wrap_shaped_rounding_result(expr, ty_res, ty_payload, expected, store, hint_name)
        {
            return wrapped;
        }
        let is_d64 = self.is_decimal_param_type(ty_res)
            || matches!(self.types.get(ty_res), Type::Primitive(Primitive::Decimal))
            || matches!(
                self.types.get(ty_res),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
            );
        let target_ty = match expected {
            None => {
                if is_d64 {
                    self.number_type()
                } else {
                    return ty;
                }
            }
            Some(exp) => {
                let exp_clean = self.numeric_expected_type(self.resolve_inferred_type(exp));
                if self.types.equals(ty_res, exp_clean) {
                    return ty;
                }
                if matches!(self.types.get(exp_clean), Type::Infer(_)) {
                    if is_d64 {
                        self.number_type()
                    } else {
                        return ty;
                    }
                } else if matches!(
                    self.types.get(exp_clean),
                    Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
                ) {
                    exp_clean
                } else if self.numeric_shape(exp_clean).is_some() {
                    exp_clean
                } else {
                    return ty;
                }
            }
        };
        let target_is_int = !matches!(
            self.types.get(target_ty),
            Type::Primitive(Primitive::Float | Primitive::Decimal)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        ) && !matches!(
            self.types.get(target_ty),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ) && !self.is_float_param_type(target_ty)
            && !self.is_decimal_param_type(target_ty);
        let params = if target_is_int {
            hint_name.into_iter().collect()
        } else {
            Vec::new()
        };
        let source = HirExpression {
            id: expr.id,
            kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
            ty: Some(ty_res),
            span: expr.span,
        };
        expr.id = self.fresh_hir_id();
        expr.kind = HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(target_ty),
            params,
            recovery: None,
            route: None,
            implicit: if is_d64 {
                None
            } else {
                store.map(|s| self.hir_store_site(s))
            },
        };
        expr.ty = Some(target_ty);
        target_ty
    }

    /// Materialize an uncommitted whole-number shaped rounding call (`ℝ → ℤ` with `ℤ ↪ ℝ`).
    ///
    /// - Unconstrained / `Infer` contexts materialize to same-shape `signed`.
    /// - Same-family float destinations or float peers stay in float with zero integer
    ///   detour (wrapping in a float-to-float conversion only when the width/policy differs).
    /// - Integer destinations materialize directly into the target element width & store policy.
    fn wrap_shaped_rounding_result(
        &mut self,
        expr: &mut HirExpression,
        ty_res: TypeId,
        ty_payload: TypeId,
        expected: Option<TypeId>,
        store: Option<StoreSite>,
        hint_name: Option<radix_lexer::Symbol>,
    ) -> Option<TypeId> {
        #[derive(Copy, Clone)]
        enum ShapedKind {
            Tensor(radix_types::IndexId),
            Vector(radix_types::IndexId),
            Matrix(radix_types::IndexId),
        }

        let (kind, recv_elem) = match self.types.get(ty_payload).clone() {
            Type::Tensor(elem, shape) => (ShapedKind::Tensor(shape), elem),
            Type::Vector(elem, width) => (ShapedKind::Vector(width), elem),
            Type::Matrix(elem, shape) => (ShapedKind::Matrix(shape), elem),
            _ => return None,
        };
        let recv_elem = self.resolve_inferred_type(recv_elem);
        let target_elem = match expected {
            None => self.number_type(),
            Some(exp) => {
                let exp_clean = self.numeric_expected_type(self.resolve_inferred_type(exp));
                if matches!(self.types.get(exp_clean), Type::Infer(_)) {
                    self.number_type()
                } else {
                    match (kind, self.types.get(exp_clean).clone()) {
                        (ShapedKind::Tensor(_), Type::Tensor(e, _))
                        | (ShapedKind::Vector(_), Type::Vector(e, _))
                        | (ShapedKind::Matrix(_), Type::Matrix(e, _)) => {
                            let e_clean = self.numeric_expected_type(self.resolve_inferred_type(e));
                            if matches!(self.types.get(e_clean), Type::Infer(_)) {
                                self.number_type()
                            } else if matches!(
                                self.types.get(e_clean),
                                Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
                            ) || self.numeric_shape(e_clean).is_some()
                            {
                                e_clean
                            } else {
                                self.number_type()
                            }
                        }
                        // An untyped scalar float peer (e.g. `2.0 * ⌊tf32⌋`) or scalar
                        // policy/ranged float peer keeps the receiver's own float carrier.
                        (
                            _,
                            Type::Primitive(Primitive::Float)
                            | Type::PolicyFloat(_, _)
                            | Type::RangedFloat { .. },
                        ) => recv_elem,
                        // Scalar numeric peer propagated from binary arithmetic (e.g.
                        // `t - ⌊t⌋`, `⌊t / s⌉ * s`, `ids + ⌊t⌋`, `1 + ⌊t⌋`).
                        _ if self.numeric_shape(exp_clean).is_some() => exp_clean,
                        _ => self.number_type(),
                    }
                }
            }
        };
        if self.types.equals(recv_elem, target_elem) {
            return Some(ty_res);
        }
        let target_ty = match kind {
            ShapedKind::Tensor(shape) => self.types.intern(Type::Tensor(target_elem, shape)),
            ShapedKind::Vector(width) => self.types.intern(Type::Vector(target_elem, width)),
            ShapedKind::Matrix(shape) => self.types.intern(Type::Matrix(target_elem, shape)),
        };
        let target_is_int = !matches!(
            self.types.get(target_elem),
            Type::Primitive(Primitive::Float | Primitive::Decimal)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        ) && !matches!(
            self.types.get(target_elem),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ) && !self.is_float_param_type(target_elem)
            && !self.is_decimal_param_type(target_elem);
        let params = if target_is_int {
            hint_name.into_iter().collect()
        } else {
            Vec::new()
        };
        let source = HirExpression {
            id: expr.id,
            kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
            ty: Some(ty_res),
            span: expr.span,
        };
        expr.id = self.fresh_hir_id();
        expr.kind = HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(target_ty),
            params,
            recovery: None,
            route: None,
            implicit: Some(store.map_or(
                radix_hir::HirStoreSite {
                    kind: radix_hir::HirStoreKind::Element,
                    slot: None,
                    inferred_from: None,
                    inferred_text: None,
                },
                |s| self.hir_store_site(s),
            )),
        };
        expr.ty = Some(target_ty);
        Some(target_ty)
    }

    /// Whether a shaped cast's `⊥` default is not a read-only value (a literal or a
    /// named place). Such a default is evaluated once, before any element converts, so
    /// an index, an operator or a call inside it is refused: it could fail or run even
    /// when every element converts.
    fn shaped_default_is_not_a_read(recovery: &Option<Box<HirExpression>>) -> bool {
        recovery
            .as_deref()
            .is_some_and(|default| !radix_hir::visit::expr_is_eager_safe_read(default))
    }

    fn unsupported_shaped_device_cast(
        &self,
        source: TypeId,
        target: TypeId,
        params: &[Symbol],
        has_default: bool,
    ) -> bool {
        use radix_types::shaped_conversion::{ShapedFamily, lane_float, parts};
        self.body.posture.is_device_function()
            && !self.body.posture.is_air_function()
            && !(self.body.posture.is_nucleum_entry()
                && params.is_empty()
                && !has_default
                && lane_float(self.types, target)
                && parts(self.types, self.resolve_inferred_type(source)).is_some_and(
                    |(family, element, _)| {
                        family == ShapedFamily::Tensor && lane_float(self.types, element)
                    },
                ))
    }
}
