//! Host MIR lowering for applied space families and direct dependent-axis spaces (`#4422`).
//!
//! Evaluates every family value argument expression exactly once into a local binding,
//! enforces pairwise runtime duplicate-coordinate checks on dynamic `Values` axes before
//! traversal/counting/membership, and lowers iteration, length, capacity, rank, shape,
//! compact ordinal lookup, and membership using nested host loops without materializing
//! a product table.
//!
//! Device/kernel lowering refuses dependent space operations explicitly.

use super::expr::HirExpressionLoweringVisitor;
use super::space::SpaceLoweringDescriptor;
use super::{
    BreakableContext, FunctionBuilder, HirBlock, HirExpression, HirExpressionKind, LocalBinding, MirAggregateFields,
    MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId, MirConstant, MirError, MirLocalDecl, MirLocalId,
    MirOperand, MirPlace, MirProjection, MirTerminatorKind, MirType, MirUnOp, MirValueKind, Primitive, Span, Type,
    TypeId,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirSpaceExpr, HirSpaceExprKind};
use radix_types::{
    DependentAxisDomain, DependentAxisSpec, DependentSpaceSpec, SpaceAxisValue, SpaceBoundExpr, SpaceDomainSpec,
    SpaceFamilySpec, SpacePredicateBinOp, SpacePredicateProjectionStep, SpacePredicateUnOp,
};

/// Resolved bound space source ready for host MIR lowering.
pub(super) enum DependentSpaceSource {
    /// Constant family whose arguments were evaluated once for side effects.
    Constant { def_id: DefId, spec: SpaceDomainSpec },
    /// Dependent family or direct dependent-axis space with bound value arguments.
    Dependent {
        spec: DependentSpaceSpec,
        env: FxHashMap<DefId, (MirLocalId, TypeId)>,
    },
}

/// Pre-evaluated runtime representation of one axis domain in the current binder environment.
pub(super) enum EvaluatedAxisDomain {
    Values {
        elems: Vec<MirLocalId>,
    },
    IntRange {
        start: MirLocalId,
        extent: MirLocalId,
        step: u64,
        ty: TypeId,
        unsigned: bool,
    },
    Space {
        descriptor: SpaceLoweringDescriptor,
    },
}

impl EvaluatedAxisDomain {
    fn is_values(&self) -> bool {
        matches!(self, Self::Values { .. })
    }
}

/// Action executed for each admitted point at the innermost axis level.
pub(super) enum DependentVisitAction<'a> {
    Loop {
        binding: DefId,
        point_ty: MirType,
        point_local: MirLocalId,
        prelude_entries: Vec<(DefId, radix_lexer::Symbol, TypeId, usize, Span)>,
        body: &'a HirBlock,
        guard_prelude_len: usize,
        guard: Option<&'a radix_hir::HirLoopGuard>,
        filter: Option<&'a HirExpression>,
        loop_expr_id: radix_hir::HirId,
        target_id: Option<radix_hir::ControlTargetId>,
    },
    Count {
        count_local: MirLocalId,
    },
    Lookup {
        remaining_local: MirLocalId,
        result_local: MirLocalId,
        point_ty: MirType,
        found_block: MirBlockId,
    },
    SumLoop {
        base_local: MirLocalId,
        member_ty: MirType,
        point_ty: MirType,
        point_local: MirLocalId,
        body: &'a HirBlock,
        guard_prelude_len: usize,
        guard: Option<&'a radix_hir::HirLoopGuard>,
        filter: Option<&'a HirExpression>,
        loop_expr_id: radix_hir::HirId,
        target_id: Option<radix_hir::ControlTargetId>,
    },
    SumLookup {
        base_local: MirLocalId,
        member_ty: MirType,
        remaining_local: MirLocalId,
        running_local: MirLocalId,
        result_local: MirLocalId,
        point_ty: MirType,
        found_block: MirBlockId,
    },
    SumOrdinalCount {
        offset_local: MirLocalId,
    },
    SumOrdinalFind {
        member_place: MirPlace,
        fiber_axes: Vec<(radix_lexer::Symbol, TypeId)>,
        offset_local: MirLocalId,
        local_ord_local: MirLocalId,
        result_local: MirLocalId,
        found_block: MirBlockId,
    },
}

fn resolve_family_spec_for_lowering(
    space: &HirSpaceExpr,
    types: &radix_types::TypeTable,
) -> Result<(SpaceFamilySpec, Vec<HirExpression>), &'static str> {
    let HirSpaceExprKind::Apply { base, args } = &space.kind else {
        return Err("space family requires specialization and value arguments");
    };
    let spec = resolve_hir_family_base(base, types)?;
    Ok((spec, args.to_vec()))
}

fn resolve_hir_family_base(
    expr: &HirSpaceExpr,
    types: &radix_types::TypeTable,
) -> Result<SpaceFamilySpec, &'static str> {
    match &expr.kind {
        HirSpaceExprKind::Named { def_id: Some(def_id), .. } => types
            .space_family(*def_id)
            .cloned()
            .ok_or("space family missing normalized domain"),
        HirSpaceExprKind::Paren(inner) => resolve_hir_family_base(inner, types),
        HirSpaceExprKind::Specialize { base, args } => {
            let base_spec = resolve_hir_family_base(base, types)?;
            let constant_domain = match &base_spec.constant_domain {
                Some(dom) if !dom.type_param_names.is_empty() && args.len() == dom.type_param_names.len() => Some(
                    dom.specialize_readonly(args, types)
                        .map_err(|_| "symbolic size arithmetic in specialized space family")?,
                ),
                other => other.clone(),
            };
            let dependent_domain = match &base_spec.dependent_domain {
                Some(dep) if !dep.type_param_names.is_empty() && args.len() == dep.type_param_names.len() => Some(
                    dep.specialize_sizes_readonly(args, types)
                        .map_err(|_| "symbolic size arithmetic in specialized space family")?,
                ),
                other => other.clone(),
            };
            let mut partial_args = base_spec.partial_args;
            partial_args.extend_from_slice(args);
            Ok(SpaceFamilySpec {
                root_def_id: base_spec.root_def_id,
                partial_args,
                params: Vec::new(),
                value_params: base_spec.value_params,
                constant_domain,
                dependent_domain,
            })
        }
        _ => Err("space family requires specialization and value arguments"),
    }
}

impl FunctionBuilder<'_> {
    /// Return `true` when `expr` denotes an applied space family or a direct
    /// dependent-axis space declaration that requires `#4422` lowering.
    pub(super) fn is_dependent_space_expr(&self, expr: &HirExpression) -> bool {
        if let HirExpressionKind::SpaceSpecialize { space } = &expr.kind {
            if matches!(space.kind, HirSpaceExprKind::Apply { .. }) {
                return true;
            }
            if let Some(ty) = expr.ty
                && let Type::Space(def_id) = self.normalized_type(ty)
            {
                return self.types.space_dependent_domain(*def_id).is_some();
            }
            return false;
        }
        let Some(ty) = expr.ty else {
            return false;
        };
        if let Type::Space(def_id) = self.normalized_type(ty) {
            self.types.space_dependent_domain(*def_id).is_some() || self.types.space_family(*def_id).is_some()
        } else {
            false
        }
    }

    /// Resolve a dependent space expression and evaluate every family value argument
    /// expression **exactly once** into its own immutable local slot.
    pub(super) fn resolve_and_bind_dependent_source(&mut self, expr: &HirExpression) -> Option<DependentSpaceSource> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device space traversal"));
            return None;
        }
        let Type::Space(def_id) = self.normalized_type(expr.ty?).clone() else {
            return None;
        };
        let (fam_spec, arg_exprs): (Option<SpaceFamilySpec>, Vec<HirExpression>) = match &expr.kind {
            HirExpressionKind::Call(_, _, args, _) => {
                let Some(spec) = self.types.space_family(def_id).cloned() else {
                    self.errors
                        .push(MirError::not_yet(expr.span, "space family missing normalized domain"));
                    return None;
                };
                (Some(spec), args.iter().map(|a| a.expr.clone()).collect())
            }
            HirExpressionKind::SpaceSpecialize { space } => {
                if matches!(space.kind, HirSpaceExprKind::Apply { .. }) {
                    match resolve_family_spec_for_lowering(space, self.types) {
                        Ok((spec, args)) => (Some(spec), args),
                        Err(reason) => {
                            self.errors.push(MirError::not_yet(expr.span, reason));
                            return None;
                        }
                    }
                } else {
                    let Some(space_ref) = space.to_space_ref() else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space traversal requires a concrete domain"));
                        return None;
                    };
                    match self.types.resolve_space_ref_domain_readonly(&space_ref) {
                        Ok(Some(spec)) => {
                            return Some(DependentSpaceSource::Constant { def_id, spec });
                        }
                        Ok(None) | Err(_) => {
                            self.errors
                                .push(MirError::not_yet(expr.span, "space traversal requires a concrete domain"));
                            return None;
                        }
                    }
                }
            }
            _ => (None, Vec::new()),
        };

        if let Some(spec) = fam_spec {
            if !spec.params.is_empty() || arg_exprs.len() != spec.value_params.len() {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "space family requires specialization and value arguments",
                ));
                return None;
            }
            let mut env = FxHashMap::default();
            for (arg_expr, param) in arg_exprs.iter().zip(spec.value_params.iter()) {
                let val = self.lower_expr_value(arg_expr)?;
                let arg_ty = self
                    .expr_ty(arg_expr)
                    .unwrap_or_else(|| MirType::semantic(param.ty));
                let local = self.alloc_point_coord_local(arg_ty, val, arg_expr.span);
                env.insert(param.def_id, (local, arg_ty.semantic_id()));
            }
            if let Some(const_dom) = spec.constant_domain {
                return Some(DependentSpaceSource::Constant { def_id: spec.root_def_id, spec: const_dom });
            }
            if let Some(dep_dom) = spec.dependent_domain {
                return Some(DependentSpaceSource::Dependent { spec: dep_dom, env });
            }
            self.errors
                .push(MirError::not_yet(expr.span, "space family missing normalized domain"));
            return None;
        }

        let Some(dep_dom) = self.types.space_dependent_domain(def_id).cloned() else {
            self.errors
                .push(MirError::not_yet(expr.span, "space traversal requires a concrete domain"));
            return None;
        };
        Some(DependentSpaceSource::Dependent { spec: dep_dom, env: FxHashMap::default() })
    }

    /// Lower a `for ... from <dependent space>` loop on the host.
    pub(super) fn lower_dependent_space_itera(
        &mut self,
        coordinates: &[(DefId, radix_lexer::Symbol)],
        binding: DefId,
        name: radix_lexer::Symbol,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<()> {
        if !coordinates.is_empty() {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent space coordinate binders"));
            return None;
        }
        let source = self.resolve_and_bind_dependent_source(iter)?;
        let (guard_prelude_len, guard, filter) = super::control::loop_guards(expr);
        match source {
            DependentSpaceSource::Constant { def_id, spec } => self.lower_concrete_space_spec_itera(
                &spec,
                def_id,
                coordinates,
                binding,
                name,
                iter,
                body,
                expr,
                target_id,
                None,
            ),
            DependentSpaceSource::Dependent { spec, env } => {
                let point_ty = match &expr.kind {
                    HirExpressionKind::For { binding_ty: Some(ty), .. } => MirType::semantic(*ty),
                    _ => {
                        self.errors
                            .push(MirError::missing_type(expr.span, "space iteration point binder"));
                        return None;
                    }
                };
                let point_local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: point_local,
                    name: Some(name),
                    ty: point_ty,
                    mutable: true,
                    span: expr.span,
                });
                let prev_binding = self
                    .bindings
                    .insert(binding, LocalBinding { local: point_local, ty: point_ty });

                let prelude_entries = extract_dependent_destructure_prelude(body, guard_prelude_len, binding, &spec);
                let after = self.fresh_block(expr.span);
                let action = DependentVisitAction::Loop {
                    binding,
                    point_ty,
                    point_local,
                    prelude_entries,
                    body,
                    guard_prelude_len,
                    guard,
                    filter,
                    loop_expr_id: expr.id,
                    target_id,
                };
                let mut pre_eval = self.pre_evaluate_non_ragged_values_axes(&spec, &env, expr.span)?;
                let mut active_env = env;
                let mut axis_locals = vec![None; spec.axes.len()];
                let ok = self.lower_dependent_axis_level(
                    &spec,
                    0,
                    &mut active_env,
                    &mut pre_eval,
                    &mut axis_locals,
                    &action,
                    after,
                    expr.span,
                );
                if let Some(prev) = prev_binding {
                    self.bindings.insert(binding, prev);
                } else {
                    self.bindings.remove(&binding);
                }
                ok?;
                self.terminate_open_current(MirTerminatorKind::Goto(after), expr.span);
                self.switch_to(after);
                Some(())
            }
        }
    }

    /// Lower `Family(arg).length()`, `.capacity()`, `.rank()`, `.shape()` on the host.
    pub(super) fn lower_dependent_space_method(
        &mut self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let name = self.resolve_method_name(method)?.to_owned();
        let source = self.resolve_and_bind_dependent_source(receiver)?;
        let result_ty = self.expr_ty(expr)?;
        match source {
            DependentSpaceSource::Constant { spec, .. } => match name.as_str() {
                "rank" => Some(MirOperand::Constant(MirConstant::Int(i64::try_from(spec.axes.len()).ok()?))),
                "capacitas" => {
                    self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                    let count = spec.capacity(self.types).ok().flatten()?;
                    Some(self.lower_space_count_constant(&count, result_ty, expr.span))
                }
                "shape" => {
                    self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                    let extents = spec.concrete_shape(self.types).ok().flatten()?;
                    let fields = extents
                        .iter()
                        .map(|e| {
                            i64::try_from(*e)
                                .ok()
                                .map(|n| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n))))
                        })
                        .collect::<Option<Vec<_>>>()?;
                    Some(self.construct_temp(
                        MirAggregateKind::Array,
                        MirAggregateFields::Ordered(fields),
                        result_ty,
                        expr.span,
                    ))
                }
                "longitudo" => {
                    let count = spec.cardinality(self.types).ok()?;
                    match count.exact() {
                        Some(exact) => {
                            self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                            Some(self.lower_space_count_constant(exact, result_ty, expr.span))
                        }
                        None => {
                            let descriptor = SpaceLoweringDescriptor::from_spec(&spec, self.types).ok()?;
                            self.lower_space_cardinality(&descriptor, expr)
                        }
                    }
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "unsupported space method"));
                    None
                }
            },
            DependentSpaceSource::Dependent { spec, env } => match name.as_str() {
                "rank" => Some(MirOperand::Constant(MirConstant::Int(i64::try_from(spec.axes.len()).ok()?))),
                "capacitas" => {
                    if spec.has_axis_domain_dependency() {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space capacity requires a concrete domain"));
                        return None;
                    }
                    let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                    let cap_local =
                        self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(1)), expr.span);
                    for axis in &spec.axes {
                        let evaled = self.evaluate_dependent_axis_domain(axis, &env, expr.span)?;
                        let ext_op = self.evaluated_axis_extent_operand(&evaled, expr.span)?;
                        let prod = self.binary_temp(
                            MirBinOp::Mul,
                            MirOperand::Place(MirPlace::local(cap_local)),
                            ext_op,
                            int_ty,
                            expr.span,
                        );
                        self.assign(MirPlace::local(cap_local), prod, int_ty, expr.span);
                    }
                    self.convert_space_operand(
                        MirOperand::Place(MirPlace::local(cap_local)),
                        int_ty.semantic_id(),
                        result_ty,
                        expr.span,
                    )
                }
                "shape" => {
                    if spec.has_axis_domain_dependency() {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space shape requires a concrete domain"));
                        return None;
                    }
                    let mut fields = Vec::with_capacity(spec.axes.len());
                    for axis in &spec.axes {
                        let evaled = self.evaluate_dependent_axis_domain(axis, &env, expr.span)?;
                        let ext_op = self.evaluated_axis_extent_operand(&evaled, expr.span)?;
                        fields.push(MirAggregateItem::Operand(ext_op));
                    }
                    Some(self.construct_temp(
                        MirAggregateKind::Array,
                        MirAggregateFields::Ordered(fields),
                        result_ty,
                        expr.span,
                    ))
                }
                "longitudo" => {
                    let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                    let count_local =
                        self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), expr.span);
                    let after = self.fresh_block(expr.span);
                    let action = DependentVisitAction::Count { count_local };
                    let mut pre_eval = self.pre_evaluate_non_ragged_values_axes(&spec, &env, expr.span)?;
                    let mut active_env = env;
                    let mut axis_locals = vec![None; spec.axes.len()];
                    self.lower_dependent_axis_level(
                        &spec,
                        0,
                        &mut active_env,
                        &mut pre_eval,
                        &mut axis_locals,
                        &action,
                        after,
                        expr.span,
                    )?;
                    self.terminate_open_current(MirTerminatorKind::Goto(after), expr.span);
                    self.switch_to(after);
                    self.convert_space_operand(
                        MirOperand::Place(MirPlace::local(count_local)),
                        int_ty.semantic_id(),
                        result_ty,
                        expr.span,
                    )
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "unsupported space method"));
                    None
                }
            },
        }
    }

    /// Lower `Family(arg)[index]` or `Triangle[index]` on the host.
    pub(super) fn lower_dependent_space_lookup(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let source = self.resolve_and_bind_dependent_source(object)?;
        let index_ty = self.expr_ty(index)?;
        let index_val = self.lower_expr_value(index)?;
        let point_ty = self.expr_ty(expr)?;
        match source {
            DependentSpaceSource::Constant { spec, .. } => {
                self.lower_space_lookup_operand(&spec, index_val, index_ty, point_ty, expr.span)
            }
            DependentSpaceSource::Dependent { spec, env } => {
                self.lower_dependent_spec_lookup(&spec, env, index_val, index_ty, point_ty, expr.span)
            }
        }
    }

    /// Lower compact ordinal lookup `spec[index]` with already bound dependent value arguments.
    pub(super) fn lower_dependent_spec_lookup(
        &mut self,
        spec: &DependentSpaceSpec,
        env: FxHashMap<DefId, (MirLocalId, TypeId)>,
        index_val: MirOperand,
        index_ty: MirType,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let idx_i64 = self.convert_space_operand(index_val, index_ty.semantic_id(), int_ty, span)?;
        let remaining_local = self.alloc_point_coord_local(int_ty, idx_i64, span);
        let result_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result_local, name: None, ty: point_ty, mutable: true, span });
        let mut trap_block = None;
        let nonneg = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(MirPlace::local(remaining_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.emit_branch_or_trap(nonneg, &mut trap_block, span);

        let not_found = self.fresh_block(span);
        let found = self.fresh_block(span);
        let action = DependentVisitAction::Lookup { remaining_local, result_local, point_ty, found_block: found };
        let mut pre_eval = self.pre_evaluate_non_ragged_values_axes(spec, &env, span)?;
        let mut active_env = env;
        let mut axis_locals = vec![None; spec.axes.len()];
        self.lower_dependent_axis_level(
            spec,
            0,
            &mut active_env,
            &mut pre_eval,
            &mut axis_locals,
            &action,
            not_found,
            span,
        )?;
        self.terminate_open_current(MirTerminatorKind::Goto(not_found), span);
        self.switch_to(not_found);
        self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        if let Some(trap) = trap_block {
            self.switch_to(trap);
            self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
            self.terminate_current(MirTerminatorKind::Unreachable, span);
        }
        self.switch_to(found);
        Some(MirOperand::Place(MirPlace::local(result_local)))
    }

    /// Lower `p in Family(arg)` / `p not in Family(arg)` / `p in Triangle` on the host.
    pub(super) fn lower_dependent_space_membership(
        &mut self,
        point: &HirExpression,
        space: &HirExpression,
        negated: bool,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let source = self.resolve_and_bind_dependent_source(space)?;
        let point_ty = self.expr_ty(point)?;
        let point_val = self.lower_expr_value(point)?;
        let point_place = match point_val {
            MirOperand::Place(place) => place,
            other => self.assign_temp_place(MirValueKind::Operand(other), point_ty, point.span),
        };
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        match source {
            DependentSpaceSource::Constant { spec, .. } => {
                self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                let coords: Vec<_> = spec
                    .axes
                    .iter()
                    .map(|axis| {
                        let mut c = point_place.clone();
                        c.projections.push(MirProjection::Field(axis.name));
                        c
                    })
                    .collect();
                let mut fail_block = None;
                for (axis, coord_place) in spec.axes.iter().zip(&coords) {
                    self.emit_axis_domain_check_at_depth(axis, coord_place, &mut fail_block, expr.span, 0)?;
                }
                let pred_ok = self.lower_space_predicate_bool(&spec.predicate, &spec, &coords, expr.span)?;
                let member = self.finish_membership_branch(pred_ok, fail_block, bool_ty, expr.span);
                if negated {
                    Some(self.assign_temp(
                        MirValueKind::Unary { op: MirUnOp::Not, operand: member },
                        bool_ty,
                        expr.span,
                    ))
                } else {
                    Some(member)
                }
            }
            DependentSpaceSource::Dependent { spec, env } => {
                let mut pre_eval = self.pre_evaluate_non_ragged_values_axes(&spec, &env, expr.span)?;
                let mut active_env = env;
                let mut fail_block = None;
                for (idx, axis) in spec.axes.iter().enumerate() {
                    let mut coord_place = point_place.clone();
                    coord_place
                        .projections
                        .push(MirProjection::Field(axis.name));
                    let coord_local = self.alloc_point_coord_local(
                        MirType::semantic(axis.ty),
                        MirOperand::Place(coord_place),
                        expr.span,
                    );
                    let evaled = if let Some(ev) = pre_eval.get_mut(idx).and_then(Option::take) {
                        ev
                    } else {
                        self.evaluate_dependent_axis_domain(axis, &active_env, expr.span)?
                    };
                    self.emit_evaluated_axis_membership_check(&evaled, coord_local, &mut fail_block, expr.span)?;
                    active_env.insert(axis.def_id, (coord_local, axis.ty));
                }
                let (pred_ok, _) =
                    self.lower_space_bound_expr(&spec.predicate, &active_env, bool_ty.semantic_id(), expr.span)?;
                let member = self.finish_membership_branch(pred_ok, fail_block, bool_ty, expr.span);
                if negated {
                    Some(self.assign_temp(
                        MirValueKind::Unary { op: MirUnOp::Not, operand: member },
                        bool_ty,
                        expr.span,
                    ))
                } else {
                    Some(member)
                }
            }
        }
    }

    fn finish_membership_branch(
        &mut self,
        pred_ok: MirOperand,
        fail_block: Option<MirBlockId>,
        bool_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let Some(fail) = fail_block else {
            return pred_ok;
        };
        let result_local = self.alloc_point_coord_local(bool_ty, MirOperand::Constant(MirConstant::Bool(false)), span);
        let done = self.fresh_block(span);
        self.assign(MirPlace::local(result_local), pred_ok, bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(fail);
        self.assign(
            MirPlace::local(result_local),
            MirOperand::Constant(MirConstant::Bool(false)),
            bool_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        MirOperand::Place(MirPlace::local(result_local))
    }

    /// Pre-evaluate and duplicate-check any `Values` axis that does not depend on
    /// earlier axes so duplicate errors fire even when another axis is empty (`n = 0`).
    pub(super) fn pre_evaluate_non_ragged_values_axes(
        &mut self,
        spec: &DependentSpaceSpec,
        env: &FxHashMap<DefId, (MirLocalId, TypeId)>,
        span: Span,
    ) -> Option<Vec<Option<EvaluatedAxisDomain>>> {
        let mut out = Vec::with_capacity(spec.axes.len());
        for axis in &spec.axes {
            if matches!(axis.domain, DependentAxisDomain::Values(_)) && !axis.domain.depends_on_earlier_axis() {
                let evaled = self.evaluate_dependent_axis_domain(axis, env, span)?;
                debug_assert!(evaled.is_values());
                out.push(Some(evaled));
            } else {
                out.push(None);
            }
        }
        Some(out)
    }

    fn evaluate_dependent_axis_domain(
        &mut self,
        axis: &DependentAxisSpec,
        env: &FxHashMap<DefId, (MirLocalId, TypeId)>,
        span: Span,
    ) -> Option<EvaluatedAxisDomain> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let axis_mir_ty = MirType::semantic(axis.ty);
        match &axis.domain {
            DependentAxisDomain::Values(exprs) => {
                let mut elems = Vec::with_capacity(exprs.len());
                for expr in exprs {
                    let (op, op_ty) = self.lower_space_bound_expr(expr, env, axis.ty, span)?;
                    let converted = self.convert_space_operand(op, op_ty, axis_mir_ty, span)?;
                    let local = self.alloc_point_coord_local(axis_mir_ty, converted, span);
                    elems.push(local);
                }
                // Pairwise runtime duplicate-coordinate check before traversal/counting/membership.
                let mut trap_block: Option<MirBlockId> = None;
                for i in 0..elems.len() {
                    for j in (i + 1)..elems.len() {
                        let neq = self.binary_temp(
                            MirBinOp::NotEq,
                            MirOperand::Place(MirPlace::local(elems[i])),
                            MirOperand::Place(MirPlace::local(elems[j])),
                            bool_ty,
                            span,
                        );
                        self.emit_branch_or_trap(neq, &mut trap_block, span);
                    }
                }
                if let Some(trap) = trap_block {
                    let resume = self.storage.frontier.current();
                    self.switch_to(trap);
                    self.emit_space_trap(self.context.diagnostics.space_axis_duplicate_coordinate, span);
                    self.terminate_current(MirTerminatorKind::Unreachable, span);
                    if let Some(resume_block) = resume {
                        self.switch_to(resume_block);
                    }
                }
                Some(EvaluatedAxisDomain::Values { elems })
            }
            DependentAxisDomain::IntRange { start, end, inclusive, step } => {
                let unsigned = self.is_unsigned_space_int_type(axis.ty);
                let u64_ty = MirType::semantic(self.types.primitive(Primitive::Unsigned));
                let work_ty = if unsigned { u64_ty } else { int_ty };
                let (start_raw, start_raw_ty) = self.lower_space_bound_expr(start, env, axis.ty, span)?;
                let (end_raw, end_raw_ty) = self.lower_space_bound_expr(end, env, axis.ty, span)?;
                let start_local_raw = self.alloc_point_coord_local(MirType::semantic(start_raw_ty), start_raw, span);
                let end_local_raw = self.alloc_point_coord_local(MirType::semantic(end_raw_ty), end_raw, span);

                let mut neg_trap: Option<MirBlockId> = None;
                if unsigned {
                    if !self.is_unsigned_space_int_type(start_raw_ty) {
                        let zero = self.space_axis_int_constant(0, start_raw_ty, span)?;
                        let ok = self.binary_temp(
                            MirBinOp::GtEq,
                            MirOperand::Place(MirPlace::local(start_local_raw)),
                            zero,
                            bool_ty,
                            span,
                        );
                        self.emit_branch_or_trap(ok, &mut neg_trap, span);
                    }
                    if !self.is_unsigned_space_int_type(end_raw_ty) {
                        let zero = self.space_axis_int_constant(0, end_raw_ty, span)?;
                        let ok = self.binary_temp(
                            MirBinOp::GtEq,
                            MirOperand::Place(MirPlace::local(end_local_raw)),
                            zero,
                            bool_ty,
                            span,
                        );
                        self.emit_branch_or_trap(ok, &mut neg_trap, span);
                    }
                }
                if *step == 0 {
                    self.emit_branch_or_trap(MirOperand::Constant(MirConstant::Bool(false)), &mut neg_trap, span);
                }
                if let Some(trap) = neg_trap {
                    let resume = self.storage.frontier.current();
                    self.switch_to(trap);
                    self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
                    self.terminate_current(MirTerminatorKind::Unreachable, span);
                    if let Some(resume_block) = resume {
                        self.switch_to(resume_block);
                    }
                }

                let start_w = self.convert_space_operand(
                    MirOperand::Place(MirPlace::local(start_local_raw)),
                    start_raw_ty,
                    work_ty,
                    span,
                )?;
                let end_w = self.convert_space_operand(
                    MirOperand::Place(MirPlace::local(end_local_raw)),
                    end_raw_ty,
                    work_ty,
                    span,
                )?;
                let start_local = self.alloc_point_coord_local(work_ty, start_w, span);
                let end_local = self.alloc_point_coord_local(work_ty, end_w, span);
                let extent_local =
                    self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);

                let non_empty_cmp = if *inclusive { MirBinOp::LtEq } else { MirBinOp::Lt };
                let is_non_empty = self.binary_temp(
                    non_empty_cmp,
                    MirOperand::Place(MirPlace::local(start_local)),
                    MirOperand::Place(MirPlace::local(end_local)),
                    bool_ty,
                    span,
                );
                let compute = self.fresh_block(span);
                let done = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_non_empty, then_block: compute, else_block: done },
                    span,
                );
                self.switch_to(compute);
                let diff = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(end_local)),
                    MirOperand::Place(MirPlace::local(start_local)),
                    work_ty,
                    span,
                );
                let span_op = if *inclusive {
                    diff
                } else {
                    let one = if unsigned {
                        MirOperand::Constant(MirConstant::UInt(1))
                    } else {
                        MirOperand::Constant(MirConstant::Int(1))
                    };
                    self.binary_temp(MirBinOp::Sub, diff, one, work_ty, span)
                };
                let steps = if *step == 1 {
                    span_op
                } else {
                    let step_op = if unsigned {
                        MirOperand::Constant(MirConstant::UInt(*step))
                    } else {
                        let Ok(s) = i64::try_from(*step) else {
                            self.errors
                                .push(MirError::not_yet(span, "space axis range exceeds host index arithmetic"));
                            return None;
                        };
                        MirOperand::Constant(MirConstant::Int(s))
                    };
                    self.binary_temp(MirBinOp::Div, span_op, step_op, work_ty, span)
                };
                let steps_i64 = self.convert_space_operand(steps, work_ty.semantic_id(), int_ty, span)?;
                let extent = self.binary_temp(
                    MirBinOp::Add,
                    steps_i64,
                    MirOperand::Constant(MirConstant::Int(1)),
                    int_ty,
                    span,
                );
                self.assign(MirPlace::local(extent_local), extent, int_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(done), span);
                self.switch_to(done);

                Some(EvaluatedAxisDomain::IntRange {
                    start: start_local,
                    extent: extent_local,
                    step: *step,
                    ty: axis.ty,
                    unsigned,
                })
            }
            DependentAxisDomain::Space(source_ref) => {
                let inner_spec = match self.types.resolve_space_ref_domain_readonly(source_ref) {
                    Ok(Some(spec)) => spec,
                    _ => {
                        self.errors
                            .push(MirError::not_yet(span, "nested point axis requires a concrete domain"));
                        return None;
                    }
                };
                let descriptor = match SpaceLoweringDescriptor::from_spec(&inner_spec, self.types) {
                    Ok(desc) => desc,
                    Err(_) => {
                        self.errors
                            .push(MirError::not_yet(span, "nested point axis requires a concrete dense layout"));
                        return None;
                    }
                };
                self.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, span)?;
                Some(EvaluatedAxisDomain::Space { descriptor })
            }
        }
    }

    fn evaluated_axis_extent_operand(&mut self, evaled: &EvaluatedAxisDomain, span: Span) -> Option<MirOperand> {
        match evaled {
            EvaluatedAxisDomain::Values { elems, .. } => {
                Some(MirOperand::Constant(MirConstant::Int(i64::try_from(elems.len()).ok()?)))
            }
            EvaluatedAxisDomain::IntRange { extent, .. } => Some(MirOperand::Place(MirPlace::local(*extent))),
            EvaluatedAxisDomain::Space { descriptor, .. } => {
                if descriptor.is_unconstrained {
                    Some(MirOperand::Constant(MirConstant::Int(
                        i64::try_from(descriptor.capacity()).ok()?,
                    )))
                } else {
                    let cap = i64::try_from(descriptor.capacity()).ok()?;
                    self.lower_space_count_before(descriptor, MirOperand::Constant(MirConstant::Int(cap)), span)
                }
            }
        }
    }

    fn emit_evaluated_axis_membership_check(
        &mut self,
        evaled: &EvaluatedAxisDomain,
        coord_local: MirLocalId,
        fail_block: &mut Option<MirBlockId>,
        span: Span,
    ) -> Option<()> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let u64_ty = MirType::semantic(self.types.primitive(Primitive::Unsigned));
        let coord_op = MirOperand::Place(MirPlace::local(coord_local));
        match evaled {
            EvaluatedAxisDomain::Values { elems, .. } => {
                if elems.is_empty() {
                    self.emit_branch_or_trap(MirOperand::Constant(MirConstant::Bool(false)), fail_block, span);
                    return Some(());
                }
                let ok_block = self.fresh_block(span);
                let fail = *fail_block.get_or_insert_with(|| self.fresh_block(span));
                for (i, &elem) in elems.iter().enumerate() {
                    let eq = self.binary_temp(
                        MirBinOp::Eq,
                        coord_op.clone(),
                        MirOperand::Place(MirPlace::local(elem)),
                        bool_ty,
                        span,
                    );
                    let next = if i + 1 < elems.len() {
                        self.fresh_block(span)
                    } else {
                        fail
                    };
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: eq, then_block: ok_block, else_block: next },
                        span,
                    );
                    if i + 1 < elems.len() {
                        self.switch_to(next);
                    }
                }
                self.switch_to(ok_block);
                Some(())
            }
            EvaluatedAxisDomain::IntRange { start, extent, step, ty, unsigned, .. } => {
                let work_ty = if *unsigned { u64_ty } else { int_ty };
                let non_empty = self.binary_temp(
                    MirBinOp::Gt,
                    MirOperand::Place(MirPlace::local(*extent)),
                    MirOperand::Constant(MirConstant::Int(0)),
                    bool_ty,
                    span,
                );
                self.emit_branch_or_trap(non_empty, fail_block, span);
                let coord_w = self.convert_space_operand(coord_op, *ty, work_ty, span)?;
                let coord_w_local = self.alloc_point_coord_local(work_ty, coord_w, span);
                let ge_start = self.binary_temp(
                    MirBinOp::GtEq,
                    MirOperand::Place(MirPlace::local(coord_w_local)),
                    MirOperand::Place(MirPlace::local(*start)),
                    bool_ty,
                    span,
                );
                self.emit_branch_or_trap(ge_start, fail_block, span);
                let diff = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(coord_w_local)),
                    MirOperand::Place(MirPlace::local(*start)),
                    work_ty,
                    span,
                );
                let diff_local = self.alloc_point_coord_local(work_ty, diff, span);
                let pos = if *step == 1 {
                    MirOperand::Place(MirPlace::local(diff_local))
                } else {
                    let step_op = if *unsigned {
                        MirOperand::Constant(MirConstant::UInt(*step))
                    } else {
                        MirOperand::Constant(MirConstant::Int(i64::try_from(*step).ok()?))
                    };
                    let rem = self.binary_temp(
                        MirBinOp::Mod,
                        MirOperand::Place(MirPlace::local(diff_local)),
                        step_op.clone(),
                        work_ty,
                        span,
                    );
                    let zero = if *unsigned {
                        MirOperand::Constant(MirConstant::UInt(0))
                    } else {
                        MirOperand::Constant(MirConstant::Int(0))
                    };
                    let aligned = self.binary_temp(MirBinOp::Eq, rem, zero, bool_ty, span);
                    self.emit_branch_or_trap(aligned, fail_block, span);
                    self.binary_temp(
                        MirBinOp::Div,
                        MirOperand::Place(MirPlace::local(diff_local)),
                        step_op,
                        work_ty,
                        span,
                    )
                };
                let pos_i64 = self.convert_space_operand(pos, work_ty.semantic_id(), int_ty, span)?;
                let in_bounds = self.binary_temp(
                    MirBinOp::Lt,
                    pos_i64,
                    MirOperand::Place(MirPlace::local(*extent)),
                    bool_ty,
                    span,
                );
                self.emit_branch_or_trap(in_bounds, fail_block, span);
                Some(())
            }
            EvaluatedAxisDomain::Space { descriptor, .. } => {
                let mut inner_places = Vec::with_capacity(descriptor.rank());
                for axis in &descriptor.spec.axes {
                    let mut p = MirPlace::local(coord_local);
                    p.projections.push(MirProjection::Field(axis.name));
                    self.emit_axis_domain_check_at_depth(axis, &p, fail_block, span, 1)?;
                    inner_places.push(p);
                }
                if !descriptor.is_unconstrained {
                    let pred_ok = self.lower_space_predicate_bool(
                        &descriptor.spec.predicate,
                        &descriptor.spec,
                        &inner_places,
                        span,
                    )?;
                    self.emit_branch_or_trap(pred_ok, fail_block, span);
                }
                Some(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_dependent_axis_level(
        &mut self,
        spec: &DependentSpaceSpec,
        axis_index: usize,
        env: &mut FxHashMap<DefId, (MirLocalId, TypeId)>,
        pre_eval: &mut [Option<EvaluatedAxisDomain>],
        axis_locals: &mut [Option<MirLocalId>],
        action: &DependentVisitAction<'_>,
        outer_after: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let u64_ty = MirType::semantic(self.types.primitive(Primitive::Unsigned));

        if axis_index >= spec.axes.len() {
            let (member, _) = self.lower_space_bound_expr(&spec.predicate, env, bool_ty.semantic_id(), span)?;
            let skip = self.fresh_block(span);
            let admitted = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: skip },
                span,
            );
            self.switch_to(admitted);
            match action {
                DependentVisitAction::Loop {
                    binding,
                    point_ty,
                    point_local,
                    prelude_entries,
                    body,
                    guard_prelude_len,
                    guard,
                    filter,
                    loop_expr_id,
                    target_id,
                    ..
                } => {
                    let fields = axis_locals
                        .iter()
                        .map(|opt| opt.map(|l| MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(l)))))
                        .collect::<Option<Vec<_>>>()?;
                    let point_val = self.construct_temp(
                        MirAggregateKind::Point,
                        MirAggregateFields::Ordered(fields),
                        *point_ty,
                        span,
                    );
                    self.assign(MirPlace::local(*point_local), point_val, *point_ty, span);
                    let mut saved_prelude = Vec::with_capacity(prelude_entries.len());
                    for &(def_id, local_name, local_ty, axis_idx, pspan) in prelude_entries {
                        let local = axis_locals[axis_idx]?;
                        self.bind_head_value(
                            (def_id, local_name),
                            MirType::semantic(local_ty),
                            MirOperand::Place(MirPlace::local(local)),
                            pspan,
                        );
                        saved_prelude.push(def_id);
                    }
                    let _ = binding;
                    self.scopes.breakables.push(BreakableContext {
                        lane_exit: None,
                        perge_target: Some(skip),
                        rumpe_target: outer_after,
                        rumpe_used: false,
                        resource_depth: self.scopes.resource_scopes.len(),
                        hir_id: Some(*loop_expr_id),
                        target_id: *target_id,
                    });
                    let res = self.lower_guarded_loop_body(body, *guard_prelude_len, *guard, *filter);
                    self.scopes.breakables.pop();
                    res?;
                    self.terminate_open_current(MirTerminatorKind::Goto(skip), span);
                }
                DependentVisitAction::Count { count_local } => {
                    let next = self.binary_temp(
                        MirBinOp::Add,
                        MirOperand::Place(MirPlace::local(*count_local)),
                        MirOperand::Constant(MirConstant::Int(1)),
                        int_ty,
                        span,
                    );
                    self.assign(MirPlace::local(*count_local), next, int_ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(skip), span);
                }
                DependentVisitAction::Lookup { remaining_local, result_local, point_ty, found_block } => {
                    let is_zero = self.binary_temp(
                        MirBinOp::Eq,
                        MirOperand::Place(MirPlace::local(*remaining_local)),
                        MirOperand::Constant(MirConstant::Int(0)),
                        bool_ty,
                        span,
                    );
                    let hit = self.fresh_block(span);
                    let dec = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: is_zero, then_block: hit, else_block: dec },
                        span,
                    );
                    self.switch_to(hit);
                    let fields = axis_locals
                        .iter()
                        .map(|opt| opt.map(|l| MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(l)))))
                        .collect::<Option<Vec<_>>>()?;
                    let point_val = self.construct_temp(
                        MirAggregateKind::Point,
                        MirAggregateFields::Ordered(fields),
                        *point_ty,
                        span,
                    );
                    self.assign(MirPlace::local(*result_local), point_val, *point_ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(*found_block), span);
                    self.switch_to(dec);
                    let next = self.binary_temp(
                        MirBinOp::Sub,
                        MirOperand::Place(MirPlace::local(*remaining_local)),
                        MirOperand::Constant(MirConstant::Int(1)),
                        int_ty,
                        span,
                    );
                    self.assign(MirPlace::local(*remaining_local), next, int_ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(skip), span);
                }
                DependentVisitAction::SumLoop {
                    base_local,
                    member_ty,
                    point_ty,
                    point_local,
                    body,
                    guard_prelude_len,
                    guard,
                    filter,
                    loop_expr_id,
                    target_id,
                } => {
                    let fields = axis_locals
                        .iter()
                        .map(|opt| opt.map(|l| MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(l)))))
                        .collect::<Option<Vec<_>>>()?;
                    let member_val = self.construct_temp(
                        MirAggregateKind::Point,
                        MirAggregateFields::Ordered(fields),
                        *member_ty,
                        span,
                    );
                    let sum_val = self.construct_temp(
                        MirAggregateKind::Point,
                        MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(*base_local))),
                            MirAggregateItem::Operand(member_val),
                        ]),
                        *point_ty,
                        span,
                    );
                    self.assign(MirPlace::local(*point_local), sum_val, *point_ty, span);
                    self.scopes.breakables.push(BreakableContext {
                        lane_exit: None,
                        perge_target: Some(skip),
                        rumpe_target: outer_after,
                        rumpe_used: false,
                        resource_depth: self.scopes.resource_scopes.len(),
                        hir_id: Some(*loop_expr_id),
                        target_id: *target_id,
                    });
                    let res = self.lower_guarded_loop_body(body, *guard_prelude_len, *guard, *filter);
                    self.scopes.breakables.pop();
                    res?;
                    self.terminate_open_current(MirTerminatorKind::Goto(skip), span);
                }
                DependentVisitAction::SumLookup {
                    base_local,
                    member_ty,
                    remaining_local,
                    running_local,
                    result_local,
                    point_ty,
                    found_block,
                } => {
                    let fields = axis_locals
                        .iter()
                        .map(|opt| opt.map(|l| MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(l)))))
                        .collect::<Option<Vec<_>>>()?;
                    self.emit_sum_lookup_step(
                        *base_local,
                        fields,
                        *member_ty,
                        *remaining_local,
                        *running_local,
                        *result_local,
                        *point_ty,
                        *found_block,
                        skip,
                        span,
                    )?;
                }
                DependentVisitAction::SumOrdinalCount { offset_local } => {
                    self.emit_sum_checked_inc_or_trap(*offset_local, span);
                    self.terminate_current(MirTerminatorKind::Goto(skip), span);
                }
                DependentVisitAction::SumOrdinalFind {
                    member_place,
                    fiber_axes,
                    offset_local,
                    local_ord_local,
                    result_local,
                    found_block,
                } => {
                    self.emit_sum_ordinal_find_step(
                        axis_locals,
                        member_place,
                        fiber_axes,
                        *offset_local,
                        *local_ord_local,
                        *result_local,
                        *found_block,
                        skip,
                        span,
                    )?;
                }
            }
            self.switch_to(skip);
            return Some(());
        }

        let axis = &spec.axes[axis_index];
        let evaled = if let Some(ev) = pre_eval.get_mut(axis_index).and_then(Option::take) {
            ev
        } else {
            self.evaluate_dependent_axis_domain(axis, env, span)?
        };
        let axis_mir_ty = MirType::semantic(axis.ty);
        let pos_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
        let limit_op = match &evaled {
            EvaluatedAxisDomain::Values { elems, .. } => {
                MirOperand::Constant(MirConstant::Int(i64::try_from(elems.len()).ok()?))
            }
            EvaluatedAxisDomain::IntRange { extent, .. } => MirOperand::Place(MirPlace::local(*extent)),
            EvaluatedAxisDomain::Space { descriptor, .. } => {
                MirOperand::Constant(MirConstant::Int(i64::try_from(descriptor.capacity()).ok()?))
            }
        };
        let cond_block = self.fresh_block(span);
        let body_block = self.fresh_block(span);
        let inc_block = self.fresh_block(span);
        let exit_block = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond_block), span);
        self.switch_to(cond_block);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(pos_local)),
            limit_op,
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: body_block, else_block: exit_block },
            span,
        );
        self.switch_to(body_block);

        let coord_local = match &evaled {
            EvaluatedAxisDomain::Values { elems, .. } => {
                if elems.is_empty() {
                    self.terminate_current(MirTerminatorKind::Goto(inc_block), span);
                    self.switch_to(exit_block);
                    return Some(());
                }
                let out = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: out, name: None, ty: axis_mir_ty, mutable: true, span });
                let join = self.fresh_block(span);
                let blocks: Vec<_> = elems.iter().map(|_| self.fresh_block(span)).collect();
                let cases = blocks
                    .iter()
                    .enumerate()
                    .take(blocks.len().saturating_sub(1))
                    .map(|(i, target)| super::MirSwitchCase { value: MirConstant::Int(i as i64), target: *target })
                    .collect();
                self.terminate_current(
                    MirTerminatorKind::Switch {
                        value: MirOperand::Place(MirPlace::local(pos_local)),
                        cases,
                        default: *blocks.last()?,
                    },
                    span,
                );
                for (&elem, blk) in elems.iter().zip(blocks) {
                    self.switch_to(blk);
                    self.assign(
                        MirPlace::local(out),
                        MirOperand::Place(MirPlace::local(elem)),
                        axis_mir_ty,
                        span,
                    );
                    self.terminate_current(MirTerminatorKind::Goto(join), span);
                }
                self.switch_to(join);
                out
            }
            EvaluatedAxisDomain::IntRange { start, step, unsigned, .. } => {
                let work_ty = if *unsigned { u64_ty } else { int_ty };
                let pos_w = self.convert_space_operand(
                    MirOperand::Place(MirPlace::local(pos_local)),
                    int_ty.semantic_id(),
                    work_ty,
                    span,
                )?;
                let offset = if *step == 1 {
                    pos_w
                } else {
                    let step_op = if *unsigned {
                        MirOperand::Constant(MirConstant::UInt(*step))
                    } else {
                        MirOperand::Constant(MirConstant::Int(i64::try_from(*step).ok()?))
                    };
                    self.binary_temp(MirBinOp::Mul, pos_w, step_op, work_ty, span)
                };
                let val_w =
                    self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(*start)), offset, work_ty, span);
                let val = self.convert_space_operand(val_w, work_ty.semantic_id(), axis_mir_ty, span)?;
                self.alloc_point_coord_local(axis_mir_ty, val, span)
            }
            EvaluatedAxisDomain::Space { descriptor, .. } => {
                if descriptor.is_empty() || descriptor.is_constantly_false {
                    self.terminate_current(MirTerminatorKind::Goto(exit_block), span);
                    self.switch_to(exit_block);
                    return Some(());
                }
                let mut inner_places = Vec::with_capacity(descriptor.rank());
                for (i, inner_axis) in descriptor.spec.axes.iter().enumerate() {
                    let stride = i64::try_from(descriptor.dense_strides()[i]).ok()?;
                    let extent = i64::try_from(descriptor.extents()[i]).ok()?;
                    let mut p = MirOperand::Place(MirPlace::local(pos_local));
                    if stride != 1 {
                        p = self.binary_temp(
                            MirBinOp::Div,
                            p,
                            MirOperand::Constant(MirConstant::Int(stride)),
                            int_ty,
                            span,
                        );
                    }
                    if i != 0 {
                        p = self.binary_temp(
                            MirBinOp::Mod,
                            p,
                            MirOperand::Constant(MirConstant::Int(extent)),
                            int_ty,
                            span,
                        );
                    }
                    let v = self.lower_space_axis_nested_at(inner_axis, p, extent, span)?;
                    let l = self.alloc_point_coord_local(MirType::semantic(inner_axis.ty), v, span);
                    inner_places.push(MirPlace::local(l));
                }
                if !descriptor.is_unconstrained {
                    let member = self.lower_space_predicate_bool(
                        &descriptor.spec.predicate,
                        &descriptor.spec,
                        &inner_places,
                        span,
                    )?;
                    let admitted = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: inc_block },
                        span,
                    );
                    self.switch_to(admitted);
                }
                let fields = inner_places
                    .into_iter()
                    .map(|p| MirAggregateItem::Operand(MirOperand::Place(p)))
                    .collect();
                let inner_pt = self.construct_temp(
                    MirAggregateKind::Point,
                    MirAggregateFields::Ordered(fields),
                    axis_mir_ty,
                    span,
                );
                self.alloc_point_coord_local(axis_mir_ty, inner_pt, span)
            }
        };

        axis_locals[axis_index] = Some(coord_local);
        let prev = env.insert(axis.def_id, (coord_local, axis.ty));
        self.lower_dependent_axis_level(spec, axis_index + 1, env, pre_eval, axis_locals, action, outer_after, span)?;
        if let Some(p) = prev {
            env.insert(axis.def_id, p);
        } else {
            env.remove(&axis.def_id);
        }
        axis_locals[axis_index] = None;

        self.terminate_open_current(MirTerminatorKind::Goto(inc_block), span);
        self.switch_to(inc_block);
        let next_pos = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(pos_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(pos_local), next_pos, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_block), span);
        self.switch_to(exit_block);
        Some(())
    }

    fn lower_space_bound_expr(
        &mut self,
        expr: &SpaceBoundExpr,
        env: &FxHashMap<DefId, (MirLocalId, TypeId)>,
        hint_ty: TypeId,
        span: Span,
    ) -> Option<(MirOperand, TypeId)> {
        let bool_ty = self.types.primitive(Primitive::Bool);
        let bool_mir = MirType::semantic(bool_ty);
        match expr {
            SpaceBoundExpr::Value(val) => {
                let target_ty = match val {
                    SpaceAxisValue::Bool(_) => bool_ty,
                    SpaceAxisValue::FloatBits(_) => self.types.primitive(Primitive::Float),
                    SpaceAxisValue::Text(_) => self.types.primitive(Primitive::String),
                    SpaceAxisValue::SizeExpr(_) => self.types.primitive(Primitive::Unsigned),
                    SpaceAxisValue::Nil => self.types.primitive(Primitive::None),
                    _ => hint_ty,
                };
                let op = self.space_axis_value_operand(val, target_ty, span)?;
                Some((op, target_ty))
            }
            SpaceBoundExpr::Binder(binder) => {
                let Some(&(local, ty)) = env.get(&binder.def_id()) else {
                    self.errors
                        .push(MirError::not_yet(span, "missing dependent space binder"));
                    return None;
                };
                Some((MirOperand::Place(MirPlace::local(local)), ty))
            }
            SpaceBoundExpr::Projection { binder, steps, ty } => {
                let Some(&(root_local, root_ty)) = env.get(&binder.def_id()) else {
                    self.errors
                        .push(MirError::not_yet(span, "missing dependent space binder"));
                    return None;
                };
                let mut place = MirPlace::local(root_local);
                let mut current_ty = root_ty;
                for step in steps {
                    match step {
                        SpacePredicateProjectionStep::Axis { order, name } => {
                            let Type::Point(space_ref) = self.normalized_type(current_ty).clone() else {
                                self.errors
                                    .push(MirError::not_yet(span, "nested point projection requires a point axis"));
                                return None;
                            };
                            let inner_domain = match self.types.resolve_space_ref_domain_readonly(&space_ref) {
                                Ok(Some(dom)) => dom,
                                _ => {
                                    self.errors.push(MirError::not_yet(
                                        span,
                                        "nested point projection missing inner space domain",
                                    ));
                                    return None;
                                }
                            };
                            let Some(inner_axis) = inner_domain.axes.get(*order as usize) else {
                                self.errors
                                    .push(MirError::not_yet(span, "nested point projection inner axis out of range"));
                                return None;
                            };
                            if inner_axis.name != *name {
                                self.errors
                                    .push(MirError::not_yet(span, "nested point projection axis name mismatch"));
                                return None;
                            }
                            place.projections.push(MirProjection::Field(*name));
                            current_ty = inner_axis.ty;
                        }
                        SpacePredicateProjectionStep::Method { order, .. } => {
                            let Type::Point(space_ref) = self.normalized_type(current_ty).clone() else {
                                self.errors
                                    .push(MirError::not_yet(span, "nested point method projection in space predicate"));
                                return None;
                            };
                            let inner_domain = match self.types.resolve_space_ref_domain_readonly(&space_ref) {
                                Ok(Some(dom)) => dom,
                                _ => {
                                    self.errors.push(MirError::not_yet(
                                        span,
                                        "nested point method projection in space predicate",
                                    ));
                                    return None;
                                }
                            };
                            let Some(method_body) = self
                                .types
                                .space_method_body(inner_domain.space_def_id, *order)
                                .cloned()
                            else {
                                self.errors
                                    .push(MirError::not_yet(span, "nested point method projection in space predicate"));
                                return None;
                            };
                            let coord_places: Vec<_> = inner_domain
                                .axes
                                .iter()
                                .map(|a| {
                                    let mut p = place.clone();
                                    p.projections.push(MirProjection::Field(a.name));
                                    p
                                })
                                .collect();
                            let (val, val_ty) = self.lower_space_predicate_expr(
                                &method_body,
                                *ty,
                                &inner_domain,
                                &coord_places,
                                None,
                                span,
                            )?;
                            let tmp = self.alloc_point_coord_local(MirType::semantic(val_ty), val, span);
                            place = MirPlace::local(tmp);
                            current_ty = val_ty;
                        }
                    }
                }
                Some((MirOperand::Place(place), *ty))
            }
            SpaceBoundExpr::Unary { op, operand } => {
                let (val, val_ty) = self.lower_space_bound_expr(operand, env, hint_ty, span)?;
                let (mir_op, res_ty) = match op {
                    SpacePredicateUnOp::Not => (MirUnOp::Not, bool_ty),
                    SpacePredicateUnOp::Neg => (MirUnOp::Neg, val_ty),
                    SpacePredicateUnOp::BitNot => (MirUnOp::BitNot, val_ty),
                };
                let res = self.assign_temp(
                    MirValueKind::Unary { op: mir_op, operand: val },
                    MirType::semantic(res_ty),
                    span,
                );
                Some((res, res_ty))
            }
            SpaceBoundExpr::Binary { op, lhs, rhs } => match op {
                SpacePredicateBinOp::And => {
                    let out =
                        self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(false)), span);
                    let (lhs_val, _) = self.lower_space_bound_expr(lhs, env, bool_ty, span)?;
                    let rhs_blk = self.fresh_block(span);
                    let join = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: lhs_val, then_block: rhs_blk, else_block: join },
                        span,
                    );
                    self.switch_to(rhs_blk);
                    let (rhs_val, _) = self.lower_space_bound_expr(rhs, env, bool_ty, span)?;
                    self.assign(MirPlace::local(out), rhs_val, bool_mir, span);
                    self.terminate_current(MirTerminatorKind::Goto(join), span);
                    self.switch_to(join);
                    Some((MirOperand::Place(MirPlace::local(out)), bool_ty))
                }
                SpacePredicateBinOp::Or => {
                    let out =
                        self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(true)), span);
                    let (lhs_val, _) = self.lower_space_bound_expr(lhs, env, bool_ty, span)?;
                    let rhs_blk = self.fresh_block(span);
                    let join = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: lhs_val, then_block: join, else_block: rhs_blk },
                        span,
                    );
                    self.switch_to(rhs_blk);
                    let (rhs_val, _) = self.lower_space_bound_expr(rhs, env, bool_ty, span)?;
                    self.assign(MirPlace::local(out), rhs_val, bool_mir, span);
                    self.terminate_current(MirTerminatorKind::Goto(join), span);
                    self.switch_to(join);
                    Some((MirOperand::Place(MirPlace::local(out)), bool_ty))
                }
                SpacePredicateBinOp::TrueDiv => {
                    let child_hint = self.infer_bound_operand_hint(lhs, rhs, env);
                    let (lval, lty) = self.lower_space_bound_expr(lhs, env, child_hint, span)?;
                    let (rval, rty) = self.lower_space_bound_expr(rhs, env, lty, span)?;
                    let float_ty = self.types.primitive(Primitive::Float);
                    let float_mir = MirType::semantic(float_ty);
                    let lf = self.convert_space_operand(lval, lty, float_mir, span)?;
                    let rf = self.convert_space_operand(rval, rty, float_mir, span)?;
                    let res = self.binary_temp(MirBinOp::Div, lf, rf, float_mir, span);
                    Some((res, float_ty))
                }
                _ => {
                    let child_hint = self.infer_bound_operand_hint(lhs, rhs, env);
                    let (lval, lty) = self.lower_space_bound_expr(lhs, env, child_hint, span)?;
                    let (rval, rty) = self.lower_space_bound_expr(rhs, env, lty, span)?;
                    let op_ty = self.join_predicate_operand_type(lty, rty);
                    let op_mir = MirType::semantic(op_ty);
                    let lval = self.convert_space_operand(lval, lty, op_mir, span)?;
                    let rval = self.convert_space_operand(rval, rty, op_mir, span)?;
                    let (mir_op, res_ty) = match op {
                        SpacePredicateBinOp::Eq => (MirBinOp::Eq, bool_ty),
                        SpacePredicateBinOp::NotEq => (MirBinOp::NotEq, bool_ty),
                        SpacePredicateBinOp::Lt => (MirBinOp::Lt, bool_ty),
                        SpacePredicateBinOp::LtEq => (MirBinOp::LtEq, bool_ty),
                        SpacePredicateBinOp::Gt => (MirBinOp::Gt, bool_ty),
                        SpacePredicateBinOp::GtEq => (MirBinOp::GtEq, bool_ty),
                        SpacePredicateBinOp::Add => (MirBinOp::Add, op_ty),
                        SpacePredicateBinOp::Sub => (MirBinOp::Sub, op_ty),
                        SpacePredicateBinOp::Mul => (MirBinOp::Mul, op_ty),
                        SpacePredicateBinOp::Div => (MirBinOp::Div, op_ty),
                        SpacePredicateBinOp::Mod => (MirBinOp::Mod, op_ty),
                        SpacePredicateBinOp::BitAnd => (MirBinOp::BitAnd, op_ty),
                        SpacePredicateBinOp::BitOr => (MirBinOp::BitOr, op_ty),
                        SpacePredicateBinOp::BitXor => (MirBinOp::BitXor, op_ty),
                        SpacePredicateBinOp::Shl => (MirBinOp::Shl, op_ty),
                        SpacePredicateBinOp::Shr => (MirBinOp::Shr, op_ty),
                        SpacePredicateBinOp::And | SpacePredicateBinOp::Or | SpacePredicateBinOp::TrueDiv => {
                            unreachable!()
                        }
                    };
                    let res = self.binary_temp(mir_op, lval, rval, MirType::semantic(res_ty), span);
                    Some((res, res_ty))
                }
            },
            SpaceBoundExpr::InRange { value, start, end, inclusive, step, negated } => {
                let int_ty = self.types.primitive(Primitive::Int);
                let hint = self.infer_bound_expr_type(value, env).unwrap_or(int_ty);
                let (val, val_ty) = self.lower_space_bound_expr(value, env, hint, span)?;
                let (lo, _) = self.lower_space_bound_expr(start, env, val_ty, span)?;
                let (hi, _) = self.lower_space_bound_expr(end, env, val_ty, span)?;
                let out =
                    self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(*negated)), span);
                if *step == 0 {
                    return Some((MirOperand::Place(MirPlace::local(out)), bool_ty));
                }
                let upper_check = self.fresh_block(span);
                let join = self.fresh_block(span);
                let ge_lo = self.binary_temp(MirBinOp::GtEq, val.clone(), lo.clone(), bool_mir, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: ge_lo, then_block: upper_check, else_block: join },
                    span,
                );
                self.switch_to(upper_check);
                let cmp = if *inclusive { MirBinOp::LtEq } else { MirBinOp::Lt };
                let upper_ok = self.binary_temp(cmp, val.clone(), hi, bool_mir, span);
                if *step > 1 {
                    let step_check = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: upper_ok, then_block: step_check, else_block: join },
                        span,
                    );
                    self.switch_to(step_check);
                    let (v_w, lo_w, diff_ty) =
                        if self.is_unsigned_space_int_type(val_ty) || self.is_i64_space_int_type(val_ty) {
                            (val, lo, val_ty)
                        } else {
                            let int_mir = MirType::semantic(int_ty);
                            (
                                self.convert_space_operand(val, val_ty, int_mir, span)?,
                                self.convert_space_operand(lo, val_ty, int_mir, span)?,
                                int_ty,
                            )
                        };
                    let diff_mir = MirType::semantic(diff_ty);
                    let diff = self.binary_temp(MirBinOp::Sub, v_w, lo_w, diff_mir, span);
                    let step_op = self.space_axis_int_constant(i128::from(*step), diff_ty, span)?;
                    let rem = self.binary_temp(MirBinOp::Mod, diff, step_op, diff_mir, span);
                    let zero = self.space_axis_int_constant(0, diff_ty, span)?;
                    let aligned = self.binary_temp(MirBinOp::Eq, rem, zero, bool_mir, span);
                    let final_val = if *negated {
                        self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: aligned }, bool_mir, span)
                    } else {
                        aligned
                    };
                    self.assign(MirPlace::local(out), final_val, bool_mir, span);
                } else {
                    let final_val = if *negated {
                        self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: upper_ok }, bool_mir, span)
                    } else {
                        upper_ok
                    };
                    self.assign(MirPlace::local(out), final_val, bool_mir, span);
                }
                self.terminate_current(MirTerminatorKind::Goto(join), span);
                self.switch_to(join);
                Some((MirOperand::Place(MirPlace::local(out)), bool_ty))
            }
            SpaceBoundExpr::InList { value, elements, negated } => {
                let int_ty = self.types.primitive(Primitive::Int);
                let hint = self.infer_bound_expr_type(value, env).unwrap_or(int_ty);
                let (cand, cand_ty) = self.lower_space_bound_expr(value, env, hint, span)?;
                let out =
                    self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(*negated)), span);
                if elements.is_empty() {
                    return Some((MirOperand::Place(MirPlace::local(out)), bool_ty));
                }
                let matched = self.fresh_block(span);
                let join = self.fresh_block(span);
                for (i, elem) in elements.iter().enumerate() {
                    let (elem_val, _) = self.lower_space_bound_expr(elem, env, cand_ty, span)?;
                    let eq = self.binary_temp(MirBinOp::Eq, cand.clone(), elem_val, bool_mir, span);
                    let next = if i + 1 < elements.len() {
                        self.fresh_block(span)
                    } else {
                        join
                    };
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: eq, then_block: matched, else_block: next },
                        span,
                    );
                    if i + 1 < elements.len() {
                        self.switch_to(next);
                    }
                }
                self.switch_to(matched);
                self.assign(
                    MirPlace::local(out),
                    MirOperand::Constant(MirConstant::Bool(!*negated)),
                    bool_mir,
                    span,
                );
                self.terminate_current(MirTerminatorKind::Goto(join), span);
                self.switch_to(join);
                Some((MirOperand::Place(MirPlace::local(out)), bool_ty))
            }
        }
    }

    fn infer_bound_expr_type(
        &self,
        expr: &SpaceBoundExpr,
        env: &FxHashMap<DefId, (MirLocalId, TypeId)>,
    ) -> Option<TypeId> {
        match expr {
            SpaceBoundExpr::Binder(binder) => env.get(&binder.def_id()).map(|&(_, ty)| ty),
            SpaceBoundExpr::Projection { ty, .. } => Some(*ty),
            SpaceBoundExpr::Value(SpaceAxisValue::SizeExpr(_)) => Some(self.types.primitive(Primitive::Unsigned)),
            SpaceBoundExpr::Value(SpaceAxisValue::FloatBits(_)) => Some(self.types.primitive(Primitive::Float)),
            SpaceBoundExpr::Value(SpaceAxisValue::Bool(_)) => Some(self.types.primitive(Primitive::Bool)),
            SpaceBoundExpr::Value(SpaceAxisValue::Text(_)) => Some(self.types.primitive(Primitive::String)),
            SpaceBoundExpr::Value(_) => None,
            SpaceBoundExpr::Unary { op: SpacePredicateUnOp::Not, .. }
            | SpaceBoundExpr::InRange { .. }
            | SpaceBoundExpr::InList { .. } => Some(self.types.primitive(Primitive::Bool)),
            SpaceBoundExpr::Unary { operand, .. } => self.infer_bound_expr_type(operand, env),
            SpaceBoundExpr::Binary { op: SpacePredicateBinOp::TrueDiv, .. } => {
                Some(self.types.primitive(Primitive::Float))
            }
            SpaceBoundExpr::Binary {
                op:
                    SpacePredicateBinOp::And
                    | SpacePredicateBinOp::Or
                    | SpacePredicateBinOp::Eq
                    | SpacePredicateBinOp::NotEq
                    | SpacePredicateBinOp::Lt
                    | SpacePredicateBinOp::LtEq
                    | SpacePredicateBinOp::Gt
                    | SpacePredicateBinOp::GtEq,
                ..
            } => Some(self.types.primitive(Primitive::Bool)),
            SpaceBoundExpr::Binary { lhs, rhs, .. } => {
                match (self.infer_bound_expr_type(lhs, env), self.infer_bound_expr_type(rhs, env)) {
                    (Some(l), Some(r)) => Some(self.join_predicate_operand_type(l, r)),
                    (Some(t), None) | (None, Some(t)) => Some(t),
                    (None, None) => None,
                }
            }
        }
    }

    fn infer_bound_operand_hint(
        &self,
        lhs: &SpaceBoundExpr,
        rhs: &SpaceBoundExpr,
        env: &FxHashMap<DefId, (MirLocalId, TypeId)>,
    ) -> TypeId {
        match (self.infer_bound_expr_type(lhs, env), self.infer_bound_expr_type(rhs, env)) {
            (Some(l), Some(r)) => self.join_predicate_operand_type(l, r),
            (Some(t), None) | (None, Some(t)) => t,
            (None, None) => self.types.primitive(Primitive::Int),
        }
    }
}

fn extract_dependent_destructure_prelude(
    body: &HirBlock,
    guard_prelude_len: usize,
    binding: DefId,
    spec: &DependentSpaceSpec,
) -> Vec<(DefId, radix_lexer::Symbol, TypeId, usize, Span)> {
    let Some(prelude) = body.statements.get(..guard_prelude_len) else {
        return Vec::new();
    };
    let mut entries = Vec::with_capacity(prelude.len());
    for stmt in prelude {
        let radix_hir::HirStatementKind::Local(local) = &stmt.kind else {
            return Vec::new();
        };
        let Some(HirExpression { kind: HirExpressionKind::Field(subject, field), .. }) = &local.init else {
            return Vec::new();
        };
        if !matches!(subject.kind, HirExpressionKind::Path(id) if id == binding) {
            return Vec::new();
        }
        let Some(axis_idx) = spec.axes.iter().position(|axis| axis.name == *field) else {
            return Vec::new();
        };
        let Some(ty) = local.ty else {
            return Vec::new();
        };
        entries.push((local.def_id, local.name, ty, axis_idx, stmt.span));
    }
    entries
}

#[cfg(test)]
#[path = "space_dependent_test.rs"]
mod tests;
