//! One invocation of a lane head that contains an aligned walk.

use super::*;
use radix_codegen_shared::lane_region::next_head_clause;
use radix_hir::{HirLiteral, HirRangeKind};
use radix_types::IndexExpr;

struct Clause<'h> {
    expr: &'h HirExpression,
    body: &'h HirBlock,
    coordinates: &'h [(DefId, Symbol)],
    extents: Vec<MirOperand>,
    elements: Vec<((DefId, Symbol), MirType, MirPlace)>,
    range: Option<((DefId, Symbol), MirType, &'h HirExpression)>,
}

impl FunctionBuilder<'_> {
    pub(in crate::lower) fn refuse_lockstep_lane<T>(&mut self, span: Span, reason: &str) -> Option<T> {
        self.errors.push(MirError {
            message: reason.to_owned(),
            issue: LANE_FORM_LOCKSTEP_LANE_ISSUE.to_owned(),
            span,
            definition_span: None,
        });
        None
    }

    /// Flatten only the selected, same-domain HIR spine. All source shapes are
    /// established before the guarded body; each aligned fetch uses the same
    /// clause coordinate, not a separate factor in the grid.
    pub(in crate::lower) fn lower_lockstep_lane_head(&mut self, head: &HirExpression) -> Option<MirOperand> {
        let errors = self.errors.len();
        let result = self.lower_lockstep_product(head);
        if result.is_none() && self.errors.len() == errors {
            return self.refuse_lockstep_lane(head.span, "lockstep lane head has no launchable coordinate product");
        }
        result
    }

    fn lower_lockstep_product(&mut self, head: &HirExpression) -> Option<MirOperand> {
        let region = self.device.lane?;
        let thread = iteration_thread(head)?;
        if thread.mode != radix_hir::HirFilumMode::Lane {
            return self.refuse_lockstep_lane(head.span, "lockstep walk in a thread group region");
        }
        self.device.lane.as_mut()?.head_product = true;
        let span = head.span;
        let word = MirType::semantic(lane_word(self.types)?);
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut size_extents = Vec::new();
        let mut positive_sizes = Vec::new();
        let mut clauses = Vec::new();
        let mut expr = head;
        loop {
            let (body, coordinates, sources, binders, range) = match &expr.kind {
                HirExpressionKind::For {
                    mode: HirForMode::From,
                    body,
                    coordinates,
                    binding,
                    binding_name,
                    iter,
                    ..
                } => (
                    body,
                    coordinates.as_slice(),
                    std::slice::from_ref(iter.as_ref()),
                    vec![(*binding, *binding_name)],
                    None,
                ),
                HirExpressionKind::For {
                    mode: HirForMode::Range,
                    body,
                    coordinates,
                    binding,
                    binding_name,
                    binding_ty,
                    iter,
                    ..
                } => (
                    body,
                    coordinates.as_slice(),
                    &[][..],
                    Vec::new(),
                    Some(((*binding, *binding_name), MirType::semantic((*binding_ty)?), iter.as_ref())),
                ),
                HirExpressionKind::ForLockstep { body, coordinates, sources, bindings, .. }
                    if sources.len() >= 2 && sources.len() == bindings.len() =>
                {
                    (body, coordinates.as_slice(), sources.as_slice(), bindings.clone(), None)
                }
                _ => return None,
            };
            let mut clause = Clause { expr, body, coordinates, extents: Vec::new(), elements: Vec::new(), range };
            let mut first_shape = None;
            for (source, binding) in sources.iter().zip(binders) {
                let source_ty = source.ty?;
                let Type::Tensor(element, shape) = self.normalized_type(self.types.peel_access_marker(source_ty).1)
                else {
                    return self.refuse_lockstep_lane(source.span, "lockstep lane requires ranked tensor sources");
                };
                let (element, shape) = (*element, *shape);
                let rank = self.tensor_shape_rank(shape)?;
                let axis_count = if sources.len() > 1 { 1 } else { rank };
                if rank == 0 || (!coordinates.is_empty() && coordinates.len() != axis_count) {
                    return self.refuse_lockstep_lane(source.span, "lockstep lane axis does not match the tensor rank");
                }
                if sources.len() > 1
                    && (!self.device_lockstep_shape_is_definite(shape)
                        || first_shape.is_some_and(|first| !self.types.index_equals(first, shape)))
                {
                    return self.refuse_lockstep_lane(source.span, "lockstep lane tensor extents are not proved equal");
                }
                let operand = self.lower_expr_value(source)?;
                let tensor = self.materialize_operand_place(operand, MirType::semantic(source_ty), source.span);
                if first_shape.is_none() {
                    let selected = self.device.lane.as_mut()?;
                    if selected.source_local.is_none() {
                        let (local, field) = match (&tensor.base, tensor.projections.as_slice()) {
                            (MirPlaceBase::Local(local), []) => (*local, None),
                            (MirPlaceBase::Local(local), [MirProjection::Field(field)]) => (*local, Some(*field)),
                            (MirPlaceBase::Temp(_), []) => view_base_place(&self.blocks, &tensor.base)?,
                            _ => return None,
                        };
                        selected.source_local = Some(local);
                        selected.source_field = field;
                    }
                    clause.extents = self.lane_form_extents(&tensor, source_ty, rank, source.span)?;
                    let dims = match self.types.get_index(shape) {
                        IndexExpr::Tuple(dims) => dims.as_slice(),
                        _ => std::slice::from_ref(&shape),
                    };
                    for (dim, extent) in dims.iter().zip(&clause.extents) {
                        if let IndexExpr::Param(name) = self.types.get_index(*dim) {
                            size_extents.push((*name, extent.clone()));
                            positive_sizes.extend(
                                self.signature
                                    .size_params
                                    .iter()
                                    .filter_map(|(def, param)| (param == name).then_some(*def)),
                            );
                        }
                    }
                    if sources.len() > 1 && rank > 1 {
                        let mut count = clause.extents[0].clone();
                        for extent in &clause.extents[1..] {
                            count = self.binary_temp(MirBinOp::Mul, count, extent.clone(), word, source.span);
                        }
                        clause.extents = vec![count];
                    }
                    first_shape = Some(shape);
                }
                clause
                    .elements
                    .push((binding, MirType::semantic(element), tensor));
            }
            clauses.push(clause);
            let (prelude, guard, filter) = super::super::control::loop_guards(expr);
            if let Some(next) = next_head_clause(body, prelude, thread) {
                if guard.is_some() || filter.is_some() {
                    return None;
                }
                expr = next;
            } else {
                break;
            }
        }

        for clause in &mut clauses {
            if let Some((_, _, iter)) = clause.range {
                let HirExpressionKind::Range { start, end, step: None, kind, .. } = &iter.kind else {
                    return None;
                };
                if !matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0))) {
                    return self.refuse_lockstep_lane(iter.span, "lockstep lane range must start at zero");
                }
                let inclusive = *kind == HirRangeKind::Inclusive;
                let extent = if let Some(n) = radix_semantic_core::passes::const_int_value(end) {
                    let count = if n < 0 {
                        0
                    } else {
                        u32::try_from(n.checked_add(i128::from(inclusive))?).ok()?
                    };
                    MirOperand::Constant(MirConstant::Int(i64::from(count)))
                } else if let HirExpressionKind::Path(def) = end.kind {
                    let name = *self.signature.size_params.get(&def)?;
                    if !inclusive {
                        positive_sizes.push(def);
                    }
                    let extent = size_extents
                        .iter()
                        .find_map(|(size, extent)| (*size == name).then(|| extent.clone()))
                        .or_else(|| self.product_size_extent(name, word, iter.span))?;
                    if inclusive {
                        self.binary_temp(
                            MirBinOp::Add,
                            extent,
                            MirOperand::Constant(MirConstant::Int(1)),
                            word,
                            iter.span,
                        )
                    } else {
                        extent
                    }
                } else {
                    return self.refuse_lockstep_lane(iter.span, "lockstep lane range end has no launch extent");
                };
                clause.extents.push(extent);
            }
        }
        let extents: Vec<_> = clauses
            .iter()
            .flat_map(|clause| clause.extents.iter().cloned())
            .collect();
        let mut total = extents.first()?.clone();
        for extent in &extents[1..] {
            total = self.binary_temp(MirBinOp::Mul, total, extent.clone(), word, span);
        }
        let lane = MirOperand::Place(MirPlace::local(region.lane));
        // Launch planning reads this canonical `lane < product` guard. Use the
        // very same extent operands to unflatten, and guard before division.
        let active = self.binary_temp(MirBinOp::Lt, lane.clone(), total, boolean, span);
        let entry = self.fresh_block(span);
        let exit = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: active, then_block: entry, else_block: exit },
            span,
        );
        self.switch_to(exit);
        self.terminate_current(MirTerminatorKind::Return(None), span);
        self.switch_to(entry);

        let mut values = vec![lane.clone(); extents.len()];
        let mut remaining = lane;
        for axis in (1..extents.len()).rev() {
            let divisor = match &extents[axis] {
                MirOperand::Constant(MirConstant::Int(0)) => MirOperand::Constant(MirConstant::Int(1)),
                extent => extent.clone(),
            };
            values[axis] = self.binary_temp(MirBinOp::Mod, remaining.clone(), divisor.clone(), word, span);
            remaining = self.binary_temp(MirBinOp::Div, remaining, divisor, word, span);
        }
        values[0] = remaining;
        let first_local = self.next_local_id();
        let ceilings = self.aux.guard_ceilings.len();
        let mut offset = 0;
        for clause in &clauses {
            for (axis, binding) in clause.coordinates.iter().enumerate() {
                self.bind_head_value(*binding, integer, values[offset + axis].clone(), span);
                if let MirOperand::Constant(MirConstant::Int(n)) = extents[offset + axis]
                    && n > 0
                {
                    self.aux.guard_ceilings.push((binding.0, i128::from(n) - 1));
                }
            }
            if let Some((binding, ty, iter)) = clause.range {
                let descending = matches!(&iter.kind, HirExpressionKind::Range { descending: true, .. });
                let value = if descending {
                    // The active-lane guard proves the extent is nonzero before this subtraction.
                    let last = self.binary_temp(
                        MirBinOp::Sub,
                        extents[offset].clone(),
                        MirOperand::Constant(MirConstant::Int(1)),
                        word,
                        span,
                    );
                    self.binary_temp(MirBinOp::Sub, last, values[offset].clone(), word, span)
                } else {
                    values[offset].clone()
                };
                self.bind_head_value(binding, ty, value, span);
                if let MirOperand::Constant(MirConstant::Int(n)) = extents[offset]
                    && n > 0
                {
                    self.aux.guard_ceilings.push((binding.0, i128::from(n) - 1));
                }
            }
            offset += clause.extents.len();
        }
        self.device.lane.as_mut()?.coordinate_locals = Some((first_local, self.next_local_id()));
        let (lowered, _) = self.with_lane_positive_size_params(positive_sizes, |builder| {
            builder.with_lane_owner(Some(thread), head.id, |builder, target_id| {
                builder.with_breakable(Some(done), done, None, target_id, |builder| {
                    if let Some(frame) = builder.scopes.breakables.last_mut() {
                        frame.lane_exit = Some(done);
                    }
                    let mut offset = 0;
                    for (clause_index, clause) in clauses.iter().enumerate() {
                        if !clause.elements.is_empty() {
                            let mut index = values[offset].clone();
                            for (axis, extent) in clause.extents.iter().enumerate().skip(1) {
                                index = builder.binary_temp(MirBinOp::Mul, index, extent.clone(), word, span);
                                index = builder.binary_temp(
                                    MirBinOp::Add,
                                    index,
                                    values[offset + axis].clone(),
                                    word,
                                    span,
                                );
                            }
                            for (binding, ty, tensor) in &clause.elements {
                                let mut read = tensor.clone();
                                read.projections.push(MirProjection::Index(index.clone()));
                                builder.bind_head_value(*binding, *ty, MirOperand::Place(read), span);
                            }
                        }
                        offset += clause.extents.len();
                        let (prelude, guard, filter) = super::super::control::loop_guards(clause.expr);
                        if clause_index + 1 == clauses.len() {
                            return builder.lower_guarded_loop_body(clause.body, prelude, guard, filter);
                        }
                        for statement in clause.body.statements.get(..prelude)? {
                            builder.visit_stmt(statement);
                        }
                    }
                    Some(())
                })
            })
        });
        self.aux.guard_ceilings.truncate(ceilings);
        lowered?;
        self.terminate_open_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// A range may be driven by a size parameter carried by a tensor that
    /// the head does not itself walk (for example the output's second axis).
    pub(in crate::lower) fn product_size_extent(
        &mut self,
        name: Symbol,
        word: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        self.product_size_extent_with_offset(name, false, word, span)
    }

    /// Resolve a symbolic size parameter `name` (or `name + 1` when `plus_one` is
    /// `true`) against any declared tensor parameter shape.
    ///
    /// When `plus_one` is `true`, an existing `Affine(name, 1)` tensor axis is
    /// read directly without adding a second `+ 1`; otherwise a bare `name` axis
    /// is read and incremented by `1`.
    pub(in crate::lower) fn product_size_extent_with_offset(
        &mut self,
        name: Symbol,
        plus_one: bool,
        word: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let (local, axis, add_one) = self.storage.params.iter().find_map(|param| {
            let (_, ty) = self.types.peel_access_marker(param.ty.semantic_id());
            let Type::Tensor(_, shape) = self.normalized_type(ty) else {
                return None;
            };
            let dims = match self.types.get_index(*shape) {
                IndexExpr::Tuple(dims) => dims.as_slice(),
                _ => std::slice::from_ref(shape),
            };
            if let Some(axis) = dims
                .iter()
                .position(|dim| match self.types.get_index(*dim) {
                    IndexExpr::Param(size) => !plus_one && *size == name,
                    IndexExpr::Affine { base, offset: 1 } => {
                        plus_one && matches!(self.types.get_index(*base), IndexExpr::Param(size) if *size == name)
                    }
                    _ => false,
                })
            {
                return Some((param.local, u32::try_from(axis).ok()?, false));
            }
            if plus_one
                && let Some(axis) = dims
                    .iter()
                    .position(|dim| matches!(self.types.get_index(*dim), IndexExpr::Param(size) if *size == name))
            {
                return Some((param.local, u32::try_from(axis).ok()?, true));
            }
            None
        })?;
        let base = self.assign_temp(
            MirValueKind::TensorExtent { tensor: MirOperand::Place(MirPlace::local(local)), axis },
            word,
            span,
        );
        if add_one {
            Some(self.binary_temp(MirBinOp::Add, base, MirOperand::Constant(MirConstant::Int(1)), word, span))
        } else {
            Some(base)
        }
    }

    pub(in crate::lower) fn bind_head_value(
        &mut self,
        (def, name): (DefId, Symbol),
        ty: MirType,
        value: MirOperand,
        span: Span,
    ) {
        let local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: local, name: Some(name), ty, mutable: true, span });
        self.bindings.insert(def, LocalBinding { local, ty });
        self.assign(MirPlace::local(local), value, ty, span);
    }
}
