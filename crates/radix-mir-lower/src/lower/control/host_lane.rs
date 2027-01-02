//! Extraction of the conservative host lane subset.

use super::*;
use radix_codegen_shared::host_lane::{HostLanePlan, host_lane_plan};
use radix_mir::{MirHostLaneCaptureMode, MirHostLaneLaunch};

impl FunctionBuilder<'_> {
    /// Return `None` before emitting anything when this loop needs ordinary lowering.
    pub(super) fn try_lower_host_lane(
        &mut self,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<Option<MirOperand>> {
        let HirExpressionKind::For {
            coordinates,
            filum: Some(filum),
            binding,
            binding_name,
            binding_ty: Some(element),
            iter,
            body,
            guard_prelude_len: 0,
            ..
        } = &expr.kind
        else {
            return None;
        };
        if filum.mode != radix_hir::HirFilumMode::Lane {
            return None;
        }
        let HostLanePlan::Parallel { written_root, min_parallel_lanes } =
            host_lane_plan(expr, self.types, self.context.interner?)
        else {
            return None;
        };
        // Materialize collection slices once before the launch.
        let source = match iter.kind {
            HirExpressionKind::Path(source) => Some(source),
            HirExpressionKind::Index(_, ref index) if matches!(index.kind, HirExpressionKind::Range { .. }) => None,
            _ => return None,
        };
        let source_ty = iter.ty?;
        let supported_source = match self.normalized_type(source_ty) {
            Type::Array(inner) => inner == element,
            Type::Tensor(inner, shape) => inner == element && self.tensor_shape_rank(*shape) == Some(1),
            _ => false,
        };
        if !supported_source {
            return None;
        }
        if source.is_some_and(|id| self.closures.captured_bindings.contains_key(&id)) {
            return None;
        }
        let (source_name, source_ty) = if let Some(source) = source {
            let source_binding = self.bindings.get(&source)?;
            let name = self
                .storage
                .locals
                .iter()
                .find(|l| l.id == source_binding.local)?
                .name?;
            (name, source_binding.ty)
        } else {
            (*binding_name, MirType::semantic(source_ty))
        };
        let [(coordinate, coordinate_name)] = coordinates.as_slice() else {
            return None;
        };
        let mut excluded = FxHashSet::default();
        excluded.insert(*binding);
        excluded.insert(*coordinate);
        if let Some(source) = source {
            excluded.insert(source);
        }
        let captures = self.collect_block_captures(excluded, body);
        // A single indexed copy reads before its only write. The semantic lane
        // independence check has already ruled out cross-lane aliasing.
        let indexed_copy = match (body.statements.as_slice(), body.expr.as_deref()) {
            ([statement], None) => match &statement.kind {
                HirStatementKind::Expr(expr) => match &expr.kind {
                    HirExpressionKind::Assign(_, value) => match &value.kind {
                        HirExpressionKind::Index(object, index) => {
                            matches!(object.kind, HirExpressionKind::Path(_))
                                && matches!(index.kind, HirExpressionKind::Path(id) if id == *coordinate)
                        }
                        _ => false,
                    },
                    _ => false,
                },
                _ => false,
            },
            _ => false,
        };
        // Lane-indexed scalar reads and stores may be interleaved when every
        // collection read uses the same coordinate, so aliases cannot observe
        // another lane's write.
        fn indexed_scalar_value(
            value: &HirExpression,
            prefix: &[HirStatement],
            binding: DefId,
            scalar_captures: &FxHashSet<DefId>,
            coordinate: DefId,
        ) -> bool {
            match &value.kind {
                HirExpressionKind::Path(id) => {
                    *id == binding
                        || *id == coordinate
                        || scalar_captures.contains(id)
                        || prefix
                            .iter()
                            .any(|s| matches!(&s.kind, HirStatementKind::Local(local) if local.def_id == *id))
                }
                HirExpressionKind::Literal(_) => true,
                HirExpressionKind::Index(object, index) => {
                    matches!(object.kind, HirExpressionKind::Path(_))
                        && matches!(index.kind, HirExpressionKind::Path(id) if id == coordinate)
                }
                HirExpressionKind::Binary(_, left, right) => {
                    indexed_scalar_value(left, prefix, binding, scalar_captures, coordinate)
                        && indexed_scalar_value(right, prefix, binding, scalar_captures, coordinate)
                }
                HirExpressionKind::Unary(_, operand) => {
                    indexed_scalar_value(operand, prefix, binding, scalar_captures, coordinate)
                }
                HirExpressionKind::Conversion { source, params, recovery, implicit, .. }
                    if implicit.is_some() && params.is_empty() && recovery.is_none() =>
                {
                    indexed_scalar_value(source, prefix, binding, scalar_captures, coordinate)
                }
                _ => false,
            }
        }
        let scalar_captures: FxHashSet<_> = captures
            .iter()
            .filter(|capture| {
                matches!(
                    self.normalized_type(capture.ty.semantic_id()),
                    Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float | Primitive::Bool)
                )
            })
            .map(|capture| capture.source)
            .collect();
        let indexed_read_then_store = body.expr.is_none()
            && body.statements.split_last().is_some_and(|(last, prefix)| {
                prefix
                    .iter()
                    .enumerate()
                    .all(|(i, statement)| match &statement.kind {
                        HirStatementKind::Local(local) => local.init.as_ref().is_some_and(|init| {
                            matches!(&init.kind, HirExpressionKind::Index(object, index)
                                if matches!(object.kind, HirExpressionKind::Path(_))
                                && matches!(index.kind, HirExpressionKind::Path(id) if id == *coordinate))
                                || indexed_scalar_value(init, &prefix[..i], *binding, &scalar_captures, *coordinate)
                        }),
                        HirStatementKind::Expr(expr) => match &expr.kind {
                            HirExpressionKind::Assign(target, value) => {
                                (matches!(target.kind, HirExpressionKind::Path(id)
                                    if prefix[..i].iter().any(|s| matches!(&s.kind,
                                        HirStatementKind::Local(local) if local.def_id == id)))
                                    || matches!(&target.kind, HirExpressionKind::Index(object, index)
                                        if matches!(object.kind, HirExpressionKind::Path(id) if id == written_root)
                                        && matches!(index.kind, HirExpressionKind::Path(id) if id == *coordinate)))
                                    && indexed_scalar_value(
                                        value,
                                        &prefix[..i],
                                        *binding,
                                        &scalar_captures,
                                        *coordinate,
                                    )
                            }
                            _ => false,
                        },
                        _ => false,
                    })
                    && matches!(&last.kind, HirStatementKind::Expr(expr)
                        if matches!(&expr.kind, HirExpressionKind::Assign(_, value)
                            if indexed_scalar_value(value, prefix, *binding, &scalar_captures, *coordinate)))
            });
        let safe_indexed_reads = indexed_copy || indexed_read_then_store;
        // Other bodies may observe a stale snapshot through an alias of the
        // written root, so retain the ordinary loop for those reads.
        struct ReadsSource {
            source: DefId,
            found: bool,
        }
        impl HirVisitor for ReadsSource {
            fn visit_expr(&mut self, expression: &HirExpression) {
                if matches!(expression.kind, HirExpressionKind::Path(id) if id == self.source) {
                    self.found = true;
                }
                radix_hir::visit::walk_expr(self, expression);
            }
        }
        if let Some(source) = source.filter(|source| *source != written_root) {
            let mut reads = ReadsSource { source, found: false };
            reads.visit_block(body);
            if reads.found && !safe_indexed_reads {
                return None;
            }
        }
        if !safe_indexed_reads
            && captures.iter().any(|capture| {
                capture.source != written_root
                    && matches!(
                        self.normalized_type(capture.ty.semantic_id()),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Tensor(..)
                    )
            })
        {
            return None;
        }
        if captures
            .iter()
            .any(|c| c.mode == MirCaptureMode::Shared || !c.source_place.projections.is_empty())
        {
            return None;
        }
        if source != Some(written_root) && !captures.iter().any(|c| c.source == written_root) {
            return None;
        }
        self.lower_host_lane_list(
            expr,
            iter,
            body,
            *binding,
            *binding_name,
            *element,
            *coordinate,
            *coordinate_name,
            source,
            source_name,
            source_ty,
            written_root,
            min_parallel_lanes,
            &captures,
            target_id,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "host lane extraction passes resolved lane target id"
    )]
    fn lower_host_lane_list(
        &mut self,
        expr: &HirExpression,
        iter: &HirExpression,
        body: &HirBlock,
        binding: DefId,
        binding_name: Symbol,
        element: TypeId,
        coordinate: DefId,
        coordinate_name: Symbol,
        source: Option<DefId>,
        source_name: Symbol,
        source_ty: MirType,
        written_root: DefId,
        min_parallel_lanes: u64,
        captures: &[MirClosureCapture],
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<Option<MirOperand>> {
        #[expect(clippy::cast_possible_truncation, reason = "synthetic function IDs are u32")]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested =
            FunctionBuilder::for_function(self.types, None, Self::clone_context(&self.context), id, None, None);
        let integer = self.types.primitive(Primitive::Int);
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
        nested.add_param(coordinate, coordinate_name, integer, HirParamMode::Owned, expr.span);
        let source_written = source == Some(written_root);
        nested.add_param(
            source.unwrap_or(binding),
            source_name,
            source_ty.semantic_id(),
            if source_written {
                HirParamMode::Mut
            } else {
                HirParamMode::Ref
            },
            expr.span,
        );
        let source_local = nested.storage.params.last()?.local;
        let mut modes = vec![if source_written {
            MirHostLaneCaptureMode::MutRef
        } else {
            MirHostLaneCaptureMode::Ref
        }];
        for capture in captures {
            let write = capture.source == written_root;
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                if write { HirParamMode::Mut } else { HirParamMode::Ref },
                expr.span,
            );
            modes.push(if write {
                MirHostLaneCaptureMode::MutRef
            } else {
                MirHostLaneCaptureMode::Ref
            });
        }
        let local = nested.next_local_id();
        let element_ty = MirType::semantic(element);
        nested.storage.locals.push(MirLocalDecl {
            id: local,
            name: Some(binding_name),
            ty: element_ty,
            mutable: true,
            span: expr.span,
        });
        nested
            .bindings
            .insert(binding, LocalBinding { local, ty: element_ty });
        let entry = nested.fresh_block(expr.span);
        nested.switch_to(entry);
        nested.materialize_referenced_top_level_consts(body);
        let mut place = MirPlace::local(source_local);
        place
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(
                nested.bindings.get(&coordinate)?.local,
            ))));
        nested.assign(MirPlace::local(local), MirOperand::Place(place), element_ty, expr.span);
        if let Some(target_id) = target_id {
            let done_id = nested.fresh_block(body.span);
            nested.with_breakable(Some(done_id), done_id, None, Some(target_id), |nested| {
                if let Some(frame) = nested.scopes.breakables.last_mut() {
                    frame.lane_exit = Some(done_id);
                }
                nested.visit_block(body);
            });
            let body_reaches = nested.terminate_open_current(MirTerminatorKind::Goto(done_id), body.span);
            if body_reaches || nested.range_increment_has_predecessor(done_id) {
                nested.switch_to(done_id);
                nested.terminate_current(MirTerminatorKind::Return(None), body.span);
            }
        } else {
            nested.visit_block(body);
            nested.terminate_open_current(MirTerminatorKind::Return(None), body.span);
        }
        let blocks = nested.finish_blocks();
        let synthetics = nested.take_synthetic_functions();
        let environments = nested.take_closure_environments();
        let metadata = nested.take_device_function_metadata();
        // No parent MIR has been emitted yet. If the helper cannot lower a shape
        // admitted by the structural planner, keep the original loop instead.
        if !nested.errors.is_empty()
            || nested
                .storage
                .locals
                .iter()
                .any(|local| type_contains_param(self.types, local.ty.semantic_id()))
            || nested
                .temps
                .iter()
                .any(|temp| type_contains_param(self.types, temp.ty.semantic_id()))
            || synthetics
                .iter()
                .any(|function| crate::lower::monomorphize::function_contains_param(self.types, function))
        {
            return None;
        }
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: expr.span,
        });
        self.synthetics.functions.extend(synthetics);
        self.closures.environments.extend(environments);
        self.synthetics.device_metadata.extend(metadata);
        let Some(source_value) = self.lower_expr_value(iter) else {
            return Some(None);
        };
        let source_place = self.materialize_operand_place(source_value, source_ty, iter.span);
        let extent = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(source_place.clone())],
            MirType::semantic(integer),
            iter.span,
        );
        let mut args = vec![extent, MirOperand::Place(source_place)];
        args.extend(
            captures
                .iter()
                .map(|c| MirOperand::Place(c.source_place.clone())),
        );
        self.runtime_call_to_place(
            None,
            MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch { body: id, captures: modes, min_parallel_lanes }),
            args,
            vacuum,
            expr.span,
        );
        Some(Some(MirOperand::Constant(MirConstant::Unit)))
    }
}
