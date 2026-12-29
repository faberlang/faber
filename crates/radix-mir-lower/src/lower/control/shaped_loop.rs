//! Shaped loops: shaped iteration levels, tensor and matrix bodies, and scalar
//! snapshots.

use super::{
    ArrayIteraLowering, BreakableContext, DefId, FunctionBuilder, LocalBinding, MirAggregateFields, MirAggregateItem,
    MirAggregateKind, MirBinOp, MirBlockId, MirCollectionOp, MirConstant, MirDeviceRole, MirError, MirIntrinsic,
    MirLocalDecl, MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode, MirPlace, MirProjection, MirSwitchCase,
    MirTerminatorKind, MirType, MirValueKind, NumericWidth, Primitive, Span, Type, TypeId, coordinate_type,
};

impl FunctionBuilder<'_> {
    /// Build a rank-N coordinate walk with hoisted bounds and an element local.
    /// Requires nonzero rank matching coordinate count; matrix dimensions must be
    /// literal. Tensor bodies use checked runtime reads plus assumed unwraps;
    /// matrices dispatch dynamic coordinates to static cell projections.
    pub(super) fn lower_shaped_itera(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        element: TypeId,
        rank: usize,
        literal: Option<&[i64]>,
        matrix: bool,
    ) -> Option<()> {
        if rank == 0 || rank != iter.coordinates.len() || (matrix && literal.is_none()) {
            self.errors.push(MirError::not_yet(
                iter.iter.span,
                "itera shaped collection dimensions before nested loop MIR lowering",
            ));
            return None;
        }

        let element_ty = if matches!(iter.mode, super::HirForMode::Ref) {
            MirType::semantic(self.types.primitive(Primitive::Int))
        } else {
            MirType::semantic(element)
        };
        let binding = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: element_ty,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: element_ty });

        // Tensor shape is invariant for this walk, so bounds can be hoisted.
        let bounds = self.tensor_axis_bounds(&collection, literal, rank, iter.span)?;
        let matrix_dimensions = if matrix { literal } else { None };
        let after_id = self.fresh_block(iter.span);
        self.lower_shaped_level(iter, collection, element, binding, &bounds, matrix_dimensions, 0, after_id)?;
        self.switch_to(after_id);
        Some(())
    }

    /// Build one nested shaped axis; the last axis owns the user body and loop exits.
    /// Bounds/coordinates must agree in rank. Kernel non-AIR counters use declared i32,
    /// not potentially widened body uses. Exhaustion reaches the outer continuation.
    pub(super) fn lower_shaped_level(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        element: TypeId,
        binding: MirLocalId,
        bounds: &[MirOperand],
        matrix: Option<&[i64]>,
        level: usize,
        continuation: MirBlockId,
    ) -> Option<()> {
        let (coordinate_def, coordinate_name) = iter.coordinates[level];
        let coordinate_ty = if self.device.role == Some(MirDeviceRole::Kernel) && !self.device.air_coordinates {
            let Some(coordinate) = self
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::I32)
            else {
                self.errors
                    .push(MirError::missing_type(iter.span, "kernel coordinate carrier"));
                return None;
            };
            coordinate
        } else {
            let raw = coordinate_type(iter.body, coordinate_def)
                .or_else(|| {
                    iter.coordinates
                        .iter()
                        .find_map(|(def, _)| coordinate_type(iter.body, *def))
                })
                .unwrap_or_else(|| self.types.primitive(Primitive::Int));
            // Shaped loop counters increment past the last valid index before checking the exit
            // condition, and `lower_shaped_tensor_body` packs all axes into one uniform `TensorGet`
            // index list. Unwrap per-axis `RangedInt`/`WitnessRangedInt` cells to their plain
            // integer carrier so mixed static/runtime axes agree and never trap on loop exit.
            self.unwrap_ranged_int_carrier(raw)
        };
        let numerus = MirType::semantic(coordinate_ty);
        let coordinate = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: coordinate,
            name: Some(coordinate_name),
            ty: numerus,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(coordinate_def, LocalBinding { local: coordinate, ty: numerus });
        self.assign(
            MirPlace::local(coordinate),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            iter.span,
        );

        let condition_id = self.fresh_block(iter.span);
        let body_id = self.fresh_block(iter.body.span);
        let increment_id = self.fresh_block(iter.span);
        let loop_after_id = self.fresh_block(iter.span);
        self.terminate_current(MirTerminatorKind::Goto(condition_id), iter.span);

        self.switch_to(condition_id);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(coordinate)),
            bounds[level].clone(),
            MirType::semantic(self.types.primitive(Primitive::Bool)),
            iter.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: loop_after_id },
            iter.span,
        );

        self.switch_to(body_id);
        let ceilings = self.aux.guard_ceilings.len();
        if let MirOperand::Constant(MirConstant::Int(bound)) = &bounds[level]
            && *bound > 0
        {
            self.aux
                .guard_ceilings
                .push((coordinate_def, i128::from(*bound) - 1));
        }
        let axis_target_id = match iter.target_id {
            Some(radix_hir::ControlTargetId::Lane(_)) => (level + 1 == bounds.len())
                .then_some(iter.target_id)
                .flatten(),
            None => None,
            Some(_) => iter
                .hir_id
                .map(|id| radix_hir::ControlTargetId::Sequential(id, level)),
        };
        let lowered = if level + 1 < bounds.len() {
            self.scopes.breakables.push(BreakableContext {
                lane_exit: None,
                perge_target: Some(increment_id),
                rumpe_target: loop_after_id,
                rumpe_used: false,
                resource_depth: self.scopes.resource_scopes.len(),
                hir_id: None,
                target_id: axis_target_id,
            });
            let inner =
                self.lower_shaped_level(iter, collection, element, binding, bounds, matrix, level + 1, increment_id);
            self.scopes.breakables.pop();
            inner
        } else if let Some(dimensions) = matrix {
            self.lower_shaped_matrix_body(
                iter,
                &collection,
                element,
                binding,
                coordinate,
                iter.coordinates[level - 1].0,
                dimensions,
                increment_id,
                loop_after_id,
                axis_target_id,
            )
        } else {
            self.lower_shaped_tensor_body(
                iter,
                collection,
                element,
                binding,
                bounds,
                increment_id,
                loop_after_id,
                axis_target_id,
            )
        };
        self.aux.guard_ceilings.truncate(ceilings);
        lowered?;

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(coordinate)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            iter.span,
        );
        self.assign(MirPlace::local(coordinate), next, numerus, iter.span);
        self.terminate_current(MirTerminatorKind::Goto(condition_id), iter.span);

        self.switch_to(loop_after_id);
        self.terminate_open_current(MirTerminatorKind::Goto(continuation), iter.span);
        Some(())
    }

    /// Gather the current coordinate tuple and read the known-in-range tensor element.
    /// Device bodies read through a row-major linear `Index` projection; host bodies build
    /// the coordinate list and call `TensorGet` plus an assumed unwrap. Continue/break target
    /// this innermost axis only.
    #[expect(clippy::too_many_arguments, reason = "shaped tensor body carries axis target id")]
    pub(super) fn lower_shaped_tensor_body(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        element: TypeId,
        binding: MirLocalId,
        bounds: &[MirOperand],
        increment_id: MirBlockId,
        loop_after_id: MirBlockId,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<()> {
        let numerus = self.bindings.get(&iter.coordinates.first()?.0)?.ty;
        if matches!(iter.mode, super::HirForMode::Ref) {
            let mut coordinate_locals = Vec::with_capacity(iter.coordinates.len());
            for (def_id, _) in iter.coordinates {
                let Some(coord) = self.bindings.get(def_id) else {
                    self.errors
                        .push(MirError::validation(iter.iter.span, "shaped itera coordinate has no binding"));
                    return None;
                };
                coordinate_locals.push(coord.local);
            }
            let mut linear = MirOperand::Place(MirPlace::local(coordinate_locals[0]));
            for (axis, coord_local) in coordinate_locals.iter().enumerate().skip(1) {
                let scaled = self.binary_temp(MirBinOp::Mul, linear, bounds[axis].clone(), numerus, iter.span);
                linear = self.binary_temp(
                    MirBinOp::Add,
                    scaled,
                    MirOperand::Place(MirPlace::local(*coord_local)),
                    numerus,
                    iter.span,
                );
            }
            self.assign(MirPlace::local(binding), linear, numerus, iter.span);
        } else if self.is_device_lowering() {
            // A device body reads its element through one linear place projection;
            // the host index list (`TensorGet`) has no device form.
            let mut coordinate_locals = Vec::with_capacity(iter.coordinates.len());
            for (def_id, _) in iter.coordinates {
                let Some(coord) = self.bindings.get(def_id) else {
                    self.errors
                        .push(MirError::validation(iter.iter.span, "shaped itera coordinate has no binding"));
                    return None;
                };
                coordinate_locals.push(coord.local);
            }
            let mut linear = MirOperand::Place(MirPlace::local(coordinate_locals[0]));
            for (axis, coord_local) in coordinate_locals.iter().enumerate().skip(1) {
                let scaled = self.binary_temp(MirBinOp::Mul, linear, bounds[axis].clone(), numerus, iter.span);
                linear = self.binary_temp(
                    MirBinOp::Add,
                    scaled,
                    MirOperand::Place(MirPlace::local(*coord_local)),
                    numerus,
                    iter.span,
                );
            }
            let mut cell = collection;
            cell.projections.push(MirProjection::Index(linear));
            self.assign(
                MirPlace::local(binding),
                MirOperand::Place(cell),
                MirType::semantic(element),
                iter.span,
            );
        } else {
            let index_array =
                self.require_array(numerus.semantic_id(), iter.iter.span, "shaped itera coordinate list")?;
            let mut coordinate_operands = Vec::with_capacity(iter.coordinates.len());
            for (def_id, _) in iter.coordinates {
                let Some(binding) = self.bindings.get(def_id) else {
                    self.errors
                        .push(MirError::validation(iter.iter.span, "shaped itera coordinate has no binding"));
                    return None;
                };
                coordinate_operands.push(MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(binding.local))));
            }
            let index_list = self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(coordinate_operands),
                MirType::semantic(index_array),
                iter.span,
            );
            let Some(option_ty) = self.types.find_equal(&Type::Option(element)) else {
                self.errors
                    .push(MirError::missing_type(iter.iter.span, "shaped itera element option"));
                return None;
            };
            let option = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![MirOperand::Place(collection), index_list],
                MirType::semantic(option_ty),
                iter.iter.span,
            );
            if !self.current_is_open() {
                return None;
            }
            let value = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: option, mode: MirOptionUnwrapMode::Assume }),
                MirType::semantic(element),
                iter.span,
            );
            self.assign(MirPlace::local(binding), value, MirType::semantic(element), iter.span);
        }
        self.scopes.breakables.push(BreakableContext {
            lane_exit: matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))).then_some(increment_id),
            perge_target: Some(increment_id),
            rumpe_target: loop_after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: iter.hir_id,
            target_id,
        });
        self.lower_guarded_loop_body(iter.body, iter.guard_prelude_len, iter.guard, iter.filter)?;
        self.scopes.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), iter.span);
        Some(())
    }

    /// Switch a row-major offset into literal `MatrixCell` projections before one body.
    /// Requires two dimensions fitting `u8` and the row binding. The default skips to
    /// increment; loop bounds are responsible for keeping it dynamically unreachable.
    #[expect(clippy::too_many_arguments, reason = "matrix body carries axis target id")]
    pub(super) fn lower_shaped_matrix_body(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: &MirPlace,
        element: TypeId,
        binding: MirLocalId,
        column: MirLocalId,
        row_def: DefId,
        dimensions: &[i64],
        increment_id: MirBlockId,
        loop_after_id: MirBlockId,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<()> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let Some(row) = self.bindings.get(&row_def).map(|binding| binding.local) else {
            self.errors
                .push(MirError::validation(iter.iter.span, "matrix row coordinate has no binding"));
            return None;
        };
        let rows = u8::try_from(dimensions[0]).ok()?;
        let columns = u8::try_from(dimensions[1]).ok()?;
        let row_stride = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(MirPlace::local(row)),
            MirOperand::Constant(MirConstant::Int(i64::from(columns))),
            numerus,
            iter.span,
        );
        let linear = self.binary_temp(
            MirBinOp::Add,
            row_stride,
            MirOperand::Place(MirPlace::local(column)),
            numerus,
            iter.span,
        );
        let body_id = self.fresh_block(iter.body.span);
        if matches!(iter.mode, super::HirForMode::Ref) {
            self.assign(MirPlace::local(binding), linear, numerus, iter.span);
            self.terminate_current(MirTerminatorKind::Goto(body_id), iter.span);
        } else {
            let cases = (0..u16::from(rows) * u16::from(columns))
                .map(|offset| MirSwitchCase {
                    value: MirConstant::Int(i64::from(offset)),
                    target: self.fresh_block(iter.span),
                })
                .collect::<Vec<_>>();
            let cell_blocks = cases.iter().map(|case| case.target).collect::<Vec<_>>();
            self.terminate_current(
                MirTerminatorKind::Switch { value: linear, cases, default: increment_id },
                iter.span,
            );
            for (offset, cell_id) in cell_blocks.into_iter().enumerate() {
                let matrix_row = u8::try_from(offset / usize::from(columns)).ok()?;
                let matrix_column = u8::try_from(offset % usize::from(columns)).ok()?;
                self.switch_to(cell_id);
                let mut cell = collection.clone();
                cell.projections
                    .push(MirProjection::MatrixCell { row: matrix_row, column: matrix_column });
                self.assign(
                    MirPlace::local(binding),
                    MirOperand::Place(cell),
                    MirType::semantic(element),
                    iter.span,
                );
                self.terminate_current(MirTerminatorKind::Goto(body_id), iter.span);
            }
        }
        self.switch_to(body_id);
        self.scopes.breakables.push(BreakableContext {
            lane_exit: matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))).then_some(increment_id),
            perge_target: Some(increment_id),
            rumpe_target: loop_after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: iter.hir_id,
            target_id,
        });
        self.lower_guarded_loop_body(iter.body, iter.guard_prelude_len, iter.guard, iter.filter)?;
        self.scopes.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), iter.span);
        Some(())
    }

    /// Find a buffer's existing u8/scalar element type, or `None` if unavailable.
    pub(super) fn scalar_buffer_element(&self, ty: &Type) -> Option<TypeId> {
        match ty {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => self
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::U8),
            Type::BoundedAscii { .. } => self.types.find_bounded_ascii_one(),
            Type::BoundedString { .. } => self.types.find_bounded_string_one(),
            _ => None,
        }
    }

    /// Drain a text cursor once into a list of Unicode scalars for indexed iteration.
    /// This avoids byte-index text projections. Missing cursor/list types are errors.
    pub(super) fn text_scalar_snapshot(&mut self, text: MirOperand, element: TypeId, span: Span) -> Option<MirPlace> {
        let Some(cursor) = self.types.find_equal(&Type::Cursor(element)) else {
            self.errors
                .push(MirError::missing_type(span, "itera text scalar cursor"));
            return None;
        };
        let cursor_ty = MirType::semantic(cursor);
        let array_ty = MirType::semantic(self.require_array(element, span, "itera text scalar list")?);
        let cursor = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::CordCursor),
            vec![text],
            cursor_ty,
            span,
        );
        let snapshot = self.runtime_call_value(
            MirIntrinsic::Channel(radix_mir::MirSermoOp::DrainCursor),
            vec![cursor],
            array_ty,
            span,
        );
        Some(self.materialize_operand_place(snapshot, array_ty, span))
    }
}
