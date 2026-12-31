//! Inverse queries over a concrete space domain.

use super::*;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_types::space::MAX_NESTED_SPACE_DEPTH;
use radix_types::{SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceRef};

impl FunctionBuilder<'_> {
    /// Obtain the compact member ordinal from an already evaluated point.
    /// The result is always `inf`, regardless of the domain's capacity.
    pub(in crate::lower) fn lower_space_member_ordinal_operand(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        value: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(span, "space member ordinal requires inf type"));
            return None;
        };
        let Ok(layout) = radix_types::space::SpaceWideExtentLayout::from_spec(spec, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "space member ordinal requires a concrete layout"));
            return None;
        };
        if layout.capacity > radix_types::space_count::SpaceCount::from(i64::MAX as u128)
            || radix_types::space::SpaceWideExtentLayout::has_mapping_axis(spec, self.types)
        {
            return self.lower_wide_space_point_query_operand(spec, &layout, value, point_ty, inf, span, false);
        }
        let Ok(descriptor) = SpaceLoweringDescriptor::from_spec(spec, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "space member ordinal requires a concrete dense layout"));
            return None;
        };
        let int = MirType::semantic(self.types.primitive(Primitive::Int));
        let ordinal = self.lower_space_point_query_operand(&descriptor, value, point_ty, int, span, false)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), int, span);
        self.convert_space_operand(ordinal, int.semantic_id(), inf, span)
    }

    /// Dispatch a positional point query (`ordinalis` / `indices`) over a concrete domain,
    /// selecting wide or host-index lowering using the same capacity threshold for both
    /// `S.ordinal(p)` / `S.indices(p)` and `p.ordinal()` / `p.indices()`.
    pub(super) fn lower_space_point_query_dispatch(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        point: &HirExpression,
        expr: &HirExpression,
        indices: bool,
    ) -> Option<MirOperand> {
        let layout = match radix_types::space::SpaceWideExtentLayout::from_spec(spec, self.types) {
            Ok(layout) => layout,
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "space point query requires a concrete dense layout",
                ));
                return None;
            }
        };
        if layout.capacity > radix_types::space_count::SpaceCount::from(i64::MAX as u128)
            || radix_types::space::SpaceWideExtentLayout::has_mapping_axis(spec, self.types)
        {
            return self.lower_wide_space_point_query(spec, &layout, point, expr, indices);
        }
        let descriptor = match SpaceLoweringDescriptor::from_spec(spec, self.types) {
            Ok(descriptor) => descriptor,
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "space point query requires a concrete dense layout",
                ));
                return None;
            }
        };
        self.lower_space_point_query(&descriptor, point, expr, indices)
    }

    pub(super) fn lower_wide_space_point_query(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        layout: &radix_types::space::SpaceWideExtentLayout,
        point: &HirExpression,
        expr: &HirExpression,
        indices: bool,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device space point query"));
            return None;
        }
        let point_ty = self.expr_ty(point)?;
        let value = self.lower_expr_value(point)?;
        let result_ty = self.expr_ty(expr)?;
        self.lower_wide_space_point_query_operand(spec, layout, value, point_ty, result_ty, expr.span, indices)
    }

    fn lower_wide_space_point_query_operand(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        layout: &radix_types::space::SpaceWideExtentLayout,
        value: MirOperand,
        point_ty: MirType,
        result_ty: MirType,
        span: Span,
        indices: bool,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(span, "device space point query"));
            return None;
        }
        let has_mapping_axis = radix_types::space::SpaceWideExtentLayout::has_mapping_axis(spec, self.types);
        let predicate_const = spec.predicate.constant_bool(Some(self.types));
        if has_mapping_axis && predicate_const.is_none() {
            self.errors.push(MirError::not_yet(
                span,
                "filtered space point query with mapping coordinate axis",
            ));
            return None;
        }
        if !indices && predicate_const == Some(false) {
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![MirOperand::Constant(MirConstant::String(
                            self.context.diagnostics.point_membership_failed,
                        ))],
                        return_ty: never,
                    },
                },
                span,
            });
            let local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: result_ty, mutable: false, span });
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        let has_wide_extent = layout.extents.iter().any(|extent| {
            extent
                .to_u128()
                .and_then(|n| i64::try_from(n).ok())
                .is_none()
        });
        let inf_pair = if !indices || has_wide_extent || has_mapping_axis {
            let Some(inf_id) = self
                .types
                .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf)
            else {
                self.errors
                    .push(MirError::not_yet(span, "wide space point query requires inf type"));
                return None;
            };
            Some((inf_id, MirType::semantic(inf_id)))
        } else {
            None
        };
        let place = self.assign_temp_place(MirValueKind::Operand(value), point_ty, span);
        self.emit_space_axis_uniqueness_checks(&spec.axes, span)?;
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut positions = Vec::with_capacity(layout.extents.len());
        for (axis, extent) in spec.axes.iter().zip(&layout.extents) {
            let mut coordinate = place.clone();
            coordinate.projections.push(MirProjection::Field(axis.name));
            if let SpaceAxisDomain::Space(source_ref) = &axis.domain
                && radix_types::space_mapping::is_mapping_ref(source_ref, self.types)
            {
                let (inf_id, inf_ty) = inf_pair?;
                let position = self.lower_mapping_ordinal_operand(
                    MirOperand::Place(coordinate),
                    MirType::semantic(axis.ty),
                    span,
                )?;
                let position = self.assign_temp(MirValueKind::Operand(position), inf_ty, span);
                let zero = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant("0"))),
                    inf_ty,
                    span,
                );
                let limit = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                        &extent.to_string(),
                    ))),
                    inf_ty,
                    span,
                );
                let check_upper = self.fresh_block(span);
                let in_range = self.fresh_block(span);
                let trap = self.fresh_block(span);
                let nonnegative = self.binary_temp(MirBinOp::GtEq, position.clone(), zero, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: nonnegative, then_block: check_upper, else_block: trap },
                    span,
                );
                self.switch_to(check_upper);
                let below = self.binary_temp(MirBinOp::Lt, position.clone(), limit, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: below, then_block: in_range, else_block: trap },
                    span,
                );
                self.switch_to(trap);
                self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
                self.terminate_current(MirTerminatorKind::Unreachable, span);
                self.switch_to(in_range);
                if indices
                    && extent
                        .to_u128()
                        .and_then(|n| i64::try_from(n).ok())
                        .is_none()
                {
                    self.errors.push(MirError::not_yet(
                        span,
                        "mapping coordinate axis index exceeds host index range",
                    ));
                    return None;
                }
                positions.push((position, inf_id));
            } else if let Some(extent_u64) = extent
                .to_u128()
                .and_then(|n| i64::try_from(n).ok())
                .map(|n| n as u64)
            {
                let position =
                    self.lower_space_axis_position_at_depth(axis, MirOperand::Place(coordinate), extent_u64, span, 0)?;
                positions.push((position, int_ty.semantic_id()));
            } else {
                let (inf_id, inf_ty) = inf_pair?;
                let position =
                    self.lower_space_axis_position_wide(axis, MirOperand::Place(coordinate), inf_ty, span)?;
                positions.push((position, inf_id));
            }
        }
        if indices {
            let mut fields = Vec::with_capacity(positions.len());
            for (position, position_ty) in positions {
                let position = self.convert_space_operand(position, position_ty, int_ty, span)?;
                fields.push(MirAggregateItem::Operand(position));
            }
            return Some(self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(fields),
                result_ty,
                span,
            ));
        }
        let (inf_id, inf_ty) = inf_pair?;
        let mut dense = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant("0"))),
            inf_ty,
            span,
        );
        for ((position, position_ty), stride) in positions.into_iter().zip(&layout.strides) {
            let position = self.convert_space_operand(position, position_ty, inf_ty, span)?;
            let position = self.assign_temp(MirValueKind::Operand(position), inf_ty, span);
            let term = if *stride == radix_types::space_count::SpaceCount::ONE {
                position
            } else {
                let stride = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                        &stride.to_string(),
                    ))),
                    inf_ty,
                    span,
                );
                self.binary_temp(MirBinOp::Mul, position, stride, inf_ty, span)
            };
            dense = self.binary_temp(MirBinOp::Add, dense, term, inf_ty, span);
        }
        let ordinal = if predicate_const == Some(true) {
            dense
        } else {
            let Some(dense_layout) = layout.try_to_dense() else {
                self.errors.push(MirError::not_yet(
                    span,
                    "filtered space point query requires concrete dense layout",
                ));
                return None;
            };
            let count = self.lower_wide_space_count_before(spec, &dense_layout, dense, inf_id, span)?;
            let count = self.assign_temp(MirValueKind::Operand(count), int_ty, span);
            self.convert_space_operand(count, int_ty.semantic_id(), inf_ty, span)?
        };
        self.convert_space_operand(ordinal, inf_id, result_ty, span)
    }

    fn lower_space_axis_position_wide(
        &mut self,
        axis: &SpaceAxisSpec,
        coordinate: MirOperand,
        inf_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        match &axis.domain {
            SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
                let coordinate = self.convert_space_operand(coordinate, axis.ty, inf_ty, span)?;
                let coordinate = self.assign_temp(MirValueKind::Operand(coordinate), inf_ty, span);
                let delta = if *start == 0 {
                    coordinate
                } else {
                    let start = self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                            &start.to_string(),
                        ))),
                        inf_ty,
                        span,
                    );
                    self.binary_temp(MirBinOp::Sub, coordinate, start, inf_ty, span)
                };
                Some(if *step == 1 {
                    delta
                } else {
                    let step = self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                            &step.to_string(),
                        ))),
                        inf_ty,
                        span,
                    );
                    self.binary_temp(MirBinOp::Div, delta, step, inf_ty, span)
                })
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "space axis position domain"));
                None
            }
        }
    }

    pub(super) fn lower_space_point_query(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        point: &HirExpression,
        expr: &HirExpression,
        indices: bool,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device space point query"));
            return None;
        }
        if !indices && i64::try_from(descriptor.capacity()).is_err() {
            self.errors
                .push(MirError::not_yet(expr.span, "space ordinal exceeds host index range"));
            return None;
        }
        let point_ty = self.expr_ty(point)?;
        let value = self.lower_expr_value(point)?;
        let result_ty = self.expr_ty(expr)?;
        self.lower_space_point_query_operand(descriptor, value, point_ty, result_ty, expr.span, indices)
    }

    pub(super) fn lower_device_mapping_key_point_ordinal(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        value: MirOperand,
        point_ty: MirType,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        self.lower_space_point_query_operand_inner(descriptor, value, point_ty, result_ty, span, false, 0, true)
    }

    pub(super) fn lower_space_point_query_operand(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        value: MirOperand,
        point_ty: MirType,
        result_ty: MirType,
        span: Span,
        indices: bool,
    ) -> Option<MirOperand> {
        self.lower_space_point_query_operand_at_depth(descriptor, value, point_ty, result_ty, span, indices, 0)
    }

    fn lower_space_point_query_operand_at_depth(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        value: MirOperand,
        point_ty: MirType,
        result_ty: MirType,
        span: Span,
        indices: bool,
        depth: usize,
    ) -> Option<MirOperand> {
        self.lower_space_point_query_operand_inner(descriptor, value, point_ty, result_ty, span, indices, depth, false)
    }

    fn lower_space_point_query_operand_inner(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        value: MirOperand,
        point_ty: MirType,
        result_ty: MirType,
        span: Span,
        indices: bool,
        depth: usize,
        allow_device_ordinal: bool,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() && !allow_device_ordinal {
            self.errors
                .push(MirError::not_yet(span, "device space point query"));
            return None;
        }
        if !indices && i64::try_from(descriptor.capacity()).is_err() {
            self.errors
                .push(MirError::not_yet(span, "space ordinal exceeds host index range"));
            return None;
        }
        self.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, span)?;
        if descriptor.is_empty() {
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![MirOperand::Constant(MirConstant::String(
                            self.context.diagnostics.point_membership_failed,
                        ))],
                        return_ty: never,
                    },
                },
                span,
            });
            let ty = result_ty;
            let local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        let place = match value {
            MirOperand::Place(place) => place,
            other => self.assign_temp_place(MirValueKind::Operand(other), point_ty, span),
        };
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let mut positions = Vec::with_capacity(descriptor.rank());
        for (axis, extent) in descriptor.spec.axes.iter().zip(descriptor.extents()) {
            let mut coordinate = place.clone();
            coordinate.projections.push(MirProjection::Field(axis.name));
            positions.push(self.lower_space_axis_position_at_depth(
                axis,
                MirOperand::Place(coordinate),
                *extent,
                span,
                depth,
            )?);
        }
        if indices {
            let fields = positions
                .into_iter()
                .map(MirAggregateItem::Operand)
                .collect();
            let ty = result_ty;
            return Some(self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(fields), ty, span));
        }
        let mut dense = MirOperand::Constant(MirConstant::Int(0));
        for (position, stride) in positions.into_iter().zip(descriptor.dense_strides()) {
            let stride = i64::try_from(*stride).ok()?;
            let term = if stride == 1 {
                position
            } else {
                self.binary_temp(
                    MirBinOp::Mul,
                    position,
                    MirOperand::Constant(MirConstant::Int(stride)),
                    int_ty,
                    span,
                )
            };
            dense = self.binary_temp(MirBinOp::Add, dense, term, int_ty, span);
        }
        if descriptor.is_unconstrained {
            Some(dense)
        } else {
            self.lower_space_count_before_at_depth(descriptor, dense, span, depth)
        }
    }

    fn lower_space_axis_position_at_depth(
        &mut self,
        axis: &SpaceAxisSpec,
        coordinate: MirOperand,
        extent: u64,
        span: Span,
        depth: usize,
    ) -> Option<MirOperand> {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        match &axis.domain {
            SpaceAxisDomain::Values(values) => {
                let output = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: output, name: None, ty: int_ty, mutable: true, span });
                let done = self.fresh_block(span);
                let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
                for (index, value) in values.iter().enumerate() {
                    let matched = self.fresh_block(span);
                    let next = self.fresh_block(span);
                    let eq = if let SpaceAxisValue::EnumVariant(variant) = value {
                        let Some(member_ty) = self.types.find_struct(*variant) else {
                            self.errors
                                .push(MirError::missing_type(span, "space axis variant member type"));
                            return None;
                        };
                        self.runtime_call_value(
                            MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                positive: true,
                                ty: MirType::semantic(member_ty),
                            }),
                            vec![coordinate.clone()],
                            bool_ty,
                            span,
                        )
                    } else {
                        let value = self.space_axis_value_operand(value, axis.ty, span)?;
                        self.binary_temp(MirBinOp::Eq, coordinate.clone(), value, bool_ty, span)
                    };
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: eq, then_block: matched, else_block: next },
                        span,
                    );
                    self.switch_to(matched);
                    self.assign(
                        MirPlace::local(output),
                        MirOperand::Constant(MirConstant::Int(i64::try_from(index).ok()?)),
                        int_ty,
                        span,
                    );
                    self.terminate_current(MirTerminatorKind::Goto(done), span);
                    self.switch_to(next);
                }
                let never = MirType::semantic(self.types.primitive(Primitive::Never));
                self.append_stmt(MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Panic,
                            args: vec![MirOperand::Constant(MirConstant::String(
                                self.context.diagnostics.point_membership_failed,
                            ))],
                            return_ty: never,
                        },
                    },
                    span,
                });
                self.terminate_current(MirTerminatorKind::Unreachable, span);
                self.switch_to(done);
                Some(MirOperand::Place(MirPlace::local(output)))
            }
            SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
                let last = start.checked_add(i128::from(*step).checked_mul(i128::from(extent.checked_sub(1)?))?)?;
                if (*start > i128::from(i64::MAX) || last > i128::from(i64::MAX)) && *start >= 0 {
                    let unsigned = MirType::semantic(self.types.primitive(Primitive::Unsigned));
                    let coordinate = self.convert_space_operand(coordinate, axis.ty, unsigned, span)?;
                    let delta = self.binary_temp(
                        MirBinOp::Sub,
                        coordinate,
                        MirOperand::Constant(MirConstant::UInt(u64::try_from(*start).ok()?)),
                        unsigned,
                        span,
                    );
                    let position = if *step == 1 {
                        delta
                    } else {
                        self.binary_temp(
                            MirBinOp::Div,
                            delta,
                            MirOperand::Constant(MirConstant::UInt(*step)),
                            unsigned,
                            span,
                        )
                    };
                    self.convert_space_operand(position, unsigned.semantic_id(), int_ty, span)
                } else {
                    if last - *start > i128::from(i64::MAX) {
                        self.errors
                            .push(MirError::not_yet(span, "space axis position exceeds host index arithmetic"));
                        return None;
                    }
                    let (Ok(start), Ok(step)) = (i64::try_from(*start), i64::try_from(*step)) else {
                        self.errors
                            .push(MirError::not_yet(span, "space axis position exceeds host index arithmetic"));
                        return None;
                    };
                    if i64::try_from(last).is_err() {
                        self.errors
                            .push(MirError::not_yet(span, "space axis position exceeds host index arithmetic"));
                        return None;
                    }
                    let coordinate = self.convert_space_operand(coordinate, axis.ty, int_ty, span)?;
                    let delta = if start == 0 {
                        coordinate
                    } else {
                        self.binary_temp(
                            MirBinOp::Sub,
                            coordinate,
                            MirOperand::Constant(MirConstant::Int(start)),
                            int_ty,
                            span,
                        )
                    };
                    Some(if step == 1 {
                        delta
                    } else {
                        self.binary_temp(
                            MirBinOp::Div,
                            delta,
                            MirOperand::Constant(MirConstant::Int(step)),
                            int_ty,
                            span,
                        )
                    })
                }
            }
            SpaceAxisDomain::Space(source_ref) => {
                self.lower_space_axis_position_space(source_ref, coordinate, axis.ty, span, depth + 1)
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "space axis position domain"));
                None
            }
        }
    }

    fn lower_space_axis_position_space(
        &mut self,
        source_ref: &SpaceRef,
        coordinate: MirOperand,
        coord_ty: TypeId,
        span: Span,
        depth: usize,
    ) -> Option<MirOperand> {
        if depth >= MAX_NESTED_SPACE_DEPTH {
            self.errors
                .push(MirError::not_yet(span, "nested point axis depth limit"));
            return None;
        }
        if let SpaceRef::Named(def) = source_ref
            && self.types.space_mapping(*def).is_some()
        {
            self.errors
                .push(MirError::not_yet(span, "mapping coordinate axis position"));
            return None;
        }
        let inner_spec = match self.types.resolve_space_ref_domain_readonly(source_ref) {
            Ok(Some(spec)) => spec,
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "nested point axis requires a concrete domain"));
                return None;
            }
        };
        let Ok(inner_layout) = radix_types::space::SpaceWideDenseLayout::from_spec(&inner_spec, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "nested point axis requires a concrete dense layout"));
            return None;
        };
        if inner_layout.capacity > radix_types::space_count::SpaceCount::from(i64::MAX as u128) {
            self.errors
                .push(MirError::not_yet(span, "nested point axis ordinal exceeds host index range"));
            return None;
        }
        let Ok(inner_desc) = SpaceLoweringDescriptor::from_spec(&inner_spec, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "nested point axis requires a concrete dense layout"));
            return None;
        };
        let coord_mir_ty = MirType::semantic(coord_ty);
        let coord_place = match coordinate {
            MirOperand::Place(place) => place,
            other => self.assign_temp_place(MirValueKind::Operand(other), coord_mir_ty, span),
        };
        if !inner_desc.is_unconstrained && !inner_desc.is_empty() {
            self.emit_space_membership_check_with_trap(&inner_desc.spec, &coord_place, span, depth)?;
        }
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        self.lower_space_point_query_operand_at_depth(
            &inner_desc,
            MirOperand::Place(coord_place),
            coord_mir_ty,
            int_ty,
            span,
            false,
            depth,
        )
    }
}
