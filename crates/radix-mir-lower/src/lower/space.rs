//! Reusable lowering-side coordinate, stride, and membership descriptor over [`SpaceDomainSpec`].
//!
//! Host and device space traversal passes in MIR lowering consume [`SpaceLoweringDescriptor`]
//! from [`SpaceDomainSpec`] and [`TypeTable`] without materializing a product table.
//! All rectangular layout, checked row-major strides, axis-index decoding/encoding,
//! pre-body predicate membership testing, and compact member-ordinal conversion delegate directly
//! to [`radix_types::space`].

use radix_hir::DefId;
use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
use radix_types::space::{
    decode_axis_indices_with_optional_types, dense_position_to_member_ordinal_with_layout,
    encode_coordinates_with_optional_types, member_ordinal_to_dense_position_with_layout,
};
use radix_types::{
    DecodedSpacePoint, DensePosition, EXACT_COUNT_BUDGET, MemberOrdinal, SpaceAxisValue, SpaceDecodeError,
    SpaceDenseLayout, SpaceDomainSpec, SpaceRef, SpaceSpecializeError, TypeTable,
};

/// Failure while resolving and building a [`SpaceLoweringDescriptor`] from a [`SpaceRef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceLoweringRefError {
    /// Specializing a parameterized space reference failed.
    Specialize(SpaceSpecializeError),
    /// Building the concrete checked layout or resolving symbolic expressions failed.
    Decode(SpaceDecodeError),
}

impl From<SpaceSpecializeError> for SpaceLoweringRefError {
    fn from(err: SpaceSpecializeError) -> Self {
        Self::Specialize(err)
    }
}

impl From<SpaceDecodeError> for SpaceLoweringRefError {
    fn from(err: SpaceDecodeError) -> Self {
        Self::Decode(err)
    }
}

/// Reusable lowering-side descriptor for a concrete [`SpaceDomainSpec`].
///
/// Captures the declaration identity, concrete-resolved axis domains and predicate, precomputed
/// `O(rank)` [`SpaceDenseLayout`], and static predicate classification so host and device
/// lowering consumers can reuse checked coordinate decoding and membership checks without
/// materializing a product table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceLoweringDescriptor {
    /// Defining space declaration identity (or derived space identity).
    pub space_def_id: DefId,
    /// Concrete-resolved domain specification (axes, methods, normalized predicate).
    pub spec: SpaceDomainSpec,
    /// Precomputed `O(rank)` row-major bounding layout (extents, checked strides, capacity).
    pub layout: SpaceDenseLayout,
    /// `true` when the normalized predicate statically folds to `true` (every dense position is
    /// a member, so [`DensePosition`] and [`MemberOrdinal`] coincide in `O(1)`).
    pub is_unconstrained: bool,
    /// `true` when the normalized predicate statically folds to `false` (zero members).
    pub is_constantly_false: bool,
}

impl SpaceLoweringDescriptor {
    /// Build a lowering descriptor from a checked [`SpaceDomainSpec`] and matching [`TypeTable`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if any axis or predicate remains symbolic or if computing
    /// checked strides or capacity overflows `u128`.
    pub fn from_spec(spec: &SpaceDomainSpec, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        let layout = SpaceDenseLayout::from_spec(spec, types)?;
        let mut resolved_spec = spec.resolve_concrete(types)?;
        for (resolved_axis, original_axis) in resolved_spec.axes.iter_mut().zip(&spec.axes) {
            // Preserve the runtime duplicate-coordinate requirement until MIR emits the check.
            resolved_axis.requires_runtime_uniqueness_check = original_axis.requires_runtime_uniqueness_check;
        }
        let const_pred = resolved_spec.predicate.constant_bool(None);
        Ok(Self {
            space_def_id: resolved_spec.space_def_id,
            spec: resolved_spec,
            layout,
            is_unconstrained: const_pred == Some(true),
            is_constantly_false: const_pred == Some(false),
        })
    }

    /// Look up `space_def_id` in `types` and build its [`SpaceLoweringDescriptor`], if registered.
    pub fn from_space_def(space_def_id: DefId, types: &TypeTable) -> Option<Result<Self, SpaceDecodeError>> {
        types
            .space_domain(space_def_id)
            .map(|spec| Self::from_spec(spec, types))
    }

    /// Look up `space_def_id` in an [`AnalyzedModuleApplicationView`] and build its
    /// [`SpaceLoweringDescriptor`], if registered.
    pub fn from_analyzed_unit(
        unit: AnalyzedModuleApplicationView<'_>,
        space_def_id: DefId,
    ) -> Option<Result<Self, SpaceDecodeError>> {
        Self::from_space_def(space_def_id, unit.types)
    }

    /// Resolve a [`SpaceRef`] against `types` and build its [`SpaceLoweringDescriptor`], returning
    /// `Ok(None)` when the reference resolves to no single registered concrete domain (e.g. a
    /// binary space algebra node or imported space without local domain metadata).
    ///
    /// # Errors
    /// Returns [`SpaceLoweringRefError`] if specialization or concrete layout construction fails.
    pub fn from_space_ref(space: &SpaceRef, types: &mut TypeTable) -> Result<Option<Self>, SpaceLoweringRefError> {
        let Some(spec) = types.resolve_space_ref_domain(space)? else {
            return Ok(None);
        };
        Self::from_spec(&spec, types).map(Some).map_err(Into::into)
    }

    /// Number of coordinate axes (`rank`) in declaration order.
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Concrete per-axis extents in declaration order.
    pub fn extents(&self) -> &[u64] {
        &self.layout.extents
    }

    /// Checked row-major dense strides in declaration order.
    pub fn dense_strides(&self) -> &[u128] {
        &self.layout.strides
    }

    /// Checked rectangular bounding capacity (`∏ extents`).
    pub const fn capacity(&self) -> u128 {
        self.layout.capacity()
    }

    /// Return `true` when the rectangular bounding box is empty (`capacity == 0`).
    pub const fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// Return `true` when a traversal over the rectangular dense box must guard user code with
    /// a membership predicate check (`!self.is_unconstrained`).
    pub const fn requires_membership_guard(&self) -> bool {
        !self.is_unconstrained
    }

    /// First dense position (`DensePosition(0)`), or `None` when the rectangular box is empty.
    pub const fn first_position(&self) -> Option<DensePosition> {
        self.layout.first_position()
    }

    /// Last dense position (`DensePosition(capacity - 1)`), or `None` when the rectangular box
    /// is empty.
    pub const fn last_position(&self) -> Option<DensePosition> {
        self.layout.last_position()
    }

    /// Decode a dense linear position (`0..capacity`) into zero-based axis indices in
    /// declaration order.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty or `pos >= capacity`.
    pub fn decode_dense_indices(&self, pos: DensePosition) -> Result<Vec<u64>, SpaceDecodeError> {
        self.layout.decode_indices(pos)
    }

    /// Encode zero-based axis indices in declaration order into a dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any index exceeds its axis extent.
    pub fn encode_dense_indices(&self, indices: &[u64]) -> Result<DensePosition, SpaceDecodeError> {
        self.layout.encode_indices(indices)
    }

    /// Decode zero-based axis indices in declaration order into typed [`SpaceAxisValue`]
    /// coordinates.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any index exceeds its axis extent.
    pub fn decode_axis_indices(&self, indices: &[u64]) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
        decode_axis_indices_with_optional_types(&self.spec.axes, indices, None)
    }

    /// Encode typed coordinates in declaration order into their dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any coordinate is absent from its axis
    /// domain.
    pub fn encode_coordinates(&self, coords: &[SpaceAxisValue]) -> Result<DensePosition, SpaceDecodeError> {
        let indices = encode_coordinates_with_optional_types(&self.spec.axes, coords, None)?;
        self.layout.encode_indices(&indices)
    }

    /// Decode a dense linear position into zero-based axis indices, typed coordinates, and
    /// checked membership (`is_member`) before executing user code.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty, `pos >= capacity`, or evaluating
    /// the membership predicate fails.
    pub fn decode_dense_position(&self, pos: DensePosition) -> Result<DecodedSpacePoint, SpaceDecodeError> {
        let axis_indices = self.decode_dense_indices(pos)?;
        let coordinates = self.decode_axis_indices(&axis_indices)?;
        let is_member = self
            .spec
            .eval_predicate(&coordinates)
            .map_err(SpaceDecodeError::from_predicate_error)?;
        Ok(DecodedSpacePoint { dense_position: pos, axis_indices, coordinates, is_member })
    }

    /// Check whether zero-based axis indices lie within their axis extents and satisfy the
    /// space's normalized membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any index is out of range, or predicate
    /// evaluation fails.
    pub fn check_membership_indices(&self, indices: &[u64]) -> Result<bool, SpaceDecodeError> {
        let coords = self.decode_axis_indices(indices)?;
        self.spec
            .eval_predicate(&coords)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Check whether typed coordinates belong to their axis domains and satisfy the space's
    /// normalized membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any coordinate is absent from its axis
    /// domain, or predicate evaluation fails.
    pub fn check_membership_coords(&self, coords: &[SpaceAxisValue]) -> Result<bool, SpaceDecodeError> {
        let _ = encode_coordinates_with_optional_types(&self.spec.axes, coords, None)?;
        self.spec
            .eval_predicate(coords)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Convert a rectangular [`DensePosition`] into its compact [`MemberOrdinal`] using
    /// [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty, `pos >= capacity`, a constrained
    /// domain exceeds `EXACT_COUNT_BUDGET`, or predicate evaluation fails.
    pub fn dense_position_to_member_ordinal(
        &self,
        pos: DensePosition,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        self.dense_position_to_member_ordinal_with_budget(pos, EXACT_COUNT_BUDGET)
    }

    /// Convert a rectangular [`DensePosition`] into its compact [`MemberOrdinal`] with an
    /// explicit iteration `budget` for constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`Self::dense_position_to_member_ordinal`].
    pub fn dense_position_to_member_ordinal_with_budget(
        &self,
        pos: DensePosition,
        budget: u128,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        dense_position_to_member_ordinal_with_layout(&self.spec, &self.layout, pos, None, budget)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] using
    /// [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty, `ordinal >= cardinality`, a
    /// constrained domain exceeds `EXACT_COUNT_BUDGET`, or predicate evaluation fails.
    pub fn member_ordinal_to_dense_position(&self, ordinal: MemberOrdinal) -> Result<DensePosition, SpaceDecodeError> {
        self.member_ordinal_to_dense_position_with_budget(ordinal, EXACT_COUNT_BUDGET)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] with an
    /// explicit iteration `budget` for constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`Self::member_ordinal_to_dense_position`].
    pub fn member_ordinal_to_dense_position_with_budget(
        &self,
        ordinal: MemberOrdinal,
        budget: u128,
    ) -> Result<DensePosition, SpaceDecodeError> {
        member_ordinal_to_dense_position_with_layout(&self.spec, &self.layout, ordinal, None, budget)
    }
}

use super::expr::HirExpressionLoweringVisitor;
use super::{
    FunctionBuilder, HirExpression, HirExpressionKind, HirLiteral, HirObjectField, HirObjectKey, HirUnOp, LocalBinding,
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId, MirConstant, MirConversion,
    MirConversionFlavor, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace, MirProjection,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTerminatorKind, MirType, MirUnOp, MirValueKind, Primitive, Span,
    Type, TypeId,
};
use radix_hir::{HirSpaceConstraint, HirSpaceExpr, HirSpaceExprKind};
use radix_syntax::SpaceConstraintPolarity;
use radix_types::space::MAX_NESTED_SPACE_DEPTH;
use radix_types::{
    SpaceAxisDomain, SpaceAxisSpec, SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateProjectionStep,
    SpacePredicateUnOp, evaluate_index_dimension,
};

impl FunctionBuilder<'_> {
    /// Check the dense bounding box before constructing a narrow layout or emitting work.
    /// Symbolic and invalid domains are left to the operation's existing concrete-domain error.
    pub(super) fn check_space_execution_capacity(
        &mut self,
        space: DefId,
        span: Span,
        issue: &str,
        operation: &str,
        target: &str,
        limit: u128,
    ) -> Option<()> {
        let Some(capacity) = self
            .types
            .space_domain(space)
            .and_then(|domain| domain.capacity(self.types).ok().flatten())
        else {
            return Some(());
        };
        if capacity > radix_types::space_count::SpaceCount::from(limit) {
            self.errors.push(MirError {
                message: format!("{operation} on {target} requires rectangular capacity {capacity}; limit is {limit}"),
                issue: issue.to_owned(),
                span,
                definition_span: None,
            });
            return None;
        }
        Some(())
    }

    pub(super) fn check_space_spec_execution_capacity(
        &mut self,
        spec: &SpaceDomainSpec,
        span: Span,
        issue: &str,
        operation: &str,
        target: &str,
        limit: u128,
    ) -> Option<()> {
        let Some(capacity) = spec.capacity(self.types).ok().flatten() else {
            return Some(());
        };
        if capacity > radix_types::space_count::SpaceCount::from(limit) {
            self.errors.push(MirError {
                message: format!("{operation} on {target} requires rectangular capacity {capacity}; limit is {limit}"),
                issue: issue.to_owned(),
                span,
                definition_span: None,
            });
            return None;
        }
        Some(())
    }

    pub(in crate::lower) fn resolve_loop_space_spec(
        iter: &radix_hir::HirExpression,
        space: DefId,
        types: &TypeTable,
    ) -> Result<Option<SpaceDomainSpec>, SpaceSpecializeError> {
        if let radix_hir::HirExpressionKind::SpaceSpecialize { space: space_expr } = &iter.kind {
            let Some(space_ref) = space_expr.to_space_ref() else {
                return Ok(None);
            };
            return types.resolve_space_ref_domain_readonly(&space_ref);
        }
        Ok(types.space_domain(space).cloned())
    }

    pub(super) fn lower_space_relation(
        &mut self,
        left: &HirExpression,
        right: &HirExpression,
        relation: radix_types::space::SpaceRelation,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Type::Space(left_def) = self.normalized_type(left.ty?).clone() else {
            return None;
        };
        let Type::Space(right_def) = self.normalized_type(right.ty?).clone() else {
            return None;
        };
        let left_ref = SpaceRef::Named(left_def);
        let right_ref = SpaceRef::Named(right_def);
        match self
            .types
            .space_ref_relation(&left_ref, &right_ref, relation)
        {
            Some(value) => Some(MirOperand::Constant(MirConstant::Bool(value))),
            None => {
                self.errors
                    .push(MirError::not_yet(expr.span, "space relation not statically provable"));
                None
            }
        }
    }

    /// Emit the destination-space predicate check against an already-materialized point `place`.
    /// Callers own evaluating the source expression once into `place`.
    fn lower_point_domain_predicate_bool(
        &mut self,
        domain: &SpaceDomainSpec,
        place: &MirPlace,
        span: Span,
    ) -> Option<MirOperand> {
        let coords: Vec<_> = domain
            .axes
            .iter()
            .map(|axis| {
                let mut coordinate = place.clone();
                coordinate.projections.push(MirProjection::Field(axis.name));
                coordinate
            })
            .collect();
        self.lower_space_predicate_bool(&domain.predicate, domain, &coords, span)
    }

    /// Enforce an unresolved compatible destination-membership obligation (Ruling 4) once at a
    /// host point store, evaluating/capturing `value` once into a local and trapping before the
    /// caller publishes the store into its destination.
    pub(super) fn enforce_point_store_membership(
        &mut self,
        value: MirOperand,
        expr: &HirExpression,
        obligation: &radix_hir::shape_obligations::PointStoreObligation,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors.push(MirError::not_yet(
                obligation.span,
                "device runtime checked point destination membership",
            ));
            return None;
        }
        let domain = match self
            .types
            .resolve_space_ref_domain_readonly(&obligation.destination)
        {
            Ok(Some(spec)) => spec,
            Ok(None) => {
                self.errors.push(MirError::not_yet(
                    obligation.span,
                    "runtime checked point destination membership missing space domain",
                ));
                return None;
            }
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    obligation.span,
                    "runtime checked point destination membership invalid space specialization",
                ));
                return None;
            }
        };
        if self.types.space_mapping(domain.space_def_id).is_some() {
            self.errors.push(MirError::not_yet(
                obligation.span,
                "mapping runtime checked point destination membership",
            ));
            return None;
        }
        self.emit_space_axis_uniqueness_checks(&domain.axes, obligation.span)?;
        let point_ty = self.expr_ty(expr)?;
        let local = self.alloc_point_coord_local(point_ty, value, expr.span);
        let place = MirPlace::local(local);
        match domain.predicate.constant_bool(Some(self.types)) {
            Some(true) => {}
            Some(false) => {
                let mut trap_block = None;
                self.emit_branch_or_trap(
                    MirOperand::Constant(MirConstant::Bool(false)),
                    &mut trap_block,
                    obligation.span,
                );
                self.emit_point_membership_trap_block(trap_block, obligation.span);
            }
            None => {
                let member = self.lower_point_domain_predicate_bool(&domain, &place, obligation.span)?;
                let mut trap_block = None;
                self.emit_branch_or_trap(member, &mut trap_block, obligation.span);
                self.emit_point_membership_trap_block(trap_block, obligation.span);
            }
        }
        if self
            .types
            .equals(point_ty.semantic_id(), obligation.destination_ty)
        {
            return Some(MirOperand::Place(place));
        }
        // Re-wrap the verified underlying coordinates at the destination point type without
        // reinterpreting ordinals so assignments, call arguments, and returns all validate cleanly.
        let ordered_coords = domain
            .axes
            .iter()
            .map(|axis| {
                let mut coordinate = place.clone();
                coordinate.projections.push(MirProjection::Field(axis.name));
                MirAggregateItem::Operand(MirOperand::Place(coordinate))
            })
            .collect();
        Some(self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(ordered_coords),
            MirType::semantic(obligation.destination_ty),
            expr.span,
        ))
    }

    pub(super) fn lower_point_space_membership(
        &mut self,
        point: &HirExpression,
        space: &HirExpression,
        negated: bool,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Type::Space(space_def) = self.normalized_type(space.ty?).clone() else {
            return None;
        };
        let Some(domain) = self.types.space_domain(space_def).cloned() else {
            self.errors
                .push(MirError::not_yet(expr.span, "point membership missing space domain"));
            return None;
        };
        self.emit_space_axis_uniqueness_checks(&domain.axes, expr.span)?;
        let point_ty = self.expr_ty(point)?;
        let point_domain = match self.normalized_type(point_ty.semantic_id()).clone() {
            Type::Point(point_ref) => self
                .types
                .resolve_space_ref_domain_readonly(&point_ref)
                .ok()
                .flatten(),
            _ => None,
        };
        let value = self.lower_expr_value(point)?;
        let place = match value {
            MirOperand::Place(place) => place,
            value => self.assign_temp_place(MirValueKind::Operand(value), point_ty, point.span),
        };
        let coords: Vec<_> = domain
            .axes
            .iter()
            .map(|axis| {
                let mut coordinate = place.clone();
                coordinate.projections.push(MirProjection::Field(axis.name));
                coordinate
            })
            .collect();
        let mut fail_block: Option<MirBlockId> = None;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        for (idx, axis) in domain.axes.iter().enumerate() {
            let SpaceAxisDomain::Space(source_ref) = &axis.domain else {
                continue;
            };
            let already_proven = point_domain
                .as_ref()
                .and_then(|pd| pd.axes.get(idx))
                .is_some_and(|pa| matches!(&pa.domain, SpaceAxisDomain::Space(src) if self.types.space_refs_equal(src, source_ref)));
            if already_proven {
                continue;
            }
            self.emit_axis_domain_check_at_depth(axis, &coords[idx], &mut fail_block, expr.span, 0)?;
        }
        let pred_ok = self.lower_space_predicate_bool(&domain.predicate, &domain, &coords, expr.span)?;
        let member = if let Some(fail) = fail_block {
            let result_local =
                self.alloc_point_coord_local(bool_ty, MirOperand::Constant(MirConstant::Bool(false)), expr.span);
            let done = self.fresh_block(expr.span);
            self.assign(MirPlace::local(result_local), pred_ok, bool_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(done), expr.span);
            self.switch_to(fail);
            self.assign(
                MirPlace::local(result_local),
                MirOperand::Constant(MirConstant::Bool(false)),
                bool_ty,
                expr.span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done), expr.span);
            self.switch_to(done);
            MirOperand::Place(MirPlace::local(result_local))
        } else {
            pred_ok
        };
        if !negated {
            return Some(member);
        }
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: member }, bool_ty, expr.span))
    }

    /// Lower `point<S> { ... } [from src]` into coordinate-only `MirAggregateKind::Point`
    /// construction preceded by runtime axis-domain and predicate membership checks (trapping
    /// on failure).
    pub(super) fn lower_point_construct(
        &mut self,
        space: &HirSpaceExpr,
        target: TypeId,
        fields: &[HirObjectField],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let point_ty = self
            .expr_ty(expr)
            .unwrap_or_else(|| MirType::semantic(target));
        let Type::Point(space_ref) = self.normalized_type(point_ty.semantic_id()).clone() else {
            self.errors
                .push(MirError::not_yet(expr.span, "point construction non-point type"));
            return None;
        };
        let domain = match self.types.resolve_space_ref_domain_readonly(&space_ref) {
            Ok(Some(spec)) => spec,
            Ok(None) => {
                self.errors
                    .push(MirError::not_yet(expr.span, "point construction missing space domain"));
                return None;
            }
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(expr.span, "point construction invalid space specialization"));
                return None;
            }
        };

        let mut coord_locals: Vec<Option<MirLocalId>> = vec![None; domain.axes.len()];
        let mut const_coords: Vec<Option<SpaceAxisValue>> = vec![None; domain.axes.len()];
        let mut needs_domain_check: Vec<bool> = vec![true; domain.axes.len()];
        let mut spread_place: Option<MirPlace> = None;

        for field in fields {
            match &field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    let Some(axis_idx) = domain.axes.iter().position(|axis| axis.name == *name) else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "point construction unknown axis"));
                        return None;
                    };
                    let axis = &domain.axes[axis_idx];
                    let Some(val_expr) = &field.value else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "point construction missing value"));
                        return None;
                    };
                    let value_op = self.lower_expr_value(val_expr)?;
                    let axis_mir_ty = MirType::semantic(axis.ty);
                    let local = self.alloc_point_coord_local(axis_mir_ty, value_op, val_expr.span);
                    coord_locals[axis_idx] = Some(local);
                    if let Some(const_val) = self.extract_mir_const_axis_value(val_expr, axis.ty) {
                        if let Ok(Some(true)) = axis
                            .domain
                            .contains_value_static(&const_val, Some(self.types))
                        {
                            const_coords[axis_idx] = Some(const_val);
                            needs_domain_check[axis_idx] = false;
                        }
                    } else if let SpaceAxisDomain::Space(source_ref) = &axis.domain
                        && let Some(val_ty) = val_expr.ty
                        && let Type::Point(val_space_ref) = self.normalized_type(val_ty)
                        && self.types.space_refs_equal(val_space_ref, source_ref)
                    {
                        // A typed point already proven to belong to the exact axis source domain
                        // requires no redundant inner membership check at outer construction time.
                        needs_domain_check[axis_idx] = false;
                    }
                }
                HirObjectKey::Spread(source_expr) => {
                    let src_op = self.lower_expr_value(source_expr)?;
                    let src_ty = self.expr_ty(source_expr).unwrap_or(point_ty);
                    let src_place = match src_op {
                        MirOperand::Place(place) => place,
                        other => self.assign_temp_place(MirValueKind::Operand(other), src_ty, source_expr.span),
                    };
                    spread_place = Some(src_place);
                }
                HirObjectKey::Computed(_) => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "point construction computed key"));
                    return None;
                }
            }
        }

        let has_spread = spread_place.is_some();
        if let Some(src_place) = &spread_place {
            for (idx, axis) in domain.axes.iter().enumerate() {
                if coord_locals[idx].is_none() {
                    let mut field_place = src_place.clone();
                    field_place
                        .projections
                        .push(MirProjection::Field(axis.name));
                    let axis_mir_ty = MirType::semantic(axis.ty);
                    let local = self.alloc_point_coord_local(axis_mir_ty, MirOperand::Place(field_place), expr.span);
                    coord_locals[idx] = Some(local);
                    // Base point coordinates from spread already satisfy axis domains.
                    needs_domain_check[idx] = false;
                }
            }
        }

        let finalized_locals: Vec<MirLocalId> = match coord_locals.into_iter().collect() {
            Some(locals) => locals,
            None => {
                self.errors
                    .push(MirError::not_yet(expr.span, "point construction incomplete coordinates"));
                return None;
            }
        };
        let coord_places: Vec<MirPlace> = finalized_locals
            .iter()
            .copied()
            .map(MirPlace::local)
            .collect();

        self.emit_space_axis_uniqueness_checks(&domain.axes, expr.span)?;

        let mut trap_block: Option<MirBlockId> = None;

        for (idx, axis) in domain.axes.iter().enumerate() {
            if needs_domain_check[idx] {
                self.emit_axis_domain_check(axis, &coord_places[idx], &mut trap_block, expr.span)?;
            }
        }

        let predicate_statically_true = !has_spread
            && domain
                .predicate
                .eval_partial(&const_coords, Some(self.types))
                == Some(true);
        if !predicate_statically_true {
            let pred_ok = self.lower_space_predicate_bool(&domain.predicate, &domain, &coord_places, expr.span)?;
            self.emit_branch_or_trap(pred_ok, &mut trap_block, expr.span);
        }

        if !all_space_ref_refinements_recorded(self.types, &space_ref) {
            let mut refine_layers: Vec<&[HirSpaceConstraint]> = Vec::new();
            collect_hir_space_refine_constraints(space, &mut refine_layers);
            if !refine_layers.is_empty() {
                let mut saved_bindings: Vec<(DefId, Option<LocalBinding>)> = Vec::with_capacity(domain.axes.len());
                for (idx, axis) in domain.axes.iter().enumerate() {
                    let binding = LocalBinding { local: finalized_locals[idx], ty: MirType::semantic(axis.ty) };
                    let prev = self.bindings.insert(axis.def_id, binding);
                    saved_bindings.push((axis.def_id, prev));
                }
                let mut refine_ok = true;
                'refine: for constraints in refine_layers {
                    for constraint in constraints {
                        let Some(mut cond) = self.lower_expr_value(&constraint.predicate) else {
                            refine_ok = false;
                            break 'refine;
                        };
                        if constraint.polarity == SpaceConstraintPolarity::Without {
                            let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
                            cond = self.assign_temp(
                                MirValueKind::Unary { op: MirUnOp::Not, operand: cond },
                                bool_ty,
                                constraint.span,
                            );
                        }
                        self.emit_branch_or_trap(cond, &mut trap_block, constraint.span);
                    }
                }
                for (def_id, prev) in saved_bindings {
                    if let Some(prev_binding) = prev {
                        self.bindings.insert(def_id, prev_binding);
                    } else {
                        self.bindings.remove(&def_id);
                    }
                }
                if !refine_ok {
                    return None;
                }
            }
        }

        self.emit_point_membership_trap_block(trap_block, expr.span);

        let ordered_coords = coord_places
            .into_iter()
            .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
            .collect();
        Some(self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(ordered_coords),
            point_ty,
            expr.span,
        ))
    }

    pub(super) fn alloc_point_coord_local(&mut self, ty: MirType, value: MirOperand, span: Span) -> MirLocalId {
        let local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
        self.assign(MirPlace::local(local), value, ty, span);
        local
    }

    pub(super) fn emit_branch_or_trap(
        &mut self,
        condition: MirOperand,
        trap_block: &mut Option<MirBlockId>,
        span: Span,
    ) {
        let pass_block = self.fresh_block(span);
        let trap = *trap_block.get_or_insert_with(|| self.fresh_block(span));
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: pass_block, else_block: trap },
            span,
        );
        self.switch_to(pass_block);
    }

    /// Emit runtime pairwise duplicate-coordinate checks for every axis flagged with
    /// [`SpaceAxisSpec::requires_runtime_uniqueness_check`].
    ///
    /// Fully concrete domains and integer ranges emit zero instructions.
    pub(in crate::lower) fn emit_space_axis_uniqueness_checks(
        &mut self,
        axes: &[SpaceAxisSpec],
        span: Span,
    ) -> Option<()> {
        for axis in axes {
            self.emit_axis_uniqueness_check(axis, span)?;
        }
        Some(())
    }

    fn emit_axis_uniqueness_check(&mut self, axis: &SpaceAxisSpec, span: Span) -> Option<()> {
        if !axis.requires_runtime_uniqueness_check {
            return Some(());
        }
        let SpaceAxisDomain::Values(values) = &axis.domain else {
            return Some(());
        };
        if values.len() < 2 {
            return Some(());
        }
        let has_size_expr = values
            .iter()
            .any(|val| matches!(val, SpaceAxisValue::SizeExpr(_)));
        let axis_mir_ty = MirType::semantic(axis.ty);
        let mut elems = Vec::with_capacity(values.len());
        for val in values {
            let op = self.space_axis_value_operand(val, axis.ty, span)?;
            let reusable = match op {
                MirOperand::Constant(_) | MirOperand::Place(_) => op,
                MirOperand::Temp(_) | MirOperand::Value(_) => {
                    let local = self.alloc_point_coord_local(axis_mir_ty, op, span);
                    MirOperand::Place(MirPlace::local(local))
                }
            };
            elems.push(reusable);
        }
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut trap_block: Option<MirBlockId> = None;
        for i in 0..elems.len() {
            for j in (i + 1)..elems.len() {
                if has_size_expr {
                    if !matches!(values[i], SpaceAxisValue::SizeExpr(_))
                        && !matches!(values[j], SpaceAxisValue::SizeExpr(_))
                    {
                        continue;
                    }
                } else if matches!(values[i], SpaceAxisValue::EnumVariant(_))
                    || matches!(values[j], SpaceAxisValue::EnumVariant(_))
                {
                    continue;
                }
                let neq = self.binary_temp(MirBinOp::NotEq, elems[i].clone(), elems[j].clone(), bool_ty, span);
                self.emit_branch_or_trap(neq, &mut trap_block, span);
            }
        }
        if let Some(trap) = trap_block {
            let resume = self.storage.frontier.current();
            self.switch_to(trap);
            let message =
                MirOperand::Constant(MirConstant::String(self.context.diagnostics.space_axis_duplicate_coordinate));
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: never },
                },
                span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            if let Some(resume_block) = resume {
                self.switch_to(resume_block);
            }
        }
        Some(())
    }

    fn emit_point_membership_trap_block(&mut self, trap_block: Option<MirBlockId>, span: Span) {
        if let Some(trap) = trap_block {
            let resume = self.storage.frontier.current();
            self.switch_to(trap);
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostics.point_membership_failed));
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: never },
                },
                span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            if let Some(resume_block) = resume {
                self.switch_to(resume_block);
            }
        }
    }

    pub(super) fn emit_space_membership_check_with_trap(
        &mut self,
        domain: &SpaceDomainSpec,
        place: &MirPlace,
        span: Span,
        depth: usize,
    ) -> Option<()> {
        let mut trap_block: Option<MirBlockId> = None;
        self.emit_space_membership_check(domain, place, &mut trap_block, span, depth)?;
        self.emit_point_membership_trap_block(trap_block, span);
        Some(())
    }

    fn emit_space_membership_check(
        &mut self,
        domain: &SpaceDomainSpec,
        place: &MirPlace,
        fail_block: &mut Option<MirBlockId>,
        span: Span,
        depth: usize,
    ) -> Option<()> {
        if depth >= MAX_NESTED_SPACE_DEPTH {
            self.errors
                .push(MirError::not_yet(span, "nested point axis depth limit"));
            return None;
        }
        self.emit_space_axis_uniqueness_checks(&domain.axes, span)?;
        let const_pred = domain.predicate.constant_bool(Some(self.types));
        if const_pred == Some(false) {
            self.emit_branch_or_trap(MirOperand::Constant(MirConstant::Bool(false)), fail_block, span);
            return Some(());
        }
        let mut inner_places = Vec::with_capacity(domain.axes.len());
        for axis in &domain.axes {
            let mut inner_place = place.clone();
            inner_place
                .projections
                .push(MirProjection::Field(axis.name));
            self.emit_axis_domain_check_at_depth(axis, &inner_place, fail_block, span, depth + 1)?;
            inner_places.push(inner_place);
        }
        if const_pred != Some(true) {
            let pred_ok = self.lower_space_predicate_bool(&domain.predicate, domain, &inner_places, span)?;
            self.emit_branch_or_trap(pred_ok, fail_block, span);
        }
        Some(())
    }

    fn emit_axis_domain_check(
        &mut self,
        axis: &SpaceAxisSpec,
        coord_place: &MirPlace,
        trap_block: &mut Option<MirBlockId>,
        span: Span,
    ) -> Option<()> {
        self.emit_axis_domain_check_at_depth(axis, coord_place, trap_block, span, 0)
    }

    pub(super) fn emit_axis_domain_check_at_depth(
        &mut self,
        axis: &SpaceAxisSpec,
        coord_place: &MirPlace,
        trap_block: &mut Option<MirBlockId>,
        span: Span,
        depth: usize,
    ) -> Option<()> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let coord_op = MirOperand::Place(coord_place.clone());
        match &axis.domain {
            SpaceAxisDomain::Values(values) => {
                if values.is_empty() {
                    self.emit_branch_or_trap(MirOperand::Constant(MirConstant::Bool(false)), trap_block, span);
                    return Some(());
                }
                let ok_block = self.fresh_block(span);
                let trap = *trap_block.get_or_insert_with(|| self.fresh_block(span));
                for (i, val) in values.iter().enumerate() {
                    let elem_op = self.space_axis_value_operand(val, axis.ty, span)?;
                    let eq = self.binary_temp(MirBinOp::Eq, coord_op.clone(), elem_op, bool_ty, span);
                    let next_block = if i + 1 < values.len() {
                        self.fresh_block(span)
                    } else {
                        trap
                    };
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: eq, then_block: ok_block, else_block: next_block },
                        span,
                    );
                    if i + 1 < values.len() {
                        self.switch_to(next_block);
                    }
                }
                self.switch_to(ok_block);
                Some(())
            }
            SpaceAxisDomain::IntRange { start, end, inclusive, step } => {
                if *step == 0 {
                    self.emit_branch_or_trap(MirOperand::Constant(MirConstant::Bool(false)), trap_block, span);
                    return Some(());
                }
                let lo = self.space_axis_value_operand(start, axis.ty, span)?;
                let hi = self.space_axis_value_operand(end, axis.ty, span)?;
                let ge_lo = self.binary_temp(MirBinOp::GtEq, coord_op.clone(), lo.clone(), bool_ty, span);
                self.emit_branch_or_trap(ge_lo, trap_block, span);

                let upper_op = if *inclusive { MirBinOp::LtEq } else { MirBinOp::Lt };
                let upper_ok = self.binary_temp(upper_op, coord_op.clone(), hi, bool_ty, span);
                self.emit_branch_or_trap(upper_ok, trap_block, span);

                if *step > 1 {
                    let (diff_coord, diff_lo, diff_ty) =
                        if self.is_unsigned_space_int_type(axis.ty) || self.is_i64_space_int_type(axis.ty) {
                            (coord_op, lo, MirType::semantic(axis.ty))
                        } else {
                            let int_ty = self.types.primitive(Primitive::Int);
                            let int_mir = MirType::semantic(int_ty);
                            let c_wide = self.convert_space_operand(coord_op, axis.ty, int_mir, span)?;
                            let lo_wide = self.convert_space_operand(lo, axis.ty, int_mir, span)?;
                            (c_wide, lo_wide, int_mir)
                        };
                    let diff = self.binary_temp(MirBinOp::Sub, diff_coord, diff_lo, diff_ty, span);
                    let step_op = self.space_axis_int_constant(i128::from(*step), diff_ty.semantic_id(), span)?;
                    let rem = self.binary_temp(MirBinOp::Mod, diff, step_op, diff_ty, span);
                    let zero = self.space_axis_int_constant(0, diff_ty.semantic_id(), span)?;
                    let aligned = self.binary_temp(MirBinOp::Eq, rem, zero, bool_ty, span);
                    self.emit_branch_or_trap(aligned, trap_block, span);
                }
                Some(())
            }
            SpaceAxisDomain::Space(source_ref) => {
                if depth >= MAX_NESTED_SPACE_DEPTH {
                    self.errors
                        .push(MirError::not_yet(span, "nested point axis depth limit"));
                    return None;
                }
                if let SpaceRef::Named(def) = source_ref
                    && self.types.space_mapping(*def).is_some()
                {
                    self.errors
                        .push(MirError::not_yet(span, "mapping coordinate axis membership check"));
                    return None;
                }
                let inner_domain = match self.types.resolve_space_ref_domain_readonly(source_ref) {
                    Ok(Some(spec)) => spec,
                    _ => {
                        self.errors
                            .push(MirError::not_yet(span, "nested point axis domain membership check"));
                        return None;
                    }
                };
                self.emit_space_membership_check(&inner_domain, coord_place, trap_block, span, depth + 1)
            }
        }
    }

    pub(super) fn is_unsigned_space_int_type(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Unsigned) | Type::Bits(_) => return true,
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w)
                | Type::RangedInt { width: w, .. }
                | Type::WitnessRangedInt { width: w, .. } => return w.is_unsigned_int(),
                _ => return false,
            }
        }
    }

    pub(super) fn is_i64_space_int_type(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Int | Primitive::Signed)
                | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64) => {
                    return true;
                }
                _ => return false,
            }
        }
    }

    pub(super) fn is_float_space_type(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(..)
                | Type::RangedFloat { .. } => return true,
                _ => return false,
            }
        }
    }

    fn space_int_width_info(&self, mut ty: TypeId) -> Option<(bool, u16)> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Unsigned) => return Some((true, 64)),
                Type::Primitive(Primitive::Int | Primitive::Signed) => return Some((false, 64)),
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w)
                | Type::RangedInt { width: w, .. }
                | Type::WitnessRangedInt { width: w, .. } => {
                    return w.int_bit_width().map(|bits| (w.is_unsigned_int(), bits));
                }
                Type::Bits(bw) => return u16::try_from(bw.bits()).ok().map(|bits| (true, bits)),
                _ => return None,
            }
        }
    }

    pub(super) fn join_predicate_operand_type(&self, lhs_ty: TypeId, rhs_ty: TypeId) -> TypeId {
        if self.types.equals(lhs_ty, rhs_ty) {
            return lhs_ty;
        }
        if self.is_float_space_type(lhs_ty) || self.is_float_space_type(rhs_ty) {
            return self.types.primitive(Primitive::Float);
        }
        match (self.space_int_width_info(lhs_ty), self.space_int_width_info(rhs_ty)) {
            (Some((true, lw)), Some((true, rw))) => {
                if lw >= rw {
                    lhs_ty
                } else {
                    rhs_ty
                }
            }
            (Some(_), Some(_)) => self.types.primitive(Primitive::Int),
            _ => lhs_ty,
        }
    }

    pub(super) fn convert_space_operand(
        &mut self,
        operand: MirOperand,
        from_ty: TypeId,
        to_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let target_id = to_ty.semantic_id();
        if self.types.equals(from_ty, target_id) {
            return Some(operand);
        }
        match &operand {
            MirOperand::Constant(MirConstant::Float(_)) if self.is_float_space_type(target_id) => {
                return Some(operand);
            }
            MirOperand::Constant(MirConstant::Int(v)) => {
                if self.is_float_space_type(target_id) {
                    return Some(MirOperand::Constant(MirConstant::Float(*v as f64)));
                }
                return self.space_axis_int_constant(i128::from(*v), target_id, span);
            }
            MirOperand::Constant(MirConstant::UInt(v)) => {
                if self.is_float_space_type(target_id) {
                    return Some(MirOperand::Constant(MirConstant::Float(*v as f64)));
                }
                return self.space_axis_int_constant(i128::from(*v), target_id, span);
            }
            _ => {}
        }
        if self.is_float_space_type(from_ty) && self.is_float_space_type(target_id) {
            return Some(operand);
        }
        Some(self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(from_ty),
                target_ty: to_ty,
                params: Vec::new(),
                struct_defaults: Vec::new(),
                recovery: None,
                recovery_block: None,
            }),
            vec![operand],
            to_ty,
            span,
        ))
    }

    pub(super) fn lower_space_predicate_bool(
        &mut self,
        pred: &SpacePredicateExpr,
        domain: &SpaceDomainSpec,
        coord_places: &[MirPlace],
        span: Span,
    ) -> Option<MirOperand> {
        let bool_ty = self.types.primitive(Primitive::Bool);
        let (val, _) = self.lower_space_predicate_expr(pred, bool_ty, domain, coord_places, None, span)?;
        Some(val)
    }

    pub(super) fn lower_space_predicate_bool_virtual(
        &mut self,
        pred: &SpacePredicateExpr,
        domain: &SpaceDomainSpec,
        virtual_values: &[super::virtual_space_lane::VirtualAxisValue],
        span: Span,
    ) -> Option<MirOperand> {
        let bool_ty = self.types.primitive(Primitive::Bool);
        let (val, _) = self.lower_space_predicate_expr(pred, bool_ty, domain, &[], Some(virtual_values), span)?;
        Some(val)
    }

    pub(super) fn lower_space_predicate_expr(
        &mut self,
        expr: &SpacePredicateExpr,
        hint_ty: TypeId,
        domain: &SpaceDomainSpec,
        coord_places: &[MirPlace],
        virtual_values: Option<&[super::virtual_space_lane::VirtualAxisValue]>,
        span: Span,
    ) -> Option<(MirOperand, TypeId)> {
        let bool_ty = self.types.primitive(Primitive::Bool);
        let bool_mir = MirType::semantic(bool_ty);
        match expr {
            SpacePredicateExpr::Value(val) => {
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
            SpacePredicateExpr::Axis(order) => {
                let Some(axis) = domain.axes.get(*order as usize) else {
                    self.errors
                        .push(MirError::not_yet(span, "space predicate axis out of range"));
                    return None;
                };
                let place = if let Some(values) = virtual_values {
                    match values.get(*order as usize) {
                        Some(super::virtual_space_lane::VirtualAxisValue::Scalar { local }) => MirPlace::local(*local),
                        Some(super::virtual_space_lane::VirtualAxisValue::MappingOrdinal { .. }) => {
                            self.errors.push(MirError::not_yet(
                                span,
                                "virtual space predicate referencing mapping coordinate",
                            ));
                            return None;
                        }
                        Some(super::virtual_space_lane::VirtualAxisValue::Nested { .. }) | None => {
                            self.errors.push(MirError::not_yet(
                                span,
                                "virtual space predicate requires scalar axis coordinate",
                            ));
                            return None;
                        }
                    }
                } else {
                    coord_places[*order as usize].clone()
                };
                Some((MirOperand::Place(place), axis.ty))
            }
            SpacePredicateExpr::Projection { axis, steps, ty } => {
                if let Some(values) = virtual_values {
                    let local = super::virtual_space_lane::resolve_virtual_projection_local(
                        values,
                        domain,
                        *axis as usize,
                        steps,
                        &mut self.errors,
                        span,
                    )?;
                    return Some((MirOperand::Place(MirPlace::local(local)), *ty));
                }
                let Some(outer_axis) = domain.axes.get(*axis as usize) else {
                    self.errors
                        .push(MirError::not_yet(span, "space predicate axis out of range"));
                    return None;
                };
                let mut place = coord_places[*axis as usize].clone();
                let mut current_ty = outer_axis.ty;
                for step in steps {
                    match step {
                        SpacePredicateProjectionStep::Axis { order, name } => {
                            let Type::Point(space_ref) = self.normalized_type(current_ty).clone() else {
                                self.errors
                                    .push(MirError::not_yet(span, "nested point projection requires a point axis"));
                                return None;
                            };
                            let Ok(Some(inner_domain)) = self.types.resolve_space_ref_domain_readonly(&space_ref)
                            else {
                                self.errors.push(MirError::not_yet(
                                    span,
                                    "nested point projection missing inner space domain",
                                ));
                                return None;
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
                        SpacePredicateProjectionStep::Method { .. } => {
                            self.errors
                                .push(MirError::not_yet(span, "nested point method projection in space predicate"));
                            return None;
                        }
                    }
                }
                Some((MirOperand::Place(place), *ty))
            }
            SpacePredicateExpr::Unary { op, operand } => {
                let (val, val_ty) =
                    self.lower_space_predicate_expr(operand, hint_ty, domain, coord_places, virtual_values, span)?;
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
            SpacePredicateExpr::Binary { op, lhs, rhs } => match op {
                SpacePredicateBinOp::And => {
                    let out_local =
                        self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(false)), span);
                    let (lhs_val, _) =
                        self.lower_space_predicate_expr(lhs, bool_ty, domain, coord_places, virtual_values, span)?;
                    let rhs_block = self.fresh_block(span);
                    let join_block = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: lhs_val, then_block: rhs_block, else_block: join_block },
                        span,
                    );
                    self.switch_to(rhs_block);
                    let (rhs_val, _) =
                        self.lower_space_predicate_expr(rhs, bool_ty, domain, coord_places, virtual_values, span)?;
                    self.assign(MirPlace::local(out_local), rhs_val, bool_mir, span);
                    self.terminate_current(MirTerminatorKind::Goto(join_block), span);
                    self.switch_to(join_block);
                    Some((MirOperand::Place(MirPlace::local(out_local)), bool_ty))
                }
                SpacePredicateBinOp::Or => {
                    let out_local =
                        self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(true)), span);
                    let (lhs_val, _) =
                        self.lower_space_predicate_expr(lhs, bool_ty, domain, coord_places, virtual_values, span)?;
                    let rhs_block = self.fresh_block(span);
                    let join_block = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: lhs_val, then_block: join_block, else_block: rhs_block },
                        span,
                    );
                    self.switch_to(rhs_block);
                    let (rhs_val, _) =
                        self.lower_space_predicate_expr(rhs, bool_ty, domain, coord_places, virtual_values, span)?;
                    self.assign(MirPlace::local(out_local), rhs_val, bool_mir, span);
                    self.terminate_current(MirTerminatorKind::Goto(join_block), span);
                    self.switch_to(join_block);
                    Some((MirOperand::Place(MirPlace::local(out_local)), bool_ty))
                }
                SpacePredicateBinOp::TrueDiv => {
                    let child_hint = self.infer_predicate_operand_hint(lhs, rhs, domain);
                    let (lhs_val, lhs_ty) =
                        self.lower_space_predicate_expr(lhs, child_hint, domain, coord_places, virtual_values, span)?;
                    let rhs_hint = if self.infer_predicate_expr_type(lhs, domain).is_some() {
                        lhs_ty
                    } else {
                        child_hint
                    };
                    let (rhs_val, rhs_ty) =
                        self.lower_space_predicate_expr(rhs, rhs_hint, domain, coord_places, virtual_values, span)?;
                    let float_ty = self.types.primitive(Primitive::Float);
                    let float_mir = MirType::semantic(float_ty);
                    let lhs_f = self.convert_space_operand(lhs_val, lhs_ty, float_mir, span)?;
                    let rhs_f = self.convert_space_operand(rhs_val, rhs_ty, float_mir, span)?;
                    let res = self.binary_temp(MirBinOp::Div, lhs_f, rhs_f, float_mir, span);
                    Some((res, float_ty))
                }
                _ => {
                    let child_hint = self.infer_predicate_operand_hint(lhs, rhs, domain);
                    let (lhs_val, lhs_ty) =
                        self.lower_space_predicate_expr(lhs, child_hint, domain, coord_places, virtual_values, span)?;
                    let rhs_hint = if self.infer_predicate_expr_type(lhs, domain).is_some() {
                        lhs_ty
                    } else {
                        child_hint
                    };
                    let (rhs_val, rhs_ty) =
                        self.lower_space_predicate_expr(rhs, rhs_hint, domain, coord_places, virtual_values, span)?;
                    let op_ty = self.join_predicate_operand_type(lhs_ty, rhs_ty);
                    let op_mir = MirType::semantic(op_ty);
                    let lhs_val = self.convert_space_operand(lhs_val, lhs_ty, op_mir, span)?;
                    let rhs_val = self.convert_space_operand(rhs_val, rhs_ty, op_mir, span)?;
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
                    let res = self.binary_temp(mir_op, lhs_val, rhs_val, MirType::semantic(res_ty), span);
                    Some((res, res_ty))
                }
            },
            SpacePredicateExpr::InRange { value, start, end, inclusive, step, negated } => {
                let int_ty = self.types.primitive(Primitive::Int);
                let hint = self
                    .infer_predicate_expr_type(value, domain)
                    .unwrap_or(int_ty);
                let (val, val_ty) =
                    self.lower_space_predicate_expr(value, hint, domain, coord_places, virtual_values, span)?;
                let (lo, _) =
                    self.lower_space_predicate_expr(start, val_ty, domain, coord_places, virtual_values, span)?;
                let (hi, _) =
                    self.lower_space_predicate_expr(end, val_ty, domain, coord_places, virtual_values, span)?;
                let out_local =
                    self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(*negated)), span);
                if *step == 0 {
                    return Some((MirOperand::Place(MirPlace::local(out_local)), bool_ty));
                }
                let upper_check = self.fresh_block(span);
                let join_block = self.fresh_block(span);
                let ge_lo = self.binary_temp(MirBinOp::GtEq, val.clone(), lo.clone(), bool_mir, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: ge_lo, then_block: upper_check, else_block: join_block },
                    span,
                );
                self.switch_to(upper_check);
                let cmp = if *inclusive { MirBinOp::LtEq } else { MirBinOp::Lt };
                let upper_ok = self.binary_temp(cmp, val.clone(), hi, bool_mir, span);
                if *step > 1 {
                    let step_check = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch {
                            condition: upper_ok,
                            then_block: step_check,
                            else_block: join_block,
                        },
                        span,
                    );
                    self.switch_to(step_check);
                    let (v_w, lo_w, diff_ty) =
                        if self.is_unsigned_space_int_type(val_ty) || self.is_i64_space_int_type(val_ty) {
                            (val, lo, val_ty)
                        } else {
                            let int_mir = MirType::semantic(int_ty);
                            let v_w = self.convert_space_operand(val, val_ty, int_mir, span)?;
                            let lo_w = self.convert_space_operand(lo, val_ty, int_mir, span)?;
                            (v_w, lo_w, int_ty)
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
                    self.assign(MirPlace::local(out_local), final_val, bool_mir, span);
                    self.terminate_current(MirTerminatorKind::Goto(join_block), span);
                } else {
                    let final_val = if *negated {
                        self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: upper_ok }, bool_mir, span)
                    } else {
                        upper_ok
                    };
                    self.assign(MirPlace::local(out_local), final_val, bool_mir, span);
                    self.terminate_current(MirTerminatorKind::Goto(join_block), span);
                }
                self.switch_to(join_block);
                Some((MirOperand::Place(MirPlace::local(out_local)), bool_ty))
            }
            SpacePredicateExpr::InList { value, elements, negated } => {
                let int_ty = self.types.primitive(Primitive::Int);
                let hint = self
                    .infer_predicate_expr_type(value, domain)
                    .unwrap_or(int_ty);
                let (candidate, cand_ty) =
                    self.lower_space_predicate_expr(value, hint, domain, coord_places, virtual_values, span)?;
                let out_local =
                    self.alloc_point_coord_local(bool_mir, MirOperand::Constant(MirConstant::Bool(*negated)), span);
                if elements.is_empty() {
                    return Some((MirOperand::Place(MirPlace::local(out_local)), bool_ty));
                }
                let matched_block = self.fresh_block(span);
                let join_block = self.fresh_block(span);
                for (i, elem) in elements.iter().enumerate() {
                    let (elem_val, _) =
                        self.lower_space_predicate_expr(elem, cand_ty, domain, coord_places, virtual_values, span)?;
                    let eq = self.binary_temp(MirBinOp::Eq, candidate.clone(), elem_val, bool_mir, span);
                    let next_block = if i + 1 < elements.len() {
                        self.fresh_block(span)
                    } else {
                        join_block
                    };
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: eq, then_block: matched_block, else_block: next_block },
                        span,
                    );
                    if i + 1 < elements.len() {
                        self.switch_to(next_block);
                    }
                }
                self.switch_to(matched_block);
                self.assign(
                    MirPlace::local(out_local),
                    MirOperand::Constant(MirConstant::Bool(!*negated)),
                    bool_mir,
                    span,
                );
                self.terminate_current(MirTerminatorKind::Goto(join_block), span);
                self.switch_to(join_block);
                Some((MirOperand::Place(MirPlace::local(out_local)), bool_ty))
            }
        }
    }

    pub(super) fn infer_predicate_expr_type(
        &self,
        expr: &SpacePredicateExpr,
        domain: &SpaceDomainSpec,
    ) -> Option<TypeId> {
        match expr {
            SpacePredicateExpr::Axis(order) => domain.axes.get(*order as usize).map(|a| a.ty),
            SpacePredicateExpr::Projection { ty, .. } => Some(*ty),
            SpacePredicateExpr::Value(SpaceAxisValue::SizeExpr(_)) => Some(self.types.primitive(Primitive::Unsigned)),
            SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(_)) => Some(self.types.primitive(Primitive::Float)),
            SpacePredicateExpr::Value(SpaceAxisValue::Bool(_)) => Some(self.types.primitive(Primitive::Bool)),
            SpacePredicateExpr::Value(SpaceAxisValue::Text(_)) => Some(self.types.primitive(Primitive::String)),
            SpacePredicateExpr::Value(_) => None,
            SpacePredicateExpr::Unary { op: SpacePredicateUnOp::Not, .. }
            | SpacePredicateExpr::InRange { .. }
            | SpacePredicateExpr::InList { .. } => Some(self.types.primitive(Primitive::Bool)),
            SpacePredicateExpr::Unary { operand, .. } => self.infer_predicate_expr_type(operand, domain),
            SpacePredicateExpr::Binary { op: SpacePredicateBinOp::TrueDiv, .. } => {
                Some(self.types.primitive(Primitive::Float))
            }
            SpacePredicateExpr::Binary {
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
            SpacePredicateExpr::Binary { lhs, rhs, .. } => {
                match (
                    self.infer_predicate_expr_type(lhs, domain),
                    self.infer_predicate_expr_type(rhs, domain),
                ) {
                    (Some(l), Some(r)) => Some(self.join_predicate_operand_type(l, r)),
                    (Some(t), None) | (None, Some(t)) => Some(t),
                    (None, None) => None,
                }
            }
        }
    }

    fn infer_predicate_operand_hint(
        &self,
        lhs: &SpacePredicateExpr,
        rhs: &SpacePredicateExpr,
        domain: &SpaceDomainSpec,
    ) -> TypeId {
        match (
            self.infer_predicate_expr_type(lhs, domain),
            self.infer_predicate_expr_type(rhs, domain),
        ) {
            (Some(l), Some(r)) => self.join_predicate_operand_type(l, r),
            (Some(t), None) | (None, Some(t)) => t,
            (None, None) => self.types.primitive(Primitive::Int),
        }
    }

    pub(super) fn space_axis_int_constant(&mut self, value: i128, target_ty: TypeId, span: Span) -> Option<MirOperand> {
        if self.literal_ty_is_unsigned(Some(target_ty)) {
            if let Ok(u) = u64::try_from(value) {
                return Some(MirOperand::Constant(MirConstant::UInt(u)));
            }
        }
        if let Ok(i) = i64::try_from(value) {
            return Some(MirOperand::Constant(MirConstant::Int(i)));
        }
        if let Ok(u) = u64::try_from(value) {
            return Some(MirOperand::Constant(MirConstant::UInt(u)));
        }
        self.errors
            .push(MirError::not_yet(span, "space axis integer constant out of 64-bit range"));
        None
    }

    pub(super) fn space_axis_value_operand(
        &mut self,
        val: &SpaceAxisValue,
        target_ty: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        match val {
            SpaceAxisValue::Int(v) => self.space_axis_int_constant(*v, target_ty, span),
            SpaceAxisValue::SizeExpr(idx) => match evaluate_index_dimension(*idx, self.types) {
                Ok(Some(concrete)) => self.space_axis_int_constant(i128::from(concrete), target_ty, span),
                Ok(None) => {
                    let mut seen = handroll::FxHashSet::default();
                    if let Some(operand) = self.try_lower_runtime_index_operand(*idx, target_ty, span, &mut seen) {
                        return Some(operand);
                    }
                    if self.is_device_lowering()
                        && let radix_types::IndexExpr::Param(name) = self.types.get_index(*idx)
                    {
                        let name = *name;
                        let target = MirType::semantic(target_ty);
                        return self.product_size_extent(name, target, span);
                    }
                    self.errors
                        .push(MirError::not_yet(span, "symbolic size expression in point domain"));
                    None
                }
                Err(_) => {
                    self.errors
                        .push(MirError::not_yet(span, "invalid size expression in point domain"));
                    None
                }
            },
            SpaceAxisValue::FloatBits(bits) => Some(MirOperand::Constant(MirConstant::Float(f64::from_bits(*bits)))),
            SpaceAxisValue::Bool(b) => Some(MirOperand::Constant(MirConstant::Bool(*b))),
            SpaceAxisValue::Text(sym) => Some(MirOperand::Constant(MirConstant::String(*sym))),
            SpaceAxisValue::EnumVariant(def_id) => Some(self.construct_temp(
                MirAggregateKind::EnumVariant(*def_id),
                MirAggregateFields::Ordered(Vec::new()),
                MirType::semantic(target_ty),
                span,
            )),
            SpaceAxisValue::Nil => Some(MirOperand::Constant(MirConstant::Nil)),
            SpaceAxisValue::Point(_) => {
                self.errors
                    .push(MirError::not_yet(span, "structured point coordinate value"));
                None
            }
        }
    }

    fn try_lower_runtime_index_operand(
        &mut self,
        idx: radix_types::IndexId,
        target_ty: TypeId,
        span: Span,
        seen: &mut handroll::FxHashSet<radix_types::IndexId>,
    ) -> Option<MirOperand> {
        if let Ok(Some(concrete)) = evaluate_index_dimension(idx, self.types) {
            return self.space_axis_int_constant(i128::from(concrete), target_ty, span);
        }
        if !seen.insert(idx) {
            return None;
        }
        let target_mir = MirType::semantic(target_ty);
        let result = match self.types.get_index(idx).clone() {
            radix_types::IndexExpr::Literal(v) => self.space_axis_int_constant(i128::from(v), target_ty, span),
            radix_types::IndexExpr::Param(sym) => {
                let source = self.size_param_source(sym)?;
                self.try_lower_runtime_index_operand(source, target_ty, span, seen)
            }
            radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(def_id)) => {
                let op = self.runtime_shape_binding_operand(def_id)?;
                let from_ty = self
                    .bindings
                    .get(&def_id)
                    .map(|binding| binding.ty.semantic_id())
                    .or_else(|| self.operand_semantic_ty(&op))?;
                self.convert_space_operand(op, from_ty, target_mir, span)
            }
            radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter { parameter }) => {
                // Hidden size carriers already include the receiver in their MIR ordinal.
                let mir_ordinal = if self
                    .signature
                    .hidden_size_start
                    .is_some_and(|start| parameter >= start)
                {
                    parameter
                } else {
                    parameter.checked_add(self.signature.formal_parameter_offset)?
                };
                let ordinal = usize::try_from(mir_ordinal).ok()?;
                let param = self.storage.params.get(ordinal)?;
                let op = MirOperand::Place(MirPlace::local(param.local));
                self.convert_space_operand(op, param.ty.semantic_id(), target_mir, span)
            }
            radix_types::IndexExpr::Affine { base, offset } => {
                let base_op = self.try_lower_runtime_index_operand(base, target_ty, span, seen)?;
                let abs_offset = i128::try_from(offset.unsigned_abs()).ok()?;
                let delta = self.space_axis_int_constant(abs_offset, target_ty, span)?;
                let bin_op = if offset >= 0 { MirBinOp::Add } else { MirBinOp::Sub };
                Some(self.binary_temp(bin_op, base_op, delta, target_mir, span))
            }
            radix_types::IndexExpr::Divide { numerator, divisor } if divisor != 0 => {
                let num_op = self.try_lower_runtime_index_operand(numerator, target_ty, span, seen)?;
                let div_op = self.space_axis_int_constant(i128::from(divisor), target_ty, span)?;
                Some(self.binary_temp(MirBinOp::Div, num_op, div_op, target_mir, span))
            }
            radix_types::IndexExpr::Scale { base, factor } => {
                let base_op = self.try_lower_runtime_index_operand(base, target_ty, span, seen)?;
                let mul_op = self.space_axis_int_constant(i128::from(factor), target_ty, span)?;
                Some(self.binary_temp(MirBinOp::Mul, base_op, mul_op, target_mir, span))
            }
            radix_types::IndexExpr::Add { lhs, rhs } => {
                let l = self.try_lower_runtime_index_operand(lhs, target_ty, span, seen)?;
                let r = self.try_lower_runtime_index_operand(rhs, target_ty, span, seen)?;
                Some(self.binary_temp(MirBinOp::Add, l, r, target_mir, span))
            }
            radix_types::IndexExpr::Subtract { lhs, rhs } => {
                let l = self.try_lower_runtime_index_operand(lhs, target_ty, span, seen)?;
                let r = self.try_lower_runtime_index_operand(rhs, target_ty, span, seen)?;
                Some(self.binary_temp(MirBinOp::Sub, l, r, target_mir, span))
            }
            _ => None,
        };
        seen.remove(&idx);
        result
    }

    fn operand_semantic_ty(&self, op: &MirOperand) -> Option<TypeId> {
        match op {
            MirOperand::Place(place) => {
                let local_id = match place.base {
                    super::MirPlaceBase::Local(id) => id,
                    super::MirPlaceBase::Temp(id) => {
                        return self
                            .temps
                            .get(usize::try_from(id.0).ok()?)
                            .map(|t| t.ty.semantic_id());
                    }
                };
                if !place.projections.is_empty() {
                    return None;
                }
                self.storage
                    .locals
                    .iter()
                    .find(|l| l.id == local_id)
                    .map(|l| l.ty.semantic_id())
            }
            MirOperand::Temp(id) => self
                .temps
                .get(usize::try_from(id.0).ok()?)
                .map(|t| t.ty.semantic_id()),
            MirOperand::Constant(_) | MirOperand::Value(_) => None,
        }
    }

    fn extract_mir_const_axis_value(&self, mut expr: &HirExpression, axis_ty: TypeId) -> Option<SpaceAxisValue> {
        loop {
            match &expr.kind {
                HirExpressionKind::Conversion { implicit: Some(_), source, .. } => expr = source,
                HirExpressionKind::Widen { operand, .. } => expr = operand,
                _ => break,
            }
        }
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. }) => {
                i128::try_from(*v).ok().map(SpaceAxisValue::Int)
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
                HirExpressionKind::Literal(HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. }) => {
                    i128::try_from(*v)
                        .ok()
                        .and_then(|x| x.checked_neg())
                        .map(SpaceAxisValue::Int)
                }
                HirExpressionKind::Literal(HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. })
                    if v.is_finite() =>
                {
                    Some(SpaceAxisValue::FloatBits(SpaceAxisValue::canonical_f64_bits(-*v)))
                }
                _ => None,
            },
            HirExpressionKind::Literal(HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. })
                if v.is_finite() =>
            {
                Some(SpaceAxisValue::FloatBits(SpaceAxisValue::canonical_f64_bits(*v)))
            }
            HirExpressionKind::Literal(HirLiteral::Bool(b)) => Some(SpaceAxisValue::Bool(*b)),
            HirExpressionKind::Literal(HirLiteral::String(sym) | HirLiteral::Ascii(sym)) => {
                Some(SpaceAxisValue::Text(*sym))
            }
            HirExpressionKind::Literal(HirLiteral::Nil) => Some(SpaceAxisValue::Nil),
            HirExpressionKind::Path(def_id)
                if self
                    .context
                    .frozen
                    .enums
                    .variant_parents
                    .contains_key(def_id) =>
            {
                let _ = axis_ty;
                Some(SpaceAxisValue::EnumVariant(*def_id))
            }
            _ => None,
        }
    }
}

fn all_space_ref_refinements_recorded(types: &TypeTable, space: &SpaceRef) -> bool {
    match space {
        SpaceRef::Named(_) => true,
        SpaceRef::Specialize { base, .. } | SpaceRef::Apply { base, .. } => {
            all_space_ref_refinements_recorded(types, base)
        }
        SpaceRef::Refine { base, span } => {
            types.space_refinement(*span).is_some() && all_space_ref_refinements_recorded(types, base)
        }
        SpaceRef::Mapping { domain: left, codomain: right }
        | SpaceRef::Binder { domain: left, body: right, .. }
        | SpaceRef::Binary { left, right, .. }
        | SpaceRef::Relation { left, right } => {
            all_space_ref_refinements_recorded(types, left) && all_space_ref_refinements_recorded(types, right)
        }
    }
}

fn collect_hir_space_refine_constraints<'a>(space: &'a HirSpaceExpr, out: &mut Vec<&'a [HirSpaceConstraint]>) {
    match &space.kind {
        HirSpaceExprKind::Named { .. } => {}
        HirSpaceExprKind::Paren(inner) => collect_hir_space_refine_constraints(inner, out),
        HirSpaceExprKind::Specialize { base, .. } | HirSpaceExprKind::Apply { base, .. } => {
            collect_hir_space_refine_constraints(base, out);
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            collect_hir_space_refine_constraints(base, out);
            out.push(constraints);
        }
        HirSpaceExprKind::Binder { domain, body, .. } => {
            collect_hir_space_refine_constraints(domain, out);
            collect_hir_space_refine_constraints(body, out);
        }
        HirSpaceExprKind::Binary { .. } | HirSpaceExprKind::Mapping { .. } | HirSpaceExprKind::Relation { .. } => {}
    }
}

#[cfg(test)]
#[path = "space_test.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "space_nested_test.rs"]
mod nested_tests;
