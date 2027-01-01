//! Addressable HIR expressions, bracket reads, and nullable access within one MIR function.
//!
//! The expression visitor in `expr.rs` delegates field/index reads and reference operations here;
//! assignment and method-call lowering also use these place builders. Callers supply analyzed HIR
//! and an open emission frontier. Local and captured `DefId`s, expression `TypeId`s, field symbols,
//! and proven-index `HirId`s must belong to the builder's matching bindings, type arena, interner,
//! and analysis tables; aliases must be acyclic. This module does not establish borrow legality,
//! infer nullability, or prove bounds. Assignment-target acceptance lives in `lower.rs`, union
//! dispatch in `union_dispatch.rs`, and collection-call construction in `runtime.rs`.
//!
//! Results are function-local `MirPlace`s or readable `MirOperand`s, not validated MIR on their
//! own. A place describes storage, not necessarily a write-through view of the source: rvalues,
//! narrowed payloads, and decoded tensor records may occupy fresh temporaries. Host tensor/matrix
//! coordinates use collection operations; tensor-view place coordinates use flat row-major
//! projections in both device and host-kernel MIR. Optional chains use the guarded option helper
//! in `lower.rs`. Record tensor targets and asserted method receivers can append deferred
//! write-back records; assignment lowering must flush the former, and method lowering must restore
//! or discard the latter after the call.
//!
//! These helpers mutate the builder's temporaries, statements, and sometimes control-flow blocks,
//! and append `MirError`s for unsupported cases or missing required metadata. `None` stops the
//! current lowering path; it does not roll back emitted MIR or always imply a new diagnostic.
//! A probe distinguishes an inapplicable specialization from one that failed after selection;
//! callers may fall back only in the former case. The enclosing lowerer in `lower.rs` collects
//! errors and validates the completed MIR before returning it to a consumer. No helper here reads
//! files, launches processes, renders diagnostics, or executes the runtime operations it emits.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

/// One axis of a kernel tensor range slice.
#[derive(Debug, Clone)]
pub(super) enum SliceAxis {
    /// An `a ‥ b step s` slot: the outer coordinate `k` maps to `a + k*s`.
    Kept { start: i64, step: i64 },
    /// An integer slot: the axis is dropped and contributes this coordinate.
    Dropped(MirOperand),
}

/// The base tensor and per-axis composition of one kernel range slice.
///
/// A slice binding has no storage of its own; every access through it composes
/// into `base`'s row-major linear index. `extents` stay the base's own extents.
#[derive(Debug, Clone)]
pub(super) struct DeviceSliceView {
    pub(super) base: MirPlace,
    pub(super) base_ty: MirType,
    pub(super) extents: Vec<Option<i64>>,
    pub(super) axes: Vec<SliceAxis>,
}

impl FunctionBuilder<'_> {
    /// Recognize only the contiguous tensor-window forms, not slot or range slices.
    pub(super) fn is_tensor_window(&self, expr: &HirExpression) -> bool {
        let is_tensor = |ty: Option<TypeId>| {
            ty.is_some_and(|ty| matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Tensor(..)))
        };
        match &expr.kind {
            HirExpressionKind::Index(object, index) => {
                is_tensor(object.ty)
                    && is_tensor(expr.ty)
                    && !matches!(index.kind, HirExpressionKind::Range { .. } | HirExpressionKind::Array(..))
                    && !index.ty.is_some_and(|ty| {
                        matches!(
                            self.normalized_type(self.types.peel_access_marker(ty).1),
                            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Range(..)
                        )
                    })
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) if is_tensor(receiver.ty) => {
                let Some(name) = self.resolve_method_name(*method) else {
                    return false;
                };
                let Some(ty) = receiver.ty else {
                    return false;
                };
                let payload = self.types.get(self.method_receiver_payload_id(ty));
                radix_intrinsics::lookup_method_for_type(payload, name, args.len()).is_some_and(|entry| {
                    matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::TensorSliceView)
                        || (radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                            == Some(radix_intrinsics::IntrinsicId::View)
                            && args.is_empty())
                })
            }
            _ => false,
        }
    }

    pub(super) fn refuse_tensor_window(&mut self, span: Span, destination: bool) {
        let error = if self.device.role == Some(MirDeviceRole::Kernel) || self.is_device_lowering() {
            MirError::unsupported(span, "kernel tensor slice used as a value")
        } else if destination {
            MirError::not_yet(span, "tensor slice window as a copy into target")
        } else {
            MirError::not_yet(span, "tensor slice window used as a value")
        };
        self.errors.push(error);
    }

    /// Literal extents of a tensor type, or `None` when it is not a tensor or an axis is
    /// not a literal.
    fn tensor_literal_extents(&self, ty: Option<TypeId>) -> Option<Vec<i64>> {
        let Type::Tensor(_, shape) = self.normalized_type(self.types.peel_access_marker(ty?).1) else {
            return None;
        };
        match self.types.get_index(*shape) {
            IndexExpr::Literal(extent) => Some(vec![i64::try_from(*extent).ok()?]),
            IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| match self.types.get_index(*dim) {
                    IndexExpr::Literal(extent) => i64::try_from(*extent).ok(),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    /// Match a kernel-only direct rank-1 contiguous `base.slice<size N>(off)`
    /// window with `N ∈ {2, 3, 4}` for zero-copy vector load/store lowering.
    pub(super) fn direct_kernel_slice_vector_parts<'a>(
        &self,
        expr: &'a HirExpression,
    ) -> Option<(&'a HirExpression, &'a HirExpression, u8)> {
        if !(self.device.role == Some(MirDeviceRole::Kernel) || self.is_device_lowering()) {
            return None;
        }
        let HirExpressionKind::MethodCall(base, method, generic_args, args, _) = &expr.kind else {
            return None;
        };
        if args.len() != 1 || generic_args.len() != 1 {
            return None;
        }
        let HirExpressionKind::Path(def_id) = &base.kind else {
            return None;
        };
        if self.device.slice_views.contains_key(def_id) {
            return None;
        }
        let base_ty = base.ty?;
        let base_payload = self.types.peel_access_marker(base_ty).1;
        let Type::Tensor(base_elem, base_shape) = self.normalized_type(base_payload) else {
            return None;
        };
        let rank_one = match self.types.get_index(*base_shape) {
            IndexExpr::Tuple(dims) => dims.len() == 1,
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Divide { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Scale { .. } => true,
            IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
        };
        if !rank_one {
            return None;
        }
        let name = self.resolve_method_name(*method)?;
        let entry = radix_intrinsics::lookup_method_for_type(
            self.types.get(self.method_receiver_payload_id(base_ty)),
            name,
            args.len(),
        )?;
        if !matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::TensorSliceView) {
            return None;
        }
        let res_payload = self.types.peel_access_marker(expr.ty?).1;
        let Type::Tensor(res_elem, _) = self.normalized_type(res_payload) else {
            return None;
        };
        if !self.types.equals(*base_elem, *res_elem) {
            return None;
        }
        let extents = self.tensor_literal_extents(expr.ty)?;
        let [extent] = extents.as_slice() else {
            return None;
        };
        let extent = u8::try_from(*extent).ok()?;
        matches!(extent, 2 | 3 | 4).then_some((base.as_ref(), &args[0].expr, extent))
    }

    /// Lower `window ⇇ value` for a contiguous host window as the fused
    /// `TensorSliceView(base, leading index, leading extent, value)` call.
    ///
    /// A bracket window `base[i]` spans one leading row at `i`; a sized `slice<size N>(off)`
    /// spans `N` leading rows at `off` (zero when the result's leading axis is not literal);
    /// a zero-argument `view` spans the whole base from index 0, so its leading extent is the
    /// base's literal leading axis, or zero when that axis is not literal (the runtime then
    /// bounds the source by the base's length alone). The base, the index and the value are
    /// evaluated in that order, once each. Kernel bodies keep the window refusal except for
    /// an admitted direct rank-1 `slice<size N>(off) ⇇ vector<T, [N]>` bridge (`N ∈ {2, 3, 4}`).
    pub(super) fn lower_tensor_window_copy_into(
        &mut self,
        target: &HirExpression,
        value: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.device.role == Some(MirDeviceRole::Kernel) || self.is_device_lowering() {
            if let Some((base, offset_expr, extent)) = self.direct_kernel_slice_vector_parts(target)
                && let Some(val_ty) = value.ty
                && let Type::Vector(vec_elem, vec_width) = self
                    .normalized_type(self.types.peel_access_marker(val_ty).1)
                    .clone()
                && radix_semantic_core::literal_vector_width(vec_width, self.types) == Some(extent)
                && let Some(target_ty) = target.ty
                && let Type::Tensor(base_elem, _) = self
                    .normalized_type(self.types.peel_access_marker(target_ty).1)
                    .clone()
                && self.types.equals(base_elem, vec_elem)
            {
                let base_operand = self.lower_expr_value(base)?;
                let offset_operand = self.lower_expr_value(offset_expr)?;
                let value_operand = self.lower_expr_value(value)?;
                let vacuum = self.expr_ty(expr)?;
                return Some(self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSliceVectorStore),
                    vec![
                        base_operand,
                        offset_operand,
                        MirOperand::Constant(MirConstant::Int(i64::from(extent))),
                        value_operand,
                    ],
                    vacuum,
                    expr.span,
                ));
            }
            self.refuse_tensor_window(target.span, true);
            return None;
        }
        let (base, index, leading_extent) = match &target.kind {
            HirExpressionKind::Index(base, index) => (base, Some(index.as_ref()), 1_i64),
            HirExpressionKind::MethodCall(base, _, _, args, _) if args.len() == 1 => {
                let extent = self
                    .tensor_literal_extents(target.ty)
                    .and_then(|extents| extents.first().copied())
                    .unwrap_or(0);
                (base, Some(&args[0].expr), extent)
            }
            HirExpressionKind::MethodCall(base, ..) => {
                let extent = self
                    .tensor_literal_extents(base.ty)
                    .and_then(|extents| extents.first().copied())
                    .unwrap_or(0);
                (base, None, extent)
            }
            _ => {
                self.refuse_tensor_window(target.span, true);
                return None;
            }
        };
        let base_operand = self.lower_expr_value(base)?;
        let index_operand = match index {
            Some(index) => self.lower_expr_value(index)?,
            None => MirOperand::Constant(MirConstant::Int(0)),
        };
        let value_operand = self.lower_expr_value(value)?;
        let vacuum = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSliceView),
            vec![
                base_operand,
                index_operand,
                MirOperand::Constant(MirConstant::Int(leading_extent)),
                value_operand,
            ],
            vacuum,
            expr.span,
        ))
    }

    /// Lower a field read, preserving a projected place for ordinary record fields.
    ///
    /// `name` uses the builder's interner and `expr` is the complete access, supplying its result
    /// type and span when union dispatch needs them. String-backed handler-message access is an
    /// identity read; nominal unions dispatch through `lower_union_field_read` before ordinary
    /// projection. The field projection itself emits no load: consumers read the returned place
    /// later. Neither this path nor the handler-message shortcut checks field writability.
    ///
    /// # Errors
    ///
    /// Returns `None` if receiver, union dispatch, or place lowering fails, retaining builder
    /// errors and any statements already emitted. Field validity is left to analyzed HIR and MIR
    /// validation.
    pub(super) fn lower_field(
        &mut self,
        object: &HirExpression,
        name: radix_lexer::Symbol,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let HirExpressionKind::Path(binding) = object.kind
            && let Some(local) = self.device.lane_point_fields.get(&(binding, name))
        {
            return Some(MirOperand::Place(MirPlace::local(*local)));
        }
        if !self.device.lane_point_nested_fields.is_empty() {
            let mut path = vec![name];
            let mut cursor = object;
            while let HirExpressionKind::Field(inner, field) = &cursor.kind {
                path.push(*field);
                cursor = inner;
            }
            if let HirExpressionKind::Path(binding) = cursor.kind {
                path.reverse();
                if let Some(local) = self.device.lane_point_nested_fields.get(&(binding, path)) {
                    return Some(MirOperand::Place(MirPlace::local(*local)));
                }
            }
        }
        if let Some(lanes) = self.vector_coordinate_lanes(object.ty, name) {
            let place = self.lower_projectable_place(object)?;
            let ty = self.expr_ty(expr)?;
            return self.lower_vector_coordinates(place, &lanes, ty, expr.span);
        }
        if self.is_handler_error_nuntius_projection(object, name) {
            let value = self.lower_expr_value(object)?;
            // An `ignotum` receiver keeps its dynamic carrier in storage, while the checked
            // access is `textus`: give the identity read the analyzed result type so value
            // boundaries see the pinned type instead of the unknown sink.
            let ty = self.expr_ty(expr)?;
            let object_is_ignotum = object.ty.is_some_and(|object_ty| {
                matches!(self.normalized_type(object_ty), Type::Primitive(Primitive::Unknown))
            });
            if object_is_ignotum
                && !matches!(self.normalized_type(ty.semantic_id()), Type::Primitive(Primitive::Unknown))
            {
                return Some(self.assign_temp(MirValueKind::Operand(value), ty, expr.span));
            }
            return Some(value);
        }
        if let Some(result) = self.lower_union_field_read(object, name, expr) {
            return result.ok();
        }
        let mut place = if matches!(object.kind, HirExpressionKind::Index(..))
            && object
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Point(_)))
        {
            let ty = self.expr_ty(object)?;
            let value = self.lower_expr_value(object)?;
            self.assign_temp_place(MirValueKind::Operand(value), ty, object.span)
        } else {
            self.lower_projectable_place(object)?
        };
        place
            .projections
            .push(self.lower_field_projection(object.ty, name));
        Some(MirOperand::Place(place))
    }

    fn vector_coordinate_lanes(&self, ty: Option<TypeId>, name: radix_lexer::Symbol) -> Option<Vec<u8>> {
        let ty = self.types.peel_access_marker(ty?).1;
        let Type::Vector(_, width) = self.normalized_type(ty) else {
            return None;
        };
        let width = radix_semantic_core::literal_vector_width(*width, self.types)?;
        if !(1..=4).contains(&width) {
            return None;
        }
        let spelling = self.context.interner?.resolve(name);
        if !(1..=4).contains(&spelling.len()) {
            return None;
        }
        spelling
            .bytes()
            .map(|c| match c {
                b'x' => Some(0),
                b'y' => Some(1),
                b'z' => Some(2),
                b'w' => Some(3),
                _ => None,
            })
            .collect()
    }

    fn lower_vector_coordinates(
        &mut self,
        place: MirPlace,
        lanes: &[u8],
        ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if let [lane] = lanes {
            let mut place = place;
            place.projections.push(MirProjection::VectorLane(*lane));
            return Some(MirOperand::Place(place));
        }
        let items = lanes
            .iter()
            .map(|lane| {
                let mut place = place.clone();
                place.projections.push(MirProjection::VectorLane(*lane));
                MirAggregateItem::Operand(MirOperand::Place(place))
            })
            .collect();
        Some(self.construct_temp(MirAggregateKind::Vector, MirAggregateFields::Ordered(items), ty, span))
    }

    /// Map `.re` / `.im` on `Type::Complex` to `MirProjection::ComplexPart`, and every other
    /// member access to `MirProjection::Field`.
    pub(in crate::lower) fn lower_field_projection(
        &self,
        object_ty: Option<TypeId>,
        name: radix_lexer::Symbol,
    ) -> MirProjection {
        if let Some(ty) = object_ty
            && self
                .types
                .complex_component(self.types.peel_access_marker(ty).1)
                .is_some()
            && let Some(interner) = self.context.interner
        {
            match interner.resolve(name) {
                "re" => return MirProjection::ComplexPart(radix_mir::MirComplexPart::Real),
                "im" => return MirProjection::ComplexPart(radix_mir::MirComplexPart::Imag),
                _ => {}
            }
        }
        MirProjection::Field(name)
    }

    /// Recognize `.nuntius` on alias-normalized `textus` or `ignotum` as an identity read.
    ///
    /// No handler-origin check is made here. Missing interner/type metadata returns `false` without
    /// a diagnostic, leaving the ordinary field path to handle the access.
    fn is_handler_error_nuntius_projection(&self, object: &HirExpression, field: radix_lexer::Symbol) -> bool {
        let Some(interner) = self.context.interner else {
            return false;
        };
        if interner.resolve(field) != radix_mir::HANDLER_MESSAGE_FIELD {
            return false;
        }
        let Some(ty) = object.ty else {
            return false;
        };
        matches!(
            self.normalized_type(ty),
            Type::Primitive(Primitive::String | Primitive::Unknown)
        )
    }

    /// Lower a bracket read using the receiver family and the complete access `expr`.
    ///
    /// Host coordinate receivers use tensor collection operations, list ranges use a window read,
    /// and register slices construct new aggregates. Other reads append an index projection to an
    /// addressable base. The ordinary projection path lowers the base before the index; device
    /// tensor coordinate lists may be linearized by `lower_index_projection`. A successful slice
    /// returns newly constructed storage or a collection-call result, not an assignment target.
    /// The complete access supplies the result type, source span, and identity for any index proof.
    ///
    /// # Errors
    ///
    /// Returns `None` on operand/type lowering failure or an unsupported slice. In particular,
    /// device coordinate-receiver ranges are diagnosed rather than emitted as scalar projections.
    /// Slice helpers diagnose malformed slots and nonconstant register coordinates.
    pub(super) fn lower_index(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if object
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
        {
            if self.is_dependent_sum_expr(object) {
                return self.lower_dependent_sum_lookup(object, index, expr);
            }
            if self.is_dependent_space_expr(object) {
                return self.lower_dependent_space_lookup(object, index, expr);
            }
            return self.lower_space_lookup(object, index, expr);
        }
        if object
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Field { .. }))
        {
            return self.lower_field_index_read(object, index, expr);
        }
        let object_is_coordinate = object
            .ty
            .is_some_and(|ty| radix_semantic_core::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty));
        // A composed slice can itself be indexed to produce a tensor window. Host
        // windows become views; kernel windows still fail before alias lowering.
        if self.is_tensor_window(expr) {
            if self.is_device_lowering() || self.device.role == Some(MirDeviceRole::Kernel) {
                self.refuse_tensor_window(expr.span, false);
                return None;
            }
            return self.lower_tensor_leading_window(object, index, expr);
        }
        // A kernel range slice is an alias, not a value: an access whose receiver is such a
        // binding or bracket (`row[[k]]`, `base[[i, a ‥ b]][[k]]`) composes into the base's
        // row-major linear index.
        if self.is_device_kernel_entry_lowering()
            && let HirExpressionKind::Path(def_id) = &object.kind
            && self.device.slice_views.contains_key(def_id)
        {
            let place = self.lower_device_slice_binding_place(*def_id, index, expr)?;
            return Some(MirOperand::Place(place));
        }
        if self.is_device_kernel_entry_lowering()
            && let Some((base, inner)) = self.device_range_bracket_receiver(object)
        {
            return self.lower_device_range_bracket(base, inner, index, expr);
        }
        // A slice on its own has no storage to read; the composed access above is its only form.
        if self.is_device_lowering() && object_is_coordinate && tensor_bracket_index_has_range(index) {
            self.errors
                .push(MirError::unsupported(index.span, "kernel tensor slice used as a value"));
            return None;
        }
        // Host coordinate brackets share the `TensorGet` runtime route with `accipe`. Tensor bases
        // cannot use ordinary `Index` projections in host MIR, so dispatch before building a place.
        if !self.is_device_lowering() && object_is_coordinate {
            // A bare range keeps its axis and uses the trapping slice operation, not a coordinate
            // read returning an optional element.
            if matches!(index.kind, HirExpressionKind::Range { .. }) {
                return self.lower_tensor_bracket_slice(object, index, expr);
            }
            // WHY: a slot list with a range slot (`g[[1, 0 ‥ 3]]`) retains and
            // drops axes per slot; an all-integer slot list stays a coordinate
            // read. A matrix is a register aggregate, not a tensor, so its
            // slice is built from cell reads rather than `TensorSliceNd`.
            if tensor_bracket_index_has_range(index) {
                let object_is_matrix = object.ty.is_some_and(|ty| {
                    matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Matrix(..))
                });
                if object_is_matrix {
                    return self.lower_matrix_bracket_slot_slice(object, index, expr);
                }
                return self.lower_tensor_bracket_slot_slice(object, index, expr);
            }
            return self.lower_tensor_bracket_get(object, index, expr);
        }
        // A list window is a copied list rather than an addressable element. Its declared result
        // type distinguishes the `Index` collection call from a byte-carrier read in the runner.
        if self.is_list_window(object, index) {
            let receiver = self.lower_expr_value(object)?;
            let range = self.lower_window_range(index, false, true)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![receiver, range],
                ty,
                expr.span,
            ));
        }
        // A register range must preserve the vector family and checker-computed result width.
        // Construct the kept lanes instead of trying to use a range value as one lane index.
        if object.ty.is_some_and(|ty| self.is_vector_lane_base(ty))
            && matches!(index.kind, HirExpressionKind::Range { .. })
        {
            return self.lower_vector_bracket_slice(object, index, expr);
        }
        let mut place = self.lower_projectable_place(object)?;
        let projection = self.lower_index_projection(&place, object.ty, index, expr.id)?;
        place.projections.push(projection);
        Some(MirOperand::Place(place))
    }

    /// Construct a vector slice from statically enumerated `VectorLane` reads of one base place.
    ///
    /// Analyzed HIR must supply constant integer bounds, a positive constant step (default `1`),
    /// a valid source-lane selection, and the resulting vector type. This helper diagnoses failed
    /// enumeration and coordinates outside `u8`, but does not compare them with the source width.
    /// The receiver is lowered only after coordinates have been enumerated.
    fn lower_vector_bracket_slice(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Range { start, end, step, kind, .. } = &index.kind else {
            self.errors
                .push(MirError::not_yet(index.span, "vector bracket range needs literal bounds"));
            return None;
        };
        let lanes = self.literal_range_coordinates(
            start,
            end,
            step.as_deref(),
            matches!(kind, HirRangeKind::Inclusive),
            index.span,
            "vector bracket range needs literal bounds",
            "vector bracket range lane out of range",
        )?;
        let place = self.lower_projectable_place(object)?;
        let items = lanes
            .into_iter()
            .map(|lane| {
                // Use the vector lane projection for register-slice lane reads.
                let mut lane_place = place.clone();
                lane_place.projections.push(MirProjection::VectorLane(lane));
                MirAggregateItem::Operand(MirOperand::Place(lane_place))
            })
            .collect();
        let ty = self.expr_ty(expr)?;
        Some(self.construct_temp(MirAggregateKind::Vector, MirAggregateFields::Ordered(items), ty, expr.span))
    }

    /// Recognize an array-family receiver and an interval-typed index after peeling receiver
    /// access.
    ///
    /// Missing either expression type returns `false` without diagnosing it. Unlike the tensor and
    /// vector slice dispatch, this test uses the index type rather than requiring interval syntax.
    fn is_list_window(&self, object: &HirExpression, index: &HirExpression) -> bool {
        let (Some(object_ty), Some(index_ty)) = (object.ty, index.ty) else {
            return false;
        };
        let object_ty = self.types.peel_access_marker(object_ty).1;
        matches!(
            self.normalized_type(object_ty),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::BoundedBytes { .. }
                | Type::Primitive(Primitive::Bytes)
        ) && matches!(self.normalized_type(index_ty), Type::Range(..))
    }

    /// Build, but do not append, the projection for a checked HIR bracket access.
    ///
    /// `base` is storage in this function; `base_ty` is the HIR receiver type, with `None`
    /// disabling type-specific cases. A vector index constant that fits `u8` becomes `VectorLane`;
    /// other indices become `Index` or `ProvenIndex`, selected solely by the matching access
    /// `HirId` in `context.proven_indexes`. Tensor coordinate lists used for a place projection may
    /// first become row-major scalar indices. `access` must identify this complete bracket access,
    /// not the index expression or another access with a similar base. This helper does not prove
    /// bounds or check a constant lane against the vector width. The caller appends the returned
    /// projection exactly once.
    ///
    /// # Errors
    ///
    /// Returns `None` if index lowering or applicable device linearization fails. A failed
    /// specialized linearization does not fall back to lowering the original list as an index.
    pub(super) fn lower_index_projection(
        &mut self,
        base: &MirPlace,
        base_ty: Option<TypeId>,
        index: &HirExpression,
        access: radix_hir::HirId,
    ) -> Option<MirProjection> {
        // Static lane projections carry the coordinate directly, so no runtime index operand or
        // proven-index marker is needed for this case. Source-width validity still comes from HIR.
        if base_ty.is_some_and(|ty| self.is_vector_lane_base(ty))
            && let Some(lane) =
                radix_semantic_core::passes::const_int_value(index).and_then(|lane| u8::try_from(lane).ok())
        {
            return Some(MirProjection::VectorLane(lane));
        }
        // The checker's proof for this access (every component against its own
        // container or axis) rides on the projection; nothing here derives one.
        let proven = self.context.shapes.proven_indexes.contains(&access);
        let index_projection = |operand| {
            if proven {
                MirProjection::ProvenIndex(operand)
            } else {
                MirProjection::Index(operand)
            }
        };
        if let Some(linear) = self.lower_tensor_view_linear_index(base, base_ty, index) {
            return Some(index_projection(linear.ok()?));
        }
        let window = base_ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(self.types.peel_access_marker(ty).1),
                Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Bytes)
                    | Type::BoundedString { .. }
                    | Type::BoundedAscii { .. }
                    | Type::BoundedBytes { .. }
            )
        });
        let text_window = base_ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(self.types.peel_access_marker(ty).1),
                Type::Primitive(Primitive::String | Primitive::Ascii)
                    | Type::BoundedString { .. }
                    | Type::BoundedAscii { .. }
            )
        });
        let operand = if window {
            self.lower_window_range(index, text_window, false)?
        } else {
            self.lower_expr_value(index)?
        };
        Some(index_projection(operand))
    }

    /// Window endpoints cross the runtime's signed index boundary individually.
    fn lower_window_range(
        &mut self,
        index: &HirExpression,
        text_window: bool,
        list_window: bool,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Range { start, end, step: None, kind, .. } = &index.kind else {
            if matches!(index.kind, HirExpressionKind::Range { .. }) {
                return self.lower_expr_value(index);
            }
            let source = self.expr_ty(index)?;
            let value = self.lower_expr_value(index)?;
            if matches!(self.normalized_type(source.semantic_id()), Type::Range(..)) {
                return Some(value);
            }
            let integer = self.types.primitive(Primitive::Int);
            // A scalar u64 index is accepted by MIR and must retain its unsigned type so
            // the backend can report a bounds failure instead of a conversion failure.
            let unsigned_index = matches!(
                self.normalized_type(source.semantic_id()),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
                    | Type::RangedInt { width: NumericWidth::U64, .. }
                    | Type::WitnessRangedInt { width: NumericWidth::U64, .. }
            );
            return Some(if self.types.is_assignable(source.semantic_id(), integer) || unsigned_index {
                value
            } else {
                self.convert_operand_to(value, source, integer, index.span)
            });
        };
        let integer = self.types.primitive(Primitive::Int);
        let Type::Range(bound, step) = self.normalized_type(index.ty?) else {
            return self.lower_expr_value(index);
        };
        // List windows need a plain-integer interval carrier: an assignable
        // narrow bound alone still leaves a narrow interval in MIR. Convert
        // each endpoint in evaluation order, as for byte/text windows.
        let already_integer =
            self.types.is_assignable(*bound, integer) && (!list_window || self.types.equals(*bound, integer));
        if already_integer && !text_window {
            return self.lower_expr_value(index);
        }
        let range_ty = self.types.find_equal(&Type::Range(integer, *step))?;
        let mut fields = Vec::new();
        for endpoint in [start.as_ref(), end.as_ref()] {
            let source = self.expr_ty(endpoint)?;
            let value = self.lower_expr_value(endpoint)?;
            let value = if text_window && self.types.equals(source.semantic_id(), integer) {
                value
            } else {
                self.convert_operand_to(value, source, integer, endpoint.span)
            };
            fields.push(MirAggregateItem::Operand(value));
        }
        // A bracket window is checked against its receiver, not as a standalone
        // monotonic interval. A unit stride preserves the endpoints until that check.
        if text_window {
            fields.push(MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))));
        }
        Some(self.construct_temp(
            MirAggregateKind::Interval { inclusive: matches!(kind, HirRangeKind::Inclusive) },
            MirAggregateFields::Ordered(fields),
            MirType::semantic(range_ty),
            index.span,
        ))
    }

    /// Recognize tensor coordinate-list syntax used by a MIR tensor-view place and lower it to
    /// one row-major scalar index, regardless of whether this is device or host-kernel lowering.
    ///
    /// Applies to a nonempty HIR array of plain expressions on a tensor after access/reference
    /// peeling. Known shape rank must equal the coordinate count; a symbolic non-tuple shape uses
    /// that count as its rank. Literal extents that fit `i64` fold; others require `TensorExtent`.
    ///
    /// Outer `None` means not applicable, including an empty index list, spread/inferred slot,
    /// missing base type, or rank mismatch, and permits ordinary index lowering. `Some(Err(_))`
    /// means the applicable row-major lowering failed; `Some(Ok(index))` supplies its operand.
    /// Bounds and coordinate types must already be valid; no checks are derived here.
    fn lower_tensor_view_linear_index(
        &mut self,
        base: &MirPlace,
        base_ty: Option<TypeId>,
        index: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let HirExpressionKind::Array(items) = &index.kind else {
            return None;
        };
        let elements: Vec<&HirExpression> = items
            .iter()
            .map(|item| match item {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect::<Option<_>>()?;
        let mut ty = self.types.peel_access_marker(base_ty?).1;
        if let Type::Ref(_, inner) = self.normalized_type(ty) {
            ty = *inner;
        }
        let Type::Tensor(_, shape) = self.normalized_type(ty) else {
            return None;
        };
        let shape = *shape;
        // An empty index list has no linear form; the ordinary lowering takes it.
        if elements.is_empty() {
            return None;
        }
        let extents: Vec<Option<i64>> = match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| {
                    radix_types::evaluate_index_dimension(*dim, self.types)
                        .ok()
                        .flatten()
                        .and_then(|n| i64::try_from(n).ok())
                })
                .collect(),
            _ => match radix_semantic_core::shape::i64s_from_literal_index(shape, self.types) {
                Some(literal) => literal.into_iter().map(Some).collect(),
                // WHY: a non-tuple symbolic shape states no rank; the index list does.
                None => vec![None; elements.len()],
            },
        };
        if extents.len() != elements.len() {
            return None;
        }
        Some(
            self.lower_row_major_linear_index(base, &elements, &extents, index.span)
                .ok_or(LoweringFailure),
        )
    }

    /// Unwrap a `RangedInt` or `WitnessRangedInt` type to its underlying plain integer carrier.
    pub(super) fn unwrap_ranged_int_carrier(&self, ty: TypeId) -> TypeId {
        match self.normalized_type(ty) {
            Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => {
                if *width == NumericWidth::I64 {
                    self.types.primitive(Primitive::Int)
                } else {
                    self.types
                        .find_sized_numeric(Primitive::Int, *width)
                        .unwrap_or_else(|| self.types.primitive(Primitive::Int))
                }
            }
            _ => ty,
        }
    }

    /// Emit a row-major tensor index, `((i0 * e1 + i1) * e2 + i2) ...`.
    ///
    /// Callers must provide nonempty coordinates and an equally long extent slice in axis order.
    /// The axis-0 extent is unused; subsequent `Some(n)` entries are literals and `None` entries
    /// emit `TensorExtent` reads from `base`, which must denote the corresponding tensor in this
    /// function. No extent read occurs for axis 0, even when its entry is `None`. Coordinates lower
    /// left to right; a single coordinate is returned unchanged. Arithmetic uses the first
    /// coordinate's semantic type, falling back to `numerus` if its HIR type is absent. No rank,
    /// bounds, or overflow checks are added here. Device brackets and the guarded tensor read in
    /// `control.rs` share this formula.
    ///
    /// # Errors
    ///
    /// Returns `None` on coordinate lowering failure or an axis number not representable as `u32`.
    /// Unequal slice lengths are not diagnosed: iteration stops at the shorter slice.
    ///
    /// # Panics
    ///
    /// Panics if `elements` is empty.
    pub(super) fn lower_row_major_linear_index(
        &mut self,
        base: &MirPlace,
        elements: &[&HirExpression],
        extents: &[Option<i64>],
        span: Span,
    ) -> Option<MirOperand> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let ty = self.linear_index_arithmetic_ty(elements[0].ty, numerus);
        let mut coordinates = Vec::with_capacity(elements.len());
        for element in elements {
            coordinates.push(self.lower_expr_value(element)?);
        }
        self.lower_row_major_linear_index_operands(base, &coordinates, ty, extents, span)
    }

    /// Resolve the plain integer carrier for row-major linear index arithmetic.
    ///
    /// Coordinate expressions may carry `RangedInt` or `WitnessRangedInt` bounds for a single axis,
    /// but `TensorExtent` and the flattened linear offset `i * extent + j` require the underlying
    /// plain integer type rather than one axis's range cell.
    pub(super) fn linear_index_arithmetic_ty(&self, ty: Option<TypeId>, fallback: MirType) -> MirType {
        match ty {
            Some(ty) => MirType::semantic(self.unwrap_ranged_int_carrier(ty)),
            None => fallback,
        }
    }

    /// Emit the row-major fold over already-lowered coordinates.
    ///
    /// `coordinates` and `extents` are in axis order; `ty` types every arithmetic temporary. The
    /// axis-0 extent is unused and no extent read happens for it. A single coordinate is returned
    /// unchanged. No rank, bounds, or overflow checks are added here.
    ///
    /// # Errors
    ///
    /// Returns `None` on an axis number not representable as `u32` or an empty coordinate slice.
    pub(super) fn lower_row_major_linear_index_operands(
        &mut self,
        base: &MirPlace,
        coordinates: &[MirOperand],
        ty: MirType,
        extents: &[Option<i64>],
        span: Span,
    ) -> Option<MirOperand> {
        let first = coordinates.first()?;
        let mut linear = first.clone();
        for (axis, (index, extent)) in coordinates.iter().zip(extents).enumerate().skip(1) {
            let index = index.clone();
            let extent = match extent {
                Some(n) => MirOperand::Constant(MirConstant::Int(*n)),
                None => self.assign_temp(
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(base.clone()),
                        axis: u32::try_from(axis).ok()?,
                    },
                    ty,
                    span,
                ),
            };
            let scaled =
                self.assign_temp(MirValueKind::Binary { op: MirBinOp::Mul, lhs: linear, rhs: extent }, ty, span);
            linear = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Add, lhs: scaled, rhs: index }, ty, span);
        }
        Some(linear)
    }

    /// Recognize a kernel slice receiver: `base[[…range…]]` on a coordinate tensor.
    ///
    /// Returns the base expression and the range-bearing slot list. The base type decides
    /// coordinate reception; the slot list itself is checked by the caller.
    pub(super) fn device_range_bracket_receiver<'e>(
        &self,
        object: &'e HirExpression,
    ) -> Option<(&'e HirExpression, &'e HirExpression)> {
        let HirExpressionKind::Index(base, inner) = &object.kind else {
            return None;
        };
        if !tensor_bracket_index_has_range(inner) {
            return None;
        }
        let coordinate = base
            .ty
            .is_some_and(|ty| radix_semantic_core::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty));
        coordinate.then_some((base, inner))
    }

    /// Compose one access through a kernel range slice into the base tensor's linear index.
    ///
    /// Every base axis of `inner_index` contributes its coordinate in order: a range slot keeps
    /// `start + k*step` from the outer access coordinate `k`, and an integer slot drops the axis
    /// and contributes its own lowered coordinate. `*1` and `+0` are omitted. The result is a
    /// `ProvenIndex` on the base place because the checker admits only fully proven slices. The
    /// base extents stay the base's own, since a slice is an alias into it.
    ///
    /// # Errors
    ///
    /// Returns `None` when the shape or a slot is not statically admitted, the outer access does
    /// not match the slot count, or an operand fails to lower. An unadmitted shape is refused as
    /// `MirError::unsupported(span, "kernel tensor slice used as a value")`.
    fn lower_device_range_bracket(
        &mut self,
        base: &HirExpression,
        inner_index: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let view = self.device_slice_view(base, inner_index, expr.span)?;
        let place = self.lower_device_slice_place(&view, index, expr)?;
        Some(MirOperand::Place(place))
    }

    /// Build the view for a direct `base[[…range…]]` slice expression.
    ///
    /// The base must have statically known extents and every slot must state a
    /// literal kept window or a dropped coordinate. Malformed shapes are refused
    /// by name as a kernel tensor slice used as a value.
    fn device_slice_view(
        &mut self,
        base: &HirExpression,
        inner_index: &HirExpression,
        span: Span,
    ) -> Option<DeviceSliceView> {
        let HirExpressionKind::Array(slots) = &inner_index.kind else {
            self.errors
                .push(MirError::unsupported(span, "kernel tensor slice used as a value"));
            return None;
        };
        let base_place = self.lower_projectable_place(base)?;
        let Some(extents) = self.device_tensor_extents(base.ty) else {
            self.errors
                .push(MirError::unsupported(base.span, "kernel tensor slice used as a value"));
            return None;
        };
        if extents.len() != slots.len() {
            self.errors
                .push(MirError::unsupported(inner_index.span, "kernel tensor slice used as a value"));
            return None;
        }
        let mut axes = Vec::with_capacity(slots.len());
        for slot in slots {
            let HirArrayElement::Expr(slot) = slot else {
                self.errors
                    .push(MirError::unsupported(inner_index.span, "kernel tensor slice used as a value"));
                return None;
            };
            if let HirExpressionKind::Range { start, step, .. } = &slot.kind {
                let Some(start) =
                    radix_semantic_core::passes::const_int_value(start).and_then(|start| i64::try_from(start).ok())
                else {
                    self.errors
                        .push(MirError::unsupported(slot.span, "kernel tensor slice used as a value"));
                    return None;
                };
                let step = match step
                    .as_deref()
                    .map(radix_semantic_core::passes::const_int_value)
                {
                    Some(Some(step)) => match i64::try_from(step) {
                        Ok(step) if step != 0 => step,
                        _ => {
                            self.errors
                                .push(MirError::unsupported(slot.span, "kernel tensor slice used as a value"));
                            return None;
                        }
                    },
                    Some(None) => {
                        self.errors
                            .push(MirError::unsupported(slot.span, "kernel tensor slice used as a value"));
                        return None;
                    }
                    None => 1,
                };
                axes.push(SliceAxis::Kept { start, step });
            } else {
                axes.push(SliceAxis::Dropped(self.lower_expr_value(slot)?));
            }
        }
        let base_ty = match base.ty {
            Some(ty) => MirType::semantic(ty),
            None => MirType::semantic(self.types.primitive(Primitive::Int)),
        };
        Some(DeviceSliceView { base: base_place, base_ty, extents, axes })
    }

    /// Recognize a kernel-local initializer that is a direct range slice.
    pub(super) fn device_slice_view_from_init(&mut self, init: &HirExpression) -> Option<DeviceSliceView> {
        let (base, inner) = self.device_range_bracket_receiver(init)?;
        self.device_slice_view(base, inner, init.span)
    }

    /// Lower `row[[k]]` through a recorded slice binding.
    fn lower_device_slice_binding_place(
        &mut self,
        def_id: DefId,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirPlace> {
        let view = self.device.slice_views.get(&def_id)?.clone();
        self.lower_device_slice_place(&view, index, expr)
    }

    /// Compose one outer element access through a slice view into the base place.
    ///
    /// A kept axis maps to `start + k*step` and a dropped axis contributes its
    /// recorded operand; the row-major fold uses the base's extents. The access
    /// result is a `ProvenIndex` on the base, because only proven slices are
    /// admitted.
    fn lower_device_slice_place(
        &mut self,
        view: &DeviceSliceView,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirPlace> {
        let HirExpressionKind::Array(elements) = &index.kind else {
            self.errors
                .push(MirError::unsupported(index.span, "kernel tensor slice used as a value"));
            return None;
        };
        let kept = view
            .axes
            .iter()
            .filter(|axis| matches!(axis, SliceAxis::Kept { .. }))
            .count();
        if elements.len() != kept {
            self.errors
                .push(MirError::unsupported(index.span, "kernel tensor slice used as a value"));
            return None;
        }
        let mut outer = elements.iter().filter_map(|element| match element {
            HirArrayElement::Expr(element) => Some(element),
            HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
        });
        let ty = self.linear_index_arithmetic_ty(outer.clone().next().and_then(|element| element.ty), view.base_ty);
        let mut coordinates = Vec::with_capacity(view.axes.len());
        for axis in &view.axes {
            match axis {
                SliceAxis::Kept { start, step } => {
                    let Some(element) = outer.next() else {
                        self.errors
                            .push(MirError::unsupported(index.span, "kernel tensor slice used as a value"));
                        return None;
                    };
                    let coordinate = self.lower_expr_value(element)?;
                    coordinates.push(self.compose_slice_axis(*start, *step, coordinate, ty, expr.span)?);
                }
                SliceAxis::Dropped(operand) => coordinates.push(operand.clone()),
            }
        }
        if outer.next().is_some() {
            self.errors
                .push(MirError::unsupported(index.span, "kernel tensor slice used as a value"));
            return None;
        }
        let linear =
            self.lower_row_major_linear_index_operands(&view.base, &coordinates, ty, &view.extents, expr.span)?;
        let mut place = view.base.clone();
        place.projections.push(MirProjection::ProvenIndex(linear));
        Some(place)
    }

    /// Emit `start + k*step` for one kept slice axis, dropping `*1` and `+0`.
    fn compose_slice_axis(
        &mut self,
        start: i64,
        step: i64,
        coordinate: MirOperand,
        ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if step == 0 {
            self.errors
                .push(MirError::unsupported(span, "kernel tensor slice used as a value"));
            return None;
        }
        let scaled = if step == 1 {
            coordinate
        } else {
            self.assign_temp(
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: coordinate,
                    rhs: MirOperand::Constant(MirConstant::Int(step)),
                },
                ty,
                span,
            )
        };
        if start == 0 {
            return Some(scaled);
        }
        Some(self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Add, lhs: scaled, rhs: MirOperand::Constant(MirConstant::Int(start)) },
            ty,
            span,
        ))
    }

    /// Literal base extents of a tensor receiver type, in axis order.
    fn device_tensor_extents(&self, base_ty: Option<TypeId>) -> Option<Vec<Option<i64>>> {
        let mut ty = self.types.peel_access_marker(base_ty?).1;
        if let Type::Ref(_, inner) = self.normalized_type(ty) {
            ty = *inner;
        }
        let Type::Tensor(_, shape) = self.normalized_type(ty) else {
            return None;
        };
        let shape = *shape;
        Some(match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| {
                    radix_types::evaluate_index_dimension(*dim, self.types)
                        .ok()
                        .flatten()
                        .and_then(|n| i64::try_from(n).ok())
                })
                .collect(),
            _ => match radix_semantic_core::shape::i64s_from_literal_index(shape, self.types) {
                Some(literal) => literal.into_iter().map(Some).collect(),
                None => Vec::new(),
            },
        })
    }

    /// Test for a vector after peeling aliases/access and then at most one nullable carrier.
    ///
    /// This recognizes the optional receiver type used by a non-null lane access such as `v![k]`;
    /// it does not validate the access or unwrap a runtime operand.
    fn is_vector_lane_base(&self, ty: TypeId) -> bool {
        let mut ty = self.types.peel_access_marker(ty).1;
        if let Some(inner) = self.types.nullable_inner(ty) {
            ty = inner;
        }
        matches!(self.normalized_type(ty), Type::Vector(..))
    }

    /// Return the tensor or matrix element type after peeling access markers, refs, and aliases.
    fn tensor_bracket_element_type(&self, receiver_ty: Option<TypeId>) -> Option<TypeId> {
        let mut ty = self.types.peel_access_marker(receiver_ty?).1;
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Tensor(element, _) | Type::Matrix(element, _) => return Some(*element),
                _ => return None,
            }
        }
    }

    /// Lower a host tensor or matrix coordinate read through `TensorGet`.
    ///
    /// The receiver lowers before the index list. `expr` supplies the result type; when
    /// `checked_read_result_type` selects a nonnullable call result for a declared literal shape,
    /// it is wrapped back into `Some` if the HIR result still requires the optional carrier.
    /// When contextual typing widened the bracket read past the tensor element type (for example,
    /// binding `tensor<i32, [2]>[[0]]` directly to `signed`), preserve the element type on
    /// `TensorGet` so MIR validation stays strict and widen the read result afterward.
    fn lower_tensor_bracket_get(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver = self.lower_expr_value(object)?;
        let index_list = self.lower_tensor_index_list_operand(index)?;
        let ty = self.expr_ty(expr)?;
        let element = self.tensor_bracket_element_type(object.ty);
        let checked_inner = self.checked_read_result_type(MirCollectionOp::TensorGet, object.ty, ty);
        let target_payload = checked_inner.unwrap_or(ty);
        // Only widen non-optional target payloads here; when `checked_inner` is `None`, an
        // optional `ty` denotes a dynamic-shape read that must keep `option<element>`.
        let widened_from_element = element
            .filter(|element| {
                let target = self
                    .types
                    .peel_access_marker(target_payload.semantic_id())
                    .1;
                self.types.nullable_inner(target).is_none()
                    && !self.types.equals(*element, target)
                    && self.types.is_assignable(*element, target)
            })
            .map(MirType::semantic);
        let call_ty = widened_from_element.or(checked_inner).unwrap_or(ty);
        let mut value = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![receiver, index_list],
            call_ty,
            expr.span,
        );
        if widened_from_element.is_some() {
            value = self.convert_operand_to(value, call_ty, target_payload.semantic_id(), expr.span);
        }
        if checked_inner.is_some() && self.types.nullable_inner(ty.semantic_id()) == Some(target_payload.semantic_id())
        {
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Some(value)), ty, expr.span));
        }
        Some(value)
    }

    /// Construct a leading-axis window without reading or copying tensor elements.
    fn lower_tensor_leading_window(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver = self.lower_expr_value(object)?;
        let start = self.lower_expr_value(index)?;
        let counter = self.types.primitive(Primitive::Int);
        let ints = MirType::semantic(self.require_array(counter, index.span, "tensor bracket slot index list")?);
        let flag = self.types.primitive(Primitive::Bool);
        let bools = MirType::semantic(self.require_array(flag, index.span, "tensor bracket slot index list")?);
        let rank = match self.normalized_type(self.types.peel_access_marker(object.ty?).1) {
            Type::Tensor(_, shape) => match self.types.get_index(*shape) {
                IndexExpr::Tuple(dims) => dims.len(),
                _ => 1,
            },
            _ => return None,
        };
        let mut starts = vec![start.clone()];
        let mut ends = vec![start];
        let mut steps = vec![MirOperand::Constant(MirConstant::Int(1))];
        let mut keeps = vec![MirOperand::Constant(MirConstant::Bool(false))];
        let mut inclusives = vec![MirOperand::Constant(MirConstant::Bool(true))];
        for axis in 1..rank {
            starts.push(MirOperand::Constant(MirConstant::Int(0)));
            let axis = u32::try_from(axis).ok()?;
            let extent = self.runtime_call_value(
                MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorAxis { argument: 0, axis }),
                vec![receiver.clone()],
                MirType::semantic(counter),
                expr.span,
            );
            ends.push(extent);
            steps.push(MirOperand::Constant(MirConstant::Int(1)));
            keeps.push(MirOperand::Constant(MirConstant::Bool(true)));
            inclusives.push(MirOperand::Constant(MirConstant::Bool(false)));
        }
        let starts = self.element_list(starts, ints, index.span);
        let ends = self.element_list(ends, ints, index.span);
        let steps = self.element_list(steps, ints, index.span);
        let keeps = self.element_list(keeps, bools, index.span);
        let inclusive = self.element_list(inclusives, bools, index.span);
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd),
            vec![receiver, starts, ends, steps, keeps, inclusive],
            ty,
            expr.span,
        ))
    }

    /// Lower a bare range as a one-axis `TensorSliceNd`, retaining the axis.
    ///
    /// Lowers receiver, start, end, and optional step in that order; absent step means `1`. The
    /// runtime receives one-element starts/ends/steps/keeps/inclusives lists and the HIR result
    /// type. Required integer/bool array types must already be interned; `require_array` diagnoses
    /// their absence. A non-range index delegates to the coordinate-read helper.
    fn lower_tensor_bracket_slice(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Range { start, end, step, kind, .. } = &index.kind else {
            return self.lower_tensor_bracket_get(object, index, expr);
        };
        let receiver = self.lower_expr_value(object)?;
        let start_op = self.lower_expr_value(start)?;
        let end_op = self.lower_expr_value(end)?;
        let step_op = match step.as_deref() {
            Some(step) => self.lower_expr_value(step)?,
            None => MirOperand::Constant(MirConstant::Int(1)),
        };
        // WHY: a range used only as a bracket index is not typed by the check
        // pass, so the axis entries take the counter type an ordinary `itera`
        // range defaults to. The list types are interned by
        // `ensure_tensor_bracket_index_array_types`.
        let counter = self.types.primitive(Primitive::Int);
        let int_list_ty =
            MirType::semantic(self.require_array(counter, index.span, "tensor bracket range index list")?);
        let flags = self.types.primitive(Primitive::Bool);
        let bool_list_ty =
            MirType::semantic(self.require_array(flags, index.span, "tensor bracket range flag list")?);
        let starts = self.one_element_list(start_op, int_list_ty, index.span);
        let ends = self.one_element_list(end_op, int_list_ty, index.span);
        let steps = self.one_element_list(step_op, int_list_ty, index.span);
        let keeps = self.one_element_list(MirOperand::Constant(MirConstant::Bool(true)), bool_list_ty, index.span);
        let inclusives = self.one_element_list(
            MirOperand::Constant(MirConstant::Bool(matches!(kind, HirRangeKind::Inclusive))),
            bool_list_ty,
            index.span,
        );
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd),
            vec![receiver, starts, ends, steps, keeps, inclusives],
            ty,
            expr.span,
        ))
    }

    /// Lower a mixed coordinate/range slot list through `TensorSliceNd` in receiver-axis order.
    ///
    /// Range slots retain axes; scalar slots drop them. The receiver lowers first, then slots and
    /// range bounds in source order. Spread/inferred slots are diagnosed and return `None`; rank,
    /// bound, and result-shape validity come from analysis and the runtime, not this loop.
    /// A non-array index delegates to the bare-range helper. All five metadata lists have one
    /// entry per supplied axis: starts/ends/steps are integer lists, keeps/inclusives are boolean
    /// lists. Their array types must have been interned by lowering context preparation.
    fn lower_tensor_bracket_slot_slice(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Array(elements) = &index.kind else {
            return self.lower_tensor_bracket_slice(object, index, expr);
        };
        let receiver = self.lower_expr_value(object)?;
        // WHY: a range used only as a bracket index is not typed by the check
        // pass, so the axis entries take the counter type an ordinary `itera`
        // range defaults to. The list types are interned by
        // `ensure_tensor_bracket_index_array_types`.
        let counter = self.types.primitive(Primitive::Int);
        let int_list_ty =
            MirType::semantic(self.require_array(counter, index.span, "tensor bracket slot index list")?);
        let flags = self.types.primitive(Primitive::Bool);
        let bool_list_ty = MirType::semantic(self.require_array(flags, index.span, "tensor bracket slot flag list")?);
        let mut starts = Vec::with_capacity(elements.len());
        let mut ends = Vec::with_capacity(elements.len());
        let mut steps = Vec::with_capacity(elements.len());
        let mut keeps = Vec::with_capacity(elements.len());
        let mut inclusives = Vec::with_capacity(elements.len());
        for element in elements {
            let HirArrayElement::Expr(slot) = element else {
                self.errors.push(MirError::unsupported(
                    index.span,
                    "tensor bracket slot list with a non-slot element",
                ));
                return None;
            };
            if let HirExpressionKind::Range { start, end, step, kind, .. } = &slot.kind {
                starts.push(self.lower_expr_value(start)?);
                ends.push(self.lower_expr_value(end)?);
                steps.push(match step.as_deref() {
                    Some(step) => self.lower_expr_value(step)?,
                    None => MirOperand::Constant(MirConstant::Int(1)),
                });
                keeps.push(MirOperand::Constant(MirConstant::Bool(true)));
                inclusives.push(MirOperand::Constant(MirConstant::Bool(matches!(kind, HirRangeKind::Inclusive))));
            } else {
                // WHY: a dropped axis is a one-cell window: the runner folds the
                // inclusive flag into `end_eff = end + 1`, so the slot value is
                // both bounds and no add is emitted here.
                let value = self.lower_expr_value(slot)?;
                starts.push(value.clone());
                ends.push(value);
                steps.push(MirOperand::Constant(MirConstant::Int(1)));
                keeps.push(MirOperand::Constant(MirConstant::Bool(false)));
                inclusives.push(MirOperand::Constant(MirConstant::Bool(true)));
            }
        }
        let starts = self.element_list(starts, int_list_ty, index.span);
        let ends = self.element_list(ends, int_list_ty, index.span);
        let steps = self.element_list(steps, int_list_ty, index.span);
        let keeps = self.element_list(keeps, bool_list_ty, index.span);
        let inclusives = self.element_list(inclusives, bool_list_ty, index.span);
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd),
            vec![receiver, starts, ends, steps, keeps, inclusives],
            ty,
            expr.span,
        ))
    }

    /// Construct a matrix slot slice from statically enumerated `MatrixCell` reads.
    ///
    /// Requires exactly two plain slots. One range produces a vector; two produce a row-major
    /// matrix. An all-scalar pair delegates to the coordinate-read helper. Invalid slot structure,
    /// nonconstant coordinates, nonpositive steps, and coordinates outside `u8` return `None` with
    /// an unsupported diagnostic. Source bounds and result shape are assumed checked upstream;
    /// this helper only checks coordinate representation, then lowers the receiver once.
    fn lower_matrix_bracket_slot_slice(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Array(elements) = &index.kind else {
            self.errors.push(MirError::unsupported(
                index.span,
                "matrix bracket slot list needs a slot per axis",
            ));
            return None;
        };
        let [HirArrayElement::Expr(row_slot), HirArrayElement::Expr(column_slot)] = elements.as_slice() else {
            self.errors.push(MirError::unsupported(
                index.span,
                "matrix bracket slot list needs one slot per axis",
            ));
            return None;
        };
        let rows = self.matrix_slot_indices(row_slot, index.span)?;
        let columns = self.matrix_slot_indices(column_slot, index.span)?;
        let row_is_range = matches!(row_slot.kind, HirExpressionKind::Range { .. });
        let column_is_range = matches!(column_slot.kind, HirExpressionKind::Range { .. });
        if !row_is_range && !column_is_range {
            // WHY: an all-integer slot list is a coordinate read; it cannot
            // reach here through `lower_index`, but keep the fallback honest.
            return self.lower_tensor_bracket_get(object, index, expr);
        }
        let place = self.lower_projectable_place(object)?;
        let ty = self.expr_ty(expr)?;
        let cells = |rows: &[u8], columns: &[u8]| {
            let mut items = Vec::with_capacity(rows.len().saturating_mul(columns.len()));
            for &row in rows {
                for &column in columns {
                    items.push(MirAggregateItem::Operand(runtime::matrix_cell_operand(&place, row, column)));
                }
            }
            items
        };
        let kind = if row_is_range && column_is_range {
            // WHY: two kept axes form a block; the cells are already in
            // row-major order.
            MirAggregateKind::Matrix
        } else {
            // WHY: one kept axis is a row or a column.
            MirAggregateKind::Vector
        };
        Some(self.construct_temp(kind, MirAggregateFields::Ordered(cells(&rows, &columns)), ty, expr.span))
    }

    /// Enumerate constant coordinates for one matrix slot, or diagnose an invalid representation.
    ///
    /// A scalar gives one `u8` coordinate; a range delegates to `literal_range_coordinates`.
    /// Neither path compares coordinates with the source axis extent.
    fn matrix_slot_indices(&mut self, slot: &HirExpression, span: Span) -> Option<Vec<u8>> {
        if let HirExpressionKind::Range { start, end, step, kind, .. } = &slot.kind {
            return self.literal_range_coordinates(
                start,
                end,
                step.as_deref(),
                matches!(kind, HirRangeKind::Inclusive),
                span,
                "matrix bracket range needs literal bounds",
                "matrix bracket slot coordinate out of range",
            );
        }
        let Some(value) = radix_semantic_core::passes::const_int_value(slot) else {
            self.errors
                .push(MirError::not_yet(span, "matrix bracket slot needs a literal coordinate"));
            return None;
        };
        let Ok(value) = u8::try_from(value) else {
            self.errors
                .push(MirError::unsupported(span, "matrix bracket slot coordinate out of range"));
            return None;
        };
        Some(vec![value])
    }

    /// Enumerate constant integer range coordinates and require each to fit `u8`.
    ///
    /// `step == None` means `1`; `inclusive` retains an exactly reached endpoint. Nonconstant
    /// bounds/step or a nonpositive step use `bounds_error`; an unrepresentable coordinate uses
    /// `coordinate_error`. Empty ascending ranges succeed with an empty vector. This checks the
    /// coordinate representation, not the source vector width or matrix extent.
    fn literal_range_coordinates(
        &mut self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        inclusive: bool,
        span: Span,
        bounds_error: &'static str,
        coordinate_error: &'static str,
    ) -> Option<Vec<u8>> {
        let step = step.map_or(Some(1), radix_semantic_core::passes::const_int_value);
        let (Some(start), Some(end), Some(step)) = (
            radix_semantic_core::passes::const_int_value(start),
            radix_semantic_core::passes::const_int_value(end),
            step,
        ) else {
            self.errors.push(MirError::not_yet(span, bounds_error));
            return None;
        };
        let Some(coordinates) = enumerate_literal_range(start, end, step, inclusive) else {
            self.errors.push(MirError::not_yet(span, bounds_error));
            return None;
        };
        let mut indices = Vec::with_capacity(coordinates.len());
        for coordinate in coordinates {
            let Ok(coordinate) = u8::try_from(coordinate) else {
                self.errors.push(MirError::not_yet(span, coordinate_error));
                return None;
            };
            indices.push(coordinate);
        }
        Some(indices)
    }

    /// Construct one slice-axis entry using the caller-supplied array type.
    fn one_element_list(&mut self, operand: MirOperand, list_ty: MirType, span: Span) -> MirOperand {
        self.element_list(vec![operand], list_ty, span)
    }

    /// Construct an ordered array temporary for slice metadata, including an empty array.
    ///
    /// `list_ty` must already be an array type compatible with every operand; this helper emits the
    /// aggregate without rechecking element types. `one_element_list` and this helper use ordered
    /// fields because position, rather than a symbol name, identifies a slice axis.
    fn element_list(&mut self, operands: Vec<MirOperand>, list_ty: MirType, span: Span) -> MirOperand {
        self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(
                operands
                    .into_iter()
                    .map(MirAggregateItem::Operand)
                    .collect(),
            ),
            list_ty,
            span,
        )
    }

    /// Produce the coordinate-list operand expected by host `TensorGet` and `TensorSet` calls.
    ///
    /// Array syntax or a list-shaped analyzed type lowers unchanged, including an empty list.
    /// List recognition alone does not establish integer elements or valid rank. A scalar lowers
    /// once, then is wrapped in a one-element array of its exact HIR type; that array type must
    /// already be interned. The caller establishes that coordinates are integers and their count
    /// matches the receiver. This helper does not insert coordinate conversions or bounds checks.
    ///
    /// # Errors
    ///
    /// Returns `None` on index lowering failure or a missing scalar type. A missing interned
    /// wrapper type also returns `None` and records `MirError::missing_type`.
    pub(super) fn lower_tensor_index_list_operand(&mut self, index: &HirExpression) -> Option<MirOperand> {
        if radix_semantic_core::tensor_bracket::is_bracket_index_list_expr(index, self.types) {
            return self.lower_expr_value(index);
        }
        // Scalar coordinates must use the same list-shaped call interface as rank-N coordinates.
        // Preserve the analyzed element type instead of silently coercing it to `numerus`.
        let scalar = self.lower_expr_value(index)?;
        let elem_ty = match index.ty {
            Some(ty) => ty,
            None if matches!(index.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) => {
                // `air_unroll` creates untyped integer literals for each fixed tensor lane. The
                // literal itself is enough to select the scalar coordinate carrier.
                self.types.primitive(Primitive::Int)
            }
            None => return None,
        };
        let carrier_ty = self.unwrap_ranged_int_carrier(elem_ty);
        let list_ty = self
            .operand_carrier_ty(&scalar)
            .and_then(|mir_ty| self.types.find_array(mir_ty.semantic_id()))
            .or_else(|| self.types.find_array(carrier_ty))
            .or_else(|| self.types.find_array(elem_ty));
        let Some(list_ty) = list_ty else {
            self.errors
                .push(MirError::missing_type(index.span, "tensor scalar bracket index list wrapper"));
            return None;
        };
        let list_ty = MirType::semantic(list_ty);
        Some(self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(scalar)]),
            list_ty,
            index.span,
        ))
    }

    /// Lower a shallow `de`/`in` reference as the inner expression's projectable place.
    ///
    /// Borrow/access legality must already be established. No reference allocation or borrow
    /// analysis is performed, and the outer expression is unused. An rvalue can acquire temporary
    /// storage. Existing projections on that storage are preserved, so this is not a promise of
    /// a fresh or unprojected local. Access-marker representation is handled by analyzed types and
    /// MIR storage rather than by constructing a runtime pointer here.
    ///
    /// # Errors
    ///
    /// Returns `None` if `lower_projectable_place` cannot lower the inner expression.
    pub(super) fn lower_ref(&mut self, inner: &HirExpression, _expr: &HirExpression) -> Option<MirOperand> {
        let place = self.lower_projectable_place(inner)?;
        Some(MirOperand::Place(place))
    }

    /// Lower a shallow dereference using the complete expression's analyzed result type.
    ///
    /// A place operand is read into a new temporary of that type; every other operand passes
    /// through unchanged. This does not append a pointer-dereference projection or repeat borrow
    /// analysis.
    ///
    /// # Errors
    ///
    /// Returns `None` if the result type is missing or the inner value cannot be lowered.
    pub(super) fn lower_deref(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        match self.lower_expr_value(inner)? {
            MirOperand::Place(place) => {
                Some(self.assign_temp(MirValueKind::Operand(MirOperand::Place(place)), ty, expr.span))
            }
            operand => Some(operand),
        }
    }

    /// Read a host record-tensor element into projection-ready storage, optionally tracking
    /// write-back.
    ///
    /// Applies to coordinate brackets with a struct result and no ranges, never device accesses.
    /// `TensorGet` returns a decoded copy rather than a write-through element place. While an
    /// assignment target is collecting `element_writebacks`, record its receiver, coordinate list,
    /// and materialized element so `flush_element_writebacks` can emit `TensorSet` after mutation.
    /// An inactive collection still returns a readable copy, but records no route back to the
    /// tensor. Receiver/coordinate lowering temporarily suspends collection, restoring it even on
    /// failure; reads within those expressions are not part of the containing target's mutation.
    ///
    /// Outer `None` means not this case or a missing result type; `Some(Err(_))` is an applicable
    /// operand-lowering failure. `Some(Ok(place))` returns the decoded copy's storage.
    fn lower_record_tensor_element_place(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirPlace> {
        if self.is_device_lowering()
            || !object
                .ty
                .is_some_and(|ty| radix_semantic_core::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty))
            || matches!(index.kind, HirExpressionKind::Range { .. })
            || tensor_bracket_index_has_range(index)
        {
            return None;
        }
        let ty = expr.ty?;
        if !matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Struct(..)) {
            return None;
        }
        // Receiver/index reads are inputs to this target, not targets themselves. Suspending
        // collection prevents their decoded records from being written back after an unrelated
        // field mutation. Restore the outer collection before propagating an operand failure.
        let operands = self.without_element_writebacks(|builder| {
            builder
                .lower_expr_value(object)
                .and_then(|receiver| Some((receiver, builder.lower_tensor_index_list_operand(index)?)))
        });
        let Some((receiver, index_list)) = operands else {
            return Some(Err(LoweringFailure));
        };
        let ty = MirType::semantic(ty);
        let value = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![receiver.clone(), index_list.clone()],
            ty,
            expr.span,
        );
        let element = self.materialize_operand_place(value, ty, expr.span);
        self.scopes
            .writebacks
            .record(ElementWriteback { receiver, index: index_list, element: element.clone() });
        Some(Ok(element))
    }

    /// Recover addressable storage for a HIR use, materializing rvalues where necessary.
    ///
    /// Paths must resolve to captured or lexical bindings in this function and are adapted to any
    /// flow-narrowed use type. Field bases are likewise adapted, and sponte field payloads are
    /// materialized before further projection. Imported constants and union-field results are
    /// materialized before further projection. A host record-tensor element is a decoded copy,
    /// registered for later `TensorSet` only while `element_writebacks` collection is active.
    /// Other field/index cases append projections; other expression kinds lower as values and
    /// acquire a temp if needed.
    /// Existing places retain their projections, and a bare temp becomes a temp-based place.
    /// The helper does not uniformly snapshot reads: locals and captures can remain live storage.
    ///
    /// Success guarantees a local/temp-based place, not that mutating it updates the original
    /// source: copies and narrowed payloads may require caller-managed write-back. This is not a
    /// general assignment-target legality check; `lower_assignment_place_writeback` owns that
    /// boundary.
    ///
    /// # Errors
    ///
    /// Returns `None` on expression/projection failure. Unbound paths are diagnosed as unsupported;
    /// value materialization requires an analyzed result type.
    pub(super) fn lower_projectable_place(&mut self, expr: &HirExpression) -> Option<MirPlace> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if let Some(place) = self.closures.captured_bindings.get(def_id).cloned() {
                    let storage_ty = self
                        .closures
                        .captured_binding_metadata
                        .get(def_id)
                        .map(|(_, ty)| *ty);
                    return Some(self.adapt_narrowed_place(place, storage_ty, expr));
                }
                if let Some(binding) = self.bindings.get(def_id).copied() {
                    return Some(self.adapt_narrowed_place(MirPlace::local(binding.local), Some(binding.ty), expr));
                }
                // A base that reads as a value — a selective-import constant, a variant, a
                // top-level constant, a size parameter — is materialized, so the projection
                // runs on a place. The order is `lower_path`'s, not a second fallback chain.
                if let Some(operand) = self.lower_unbound_path(*def_id, expr) {
                    let ty = self.expr_ty(expr)?;
                    return Some(self.materialize_operand_place(operand, ty, expr.span));
                }
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "projection base that does not resolve to a local value",
                ));
                None
            }
            HirExpressionKind::Field(object, name) => {
                if let HirExpressionKind::Path(binding) = &object.kind
                    && let Some(local) = self
                        .device
                        .lane_point_fields
                        .get(&(*binding, *name))
                        .copied()
                {
                    let ty = self.expr_ty(expr);
                    return Some(self.adapt_narrowed_place(MirPlace::local(local), ty, expr));
                }
                // A folded imported module constant (`module.NAME`) has no
                // local base to project from: materialize its value first.
                if let HirExpressionKind::Path(module) = &object.kind
                    && self
                        .context
                        .frozen
                        .consts
                        .imported_constants
                        .contains_key(&(*module, *name))
                {
                    let ty = self.expr_ty(expr)?;
                    let operand = self.lower_expr_value(expr)?;
                    return Some(self.materialize_operand_place(operand, ty, expr.span));
                }
                // A const member read through its type name (`Tab.D`) is the folded initializer,
                // not instance storage: materialize it before any further projection.
                if let HirExpressionKind::Path(type_def) = &object.kind
                    && (self
                        .context
                        .frozen
                        .consts
                        .static_fields
                        .contains_key(&(*type_def, *name))
                        || self
                            .context
                            .frozen
                            .consts
                            .imported_static_fields
                            .contains_key(&(*type_def, *name)))
                {
                    let ty = self.expr_ty(expr)?;
                    let operand = self.lower_expr_value(expr)?;
                    return Some(self.materialize_operand_place(operand, ty, expr.span));
                }
                if let Some(result) = self.lower_union_field_read(object, *name, expr) {
                    let ty = self.expr_ty(expr)?;
                    let operand = result.ok()?;
                    return Some(self.materialize_operand_place(operand, ty, expr.span));
                }
                if self.vector_coordinate_lanes(object.ty, *name).is_some() {
                    let ty = self.expr_ty(expr)?;
                    let operand = self.lower_field(object, *name, expr)?;
                    return Some(self.materialize_operand_place(operand, ty, expr.span));
                }
                if let Some(obj_ty) = object.ty
                    && let Type::Point(space_ref) = self.normalized_type(obj_ty)
                    && self.types.is_dependent_sum_ref(space_ref)
                {
                    return self.lower_dependent_sum_field_place(object, *name, expr);
                }
                let mut place = self.lower_projectable_place(object)?;
                place
                    .projections
                    .push(self.lower_field_projection(object.ty, *name));
                let storage_ty = self.place_ty(&place);
                // Sponte fields have a plain declared MIR type but an optional storage carrier.
                // Materialize the payload before adding another projection, just as for narrowed
                // optional parameters; the backend's typed store unwraps the carrier.
                let sponte = object
                    .ty
                    .and_then(|ty| self.method_receiver_struct_def(ty))
                    .is_some_and(|def| {
                        self.context
                            .body_tables
                            .nullable_struct_fields
                            .get(&def)
                            .is_some_and(|fields| fields.contains(name))
                    });
                if sponte
                    && let Some(ty) = storage_ty
                    && self.types.nullable_inner(ty.semantic_id()).is_none()
                {
                    return Some(self.assign_temp_place(
                        MirValueKind::Operand(MirOperand::Place(place)),
                        ty,
                        expr.span,
                    ));
                }
                Some(self.adapt_narrowed_place(place, storage_ty, expr))
            }
            HirExpressionKind::Index(object, index) => {
                if object
                    .ty
                    .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
                {
                    let ty = self.expr_ty(expr)?;
                    let value = if self.is_dependent_sum_expr(object) {
                        self.lower_dependent_sum_lookup(object, index, expr)?
                    } else if self.is_dependent_space_expr(object) {
                        self.lower_dependent_space_lookup(object, index, expr)?
                    } else {
                        self.lower_space_lookup(object, index, expr)?
                    };
                    return Some(self.materialize_operand_place(value, ty, expr.span));
                }
                if object.ty.is_some_and(|ty| {
                    matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Field { .. })
                }) {
                    let ty = self.expr_ty(expr)?;
                    let value = self.lower_field_index_read(object, index, expr)?;
                    return Some(self.materialize_operand_place(value, ty, expr.span));
                }
                if self.is_tensor_window(expr) {
                    let value = self.lower_index(object, index, expr)?;
                    return match value {
                        MirOperand::Place(place) => Some(place),
                        MirOperand::Temp(temp) => Some(MirPlace::temp(temp)),
                        other => {
                            let ty = self.expr_ty(expr)?;
                            Some(self.assign_temp_place(MirValueKind::Operand(other), ty, expr.span))
                        }
                    };
                }
                if self.is_device_kernel_entry_lowering() {
                    if let HirExpressionKind::Path(def_id) = &object.kind
                        && self.device.slice_views.contains_key(def_id)
                    {
                        return self.lower_device_slice_binding_place(*def_id, index, expr);
                    }
                    if let Some((base, inner)) = self.device_range_bracket_receiver(object) {
                        let view = self.device_slice_view(base, inner, expr.span)?;
                        return self.lower_device_slice_place(&view, index, expr);
                    }
                }
                if let Some(result) = self.lower_record_tensor_element_place(object, index, expr) {
                    return result.ok();
                }
                let mut place = self.lower_projectable_place(object)?;
                let projection = self.lower_index_projection(&place, object.ty, index, expr.id)?;
                place.projections.push(projection);
                Some(place)
            }
            _ => {
                let ty = self.expr_ty(expr)?;
                let operand = self.lower_expr_value(expr)?;
                match operand {
                    MirOperand::Place(place) => Some(place),
                    MirOperand::Temp(temp) => Some(MirPlace::temp(temp)),
                    MirOperand::Constant(_) | MirOperand::Value(_) => {
                        Some(self.assign_temp_place(MirValueKind::Operand(operand), ty, expr.span))
                    }
                }
            }
        }
    }

    /// Lower an optional-chain access using the shared guarded-option builder in `lower.rs`.
    ///
    /// The base lowers first and is captured by that helper before link operands. For a nullable
    /// base, effectful index/call operands are emitted only on the present branch. Members and
    /// links whose operands satisfy `is_effect_free_operand` can use a single option-chain
    /// operation. `expr` must supply the complete chain's analyzed result type. The effect-free
    /// predicate authorizes eager operand construction, not removal of the chain's absence check;
    /// the emitted option operation still represents that check.
    ///
    /// # Errors
    ///
    /// Returns `None` on missing required types or failed base/link lowering. Emitted statements
    /// and control-flow changes remain in the builder for the enclosing error path to discard.
    pub(super) fn lower_optional_chain(
        &mut self,
        object: &HirExpression,
        chain: &HirOptionalChainKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let HirOptionalChainKind::Member(name) = chain
            && let Some(object_ty) = object.ty
            && let Some(inner_ty) = self.types.nullable_inner(object_ty)
            && let Some(lanes) = self.vector_coordinate_lanes(Some(inner_ty), *name)
        {
            let base = self.lower_expr_value(object)?;
            let ty = self.expr_ty(expr)?;
            let payload_ty = self.types.nullable_inner(ty.semantic_id())?;
            let result = self.push_temp(ty, expr.span);
            let result_place = MirPlace::temp(result);
            let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
            let is_nil = self.assign_temp(
                MirValueKind::Unary { op: MirUnOp::IsNil, operand: base.clone() },
                bool_ty,
                expr.span,
            );
            let absent = self.fresh_block(expr.span);
            let present = self.fresh_block(expr.span);
            let join = self.fresh_block(expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_nil, then_block: absent, else_block: present },
                expr.span,
            );
            self.switch_to(absent);
            let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), ty, expr.span);
            self.assign(result_place.clone(), none, ty, expr.span);
            self.terminate_open_current(MirTerminatorKind::Goto(join), expr.span);
            self.switch_to(present);
            let vector = self.assign_temp_place(
                MirValueKind::Option(MirOptionOp::Unwrap { value: base, mode: MirOptionUnwrapMode::Assume }),
                MirType::semantic(inner_ty),
                expr.span,
            );
            let selected = self.lower_vector_coordinates(vector, &lanes, MirType::semantic(payload_ty), expr.span)?;
            let some = self.assign_temp(MirValueKind::Option(MirOptionOp::Some(selected)), ty, expr.span);
            self.assign(result_place, some, ty, expr.span);
            self.terminate_open_current(MirTerminatorKind::Goto(join), expr.span);
            self.switch_to(join);
            return Some(MirOperand::Temp(result));
        }
        if let HirOptionalChainKind::Member(name) = chain
            && let Some(lanes) = self.vector_coordinate_lanes(object.ty, *name)
        {
            let place = self.lower_projectable_place(object)?;
            let ty = self.expr_ty(expr)?;
            let payload_ty = self.types.nullable_inner(ty.semantic_id())?;
            let selected = self.lower_vector_coordinates(place, &lanes, MirType::semantic(payload_ty), expr.span)?;
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Some(selected)), ty, expr.span));
        }
        let base = self.lower_expr_value(object)?;
        let ty = self.expr_ty(expr)?;
        let operands_effect_free = match chain {
            HirOptionalChainKind::Member(_) => true,
            HirOptionalChainKind::Index(index) => index.is_effect_free_operand(),
            HirOptionalChainKind::Call(args) => args
                .iter()
                .all(|arg| arg.marker != Some(radix_hir::HirArgMarker::Copy) && arg.expr.is_effect_free_operand()),
        };
        self.lower_option_chain_guarded(&base, object.ty, operands_effect_free, ty, expr.span, |this, captured_base| {
            this.lower_optional_chain_link(captured_base.clone(), object.ty, chain, expr.span)
        })
    }

    /// Build a chain link at the evaluation point chosen by the optional-chain guard.
    ///
    /// `base` is the captured receiver, also used as the callee for a call link. Call arguments
    /// lower left to right; this helper itself neither tests absence nor decides whether operands
    /// may run.
    fn lower_optional_chain_link(
        &mut self,
        base: MirOperand,
        object_ty: Option<TypeId>,
        chain: &HirOptionalChainKind,
        span: Span,
    ) -> Option<MirOptionChainLink> {
        match chain {
            HirOptionalChainKind::Member(name) => Some(MirOptionChainLink::Field(*name)),
            HirOptionalChainKind::Index(index) => Some(MirOptionChainLink::Index(self.lower_expr_value(index)?)),
            HirOptionalChainKind::Call(args) => {
                let mut lowered_args = Vec::with_capacity(args.len());
                for arg in args {
                    lowered_args.push(self.lower_marked_call_arg(arg)?);
                }
                self.coerce_call_args_for_callable_ty(object_ty, args, &mut lowered_args, span);
                Some(MirOptionChainLink::Call { callee: MirCallee::Value(base), args: lowered_args })
            }
        }
    }

    /// Lower a non-null assertion and its optional field, index, or call suffix.
    ///
    /// A nullable storage place is asserted into a payload temp unless its known storage type is
    /// already nonnullable. A bare value assertion records the storage/payload pair in
    /// `asserted_receivers`; method lowering later writes it back only for a mutating receiver
    /// call. Other suffixes use the payload directly, and calls lower positional arguments after
    /// assertion. A member/index result remains a projection of the payload place; these suffixes
    /// do not themselves add an asserted-receiver record. Access legality and the relationship
    /// between the source option and the result type must already be established by analysis.
    ///
    /// # Errors
    ///
    /// Returns `None` on base, projection, argument, or required result-type failure. A failed
    /// runtime assertion is represented by `MirOptionUnwrapMode::Assert`, not evaluated during
    /// lowering.
    pub(super) fn lower_non_null(
        &mut self,
        object: &HirExpression,
        chain: &HirNonNullKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (mut place, storage) = self.lower_non_null_base(object)?;
        match chain {
            HirNonNullKind::Value => {
                if let Some((storage, storage_ty)) = storage {
                    self.aux
                        .asserted_receivers
                        .push((storage, place.clone(), storage_ty));
                }
                Some(MirOperand::Place(place))
            }
            HirNonNullKind::Member(name) => {
                let inner_ty = object.ty.and_then(|ty| match self.normalized_type(ty) {
                    Type::Option(inner) => Some(*inner),
                    _ => Some(ty),
                });
                if let Some(lanes) = self.vector_coordinate_lanes(inner_ty, *name) {
                    let ty = self.expr_ty(expr)?;
                    return self.lower_vector_coordinates(place, &lanes, ty, expr.span);
                }
                place
                    .projections
                    .push(self.lower_field_projection(inner_ty, *name));
                Some(MirOperand::Place(place))
            }
            HirNonNullKind::Index(index) => {
                let projection = self.lower_index_projection(&place, object.ty, index, expr.id)?;
                place.projections.push(projection);
                Some(MirOperand::Place(place))
            }
            HirNonNullKind::Call(args) => {
                let mut lowered_args = self.lower_positional_call_args(args)?;
                self.coerce_call_args_for_callable_ty(object.ty, args, &mut lowered_args, expr.span);
                let ty = self.expr_ty(expr)?;
                self.call_value_operand(MirOperand::Place(place), lowered_args, ty, expr.span)
            }
        }
    }

    /// Return the asserted payload place and, when copied out, its original option storage/type.
    ///
    /// The inner `None` means no write-back is needed: the HIR type is not recognized as nullable,
    /// or a known nonnullable storage type already holds the payload. An unknown storage type does
    /// not suppress unwrapping. The outer `None` means place/type lowering failed.
    fn lower_non_null_base(&mut self, object: &HirExpression) -> Option<(MirPlace, Option<(MirPlace, MirType)>)> {
        let place = self.lower_projectable_place(object)?;
        self.lower_non_null_base_at_place(object, place)
    }

    /// Assert an already stabilized place without evaluating its projections again.
    pub(super) fn lower_non_null_base_at_place(
        &mut self,
        object: &HirExpression,
        place: MirPlace,
    ) -> Option<(MirPlace, Option<(MirPlace, MirType)>)> {
        if let Some(inner_ty) = self.nullable_inner_ty(object) {
            // Typecheck wraps `sponte` field loads as `T ∪ nihil`, but MIR
            // stores those fields as `T` (omitted construction is `nihil` in
            // the raw slot). Unwrap only when the place is actually an option.
            if self
                .place_ty(&place)
                .is_some_and(|ty| self.types.nullable_inner(ty.semantic_id()).is_none())
            {
                return Some((place, None));
            }
            let storage_ty = MirType::semantic(object.ty?);
            let payload = self.assign_temp_place(
                MirValueKind::Option(MirOptionOp::Unwrap {
                    value: MirOperand::Place(place.clone()),
                    mode: MirOptionUnwrapMode::Assert,
                }),
                inner_ty,
                object.span,
            );
            return Some((payload, Some((place, storage_ty))));
        }
        Some((place, None))
    }

    /// Drain asserted receivers recorded since `mark` and rewrap their current payloads into
    /// storage.
    ///
    /// Method lowering saves the vector length before evaluating a receiver and calls this only for
    /// receiver-writing methods; nonmutating methods discard their records instead. Rewrapping is
    /// necessary when mutation replaces a payload value rather than updating shared backing
    /// storage. Records are collected from outer to inner and written back in reverse order, then
    /// removed from the builder even when the
    /// suffix is empty. `mark` must be a saved length from this builder and must not exceed the
    /// current length. Earlier records stay intact. `span` labels generated wraps and stores,
    /// not the original assertion. No new unwrap or assertion is emitted.
    ///
    /// # Panics
    ///
    /// Panics if `mark` exceeds the current `asserted_receivers` length.
    pub(super) fn store_back_asserted_receivers(&mut self, mark: usize, span: Span) {
        let recorded = self.aux.asserted_receivers.split_off(mark);
        for (storage, payload, storage_ty) in recorded.into_iter().rev() {
            let wrapped = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(payload))),
                storage_ty,
                span,
            );
            self.assign(storage, wrapped, storage_ty, span);
        }
    }

    /// Look up declared storage type for local/temp bases and struct-field-only projection chains.
    ///
    /// `None` means unknown storage or an unsupported projection, not necessarily an invalid place.
    /// Non-null lowering uses a known nonnullable result to avoid unwrapping raw optional-field
    /// slots.
    pub(in crate::lower) fn place_ty(&self, place: &MirPlace) -> Option<MirType> {
        let mut ty = match place.base {
            MirPlaceBase::Local(id) => self
                .storage
                .locals
                .iter()
                .find(|local| local.id == id)
                .map(|local| local.ty)?,
            MirPlaceBase::Temp(id) => self
                .temps
                .iter()
                .find(|temp| temp.id == id)
                .map(|temp| temp.ty)?,
        };
        for projection in &place.projections {
            ty = match projection {
                MirProjection::Field(name) => self.struct_field_storage_ty(ty, *name)?,
                MirProjection::ComplexPart(_) => MirType::semantic(self.types.complex_component(ty.semantic_id())?),
                _ => return None,
            };
        }
        Some(ty)
    }

    /// Read field storage metadata through aliases, references, and an applied struct base.
    ///
    /// Returns `None` for a non-struct base or absent field metadata. Applied type arguments are
    /// not substituted here; the context's stored field type is returned as recorded.
    fn struct_field_storage_ty(&self, base: MirType, name: radix_lexer::Symbol) -> Option<MirType> {
        let def_id = match self.normalized_type(base.semantic_id()) {
            Type::Struct(def_id) => *def_id,
            Type::Applied(applied, _) => match self.normalized_type(*applied) {
                Type::Struct(def_id) => *def_id,
                _ => return None,
            },
            Type::Point(space_ref) => {
                let axes = self.types.space_ref_axes(space_ref)?;
                let (_, axis_ty) = axes.into_iter().find(|(axis_name, _)| *axis_name == name)?;
                return Some(MirType::semantic(axis_ty));
            }
            Type::Ref(_, inner) => return self.struct_field_storage_ty(MirType::semantic(*inner), name),
            _ => return None,
        };
        self.context
            .body_tables
            .struct_field_types
            .get(&def_id)
            .and_then(|fields| fields.get(&name))
            .copied()
    }

    /// Adapt storage to a flow-narrowed HIR use type without changing the original slot.
    ///
    /// The caller supplies this function's place and its declared storage type, not the narrowed
    /// type from `expr`. Missing `storage_ty` or `expr.ty` leaves the place unchanged without a
    /// diagnostic. A matching union member is copied to a typed temp. Otherwise a nullable carrier
    /// is unwrapped with `Assume` only when its payload is assignable to the nonnullable use type
    /// after peeling access markers; unrecognized or incompatible types also leave the place
    /// unchanged.
    ///
    /// Analysis must justify narrowing: this does not insert a new branch or runtime assertion.
    /// The returned temporary is a readable narrowed view, not an automatic write-through alias.
    /// In the union-member case the temporary uses `expr.ty`; in the nullable case it uses the
    /// carrier's actual inner type after access peeling, which can differ from that use type.
    pub(super) fn adapt_narrowed_place(
        &mut self,
        place: MirPlace,
        storage_ty: Option<MirType>,
        expr: &HirExpression,
    ) -> MirPlace {
        let Some(storage_ty) = storage_ty else {
            return place;
        };
        let Some(use_ty) = expr.ty.map(MirType::semantic) else {
            return place;
        };
        if let Type::Union(members) = self.normalized_type(storage_ty.semantic_id()) {
            let member_match = members
                .iter()
                .any(|member| self.types.equals(*member, use_ty.semantic_id()));
            if member_match {
                return self.assign_temp_place(MirValueKind::Operand(MirOperand::Place(place)), use_ty, expr.span);
            }
        }
        // Access markers are enforced by analysis, while MIR storage can already have them peeled.
        // Compare carrier payloads so a narrowed reference view can unwrap the same optional slot.
        let (_, storage_payload) = self.types.peel_access_marker(storage_ty.semantic_id());
        let (_, use_payload) = self.types.peel_access_marker(use_ty.semantic_id());
        let Some(inner_ty) = self
            .types
            .nullable_inner(storage_payload)
            .map(MirType::semantic)
        else {
            return place;
        };
        if self.types.nullable_inner(use_payload).is_some()
            || !self
                .types
                .is_assignable(inner_ty.semantic_id(), use_payload)
        {
            return place;
        }
        // The MIR layer does not track access markers (the local lowering
        // already peels ref views), so both cases unwrap to the payload type.
        let unwrapped_ty = inner_ty;
        self.assign_temp_place(
            MirValueKind::Option(MirOptionOp::Unwrap {
                value: MirOperand::Place(place),
                mode: MirOptionUnwrapMode::Assume,
            }),
            unwrapped_ty,
            expr.span,
        )
    }

    /// Emit a fresh typed temporary assignment and return its projection-ready storage place.
    pub(in crate::lower) fn assign_temp_place(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirPlace {
        MirPlace::temp(self.assign_new_temp(kind, ty, span))
    }

    /// Get the semantic payload type of an analyzed nullable expression.
    ///
    /// `None` covers both a missing expression type and a carrier not recognized by
    /// `nullable_inner`; access markers are not peeled here and no diagnostic is emitted.
    fn nullable_inner_ty(&self, expr: &HirExpression) -> Option<MirType> {
        let ty = expr.ty?;
        self.types.nullable_inner(ty).map(MirType::semantic)
    }
}

/// Enumerate an ascending integer range with a strictly positive step.
///
/// A nonpositive step returns `None`. A start beyond the endpoint returns an empty vector; equality
/// contributes one coordinate only when inclusive. Checked addition stops at `i128` overflow after
/// retaining the current coordinate, because every further ascending coordinate is unrepresentable.
/// There is no allocation cap here; callers are expected to supply small analyzed register ranges.
fn enumerate_literal_range(start: i128, end: i128, step: i128, inclusive: bool) -> Option<Vec<i128>> {
    if step <= 0 {
        return None;
    }
    let mut coordinates = Vec::new();
    let mut coordinate = start;
    while coordinate < end || (inclusive && coordinate == end) {
        coordinates.push(coordinate);
        let Some(next) = coordinate.checked_add(step) else {
            break;
        };
        coordinate = next;
    }
    Some(coordinates)
}

#[cfg(test)]
#[path = "place_test.rs"]
mod place_test;

/// Detect range syntax at the bracket boundary, including direct range slots in an array.
///
/// This does not consult types or recurse into nested slot expressions. Host slice dispatch and
/// device range rejection share it so a range-bearing slot list cannot become a coordinate read.
fn tensor_bracket_index_has_range(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => elements.iter().any(|element| {
            matches!(
                element,
                HirArrayElement::Expr(slot) if matches!(slot.kind, HirExpressionKind::Range { ..})
            )
        }),
        _ => false,
    }
}

#[cfg(test)]
#[path = "window_guard_test.rs"]
mod window_guard_test;

#[cfg(test)]
#[path = "kernel_vector_slice_test.rs"]
mod kernel_vector_slice_test;
