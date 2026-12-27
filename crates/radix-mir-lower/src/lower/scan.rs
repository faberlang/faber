//! Sequential host scan construction and pre-interning of grouped accumulator-map types.
//!
//! Expression dispatch in `expr.rs` reaches `lower_scan_expr` with analyzed HIR and an open
//! `FunctionBuilder` frontier. Host-kernel routing expands tensor or matrix scans to MIR loops;
//! all other routing delegates to `scan_device.rs`. `ensure_scan_types` runs from `lower.rs` before
//! builders borrow the type table. It extends the lowering-owned arena, not the analyzed input.
//!
//! Coordinate arity, compatible term returns, and the tensor result type must already be checked
//! by semantic analysis. Bounds come from literal shape axes or one runtime shape query. The
//! source expression is lowered once and made addressable; existing source storage is reused,
//! not snapshotted. Each visited cell contributes one prefix stored at its original coordinate,
//! even for reverse traversal. A zero-sized source produces an allocated empty result without
//! executing the term. Group-domain presence is checked, but host state stores only observed keys;
//! the recorded domain's extents and minima are not used to lay out that state. A tuple key keeps
//! group-axis order, whereas scan coordinates follow last-axis-fastest source order.
//!
//! Terms pass the structural totality gate below; semantic analysis separately owns their effect
//! restrictions and return-type agreement. `stmt.rs` redirects valued returns into a local so the
//! loop can combine and store them; `control.rs` owns the shared bucket combination. Coordinates
//! and the element binder receive locals here, but the scan's `filum` binder is not installed.
//! A term that reads that binder cannot resolve it as a scan-local value on this path. A completed
//! host construction restores outer bindings and return contexts and selects the loop exit;
//! returning an operand does not certify that the builder's error list is empty.
//!
//! Unsupported cases append `MirError` values. Missing types or failed child lowering can also
//! return `None`; construction and temporary bindings are not rolled back on failure. Only MIR and
//! builder state are produced here: collection calls do not execute during lowering, and there is
//! no file I/O or process launch. `lower.rs` validates the assembled program before consumer access.
use super::expr::HirExpressionLoweringVisitor;
use super::{
    FilumCapture, FunctionBuilder, HirBlock, HirExpression, HirExpressionKind, HirStatement, HirStatementKind,
    LocalBinding, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirCollectionOp, MirConstant,
    MirError, MirIntrinsic, MirLocalDecl, MirOperand, MirPlace, MirTerminatorKind, MirType, Primitive, ReductionBucket,
    ReductionFoldContext, Span, Type, TypeId, TypeTable,
};
use radix_hir::visit::HirVisitor;
use radix_hir::{HirReductionOp, HirScanTotal, HirSortDirection};
use radix_types::i64s_from_literal_index;

#[path = "scan_ordered.rs"]
mod ordered;

/// Intern the sparse accumulator-map types needed by grouped scans in `hir`.
///
/// Called before function construction with the lowering-owned copy of the analyzed type table.
/// A single typed key keeps its type; zero or multiple typed keys use an ordered tuple. Only a
/// directly recorded `Type::Tensor` result contributes a map type; result aliases are not peeled.
/// Missing key types are omitted from the collected key list, not diagnosed, so this preparation
/// does not establish that the scan can lower. It prepares maps for both routes and leaves HIR
/// unchanged; coordinate-list and shape-query types are prepared separately in `lower.rs`.
/// Repeated requests use type interning rather than creating distinct map identities. The later
/// builder only looks up these rows because it borrows the arena immutably.
pub(super) fn ensure_scan_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    // Separate immutable HIR traversal from the mutable type-table extension pass.
    /// Pending key/result type IDs, all relative to the arena supplied to this pass.
    struct Collect(Vec<(Vec<TypeId>, TypeId, bool)>);
    impl HirVisitor for Collect {
        /// Include nested scans too; a containing scan does not own their accumulator maps.
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Scan { group: Some(group), directive, .. } = &expr.kind
                && let Some(result) = expr.ty
            {
                let keys = radix_hir::reduction_group_keys(group)
                    .iter()
                    .filter_map(|key| key.ty)
                    .collect();
                self.0
                    .push((keys, result, *directive == radix_hir::HirFilumDirective::Ordered));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut collector = Collect(Vec::new());
    radix_hir::visit::walk_program(&mut collector, hir);
    let integer = types.primitive(Primitive::Int);
    for (keys, result, ordered) in collector.0 {
        let Type::Tensor(element, _) = types.get(result) else {
            continue;
        };
        let element = *element;
        let key = if keys.len() == 1 {
            keys[0]
        } else {
            types.intern(Type::Tuple(keys))
        };
        types.intern(Type::Map(key, element));
        if ordered {
            types.intern(Type::Map(key, integer));
        }
    }
}

impl FunctionBuilder<'_> {
    /// Lower a scan to a sequential host CFG, or delegate when the route requests device form.
    ///
    /// Requires an open frontier, analyzed source/result/term types, coordinate bindings consistent
    /// with the source rank, and the grouped map types prepared by `ensure_scan_types`. The source
    /// is made addressable once; the output has source-axis bounds and one stored prefix per visited
    /// cell. Grouped state is sparse even though a finite `group_domain` is required for admission.
    /// The term type and accumulator type are distinct: a count consumes booleans and stores integers.
    /// The domain is an admission fact, not a host bucket-allocation recipe. Prefix state is keyed
    /// by each evaluated key, so recurrent keys resume their own prefix even when visits interleave.
    /// Terms and keys are not skipped for an already decisive `All`/`Any` prefix: every source
    /// cell still needs its output. Inclusive/exclusive changes the store's position around the
    /// fold, not whether the term runs. Descending traversal reverses the flattened visit order,
    /// not the result tensor's shape or coordinate convention.
    ///
    /// # Errors
    /// Returns `None` for non-scan input, absent required facts, child failure, or a rejected scan.
    /// Unsupported operators, exclusive extrema, unbounded groups, non-total terms, and non-tensor
    /// or non-matrix sources record errors. Emitted MIR is not rolled back; outer bindings are
    /// restored only on the successful host path.
    ///
    /// # Panics
    /// A coordinate list longer than the literal shape can index past the bounds vector during CFG
    /// construction. Semantic coordinate-arity checking must exclude this malformed HIR.
    pub(super) fn lower_scan_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::Scan {
            op,
            total,
            source,
            coordinates,
            group,
            group_domain,
            order,
            binding,
            body,
            directive,
            ..
        } = &expr.kind
        else {
            return None;
        };
        let ordered = *directive == radix_hir::HirFilumDirective::Ordered;
        if if ordered {
            self.is_device_lowering()
        } else {
            !self.is_host_kernel_lowering()
        } {
            return self.lower_device_scan_expr(expr);
        }
        if matches!(order, radix_hir::HirSortDirection::Param(_)) {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_order_unsupported"));
            return None;
        }
        if matches!(
            op,
            HirReductionOp::ArgMax | HirReductionOp::ArgMin | HirReductionOp::First | HirReductionOp::Param(_)
        ) {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_operator_unsupported"));
            return None;
        }
        if *total == HirScanTotal::Exclusive && matches!(op, HirReductionOp::Max | HirReductionOp::Min) {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_exclusive_extremum_unsupported"));
            return None;
        }
        if group.is_some() && group_domain.is_none() {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_group_domain_unbounded"));
            return None;
        }
        if !scan_term_is_total(body) {
            self.errors
                .push(MirError::unsupported(expr.span, "scan_term_return_not_total"));
            return None;
        }
        let span = expr.span;
        let source_ty = self.types.peel_access_marker(source.ty?).1;
        let (Type::Tensor(element, shape) | Type::Matrix(element, shape)) = self.normalized_type(source_ty) else {
            self.errors
                .push(MirError::unsupported(span, "scan_source_not_tensor"));
            return None;
        };
        let (element, shape) = (*element, *shape);
        let result_ty = MirType::semantic(expr.ty?);
        let Type::Tensor(result_element, _) = self.normalized_type(expr.ty?) else {
            return None;
        };
        let accumulator_ty = MirType::semantic(*result_element);
        let term_ty = scan_term_type(body)?;
        let combine = if ordered {
            let combine = ordered::ScanCombine::new(self, *op, accumulator_ty);
            if (term_ty != accumulator_ty && *op != HirReductionOp::Count) || combine.is_none() {
                self.errors.push(MirError::not_yet(
                    span,
                    "ordered thread scan with another accumulator type on the host",
                ));
                return None;
            }
            combine
        } else {
            None
        };
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
        let dimensions = i64s_from_literal_index(shape, self.types);
        let value = self.lower_expr_value(source)?;
        let source = self.materialize_operand_place(value, MirType::semantic(source_ty), span);
        let bounds = self.tensor_axis_bounds(&source, dimensions.as_deref(), coordinates.len(), span)?;
        let dims = self.scan_index_list(bounds.clone(), span)?;
        let zero = self.scan_zero(accumulator_ty);
        let initial = match op {
            HirReductionOp::Product => match zero {
                MirConstant::Float(_) => MirConstant::Float(1.0),
                _ => MirConstant::Int(1),
            },
            HirReductionOp::All => MirConstant::Bool(true),
            _ => zero.clone(),
        };
        // Allocate by source shape, not traversal order: reverse scans still write to source cells.
        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            result_ty,
            span,
        );
        let output = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![seed, MirOperand::Constant(zero.clone()), dims],
            result_ty,
            span,
        );
        let mut length = MirOperand::Constant(MirConstant::Int(1));
        for bound in &bounds {
            length = self.binary_temp(MirBinOp::Mul, length, bound.clone(), integer, span);
        }
        let grouped_schedule =
            if let (Some(group), Some(domain), Some(combine)) = (group, group_domain, combine.clone()) {
                let groups = domain.key_domains.iter().try_fold(1i64, |groups, domain| {
                    let (_, extent) = super::scan_device::scan_device_key_domain(*domain)?;
                    groups.checked_mul(i64::try_from(extent).ok()?)
                });
                let Some(groups) = groups else {
                    self.errors.push(MirError::not_yet(
                        span,
                        "ordered thread scan with an oversized group domain on the host",
                    ));
                    return None;
                };
                let key_ty = self.scan_key_type(group)?;
                Some(ordered::GroupCarries::new(self, key_ty, groups, length.clone(), combine, span)?)
            } else {
                None
            };
        let saved_bindings = self.bindings.clone();
        let coordinate_ty = coordinates
            .first()
            .and_then(|(id, _)| super::control::reduction_coordinate_type(Some(body), group.as_deref(), *id))
            .map_or(integer, MirType::semantic);
        let mut locals = Vec::new();
        for (id, name) in coordinates {
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: Some(*name),
                ty: coordinate_ty,
                mutable: true,
                span,
            });
            self.bindings
                .insert(*id, LocalBinding { local, ty: coordinate_ty });
            locals.push(local);
        }
        let element_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: element_local,
            name: Some(binding.1),
            ty: MirType::semantic(element),
            mutable: true,
            span,
        });
        self.bindings
            .insert(binding.0, LocalBinding { local: element_local, ty: MirType::semantic(element) });
        // Only redirected value returns in `stmt.rs` initialize the term-result local. The
        // structural totality gate admits its later read without seeding a default term value.
        let term_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: term_local, name: None, ty: term_ty, mutable: true, span });
        // Extrema have no neutral prefix here. `seen` lets the shared fold take the first term
        // instead of treating the initialized zero score as an observed value.
        let bucket = ReductionBucket {
            accumulator: self.push_temp(accumulator_ty, span),
            score: self.push_temp(term_ty, span),
            seen: self.push_temp(boolean, span),
            coordinates: Vec::new(),
        };
        self.assign(
            MirPlace::temp(bucket.accumulator),
            combine
                .as_ref()
                .map_or_else(|| MirOperand::Constant(initial.clone()), ordered::ScanCombine::identity),
            accumulator_ty,
            span,
        );
        let term_zero = self.scan_zero(term_ty);
        self.assign(
            MirPlace::temp(bucket.score),
            MirOperand::Constant(term_zero.clone()),
            term_ty,
            span,
        );
        self.assign(
            MirPlace::temp(bucket.seen),
            MirOperand::Constant(MirConstant::Bool(false)),
            boolean,
            span,
        );
        // Only observed keys consume host state; a wide finite key domain need not be allocated.
        let state = if let Some(group) = group.as_deref().filter(|_| !ordered) {
            let key_ty = self.scan_key_type(group)?;
            let map_ty = self
                .types
                .find_equal(&Type::Map(key_ty, accumulator_ty.semantic_id()))?;
            Some(self.construct_temp(
                MirAggregateKind::Map,
                MirAggregateFields::Keyed(Vec::new()),
                MirType::semantic(map_ty),
                span,
            ))
        } else {
            None
        };
        let schedule = combine
            .clone()
            .filter(|_| group.is_none())
            .map(|combine| ordered::ScanCarries::new(self, combine, integer, span));
        let index = self.push_temp(integer, span);
        let descending = *order == HirSortDirection::Descending;
        let start = if descending {
            self.binary_temp(
                MirBinOp::Sub,
                length.clone(),
                MirOperand::Constant(MirConstant::Int(1)),
                integer,
                span,
            )
        } else {
            MirOperand::Constant(MirConstant::Int(0))
        };
        self.assign(MirPlace::temp(index), start, integer, span);
        let condition = self.fresh_block(span);
        let step = self.fresh_block(span);
        let yielded = self.fresh_block(span);
        let after = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        // Test before decomposing the flat index: a zero extent must skip the body rather than
        // reach the coordinate division/modulo operations with a zero divisor.
        let in_range = if descending {
            self.binary_temp(
                MirBinOp::GtEq,
                MirOperand::Temp(index),
                MirOperand::Constant(MirConstant::Int(0)),
                boolean,
                span,
            )
        } else {
            self.binary_temp(MirBinOp::Lt, MirOperand::Temp(index), length.clone(), boolean, span)
        };
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_range, then_block: step, else_block: after },
            span,
        );
        self.switch_to(step);
        // The last axis varies fastest. Reversing the flat index reverses the traversal without
        // reversing axis storage or changing where each prefix is written.
        let mut remainder = MirOperand::Temp(index);
        for axis in (0..locals.len()).rev() {
            let coordinate =
                self.binary_temp(MirBinOp::Mod, remainder.clone(), bounds[axis].clone(), coordinate_ty, span);
            self.assign(MirPlace::local(locals[axis]), coordinate, coordinate_ty, span);
            remainder = self.binary_temp(MirBinOp::Div, remainder, bounds[axis].clone(), integer, span);
        }
        let indexes = self.scan_index_list(
            locals
                .iter()
                .map(|local| MirOperand::Place(MirPlace::local(*local)))
                .collect(),
            span,
        )?;
        let loaded = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![MirOperand::Place(source), indexes.clone()],
            MirType::semantic(element),
            span,
        );
        self.assign(MirPlace::local(element_local), loaded, MirType::semantic(element), span);
        // A term's `redde` must rejoin this loop, never return from the enclosing function or
        // leak into an enclosing reduction fold.
        self.with_breakable(Some(yielded), after, None, None, |builder| {
            builder.with_return_target(
                super::ReturnTarget::ThreadCapture(FilumCapture { term_result: term_local, ty: term_ty }),
                |builder| builder.visit_block(body),
            );
        });
        self.terminate_open_current(MirTerminatorKind::Goto(yielded), span);
        self.switch_to(yielded);
        // Evaluate the key after the term, with its coordinate and element bindings still live.
        // A new key resets the bucket; an existing key reloads its own previous prefix state.
        let key = if let Some(group) = group {
            let keys = radix_hir::reduction_group_keys(group)
                .iter()
                .map(|key| self.lower_expr_value(key))
                .collect::<Option<Vec<_>>>()?;
            Some(if keys.len() == 1 {
                keys[0].clone()
            } else {
                self.construct_temp(
                    MirAggregateKind::Tuple,
                    MirAggregateFields::Ordered(keys.into_iter().map(MirAggregateItem::Operand).collect()),
                    MirType::semantic(self.scan_key_type(group)?),
                    span,
                )
            })
        } else {
            None
        };
        if let (Some(state), Some(key)) = (&state, &key) {
            // Membership is the grouped bucket's `seen` bit. Only the accumulator persists in
            // the map; extrema recover their comparison score from that same stored prefix.
            let already_present = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![state.clone(), key.clone()],
                boolean,
                span,
            );
            self.assign(MirPlace::temp(bucket.seen), already_present, boolean, span);
            self.assign(
                MirPlace::temp(bucket.accumulator),
                MirOperand::Constant(initial.clone()),
                accumulator_ty,
                span,
            );
            self.assign(MirPlace::temp(bucket.score), MirOperand::Constant(term_zero), term_ty, span);
            let existing = self.fresh_block(span);
            let ready = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(bucket.seen),
                    then_block: existing,
                    else_block: ready,
                },
                span,
            );
            self.switch_to(existing);
            let previous = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![state.clone(), key.clone()],
                accumulator_ty,
                span,
            );
            self.assign(MirPlace::temp(bucket.accumulator), previous.clone(), accumulator_ty, span);
            if matches!(op, HirReductionOp::Max | HirReductionOp::Min) {
                self.assign(MirPlace::temp(bucket.score), previous, term_ty, span);
            }
            self.terminate_current(MirTerminatorKind::Goto(ready), span);
            self.switch_to(ready);
        }
        let grouped_carry = if let (Some(schedule), Some(key)) = (&grouped_schedule, &key) {
            let mut ordinal = MirOperand::Temp(index);
            if descending {
                let end = self.binary_temp(
                    MirBinOp::Sub,
                    length.clone(),
                    MirOperand::Constant(MirConstant::Int(1)),
                    integer,
                    span,
                );
                ordinal = self.binary_temp(MirBinOp::Sub, end, ordinal, integer, span);
            }
            Some(schedule.begin(self, key, ordinal, bucket.accumulator, span))
        } else {
            None
        };
        // Exclusive scans publish the previous prefix; inclusive scans publish after the fold.
        // Keep both stores at this source coordinate, including during descending traversal.
        let publish = |builder: &mut Self| {
            let prefix = MirOperand::Temp(bucket.accumulator);
            if let Some(schedule) = &schedule {
                schedule.apply(builder, prefix, span)
            } else if let (Some(carry), Some(combine)) = (&grouped_carry, &combine) {
                combine.apply(builder, carry.clone(), prefix, span)
            } else {
                prefix
            }
        };
        if *total == HirScanTotal::Exclusive {
            let prefix = publish(self);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![output.clone(), indexes.clone(), prefix],
                vacuum,
                span,
            );
        }
        let fold = ReductionFoldContext {
            ordered: None,
            op: *op,
            term_ty,
            accumulator_ty,
            buckets: Vec::new(),
            coordinates: locals,
            coordinate_ty,
            group: None,
            group_dims: Vec::new(),
            error_tensor: None,
            dynamic_output: None,
            element: None,
        };
        let term = MirOperand::Place(MirPlace::local(term_local));
        if let Some(combine) = combine.as_ref().filter(|_| *op != HirReductionOp::Count) {
            let value = combine.apply(self, MirOperand::Temp(bucket.accumulator), term, span);
            self.assign(MirPlace::temp(bucket.accumulator), value, accumulator_ty, span);
        } else {
            self.combine_reduction_bucket(&fold, &bucket, term, span);
        }
        if *total == HirScanTotal::Inclusive {
            let prefix = publish(self);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![output.clone(), indexes, prefix],
                vacuum,
                span,
            );
        }
        if let (Some(state), Some(key)) = (state, &key) {
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![state, key.clone(), MirOperand::Temp(bucket.accumulator)],
                vacuum,
                span,
            );
        }
        if let (Some(schedule), Some(key)) = (grouped_schedule, key) {
            schedule.save(self, &key, MirOperand::Temp(bucket.accumulator), span);
        }
        if let Some(schedule) = schedule {
            schedule.advance(self, bucket.accumulator, span);
        }
        let next = self.binary_temp(
            if descending { MirBinOp::Sub } else { MirBinOp::Add },
            MirOperand::Temp(index),
            MirOperand::Constant(MirConstant::Int(1)),
            integer,
            span,
        );
        self.assign(MirPlace::temp(index), next, integer, span);
        self.terminate_open_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(after);
        self.bindings = saved_bindings;
        Some(output)
    }

    fn scan_key_type(&self, group: &HirExpression) -> Option<TypeId> {
        let types = radix_hir::reduction_group_keys(group)
            .iter()
            .map(|key| key.ty)
            .collect::<Option<Vec<_>>>()?;
        match types.as_slice() {
            [key] => Some(*key),
            _ => self.types.find_equal(&Type::Tuple(types)),
        }
    }

    /// Construct the ordered integer array consumed by tensor shape/index runtime calls.
    ///
    /// Empty input produces an empty array, not an absent operand. `None` means the required array
    /// type was unavailable and `require_array` recorded an error; this does not intern new types.
    pub(super) fn scan_index_list(&mut self, values: Vec<MirOperand>, span: Span) -> Option<MirOperand> {
        let integer = self.types.primitive(Primitive::Int);
        let ty = MirType::semantic(self.require_array(integer, span, "scan tensor coordinates")?);
        Some(self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(values.into_iter().map(MirAggregateItem::Operand).collect()),
            ty,
            span,
        ))
    }

    /// Choose a zero initializer by normalized semantic type, not a universal fold identity.
    ///
    /// Booleans use false, primitive/sized floating types use floating zero, and all other types
    /// use integer zero. This is not aggregate or policy-float default construction. The caller
    /// substitutes identities for product/all and handles extrema through `seen`.
    fn scan_zero(&self, ty: MirType) -> MirConstant {
        match self.normalized_type(ty.semantic_id()) {
            Type::Primitive(Primitive::Bool) => MirConstant::Bool(false),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
            _ => MirConstant::Int(0),
        }
    }
}

/// Take the type of the last value-bearing return visited in the term subtree.
///
/// This walk includes nested bodies and is not a return-type join or totality proof. The analyzed
/// body must already have consistent term returns. `None` means no such return supplied a type,
/// including when the last visited return expression has no recorded type; no error is added here.
fn scan_term_type(body: &HirBlock) -> Option<MirType> {
    /// Last valued return observed, rather than a type inferred for the whole block.
    struct Term(Option<TypeId>);
    impl HirVisitor for Term {
        /// Keep walking the returned expression, whose nested bodies can overwrite this type.
        fn visit_stmt(&mut self, statement: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &statement.kind {
                self.0 = value.ty;
            }
            radix_hir::visit::walk_stmt(self, statement);
        }
    }
    let mut term = Term(None);
    term.visit_block(body);
    term.0.map(MirType::semantic)
}

/// Apply the structural admission check for a term that must emit a prefix for every source cell.
///
/// Refuses break/continue anywhere in the walked term, including nested loops, but skips nested
/// scans, reductions, and closures for that escape check. A value return is recognized directly,
/// through a statement block, or through an if statement whose two blocks both return. This is
/// deliberately not general CFG reachability analysis; tail expressions alone do not qualify.
/// The escape walk and return recognition inspect different scopes: skipping a nested callable
/// for escapes does not make a return inside it count as the enclosing term's required return.
/// This gate is also independent of `scan_term_type`, whose visitor does enter nested bodies.
fn scan_term_is_total(body: &HirBlock) -> bool {
    /// Record explicit loop escapes, excluding the nested callable/collective return scopes below.
    struct Escapes(bool);
    impl HirVisitor for Escapes {
        /// Reject explicit loop escapes even when an inner loop could consume them.
        fn visit_stmt(&mut self, statement: &HirStatement) {
            if matches!(statement.kind, HirStatementKind::Continue(_) | HirStatementKind::Break(_)) {
                self.0 = true;
            }
            radix_hir::visit::walk_stmt(self, statement);
        }

        /// Nested callable/collective bodies own their escapes, so do not inspect them here.
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Scan { .. } | HirExpressionKind::Reduction { .. } | HirExpressionKind::Closure(..)
            ) {
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    /// Recognize a structurally unconditional valued return, without evaluating conditions.
    ///
    /// A recognized return makes later statements irrelevant, but this does not check whether an
    /// earlier unrecognized statement diverges. The escape walk is a separate whole-subtree gate.
    fn returns(body: &HirBlock) -> bool {
        body.statements
            .iter()
            .any(|statement| match &statement.kind {
                HirStatementKind::Return(Some(_)) => true,
                HirStatementKind::Expr(expr) => match &expr.kind {
                    HirExpressionKind::If { then_block, else_block: Some(other), .. } => {
                        returns(then_block) && returns(other)
                    }
                    HirExpressionKind::Block(inner) => returns(inner),
                    _ => false,
                },
                _ => false,
            })
    }
    let mut escapes = Escapes(false);
    escapes.visit_block(body);
    !escapes.0 && returns(body)
}
