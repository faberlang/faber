//! Turn one admitted top-level device lane region into launch-shaped MIR.
//!
//! In device kernel lowering a top-level `Itera` with a lane binder is the launch grid,
//! not a sequential CFG loop. `prepare_lane_region` scans the analyzed body before normal
//! visitation, adds a compiler-internal `Lane` parameter, and records the region by span.
//! `control.rs` and `expr.rs` consult that record when dispatching loops and reductions.
//! Host lowering bypasses this preparation and retains ordinary sequential iteration.
//!
//! A lane loop evaluates/materializes its ranked tensor source once, obtains extents from
//! literal axes or `TensorExtent` temps, guards the flattened lane against their product,
//! and returns immediately when out of range. In-range lanes bind row-major coordinates
//! (last axis fastest), read the element through a flat `Index` projection, and inline the
//! body once. Both break and continue target the end of this single-lane body.
//!
//! Reductions are a different region shape: bare/coalesced/assigned whole-grid reductions
//! and grouped sum/count forms are recognized here. This module routes their identity and
//! store type into `control.rs`, which constructs the `FilumReduce` grid node. Unlike lane
//! loops, reduction nodes must retain inactive lanes for barrier participation, so their
//! contribution/guard behavior belongs to reduction lowering, not the early return here.
//! Post-reduction statements remain eligible; a second region or substantive work after
//! a lane loop is refused because it would require an unsupported whole-grid launch split.
//!
//! Inputs must be analyzed HIR with matching type/symbol arenas and device admission facts.
//! `lower.rs` interns the u32 lane word before builders borrow the type table. Lane/grid
//! arithmetic uses that word while named coordinates retain the program's integer carrier;
//! this module does not itself prove extent products fit u32. Region metadata records local
//! coordinate ranges and, when recoverable, the source local for later ABI/domain mapping.
//!
//! Failures append named or unsupported `MirError`s, or propagate `None` from missing facts
//! and failed child lowering; there is no rollback or independent admission proof here.
//! All effects are in-memory MIR/metadata construction, not GPU launches, files, or processes.
//! Whole-program validation in `lower.rs` and subsequent device consumers own later checks.

use super::control::CollectionIteraKind;
use super::{
    BreakableContext, DefId, FunctionBuilder, HirBinOp, HirBlock, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirIteraMode, HirStatement, HirStatementKind, HirVisitor, LocalBinding, MirBinOp,
    MirCollectionOp, MirConstant, MirError, MirFilumForm, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTerminatorKind, MirType, MirValueKind,
    NumericWidth, OpenBlock, Primitive, Span, Symbol, TypeId, TypeTable,
};

/// Stable issue for multiple top-level lane regions in one device body.
///
/// Preparation reports the second region as primary and the first as its definition span.
/// No lane parameter or region record is added on this failure.
pub const LANE_FORM_SECOND_REGION_ISSUE: &str = "lane_form_second_region";
/// Stable issue for work after a lane loop that would need whole-grid synchronization.
///
/// Preparation reports the trailing construct and the loop's span; reductions are exempt,
/// as are the explicitly ignored no-op/empty-return and returned-alias statement shapes.
pub const LANE_FORM_POST_LOOP_ISSUE: &str = "lane_form_post_loop_statement";
/// Stable issue used by `control.rs` when a kernel call-default is not a checked tensor read.
///
/// That route supports a bounds-based value select, not general failable-call unwinding.
pub(crate) const KERNEL_CALL_DEFAULT_PENDING_ISSUE: &str = "kernel_call_default_pending";
/// Stable issue used by reduction lowering for a lane reduction nested in a lane region.
///
/// It identifies a refused device composition, not lack of sequential host reduction support.
pub const LANE_FORM_NESTED_REDUCE_ISSUE: &str = "lane_form_nested_reduce";

/// Stable issue for device `first` reductions without an earliest-lane/optional-result recipe.
///
/// Emitted by `control.rs`; a generic grid reduction must not approximate first-match order.
pub const FIRST_REDUCE_DEVICE_ISSUE: &str = "first_reduce_device_unsupported";

/// Ensure the type arena contains the unsigned 32-bit integer used for device lanes.
///
/// Called by `lower.rs` on its owned arena before function builders borrow it immutably.
/// Interning an existing type reuses it; this emits no MIR or diagnostic and performs no I/O.
pub(crate) fn ensure_lane_word_type(types: &mut TypeTable) {
    types.sized_numeric(Primitive::Numerus, NumericWidth::U32);
}

/// Look up the pre-interned device lane/grid word without mutating the borrowed arena.
///
/// `None` means preparation of this companion type was omitted, not an inferred width.
fn lane_word(types: &TypeTable) -> Option<TypeId> {
    types.find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
}

/// Builder-local identity and lowering metadata for one admitted device lane region.
///
/// Created only after the pre-scan accepts a single region and finds the lane word type.
/// Local IDs and coordinate ranges belong to this function, not the whole program.
#[derive(Debug, Clone, Copy)]
pub(super) struct LaneRegion {
    /// Span used as the region's dispatch key, including an outer reduction wrapper.
    /// Preparation and subsequent expression dispatch must preserve this span.
    pub span: Span,
    /// Local slot for the added compiler-internal u32 `Lane` builtin parameter.
    pub lane: MirLocalId,
    /// Half-open local-ID range of the program-visible coordinate binders.
    /// `None` means these binders have not been recorded by lane-loop lowering.
    pub coordinate_locals: Option<(MirLocalId, MirLocalId)>,
    /// Local identifying the tensor domain: the materialized local, or a recovered
    /// shift-view base local. Later code resolves it to an ABI resource through aliases.
    /// `None` means no local has been recorded or the temporary's base could not be traced;
    /// it does not imply an empty tensor domain.
    pub source_local: Option<MirLocalId>,
}

/// Recognize a region carried by a top-level statement without traversing nested bodies.
///
/// Expression statements admit loops and reductions, including assignment RHS reductions.
/// Local initializers and returned values admit grouped sum/count reductions only.
/// `None` means this statement shape does not designate a region.
fn lane_loop(statement: &HirStatement) -> Option<&HirExpression> {
    match &statement.kind {
        HirStatementKind::Expr(expr) => tail_lane_loop(expr),
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .and_then(|expr| grouped_grid_reduction(expr).map(|_| expr)),
        // A grouped grid reduction can be the returned tensor itself. The
        // function result buffer is its destination, so the return belongs to
        // the region rather than being classified as post-region work.
        HirStatementKind::Redde(Some(expr)) if grouped_grid_reduction(expr).is_some() => Some(expr),
        _ => None,
    }
}

/// Recognize an expression/tail region, unwrapping an assignment only for reductions.
///
/// A plain loop must be an `Ex` iteration with lane metadata; nested blocks are not searched.
fn tail_lane_loop(expr: &HirExpression) -> Option<&HirExpression> {
    if matches!(
        &expr.kind,
        HirExpressionKind::Itera { filum: Some(_), mode: HirIteraMode::Ex, .. }
    ) {
        return Some(expr);
    }
    let candidate = match &expr.kind {
        HirExpressionKind::Assign(_, value) => value.as_ref(),
        _ => expr,
    };
    grid_reduction(candidate).is_some().then_some(candidate)
}

/// Find the reduction node under a region's optional narrowing and coalesce wrappers.
///
/// A coalesce RHS is the reduction identity, not a separate post-region expression.
/// Ungrouped lane reductions and grouped sum/count reductions are recognized; `None`
/// means no supported reduction shape, without producing a diagnostic.
fn grid_reduction(expr: &HirExpression) -> Option<&HirExpression> {
    let expr = peel_implicit_narrowing(expr);
    let reduction = match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, _) => lhs.as_ref(),
        _ => expr,
    };
    matches!(
        &reduction.kind,
        HirExpressionKind::Reduction { filum: Some(_), group: None, .. }
    )
    .then_some(reduction)
    .or_else(|| grouped_grid_reduction(reduction))
}

/// Recognize a grouped lane sum/count without unwrapping conversions or coalesces.
///
/// Other grouped operators do not have this top-level grid-region shape.
fn grouped_grid_reduction(expr: &HirExpression) -> Option<&HirExpression> {
    matches!(
        &expr.kind,
        HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum | radix_hir::HirReductionOp::Count,
            filum: Some(_),
            group: Some(_),
            ..
        }
    )
    .then_some(expr)
}

/// Peel one implicit conversion at a sized store boundary, leaving explicit casts intact.
///
/// Region recognition needs the reduction inside that wrapper; its narrowed cell type is
/// supplied separately when emitting the node. This does not recursively normalize HIR.
fn peel_implicit_narrowing(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Conversio { source, implicit: Some(_), .. } => source,
        _ => expr,
    }
}

/// Whether a recognized region uses a reduction node, permitting work after that node.
///
/// Lane loops have no corresponding whole-grid synchronization boundary.
fn is_reduce_region(expr: &HirExpression) -> bool {
    grid_reduction(expr).is_some()
}

impl FunctionBuilder<'_> {
    /// Prepare a fresh device builder for its body's single top-level lane region.
    ///
    /// Call after ordinary parameters are bound and before visiting the body. Host mode or
    /// no recognized region makes no change. A second region or disallowed trailing work
    /// appends a named error and leaves the lane parameter/record uncreated; a missing lane
    /// word appends a missing-type error. Success adds the parameter and records the span,
    /// with coordinate/domain metadata still absent. This pre-scan is not full device
    /// admission and does not validate region bodies or clear an earlier region record.
    pub(super) fn prepare_lane_region(&mut self, body: &HirBlock) {
        if !self.is_device_lowering() {
            return;
        }
        let mut regions: Vec<&HirExpression> = body.statements.iter().filter_map(lane_loop).collect();
        if let Some(tail) = body.expr.as_deref().and_then(tail_lane_loop) {
            regions.push(tail);
        }
        let Some(first) = regions.first().copied() else {
            return;
        };
        if let Some(second) = regions.get(1) {
            self.errors.push(MirError {
                message: "a kernel with a second top-level `thread lane` loop needs a whole-grid launch split, \
                          which does not exist yet"
                    .to_owned(),
                issue: LANE_FORM_SECOND_REGION_ISSUE.to_owned(),
                span: second.span,
                definition_span: Some(first.span),
            });
            return;
        }
        // Work after a loop can depend on completion of the whole grid. A reduction
        // region is exempt because its node supplies an explicit launch split point.
        let returned_alias = body.statements.iter().find_map(|statement| {
            let HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            local
                .init
                .as_ref()
                .filter(|init| init.span == first.span)
                .map(|_| local.def_id)
        });
        let after_loop = body
            .statements
            .iter()
            .skip_while(|statement| lane_loop(statement).is_none_or(|expr| expr.span != first.span))
            .skip(1)
            .find(|statement| {
                let returns_alias = returned_alias.is_some_and(|alias| {
                    matches!(
                        &statement.kind,
                        HirStatementKind::Redde(Some(expr))
                            if matches!(&expr.kind, HirExpressionKind::Path(def_id) if *def_id == alias)
                    )
                });
                !returns_alias && !matches!(statement.kind, HirStatementKind::Tacet | HirStatementKind::Redde(None))
            });
        let trailing = body.expr.as_deref().filter(|expr| expr.span != first.span);
        let post_region = if is_reduce_region(first) {
            None
        } else {
            after_loop
                .map(|statement| statement.span)
                .or(trailing.map(|expr| expr.span))
        };
        if let Some(span) = post_region {
            self.errors.push(MirError {
                message: "a statement after the top-level `thread lane` loop depends on the whole grid, which \
                          needs a launch split that does not exist yet"
                    .to_owned(),
                issue: LANE_FORM_POST_LOOP_ISSUE.to_owned(),
                span,
                definition_span: Some(first.span),
            });
            return;
        }
        let region_kind = grid_reduction(first).map_or(&first.kind, |reduction| &reduction.kind);
        let (HirExpressionKind::Itera { filum: Some((def_id, name)), .. }
        | HirExpressionKind::Reduction { filum: Some((def_id, name)), .. }) = region_kind
        else {
            return;
        };
        // The lane id is the 32-bit global invocation id the device launches.
        let Some(lane_ty) = lane_word(self.types) else {
            self.errors
                .push(MirError::missing_type(first.span, "device lane word (u32 numerus)"));
            return;
        };
        let lane = self.next_local_id();
        self.add_lane_param(*def_id, *name, lane_ty, first.span);
        self.lane_region = Some(LaneRegion { span: first.span, lane, coordinate_locals: None, source_local: None });
    }

    /// Compare `expr.span` to the prepared region's span; false if no region was prepared.
    ///
    /// This is a span-key comparison, not structural equality or an HIR-ID lookup. Callers
    /// must preserve the pre-scanned wrapper span through ordinary expression dispatch.
    pub(super) fn is_lane_region(&self, expr: &HirExpression) -> bool {
        self.lane_region
            .is_some_and(|region| region.span == expr.span)
    }

    /// Lower a grid reduction directly at an implicit store's narrowed cell type.
    ///
    /// The caller supplies the reduction source and the outer narrowing expression whose
    /// type is the destination carrier. Device admission must already have established
    /// that the result fits; this helper does not prove the range. A coalesce RHS overrides
    /// a node-carried identity. The emitted reduction uses no separate wide result and
    /// checked conversion. Returns `None` when the source is not a recognized reduction,
    /// `Some(None)` when its lowering fails, and `Some(Some(operand))` on success.
    pub(super) fn lower_grid_reduce_store(
        &mut self,
        source: &HirExpression,
        narrowing: &HirExpression,
    ) -> Option<Option<MirOperand>> {
        let reduction = grid_reduction(source)?;
        let HirExpressionKind::Reduction {
            op,
            source: tensor,
            coordinates,
            filum: Some(filum),
            binding,
            body,
            identity,
            ..
        } = &reduction.kind
        else {
            return None;
        };
        let identity = match &source.kind {
            HirExpressionKind::Binary(HirBinOp::Coalesce, _, identity) => Some(identity.as_ref()),
            _ => identity.as_deref(),
        };
        Some(self.lower_filum_reduce_expr(
            &super::control::FilumReduceLowering {
                op: *op,
                form: MirFilumForm::Grid,
                source: tensor,
                group: None,
                coordinates,
                filum,
                binding: binding.as_ref(),
                body: body.as_ref(),
                identity,
            },
            narrowing,
        ))
    }

    /// Lower a pre-scanned `Coalesce(Reduction, identity)` as a grid reduction node.
    ///
    /// `identity` is passed into reduction lowering for inactive lanes, not evaluated as
    /// an ordinary coalesce after the node. `expr` supplies the result type/span. The caller
    /// must select an admitted grid region; a non-reduction or missing lane binder returns
    /// `None` without a diagnostic, and delegated lowering can also return `None`.
    pub(super) fn lower_grid_reduce_coalesce(
        &mut self,
        reduction: &HirExpression,
        identity: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Reduction { op, source, coordinates, filum: Some(filum), binding, body, .. } =
            &reduction.kind
        else {
            return None;
        };
        self.lower_filum_reduce_expr(
            &super::control::FilumReduceLowering {
                op: *op,
                form: MirFilumForm::Grid,
                source,
                group: None,
                coordinates,
                filum,
                binding: binding.as_ref(),
                body: body.as_ref(),
                identity: Some(identity),
            },
            expr,
        )
    }

    /// Materialize source-axis extents in order for a ranked, non-matrix tensor place.
    ///
    /// `source_ty` must describe `tensor` in the matching arena. Success returns a nonempty
    /// vector of rank `coordinate_count`, using constants for literal axes and one lane-word
    /// `TensorExtent` temp per dynamic axis. Reduction nodes carry these operands to let
    /// emitters compute the count in-kernel. Unsupported sources and rank/count mismatch
    /// append errors; a missing lane word or unrepresentable axis index returns `None`.
    pub(super) fn lane_form_extents(
        &mut self,
        tensor: &MirPlace,
        source_ty: TypeId,
        coordinate_count: usize,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let CollectionIteraKind::Shaped { rank, literal, matrix: false, .. } =
            self.classify_collection_itera(source_ty, HirIteraMode::Ex, coordinate_count)
        else {
            self.errors.push(MirError::unsupported(
                span,
                "thread lane reduce over a source that is not a ranked tensor",
            ));
            return None;
        };
        if rank == 0 || rank != coordinate_count {
            self.errors.push(MirError::unsupported(
                span,
                "thread lane reduce coordinate count differs from rank",
            ));
            return None;
        }
        let word = MirType::semantic(lane_word(self.types)?);
        let mut extents = Vec::with_capacity(rank);
        for axis in 0..rank {
            extents.push(match literal.as_deref() {
                Some(dimensions) => MirOperand::Constant(MirConstant::Int(dimensions[axis])),
                None => self.assign_temp(
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(tensor.clone()),
                        axis: u32::try_from(axis).ok()?,
                    },
                    word,
                    span,
                ),
            });
        }
        Some(extents)
    }

    /// Emit one guarded lane's coordinate/element bindings and inline its loop body.
    ///
    /// Requires a prepared matching region and an analyzed, nonzero-rank tensor whose rank
    /// equals `coordinates.len()`; matrices are rejected. `binding`/`name` identify the
    /// element binder. The source is evaluated once, and region coordinate/source metadata
    /// is updated as locals are allocated. Out-of-grid lanes return; break/continue both
    /// end this lane's body. Success selects the body-done block and returns unit.
    ///
    /// Unsupported source/rank forms append errors. No prepared region, absent source type
    /// or lane word, axis-index conversion failure, and child failure can return `None`;
    /// already-emitted MIR and metadata are not rolled back. Scope admission and u32 grid
    /// arithmetic bounds are caller obligations, not established by this helper.
    pub(super) fn lower_lane_form_itera(
        &mut self,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let region = self.lane_region?;
        let span = expr.span;
        let iter_ty = iter.ty?;
        let CollectionIteraKind::Shaped { element, rank, literal, matrix: false } =
            self.classify_collection_itera(iter_ty, HirIteraMode::Ex, coordinates.len())
        else {
            self.errors.push(MirError::unsupported(
                iter.span,
                "thread lane loop over a source that is not a ranked tensor",
            ));
            return None;
        };
        if rank == 0 || rank != coordinates.len() {
            self.errors.push(MirError::unsupported(
                iter.span,
                "thread lane loop coordinate count differs from rank",
            ));
            return None;
        }
        // The grid uses u32, while named binders retain the program's int
        // carrier. Checked i32 uses are materialized at the coordinate seam.
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let word = MirType::semantic(lane_word(self.types)?);
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let element_ty = MirType::semantic(element);

        let source = self.lower_expr_value(iter)?;
        let tensor = self.materialize_operand_place(source, MirType::semantic(iter_ty), iter.span);
        // A shift view (`src.shift(s).limes<P>()`) has its base tensor's shape
        // and no storage of its own, so iterating one has the base parameter
        // for its domain — the same reading the device shift-view fold takes
        // when it retargets the view's extents and reads onto the base.
        let source_local = match &tensor.base {
            MirPlaceBase::Local(local) => Some(*local),
            MirPlaceBase::Temp(_) => view_base_local(&self.blocks, &tensor.base),
        };
        self.lane_region.as_mut()?.source_local = source_local;

        // Reuse the same shape operands for the grid guard and coordinate decoding;
        // neither may derive a different domain from the materialized source.
        let mut extents = Vec::with_capacity(rank);
        for axis in 0..rank {
            let extent = match literal.as_deref() {
                Some(dimensions) => MirOperand::Constant(MirConstant::Int(dimensions[axis])),
                None => self.assign_temp(
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(tensor.clone()),
                        axis: u32::try_from(axis).ok()?,
                    },
                    word,
                    span,
                ),
            };
            extents.push(extent);
        }
        let lane = MirOperand::Place(MirPlace::local(region.lane));
        let mut total = extents[0].clone();
        for extent in &extents[1..] {
            total = self.binary_temp(MirBinOp::Mul, total, extent.clone(), word, span);
        }

        // Guard before coordinate division/remainder: zero-length domains must return
        // without decoding coordinates or touching element storage.
        let guard = self.binary_temp(MirBinOp::GtEq, lane.clone(), total, bivalens, span);
        let exit_id = self.fresh_block(span);
        let body_id = self.fresh_block(body.span);
        let done_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: guard, then_block: exit_id, else_block: body_id },
            span,
        );
        self.switch_to(exit_id);
        self.terminate_current(MirTerminatorKind::Return(None), span);
        self.switch_to(body_id);

        // Decode from the last axis so row-major coordinates agree with the flat read.
        let mut remainder = lane.clone();
        let mut values: Vec<Option<MirOperand>> = vec![None; rank];
        for axis in (1..rank).rev() {
            values[axis] = Some(self.binary_temp(MirBinOp::Mod, remainder.clone(), extents[axis].clone(), word, span));
            remainder = self.binary_temp(MirBinOp::Div, remainder, extents[axis].clone(), word, span);
        }
        values[0] = Some(remainder);
        let coordinate_start = self.next_local_id();
        for (axis, (def_id, coordinate_name)) in coordinates.iter().enumerate() {
            let local = self.next_local_id();
            self.locals.push(MirLocalDecl {
                id: local,
                name: Some(*coordinate_name),
                ty: numerus,
                mutable: true,
                span,
            });
            self.bindings
                .insert(*def_id, LocalBinding { local, ty: numerus });
            let value = values[axis].take()?;
            self.assign(MirPlace::local(local), value, numerus, span);
        }

        let coordinate_end = self.next_local_id();
        self.lane_region.as_mut()?.coordinate_locals = Some((coordinate_start, coordinate_end));

        // The flat lane already identifies the element: keep a device Index place
        // instead of issuing a host-style TensorGet with reconstructed coordinates.
        let element_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: element_local, name: Some(name), ty: element_ty, mutable: true, span });
        self.bindings
            .insert(binding, LocalBinding { local: element_local, ty: element_ty });
        let mut read = tensor;
        read.projections.push(MirProjection::Index(lane));
        self.assign(MirPlace::local(element_local), MirOperand::Place(read), element_ty, span);

        // One invocation has no next grid element to visit. Both loop exits therefore
        // finish this lane's body rather than introducing sequential grid iteration.
        self.breakables.push(BreakableContext {
            perge_target: Some(done_id),
            rumpe_target: done_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.visit_block(body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(done_id), span);
        self.switch_to(done_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }
}

/// Recover a shift view's base local through limes wrappers and whole-value copies.
///
/// This is a bounded construction-pattern search over emitted statements, not alias or
/// reaching-definition analysis. It returns `None` for unsupported chains, absent writes,
/// or chains exceeding the recursion budget. The caller handles direct source locals.
fn view_base_local(blocks: &[OpenBlock], base: &MirPlaceBase) -> Option<MirLocalId> {
    view_base_chain(blocks, base, 0)
}

/// Follow the first whole-storage definition in block/statement order, up to depth eight.
///
/// Only limes wrappers, simple operand copies, and shifts with a direct unprojected local
/// base are recognized. Multiple writes are not resolved by dominance or execution order;
/// callers must use this for the temporary construction patterns it recognizes.
fn view_base_chain(blocks: &[OpenBlock], base: &MirPlaceBase, depth: u32) -> Option<MirLocalId> {
    if depth > 8 {
        return None;
    }
    let definition = blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find(|statement| defines(statement, base))?;
    match &definition.kind {
        MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
            MirIntrinsic::TensorLimes(_) => view_base_operand(blocks, call.args.first()?, depth),
            // The shift's base is the tensor parameter itself.
            MirIntrinsic::Collection(MirCollectionOp::TensorShift) => match call.args.first()? {
                MirOperand::Place(place) if place.projections.is_empty() => match &place.base {
                    MirPlaceBase::Local(local) => Some(*local),
                    MirPlaceBase::Temp(_) => None,
                },
                _ => None,
            },
            _ => None,
        },
        MirStatementKind::Assign { value, .. } => match &value.kind {
            MirValueKind::Operand(operand) => view_base_operand(blocks, operand, depth),
            _ => None,
        },
        _ => None,
    }
}

/// Follow an unprojected place or temp operand, charging one step to the chain budget.
///
/// Constants, block-local value operands, and projections cannot identify a base local here.
fn view_base_operand(blocks: &[OpenBlock], operand: &MirOperand, depth: u32) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(place) if place.projections.is_empty() => view_base_chain(blocks, &place.base, depth + 1),
        MirOperand::Temp(temp) => view_base_chain(blocks, &MirPlaceBase::Temp(*temp), depth + 1),
        _ => None,
    }
}

/// Whether an assignment, aggregate construction, or runtime call writes exactly `base`.
///
/// Projected writes and ordinary function calls are deliberately excluded: the view-chain
/// recognizer only understands whole-storage definitions produced by its supported patterns.
fn defines(statement: &MirStatement, base: &MirPlaceBase) -> bool {
    let place = match &statement.kind {
        MirStatementKind::Assign { place, .. } | MirStatementKind::Construct { destination: place, .. } => place,
        MirStatementKind::RuntimeCall { destination, .. } => match destination {
            Some(place) => place,
            None => return false,
        },
        MirStatementKind::Call { .. } => return false,
    };
    place.projections.is_empty() && place.base == *base
}
