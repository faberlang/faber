//! Launch-grid recognition and per-lane MIR construction for device callable bodies.
//!
//! `FunctionBuilder::prepare_lane_region` scans analyzed, typed HIR after ordinary parameters are
//! bound and before body visitation. It records one top-level region by `HirId` and adds a `Lane`
//! parameter containing the one-dimensional global invocation ID. Host lowering bypasses this
//! selection and keeps sequential iteration/folds in `control`; nested ordinary loops are not
//! separate launch grids. Expression dispatch in `expr` and `control` uses the recorded identity.
//!
//! A selected `Itera` region consumes a ranked, non-matrix tensor and matching coordinate binders.
//! It evaluates/materializes the source once, obtains extents, and emits this schematic MIR:
//!
//! ```text
//! E_k = literal extent or TensorExtent(src, k)
//! if lane >= E_0 * E_1 * ... { return }
//! j = lane % E_1; i = lane / E_1       (row-major coordinates)
//! v = src[lane]                       (linear Index projection)
//! <body, inline for this invocation>
//! ```
//!
//! Lane IDs and grid arithmetic use the pre-interned semantic `u32` type; named coordinates retain
//! `Numerus` storage, with typed coordinate views handled in `runtime`. Rank and coordinate count
//! are checked here, but the extent product's numeric range is not. HIR IDs, types, symbols, and
//! bindings must all belong to this builder's analyzed unit. Locals and blocks produced here are
//! function-local, and the recorded coordinate range and source local feed later lowering/metadata.
//!
//! Top-level reductions instead delegate to `control::lower_filum_reduce_expr` with grid form,
//! including recognized grouped sum/count regions. Reduction nodes carry extents and identity;
//! there is no early-return grid guard, since inactive lanes must still participate in the node's
//! synchronization. Destination stores and post-reduction statements remain ordinary MIR. Backend
//! recipes, launch scheduling, reduction term functions, and ABI resource resolution live
//! elsewhere.
//!
//! A second recognized region, executable post-loop work, missing lane type, or unsupported tensor
//! shape records `MirError`s for the enclosing lowerer. Helpers returning `None` can leave partial
//! builder state and are not recovery/rollback boundaries. These routines construct MIR and local
//! side tables only: no diagnostics are rendered, files accessed, or tools run. Composition and
//! MIR validation in `lower_analyzed_unit` still have to succeed before execution or code
//! generation.

use super::control::CollectionIteraKind;
use super::{
    BreakableContext, DefId, FunctionBuilder, HirBinOp, HirBlock, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirId, HirIteraMode, HirStatement, HirStatementKind, HirVisitor, LocalBinding,
    LoweringFailure, LoweringProbe, MirBinOp, MirCollectionOp, MirConstant, MirError, MirFilumForm, MirIntrinsic,
    MirLocalDecl, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirStatement, MirStatementKind,
    MirTerminatorKind, MirType, MirValueKind, NumericWidth, OpenBlock, Primitive, Span, Symbol, TypeId, TypeTable,
};

/// Stable issue identifier for a second recognized top-level lane region in one device body.
///
/// The rejection points at the second region and attaches the first region as its definition
/// span. A single invocation cannot represent two grids without a whole-grid launch split.
pub const LANE_FORM_SECOND_REGION_ISSUE: &str = "lane_form_second_region";
/// Stable issue identifier for executable work following a non-reduction lane loop.
///
/// The rejection points at the trailing work and attaches the region's definition span. No-ops
/// and valueless returns are exempt; reductions permit post-node work through their own recipe.
pub const LANE_FORM_POST_LOOP_ISSUE: &str = "lane_form_post_loop_statement";
/// Issue identifier used by `control` when a kernel call-default is not a recognized tensor read.
///
/// The checked tensor-read recipe avoids a general failable device call; other call-default
/// shapes are refused rather than silently dropping the alternate exit.
pub(crate) const KERNEL_CALL_DEFAULT_PENDING_ISSUE: &str = "kernel_call_default_pending";
/// Public issue identifier for the nested lane-reduction refusal category.
///
/// Current lowering does not emit this identifier: `control::lower_reduction_expr` routes
/// supported nested reductions to `MirFilumForm::Nested`. It is not evidence that all nested
/// reduction operations, shapes, or backend recipes are supported.
pub const LANE_FORM_NESTED_REDUCE_ISSUE: &str = "lane_form_nested_reduce";

/// Stable issue identifier for a device `First` reduction without an earliest-lane recipe.
///
/// `control::lower_filum_reduce_expr` records this refusal because both ordered lane selection
/// and the optional result need a device representation. Host folds use a separate path.
pub const FIRST_REDUCE_DEVICE_ISSUE: &str = "first_reduce_device_unsupported";

/// Ensure the semantic `u32` lane/grid word exists before builders borrow the type arena.
///
/// Interning reuses an existing type when present. This mutates only the lowering-owned arena;
/// it emits no MIR, assigns no layout, and must precede device body lowering.
pub(crate) fn ensure_lane_word_type(types: &mut TypeTable) {
    types.sized_numeric(Primitive::Numerus, NumericWidth::U32);
}

/// Find the pre-interned lane/grid word without mutating the borrowed arena.
///
/// `None` means arena preparation omitted `ensure_lane_word_type`, not that another carrier
/// should be selected. Region preparation reports that missing-type condition explicitly.
fn lane_word(types: &TypeTable) -> Option<TypeId> {
    types.find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
}

/// Builder-local selection and bookkeeping for the one recognized launch-grid region.
///
/// Created before body visitation; coordinate and source facts are filled during lane-loop
/// lowering. This is neither a semantic eligibility proof nor a validated device ABI signature.
#[derive(Debug, Clone, Copy)]
pub(super) struct LaneRegion {
    /// Identity of the selected iteration/reduction expression, including any recognized wrapper.
    ///
    /// Match nodes, not spans: nested/sibling loops can share a span. A span key could incorrectly
    /// select an inner ordinary loop and lower it a second time over the enclosing lane ID.
    pub id: HirId,
    /// Function-local parameter holding the global invocation ID in lane mode and semantic `u32`.
    pub lane: MirLocalId,
    /// Half-open function-local ID range of materialized program-visible coordinate binders.
    ///
    /// `None` means this record has no materialized lane-loop coordinates, including before loop
    /// lowering and for reductions that use separate term lowering. `runtime` uses the range to
    /// distinguish admitted coordinate views from arbitrary integer locals.
    pub coordinate_locals: Option<(MirLocalId, MirLocalId)>,
    /// Local storage identifying the selected loop's tensor domain, before ABI alias resolution.
    ///
    /// For a recognized shift view this is its base tensor local. `None` means no local has been
    /// recorded or the bounded view-chain search could not find one; it is not an empty grid.
    pub source_local: Option<MirLocalId>,
}

/// Recognize a top-level statement's lane loop or reduction without scanning arbitrary subtrees.
///
/// Expression statements admit direct loops and bare/assigned reductions. Local initializers and
/// value returns admit only direct grouped sum/count reductions. `None` is not an error: ordinary
/// statements remain on their normal lowering path.
fn lane_loop(statement: &HirStatement) -> Option<&HirExpression> {
    match &statement.kind {
        HirStatementKind::Expr(expr) => tail_lane_loop(expr),
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .and_then(|expr| grouped_grid_reduction(expr).map(|_| expr)),
        // A returned grouped tensor is still the same region: later device lowering uses the
        // function's result buffer as its destination, rather than scheduling another grid.
        HirStatementKind::Redde(Some(expr)) if grouped_grid_reduction(expr).is_some() => Some(expr),
        _ => None,
    }
}

/// Recognize a direct lane iteration or a reduction, optionally on an assignment's right side.
///
/// Returns the region-bearing expression whose ID dispatch must later match, preserving coalesce
/// and implicit-conversion wrappers. It does not recursively search blocks or assignment chains.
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

/// Extract a recognized grid reduction through one implicit conversion and/or coalesce wrapper.
///
/// Coalesce's right side is the inactive-lane identity, not a second region. Ungrouped reductions
/// with a lane binder are recognized independent of operation; grouped ones need the narrower
/// sum/count check. `None` leaves operation/subtree handling to ordinary expression lowering.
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

/// Recognize only direct grouped sum/count reductions with a lane binder.
///
/// Other grouped operations and expression wrappers do not match this helper. Key proofs and
/// tensor result validation belong to the reduction lowerer, not this syntactic selection.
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

/// Ignore one implicit store conversion while recognizing the underlying region expression.
///
/// The store's width boundary is not a new launch region. Explicit conversions remain visible;
/// nested implicit wrappers are not recursively peeled, and this performs no numeric range proof.
fn peel_implicit_narrowing(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Conversio { source, implicit: Some(_), .. } => source,
        _ => expr,
    }
}

/// Whether the selected region delegates synchronization/post-node work to a reduction recipe.
///
/// This exemption is what permits ordinary statements after a reduction, unlike a lane loop.
fn is_reduce_region(expr: &HirExpression) -> bool {
    grid_reduction(expr).is_some()
}

impl FunctionBuilder<'_> {
    /// Select a body's single top-level lane region and append its compiler-internal parameter.
    ///
    /// Call once after ordinary parameters are bound, before body visitation, using analyzed HIR
    /// and an arena prepared by `ensure_lane_word_type`. Non-device builders and bodies without
    /// a recognized region are unchanged. Successful selection records the outer expression ID;
    /// coordinate/source fields remain empty until loop lowering supplies them.
    ///
    /// # Errors
    /// Appends named errors for multiple regions or executable work after a non-reduction loop,
    /// and a missing-type error if the lane word is absent. No lane parameter is appended for
    /// those failures. Reductions allow following work; no-ops and valueless returns are ignored
    /// by the post-loop statement check. This is a structural pre-scan, not tensor/rank admission.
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
        // Everything after the loop would read results of the whole grid. A
        // reduction region is exempt: its node is a launch split point.
        // Statements are matched to the region by node identity: spans can
        // collide between sibling expressions (see `LaneRegion::id`).
        let returned_alias = body.statements.iter().find_map(|statement| {
            let HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            local
                .init
                .as_ref()
                .filter(|init| init.id == first.id)
                .map(|_| local.def_id)
        });
        let after_loop = body
            .statements
            .iter()
            .skip_while(|statement| lane_loop(statement).is_none_or(|expr| expr.id != first.id))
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
        let trailing = body.expr.as_deref().filter(|expr| expr.id != first.id);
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
        self.lane_region = Some(LaneRegion { id: first.id, lane, coordinate_locals: None, source_local: None });
    }

    /// Test exact expression identity against the region selected by `prepare_lane_region`.
    ///
    /// Returns false before selection or for an inner expression with only a matching span.
    /// The caller must supply an expression from the same analyzed HIR identity namespace.
    pub(super) fn is_lane_region(&self, expr: &HirExpression) -> bool {
        self.lane_region.is_some_and(|region| region.id == expr.id)
    }

    /// Lower a recognized grid reduction directly in an implicit store conversion's result type.
    ///
    /// `expr::visit_conversio_expr` calls this only for the selected region, an implicit store,
    /// and no explicit recovery. Callers must supply an ungrouped reduction; this request does
    /// not forward grouping keys. `narrowing` supplies the analyzed cell/result type; this helper
    /// does not recheck a range proof. The grid node uses that type rather than producing a wide
    /// intermediate followed by a checked device conversion. The ungrouped request takes its
    /// identity from an outer coalesce when present, otherwise from the reduction itself.
    ///
    /// # Errors
    /// Returns outer `None` when `source` is not recognized as a grid reduction. `Some(Err(_))`
    /// means the specialized path matched but delegated reduction lowering failed; it must not
    /// fall back to ordinary conversion. `Some(Ok(operand))` is the materialized node result.
    /// Errors and partial MIR/synthetic state from `lower_filum_reduce_expr` remain in the builder.
    pub(super) fn lower_grid_reduce_store(
        &mut self,
        source: &HirExpression,
        narrowing: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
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
        Some(
            self.lower_filum_reduce_expr(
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
            )
            .ok_or(LoweringFailure),
        )
    }

    /// Lower a selected coalesce as a grid reduction with an inactive-lane identity operand.
    ///
    /// `reduction` must be the direct reduction on the left, `identity` the right side, and `expr`
    /// the analyzed outer expression supplying the result type/span. Callers must supply an
    /// ungrouped reduction: this constructs a grid request with no grouping keys. It is not an
    /// ordinary optional-value fallback evaluated after the node.
    /// Success returns the materialized node result.
    ///
    /// # Errors
    /// Returns `None` for a non-reduction/missing lane binder or failed delegated lowering. The
    /// delegated path can append errors, MIR, and synthetic metadata before failing.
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

    /// Materialize a ranked, non-matrix tensor's per-axis extent operands in axis order.
    ///
    /// `tensor` and `source_ty` must describe the same value in this builder's arena. The source
    /// must have positive rank equal to `coordinate_count`. The classifier derives literal rank
    /// from the dimension vector, so literal indexing covers every axis. An entirely literal
    /// shape returns integer constants; otherwise every axis emits one `TensorExtent` temporary
    /// with the pre-interned lane-word type. Reduction nodes carry these operands so their
    /// consumers need not infer shape from unrelated parameters. Success is never empty.
    ///
    /// # Errors
    /// Returns `None` and records errors for unsupported source shape or rank/count mismatch.
    /// A missing lane word or unrepresentable axis index returns `None` without adding a local
    /// error here; earlier temporaries are not rolled back. This does not check total-grid range.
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

    /// Replace the selected tensor iteration with this invocation's guarded, row-major body.
    ///
    /// `control::lower_itera_expr` must have matched `expr` to the preselected region. Binder IDs,
    /// names, source type, and body must come from that analyzed iteration; the lane word must
    /// already exist. The source is evaluated once, materialized, and recorded as the lane domain
    /// when its local or a recognized view base is available. Coordinate locals form one dense
    /// half-open range; the element binder reads a linear `Index` place, not a runtime tensor get.
    ///
    /// Appends CFG blocks, locals, bindings, and region facts. Out-of-grid lanes return without
    /// entering the body. In-grid break/continue targets converge at a per-invocation done block,
    /// not a whole-grid barrier. Success returns a unit operand; body-visitor errors can still
    /// have accumulated, so `Some` alone does not certify successful enclosing lowering.
    ///
    /// # Errors
    /// Unsupported sources (including matrices) and rank/count mismatch record errors and
    /// return `None`. Missing region/type facts, failed source lowering, or an unrepresentable
    /// axis also return `None`, potentially after partial mutation. Extent multiplication uses
    /// the lane word without a local overflow check; this is not a numeric admission pass.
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

        // An entirely literal shape needs no runtime query. Otherwise all axes are captured
        // once so the guard and coordinate decomposition use the same extent operands.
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

        // A padded launch may contain lanes outside the tensor. Guard before any coordinate
        // division or element read; for an empty domain all invocations take this exit.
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

        // Row-major binders: the last axis varies fastest.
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

        // The flat lane is already checked against the full domain, so its element read needs
        // only a linear projection. Rebuilding a coordinate-array tensor get would reintroduce
        // host/runtime machinery into the device body.
        let element_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: element_local, name: Some(name), ty: element_ty, mutable: true, span });
        self.bindings
            .insert(binding, LocalBinding { local: element_local, ty: element_ty });
        let mut read = tensor;
        read.projections.push(MirProjection::Index(lane));
        self.assign(MirPlace::local(element_local), MirOperand::Place(read), element_ty, span);

        // Break and continue both finish this invocation's single iteration. A normal fallthrough
        // joins them; there is no back-edge that would run another lane on the same invocation.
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

/// Recover a tensor local behind a shift-view construction, limes wrapper, or whole-value copy.
///
/// Searches the builder's open-block statements, not a validated dominance/use-def graph. `None`
/// means no recognized chain reaches a tensor local, a required argument/definition is missing,
/// or the bounded search is exhausted. A direct arbitrary local is not accepted just as a base;
/// the recognized tensor-shift call must expose an unprojected local operand.
fn view_base_local(blocks: &[OpenBlock], base: &MirPlaceBase) -> Option<MirLocalId> {
    view_base_chain(blocks, base, 0)
}

/// Follow the first whole-storage definition of a view base in block/statement vector order.
///
/// Depths zero through eight are inspected; a deeper chain fails closed. This is tailored to
/// fresh materialized view temporaries, not reaching-definition analysis for reassigned locals.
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

/// Continue view-base lookup through an unprojected place or a temporary, consuming one hop.
///
/// Constants, computed value IDs, and projections do not preserve a whole-view storage chain.
fn view_base_operand(blocks: &[OpenBlock], operand: &MirOperand, depth: u32) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(place) if place.projections.is_empty() => view_base_chain(blocks, &place.base, depth + 1),
        MirOperand::Temp(temp) => view_base_chain(blocks, &MirPlaceBase::Temp(*temp), depth + 1),
        _ => None,
    }
}

/// Whether an assignment, construction, or runtime call writes exactly the whole named storage.
///
/// Projected stores and ordinary calls do not count, even if they write something derived from
/// the base. This predicate recognizes definitions for the bounded view lookup, not all MIR writes.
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
