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
//! The form is chosen per use, not per visibility. [`LaneFormRole::Launch`] is the host's grid, so a
//! returned ungrouped reduction is that grid's result. [`LaneFormRole::Call`] runs inside another
//! kernel's invocation, where a whole-grid reduction has no grid to be; the body keeps the
//! sequential fold, which is what `thread` means under the corpus's own semantics. One definition
//! with both uses is lowered once per role.
//!
//! A second recognized region, executable post-loop work, missing lane type, or unsupported tensor
//! shape records `MirError`s for the enclosing lowerer. Helpers returning `None` can leave partial
//! builder state and are not recovery/rollback boundaries. These routines construct MIR and local
//! side tables only: no diagnostics are rendered, files accessed, or tools run. Composition and
//! MIR validation in `lower_analyzed_unit` still have to succeed before execution or code
//! generation.

use super::control::CollectionIteraKind;
use super::{
    DefId, FunctionBuilder, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor,
    HirForMode, HirId, HirStatement, HirVisitor, LocalBinding, LoweringFailure, LoweringProbe, MirBinOp,
    MirCollectionOp, MirConstant, MirError, MirFilumForm, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTerminatorKind, MirType, MirValueKind,
    NumericWidth, OpenBlock, Primitive, Span, Symbol, Type, TypeId, TypeTable,
};
use radix_codegen_shared::lane_region::{
    LaneRegionError, grid_reduction_from_expr, iteration_thread, select_lane_region_with_ranges,
};

#[path = "lane_product.rs"]
mod lane_product;

/// Split a device reduction's binder-conversion fields.
///
/// A nonempty prelude is a well-shaped conversion the node forms lower; the raw
/// binder rides along when the primary binder is the converted one. A raw binder
/// without a prelude is malformed metadata, and the `Err` lets each caller keep its
/// own refusal discipline (decline or refuse by name, both falling back to the
/// ordinary gate's named refusal).
pub(super) fn reduction_conversion_fields<'a>(
    prelude: &'a [HirStatement],
    raw_binding: Option<&'a (DefId, Symbol)>,
) -> Result<Option<(&'a [HirStatement], Option<&'a (DefId, Symbol)>)>, ()> {
    match (raw_binding, prelude.is_empty()) {
        (raw, false) => Ok(Some((prelude, raw))),
        (None, true) => Ok(None),
        _ => Err(()),
    }
}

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
/// Stable issue identifier for a lockstep walk that carries a `thread lane`.
///
/// Unsupported lockstep lane shapes are refused instead of executing serially.
pub const LANE_FORM_LOCKSTEP_LANE_ISSUE: &str = "lane_form_lockstep_lane";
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

/// How the enclosing invocation supplies the grid a returned whole-grid reduction needs.
///
/// One definition can have two uses, so the form is decided per use rather than from visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaneFormRole {
    /// The host launches this body as a grid, so a returned ungrouped reduction is that grid.
    Launch,
    /// Another kernel calls this body inside its own invocation: there is no grid to reduce, and
    /// the sequential fold is the reduction's meaning.
    Call,
}

/// Ensure the semantic `u32` lane/grid word exists before builders borrow the type arena.
///
/// Interning reuses an existing type when present. This mutates only the lowering-owned arena;
/// it emits no MIR, assigns no layout, and must precede device body lowering.
pub(crate) fn ensure_lane_word_type(types: &mut TypeTable) {
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
}

/// Find the pre-interned lane/grid word without mutating the borrowed arena.
///
/// `None` means arena preparation omitted `ensure_lane_word_type`, not that another carrier
/// should be selected. Region preparation reports that missing-type condition explicitly.
pub(super) fn lane_word(types: &TypeTable) -> Option<TypeId> {
    types.find_sized_numeric(Primitive::Int, NumericWidth::U32)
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
    /// Authored thread mode; reductions use lane mode.
    pub mode: radix_hir::HirFilumMode,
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
    /// Field on `source_local` when the lane loop iterates a tensor field of a class parameter.
    pub source_field: Option<Symbol>,
    /// The selected region uses a whole-head product rather than one source shape.
    pub head_product: bool,
    /// Whether this region is the whole-grid reduction the enclosing body returns as its result.
    pub returned_grid_reduction: bool,
}

/// Find a nested lane site before a group region can be lowered as a uniform body.
/// Semantic independence permits group-to-lane nests, but execution of their lane sites is not yet supported.
pub(super) fn group_nested_lane_site(body: &HirBlock, ordered_only: bool) -> Option<(Span, &'static str)> {
    struct Sites {
        found: Option<(Span, &'static str)>,
        ordered_only: bool,
    }
    impl HirVisitor for Sites {
        fn visit_expr(&mut self, expr: &HirExpression) {
            use radix_hir::HirFilumDirective::{Lane, Ordered};
            if self.found.is_some() {
                return;
            }
            let refusal = match &expr.kind {
                // The authored suffix pass of a strict-prefix group. Admission (the group's
                // own source, exactly the suffix coordinates) is decided where it is lowered;
                // an unsupported site is refused by name there rather than iterated ordinarily.
                HirExpressionKind::For { mode: HirForMode::From, .. }
                    if iteration_thread(expr).is_some_and(|thread| thread.mode == radix_hir::HirFilumMode::Lane) =>
                {
                    None
                }
                HirExpressionKind::Reduction { filum: Some(Ordered), .. } => {
                    Some("thread group region containing a nested ordered reduction")
                }
                HirExpressionKind::Scan { directive: Ordered, .. } => {
                    Some("thread group region containing a nested ordered scan")
                }
                // An ungrouped lane fold over the group's own source: its domain is the
                // suffix `[G,R)` and its reads are offset by the row base, decided where the
                // fold is lowered. A grouped fold stays refused by name.
                HirExpressionKind::Reduction { filum: Some(Lane), group: None, .. } if !self.ordered_only => None,
                HirExpressionKind::Reduction { filum: Some(Lane), .. } if !self.ordered_only => {
                    Some("thread group region containing a nested lane reduction")
                }
                HirExpressionKind::Scan { directive: Lane, .. } if !self.ordered_only => {
                    Some("thread group region containing a nested lane scan")
                }
                _ if !self.ordered_only
                    && iteration_thread(expr).is_some_and(|thread| thread.mode == radix_hir::HirFilumMode::Lane) =>
                {
                    Some("thread group region containing a nested lane loop")
                }
                _ => None,
            };
            if let Some(refusal) = refusal {
                self.found = Some((expr.span, refusal));
            } else {
                radix_hir::visit::walk_expr(self, expr);
            }
        }
    }
    let mut sites = Sites { found: None, ordered_only };
    sites.visit_block(body);
    sites.found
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
    pub(super) fn prepare_lane_region(&mut self, body: &HirBlock, role: LaneFormRole) {
        if !self.is_device_lowering() {
            return;
        }
        let selection = match select_lane_region_with_ranges(body, |def| self.signature.size_params.contains_key(&def))
        {
            Ok(Some(selection)) => selection,
            Ok(None) => return,
            Err(LaneRegionError::SecondRegion { first_span, second_span }) => {
                self.errors.push(MirError {
                    message: "a kernel with a second top-level `thread lane` loop needs a whole-grid launch split, \
                              which does not exist yet"
                        .to_owned(),
                    issue: LANE_FORM_SECOND_REGION_ISSUE.to_owned(),
                    span: second_span,
                    definition_span: Some(first_span),
                });
                return;
            }
            Err(LaneRegionError::PostLoopStatement { region_span, statement_span }) => {
                self.errors.push(MirError {
                    message: "a statement after the top-level `thread lane` loop depends on the whole grid, which \
                              needs a launch split that does not exist yet"
                        .to_owned(),
                    issue: LANE_FORM_POST_LOOP_ISSUE.to_owned(),
                    span: statement_span,
                    definition_span: Some(region_span),
                });
                return;
            }
        };
        let first = selection.expression;
        let mode = iteration_thread(first).map_or(radix_hir::HirFilumMode::Lane, |thread| thread.mode);
        let returned_reduction = Self::returned_ungrouped_reduction(body, first);
        if self.returned_reduction_has_no_grid_form(first, returned_reduction, role) {
            return;
        }
        // A lane loop that is a matrix product lowers as the whole-tensor product, which
        // launches its own grid.
        if mode == radix_hir::HirFilumMode::Lane && self.contraction(first).is_some() {
            return;
        }
        // The lane id is the 32-bit global invocation id the device launches.
        let Some(lane_ty) = lane_word(self.types) else {
            self.errors
                .push(MirError::missing_type(first.span, "device lane word (u32 numerus)"));
            return;
        };
        let lane = self.next_local_id();
        // `thread lane` is a directive, not a binding: the lowering names the lane parameter
        // itself, and no source name reads the lane.
        self.add_unbound_lane_param(lane_ty, first.span);
        // Record that this body's grid result is a whole-grid reduction, so a device call body can
        // be lowered for the callers that cannot use that grid.
        self.device.lane = Some(LaneRegion {
            id: first.id,
            mode,
            lane,
            coordinate_locals: None,
            source_local: None,
            source_field: None,
            head_product: false,
            returned_grid_reduction: returned_reduction,
        });
    }

    /// Whether the body returns `region` and `region` is an ungrouped `thread lane` reduction.
    ///
    /// A grouped reduction and a reduction that is stored rather than returned are not judged
    /// here.
    fn returned_ungrouped_reduction(body: &HirBlock, region: &HirExpression) -> bool {
        use radix_hir::HirStatementKind;
        let returned = body
            .statements
            .iter()
            .any(|statement| matches!(&statement.kind, HirStatementKind::Return(Some(value)) if value.id == region.id));
        returned
            && grid_reduction_from_expr(region)
                .is_some_and(|reduction| matches!(&reduction.kind, HirExpressionKind::Reduction { group: None, .. }))
    }

    /// Whether `region` is a returned ungrouped reduction the body's role cannot carry as a grid.
    ///
    /// A launched body's grid form returns the reduction's own scalar through the kernel's one
    /// result cell, so it needs such a scalar: a numeric or boolean scalar, an optional numeric
    /// scalar whose presence the host derives from the source extent, or the coordinate tuple of
    /// a rank-r (r ≥ 2) arg extremum, stored as r cells of the result. A tensor result has no
    /// single result shape, and the term function has no error channel. A body lowered for device
    /// callers never takes the grid form, because the caller's invocation has no grid for the
    /// reduction to be and composing one grid into another kernel's lane clashes.
    fn returned_reduction_has_no_grid_form(
        &self,
        region: &HirExpression,
        returned_reduction: bool,
        role: LaneFormRole,
    ) -> bool {
        if !returned_reduction {
            return false;
        }
        match role {
            LaneFormRole::Call => true,
            LaneFormRole::Launch => !region
                .ty
                .is_some_and(|ty| grid_result_form(self.types, ty) || self.arg_coordinate_grid_form(region, ty)),
        }
    }

    /// Whether `region` is an ungrouped arg extremum whose source has rank `rank ≥ 2` and whose
    /// result the grid form carries as the winner's row-major coordinate tuple: `rank` cells of
    /// one sized integer. The reduction operation and source rank are checked here so a tuple
    /// result on any other reduction never reaches the result-layout rules unnamed.
    fn arg_coordinate_grid_form(&self, region: &HirExpression, ty: TypeId) -> bool {
        use radix_hir::HirReductionOp;
        let Some(reduction) = grid_reduction_from_expr(region) else {
            return false;
        };
        let HirExpressionKind::Reduction {
            op: HirReductionOp::ArgMax | HirReductionOp::ArgMin,
            group: None,
            source,
            ..
        } = &reduction.kind
        else {
            return false;
        };
        if source
            .ty
            .is_some_and(|source_ty| matches!(self.normalized_type(source_ty), Type::Space(_)))
        {
            let payload = self.types.nullable_inner(ty).unwrap_or(ty);
            return matches!(self.normalized_type(payload), Type::Point(_));
        }
        let Some(source_rank) = source.ty.and_then(|ty| tensor_rank(self.types, ty)) else {
            return false;
        };
        source_rank >= 2 && grid_arg_coordinate_form(self.types, ty, source_rank)
    }

    /// Test exact expression identity against the region selected by `prepare_lane_region`.
    ///
    /// Returns false before selection or for an inner expression with only a matching span.
    /// The caller must supply an expression from the same analyzed HIR identity namespace.
    pub(super) fn is_lane_region(&self, expr: &HirExpression) -> bool {
        self.device.lane.is_some_and(|region| region.id == expr.id)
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
    /// Returns outer `None` when `source` is not recognized as a grid reduction, or when it
    /// carries half-shaped binder-conversion fields (a prelude without its raw binder, or the
    /// raw binder alone); that decline falls back to ordinary conversion, whose reduction visit
    /// refuses the malformed fields by name. A well-shaped conversion is forwarded to the node.
    /// `Some(Err(_))`
    /// means the specialized path matched but delegated reduction lowering failed; it must not
    /// fall back to ordinary conversion. `Some(Ok(operand))` is the materialized node result.
    /// Errors and partial MIR/synthetic state from `lower_filum_reduce_expr` remain in the builder.
    pub(super) fn lower_grid_reduce_store(
        &mut self,
        source: &HirExpression,
        narrowing: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let reduction = grid_reduction_from_expr(source)?;
        let HirExpressionKind::Reduction {
            op,
            source: tensor,
            lockstep,
            coordinates,
            filum: Some(directive),
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            ..
        } = &reduction.kind
        else {
            return None;
        };
        if !lockstep.is_empty() {
            return None;
        }
        let conversion = match reduction_conversion_fields(prelude, raw_binding.as_ref()) {
            Ok(conversion) => conversion,
            Err(()) => return None,
        };
        let identity = match &source.kind {
            HirExpressionKind::Binary(HirBinOp::Coalesce, _, identity) => Some(identity.as_ref()),
            _ => identity.as_deref(),
        };
        if tensor
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Space(_)))
        {
            let request = super::control::reduction::ReductionExpr {
                op: *op,
                source: tensor,
                lockstep,
                coordinates,
                group: None,
                filum: Some(*directive),
                binding: binding.as_ref(),
                filter: filter.as_deref(),
                body: body.as_ref(),
                identity,
                conversion,
                expr: narrowing,
            };
            return Some(
                self.lower_virtual_space_reduction(request, true)
                    .ok_or(LoweringFailure),
            );
        }
        Some(
            self.lower_filum_reduce_expr(
                &super::control::FilumReduceLowering {
                    op: *op,
                    form: MirFilumForm::Grid,
                    source: tensor,
                    group: None,
                    coordinates,
                    filum: Some(*directive),
                    binding: binding.as_ref(),
                    filter: filter.as_deref(),
                    body: body.as_ref(),
                    identity,
                    conversion,
                },
                narrowing,
            )
            .ok_or(LoweringFailure),
        )
    }

    /// Lower a coalesce over a device reduction as one reduction node whose identity operand is
    /// the coalesce's right side: the selected grid region, or a reduction nested in a lane loop.
    ///
    /// `reduction` must be the direct reduction on the left, `identity` the right side, and `expr`
    /// the analyzed outer expression supplying the result type/span. Callers must supply an
    /// ungrouped reduction: this constructs a request with no grouping keys. It is not an
    /// ordinary optional-value fallback evaluated after the node.
    /// Success returns the materialized node result.
    ///
    /// # Errors
    /// Returns `None` for a non-reduction/missing lane binder or failed delegated lowering. The
    /// delegated path can append errors, MIR, and synthetic metadata before failing. A reduction
    /// carrying half-shaped binder-conversion fields (a prelude without its raw binder, or the
    /// raw binder alone) is refused by name before declining, because the callers of this probe
    /// early-return and would otherwise discard the malformed fields silently instead of reaching
    /// the ordinary reduction gate. A well-shaped conversion is forwarded to the node.
    pub(super) fn lower_grid_reduce_coalesce(
        &mut self,
        reduction: &HirExpression,
        identity: &HirExpression,
        expr: &HirExpression,
        form: MirFilumForm,
    ) -> Option<MirOperand> {
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            prelude,
            raw_binding,
            ..
        } = &reduction.kind
        else {
            return None;
        };
        let valid_form = match form {
            MirFilumForm::Grid => filum.is_some() || group.is_some(),
            MirFilumForm::Nested => filum.is_some() && group.is_none(),
            MirFilumForm::Declared => filum.is_some(),
        };
        if !valid_form {
            return None;
        }
        if !lockstep.is_empty() {
            self.errors.push(MirError {
                message: "unsupported MIR lowering: lockstep reduction sources have no lowering".into(),
                issue: "reducta_lockstep_unsupported".into(),
                span: reduction.span,
                definition_span: None,
            });
            return None;
        }
        let conversion = match reduction_conversion_fields(prelude, raw_binding.as_ref()) {
            Ok(conversion) => conversion,
            Err(()) => {
                self.errors
                    .push(MirError::not_yet(reduction.span, "reduction binder conversion prelude"));
                return None;
            }
        };
        if source
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Space(_)))
        {
            if form != MirFilumForm::Grid {
                self.errors
                    .push(MirError::not_yet(expr.span, "nested virtual reduction coalesce"));
                return None;
            }
            if group.is_some() {
                self.errors
                    .push(MirError::not_yet(expr.span, "grouped virtual reduction coalesce"));
                return None;
            }
            let Some(directive) = *filum else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "virtual reduction coalesce without thread directive",
                ));
                return None;
            };
            let request = super::control::reduction::ReductionExpr {
                op: *op,
                source,
                lockstep,
                coordinates,
                group: None,
                filum: Some(directive),
                binding: binding.as_ref(),
                filter: filter.as_deref(),
                body: body.as_ref(),
                identity: Some(identity),
                conversion,
                expr,
            };
            return self.lower_virtual_space_reduction(request, true);
        }
        self.lower_filum_reduce_expr(
            &super::control::FilumReduceLowering {
                op: *op,
                form,
                source,
                group: if form == MirFilumForm::Grid {
                    group.as_deref()
                } else {
                    None
                },
                coordinates,
                filum: *filum,
                binding: binding.as_ref(),
                filter: filter.as_deref(),
                body: body.as_ref(),
                identity: Some(identity),
                conversion,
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
        // Inside a strict-prefix group the fold's axes are the suffix `[G,R)`: the call
        // counts `R - G` cells and its extents are those of the source's suffix axes.
        let group_prefix = self.device.lane.as_ref().and_then(|region| {
            (region.mode == radix_hir::HirFilumMode::Group)
                .then(|| {
                    region
                        .coordinate_locals
                        .map(|(start, end)| (end.0 - start.0) as usize)
                })
                .flatten()
        });
        if let Some(region) = self.device.lane.as_ref()
            && region.mode == radix_hir::HirFilumMode::Group
            && !(tensor.projections.is_empty()
                && matches!(
                    tensor.base,
                    MirPlaceBase::Local(local) if Some(local) == region.source_local
                ))
        {
            self.errors.push(MirError::unsupported(
                span,
                "a thread group fold over a tensor that is not the group's source",
            ));
            return None;
        }
        let axis_base = group_prefix.unwrap_or(0);
        let CollectionIteraKind::Shaped { rank, literal, matrix: false, .. } =
            self.classify_collection_itera(source_ty, HirForMode::From, coordinate_count + axis_base)
        else {
            self.errors.push(MirError::unsupported(
                span,
                "thread lane reduce over a source that is not a ranked tensor",
            ));
            return None;
        };
        if rank == 0 || rank != coordinate_count + axis_base {
            self.errors.push(MirError::unsupported(
                span,
                "thread lane reduce coordinate count differs from rank",
            ));
            return None;
        }
        let word = MirType::semantic(lane_word(self.types)?);
        let mut extents = Vec::with_capacity(rank);
        for axis in axis_base..rank {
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
    /// half-open range. Full-rank heads bind an element using a linear `Index` place; a
    /// partial group head binds only its prefix coordinates.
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
        let region = self.device.lane?;
        if region.mode == radix_hir::HirFilumMode::Group {
            if let Some((site, form)) = group_nested_lane_site(body, false) {
                self.errors.push(MirError::not_yet(site, form));
                return None;
            }
        }
        let span = expr.span;
        let iter_ty = iter.ty?;
        // Only an authored group may bind a proper prefix. Classify the full source
        // rank here; ordinary collection and lane heads still require matching rank.
        let classification_count = if region.mode == radix_hir::HirFilumMode::Group && !coordinates.is_empty() {
            let mut ty = iter_ty;
            loop {
                match self.normalized_type(ty) {
                    Type::Ref(_, inner) => ty = *inner,
                    Type::Tensor(_, shape) => break self.tensor_shape_rank(*shape).unwrap_or(coordinates.len()),
                    _ => break coordinates.len(),
                }
            }
        } else {
            coordinates.len()
        };
        let CollectionIteraKind::Shaped { element, rank, literal, matrix: false } =
            self.classify_collection_itera(iter_ty, HirForMode::From, classification_count)
        else {
            self.errors.push(MirError::unsupported(
                iter.span,
                if region.mode == radix_hir::HirFilumMode::Group {
                    "thread group loop over a source that is not a ranked tensor"
                } else {
                    "thread lane loop over a source that is not a ranked tensor"
                },
            ));
            return None;
        };
        let group = region.mode == radix_hir::HirFilumMode::Group;
        if coordinates.is_empty() || coordinates.len() > rank || (!group && rank != coordinates.len()) {
            self.errors.push(MirError::unsupported(
                iter.span,
                if region.mode == radix_hir::HirFilumMode::Group {
                    "thread group loop coordinate count differs from rank"
                } else {
                    "thread lane loop coordinate count differs from rank"
                },
            ));
            return None;
        }
        // The grid uses u32, while named binders retain the program's int
        // carrier. Checked i32 uses are materialized at the coordinate seam.
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let word = MirType::semantic(lane_word(self.types)?);
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let element_ty = MirType::semantic(element);

        let source = self.lower_expr_value(iter)?;
        let tensor = self.materialize_operand_place(source, MirType::semantic(iter_ty), iter.span);
        // A shift view (`src.shift(s).limes<via P>()`) has its base tensor's shape
        // and no storage of its own, so iterating one has the base parameter
        // for its domain — the same reading the device shift-view fold takes
        // when it retargets the view's extents and reads onto the base.
        let (source_local, source_field) = match (&tensor.base, tensor.projections.as_slice()) {
            (MirPlaceBase::Local(local), []) => (Some(*local), None),
            (MirPlaceBase::Local(local), [MirProjection::Field(field)]) => (Some(*local), Some(*field)),
            (MirPlaceBase::Temp(_), []) => {
                view_base_place(&self.blocks, &tensor.base).map_or((None, None), |(local, field)| (Some(local), field))
            }
            _ => (None, None),
        };
        {
            let lane_region = self.device.lane.as_mut()?;
            lane_region.source_local = source_local;
            lane_region.source_field = source_field;
        }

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
        let outer_rank = coordinates.len();
        let mut total = extents[0].clone();
        for extent in &extents[1..outer_rank] {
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
        let mut values: Vec<Option<MirOperand>> = vec![None; outer_rank];
        for axis in (1..outer_rank).rev() {
            values[axis] = Some(self.binary_temp(MirBinOp::Mod, remainder.clone(), extents[axis].clone(), word, span));
            remainder = self.binary_temp(MirBinOp::Div, remainder, extents[axis].clone(), word, span);
        }
        values[0] = Some(remainder);
        let coordinate_start = self.next_local_id();
        for (axis, (def_id, coordinate_name)) in coordinates.iter().enumerate() {
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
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
        self.device.lane.as_mut()?.coordinate_locals = Some((coordinate_start, coordinate_end));

        // For a full-rank head the flat lane is checked against the full domain, so its element read needs
        // only a linear projection. Rebuilding a coordinate-array tensor get would reintroduce
        // host/runtime machinery into the device body.
        // A partial group names coordinates only: its flat group ID is not an
        // element index. Full-rank groups and ordinary lane heads retain their binding.
        if outer_rank == rank {
            let element_local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: element_local,
                name: Some(name),
                ty: element_ty,
                mutable: true,
                span,
            });
            self.bindings
                .insert(binding, LocalBinding { local: element_local, ty: element_ty });
            let mut read = tensor;
            read.projections.push(MirProjection::Index(lane));
            self.assign(MirPlace::local(element_local), MirOperand::Place(read), element_ty, span);
        }

        let mut extra_positive_params = Vec::new();
        let shape = match self.normalized_type(iter_ty) {
            Type::Tensor(_, shape) => Some(*shape),
            _ => None,
        };
        if let Some(shape) = shape {
            let dimensions = match self.types.get_index(shape) {
                radix_types::IndexExpr::Tuple(dimensions) => dimensions.clone(),
                _ => vec![shape],
            };
            for dimension in dimensions {
                if let radix_types::IndexExpr::Param(name) = self.types.get_index(dimension) {
                    extra_positive_params.extend(
                        self.signature
                            .size_params
                            .iter()
                            .filter_map(|(def_id, parameter)| (parameter == name).then_some(*def_id)),
                    );
                }
            }
        }

        // Break and continue both finish this invocation's single iteration. A normal fallthrough
        // joins them; there is no back-edge that would run another lane on the same invocation.
        let ceilings = self.aux.guard_ceilings.len();
        for (axis, (def_id, _)) in coordinates.iter().enumerate() {
            if let MirOperand::Constant(MirConstant::Int(bound)) = &extents[axis]
                && *bound > 0
            {
                self.aux
                    .guard_ceilings
                    .push((*def_id, i128::from(*bound) - 1));
            }
        }
        let (guard_prelude_len, guard, filter) = super::control::loop_guards(expr);
        let filum = iteration_thread(expr);
        self.with_lane_positive_size_params(extra_positive_params, |builder| {
            builder.with_lane_owner(filum, expr.id, |builder, target_id| {
                builder.with_breakable(Some(done_id), done_id, None, target_id, |builder| {
                    if matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_)))
                        && let Some(frame) = builder.scopes.breakables.last_mut()
                    {
                        frame.lane_exit = Some(done_id);
                    }
                    if builder
                        .lower_guarded_loop_body(body, guard_prelude_len, guard, filter)
                        .is_none()
                    {
                        return;
                    }
                });
            });
        });
        self.aux.guard_ceilings.truncate(ceilings);
        self.terminate_open_current(MirTerminatorKind::Goto(done_id), span);
        self.switch_to(done_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Lower the authored suffix pass of a strict-prefix group as one counted loop.
    ///
    /// The admitted site is a nested `thread lane` `From` head over the group's own source
    /// with exactly the `R - G` suffix coordinates. It emits `j_flat = 0 .. lane_total` with
    /// stride one, where `lane_total = product(shape[G..R])`, decomposes the suffix coordinates
    /// from `j_flat`, and binds the element at the physical cell `group_x() * lane_total + j_flat`:
    /// the same cell a composed `dst[[i, j]]` store addresses. The prefix coordinates stay
    /// bound by the group head; this loop never rebinds them.
    ///
    /// # Errors
    /// A lane-marked site that is not admitted records a named refusal and returns `None`; it
    /// never falls through to ordinary iteration.
    pub(super) fn lower_group_suffix_pass(
        &mut self,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let refuse = |builder: &mut Self, message: &'static str| {
            builder.errors.push(MirError::not_yet(span, message));
            None
        };
        let region = self.device.lane?;
        if region.mode != radix_hir::HirFilumMode::Group {
            return refuse(self, "a nested `thread lane` loop inside a `thread lane` region");
        }
        let (Some((coordinate_start, coordinate_end)), Some(source_local)) =
            (region.coordinate_locals, region.source_local)
        else {
            return refuse(self, "a `thread lane` loop inside a thread group without a tensor source");
        };
        let outer_rank = (coordinate_end.0 - coordinate_start.0) as usize;
        let iter_ty = iter.ty?;
        let Some(rank) = tensor_rank(self.types, iter_ty) else {
            return refuse(self, "a `thread lane` loop inside a thread group over a non-tensor source");
        };
        if outer_rank >= rank {
            return refuse(self, "a `thread lane` loop inside a full-rank thread group");
        }
        let suffix_rank = rank - outer_rank;
        let CollectionIteraKind::Shaped { element, literal, matrix: false, .. } =
            self.classify_collection_itera(iter_ty, HirForMode::From, rank)
        else {
            return refuse(self, "a `thread lane` loop inside a thread group over a matrix source");
        };
        if coordinates.len() != suffix_rank {
            return refuse(
                self,
                "a `thread lane` loop inside a prefix thread group whose coordinate count is not the suffix rank",
            );
        }
        let source = self.lower_expr_value(iter)?;
        let tensor = self.materialize_operand_place(source, MirType::semantic(iter_ty), iter.span);
        let over_own_source = match (&tensor.base, tensor.projections.as_slice()) {
            (MirPlaceBase::Local(local), []) => *local == source_local && region.source_field.is_none(),
            (MirPlaceBase::Local(local), [MirProjection::Field(field)]) => {
                *local == source_local && region.source_field == Some(*field)
            }
            _ => false,
        };
        if !over_own_source {
            return refuse(
                self,
                "a `thread lane` loop inside a prefix thread group over a source other than the group's own",
            );
        }

        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let word = MirType::semantic(lane_word(self.types)?);
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let element_ty = MirType::semantic(element);
        let mut extents = Vec::with_capacity(suffix_rank);
        for axis in outer_rank..rank {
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
        let mut lane_total = extents[0].clone();
        for extent in &extents[1..] {
            lane_total = self.binary_temp(MirBinOp::Mul, lane_total, extent.clone(), word, span);
        }
        // The physical row base: the group's flat prefix ID times the suffix extent.
        let group_x = MirOperand::Place(MirPlace::local(region.lane));
        let row_base = self.binary_temp(MirBinOp::Mul, group_x, lane_total.clone(), word, span);

        // `j_flat = 0 .. lane_total`, stride one.
        let j_flat = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: j_flat, name: None, ty: word, mutable: true, span });
        self.assign(MirPlace::local(j_flat), MirOperand::Constant(MirConstant::Int(0)), word, span);
        let header_id = self.fresh_block(span);
        let body_id = self.fresh_block(body.span);
        let latch_id = self.fresh_block(span);
        let done_id = self.fresh_block(span);
        self.terminate_open_current(MirTerminatorKind::Goto(header_id), span);
        self.switch_to(header_id);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(j_flat)),
            lane_total.clone(),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: done_id },
            span,
        );
        self.switch_to(body_id);

        // Row-major suffix coordinates: the last axis varies fastest.
        let mut remainder = MirOperand::Place(MirPlace::local(j_flat));
        let mut values: Vec<Option<MirOperand>> = vec![None; suffix_rank];
        for axis in (1..suffix_rank).rev() {
            values[axis] = Some(self.binary_temp(MirBinOp::Mod, remainder.clone(), extents[axis].clone(), word, span));
            remainder = self.binary_temp(MirBinOp::Div, remainder, extents[axis].clone(), word, span);
        }
        values[0] = Some(remainder);
        for ((def_id, coordinate_name), value) in coordinates.iter().zip(values) {
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: Some(*coordinate_name),
                ty: numerus,
                mutable: true,
                span,
            });
            self.bindings
                .insert(*def_id, LocalBinding { local, ty: numerus });
            self.assign(MirPlace::local(local), value?, numerus, span);
        }

        // The element is the physical cell `group_x() * lane_total + j_flat`.
        let cell = self.binary_temp(
            MirBinOp::Add,
            row_base.clone(),
            MirOperand::Place(MirPlace::local(j_flat)),
            word,
            span,
        );
        let element_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: element_local,
            name: Some(name),
            ty: element_ty,
            mutable: true,
            span,
        });
        self.bindings
            .insert(binding, LocalBinding { local: element_local, ty: element_ty });
        // The cell is in range by construction: the group head returned for a
        // group ID at or past the prefix extent, the loop bounds `j_flat` by
        // the suffix extent, and the source is the group's own. The proof is
        // this builder's, so the read is proven: a GPU body states no check for
        // it, and a check that could fault would take a thread out of the
        // workgroup-strided pass before its barrier.
        let mut read = tensor;
        read.projections.push(MirProjection::ProvenIndex(cell));
        self.assign(MirPlace::local(element_local), MirOperand::Place(read), element_ty, span);

        let ceilings = self.aux.guard_ceilings.len();
        for (axis, (def_id, _)) in coordinates.iter().enumerate() {
            if let MirOperand::Constant(MirConstant::Int(bound)) = &extents[axis]
                && *bound > 0
            {
                self.aux
                    .guard_ceilings
                    .push((*def_id, i128::from(*bound) - 1));
            }
        }
        let (guard_prelude_len, guard, filter) = super::control::loop_guards(expr);
        let filum = iteration_thread(expr);
        self.with_lane_owner(filum, expr.id, |builder, target_id| {
            builder.with_breakable(Some(latch_id), done_id, None, target_id, |builder| {
                if matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_)))
                    && let Some(frame) = builder.scopes.breakables.last_mut()
                {
                    frame.lane_exit = Some(latch_id);
                }
                if builder
                    .lower_guarded_loop_body(body, guard_prelude_len, guard, filter)
                    .is_none()
                {
                    return;
                }
            });
        });
        self.aux.guard_ceilings.truncate(ceilings);
        self.terminate_open_current(MirTerminatorKind::Goto(latch_id), span);
        self.switch_to(latch_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(j_flat)),
            MirOperand::Constant(MirConstant::Int(1)),
            word,
            span,
        );
        self.assign(MirPlace::local(j_flat), next, word, span);
        self.terminate_open_current(MirTerminatorKind::Goto(header_id), span);
        self.switch_to(done_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }
}

/// Whether a launched whole-grid reduction can carry `ty` through the kernel's result cell.
///
/// A scalar is admitted directly. An optional scalar is admitted because presence comes from the
/// reduction's source extent, not from the value; a tensor result still needs a result shape this
/// scalar-cell form does not have, and a tuple result takes
/// [`grid_arg_coordinate_form`] beside this predicate. Type aliases are peeled, matching the
/// result-cell admission beside it. The `FilumReduce` node lowering for the grid form shares this
/// scalar rule and adds the same coordinate-tuple form, so selection and lowering agree on every
/// optional spelling.
pub(in crate::lower) fn grid_result_form(types: &TypeTable, ty: TypeId) -> bool {
    fn scalar(types: &TypeTable, ty: TypeId) -> bool {
        let mut ty = ty;
        loop {
            match types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Float | Primitive::Int | Primitive::Signed | Primitive::Bool)
                | Type::SizedNumeric(Primitive::Float | Primitive::Int, _) => return true,
                _ => return false,
            }
        }
    }
    scalar(types, ty)
        || types
            .nullable_inner(ty)
            .is_some_and(|inner| scalar(types, inner))
}

/// Recognize a rank-matched tuple of identical sized integer coordinates.
/// This is a building block; grid selection must also check the reduction operation and rank.
pub(in crate::lower) fn grid_arg_coordinate_form(types: &TypeTable, ty: TypeId, rank: usize) -> bool {
    fn peel(types: &TypeTable, mut ty: TypeId) -> TypeId {
        while let Type::Alias(_, inner) = types.get(ty) {
            ty = *inner;
        }
        ty
    }
    let ty = peel(types, ty);
    let ty = peel(types, types.nullable_inner(ty).unwrap_or(ty));
    let Type::Tuple(elements) = types.get(ty) else {
        return false;
    };
    if rank < 2 || elements.len() != rank {
        return false;
    }
    let first = peel(types, elements[0]);
    matches!(types.get(first), Type::SizedNumeric(_, width) if width.integer_range().is_some())
        && elements
            .iter()
            .all(|element| peel(types, *element) == first)
}

/// The rank of the tensor `ty` denotes, peeling aliases and access markers.
///
/// `None` when `ty` does not denote a tensor.
pub(in crate::lower) fn tensor_rank(types: &TypeTable, ty: TypeId) -> Option<usize> {
    let (_, ty) = types.peel_access_marker(ty);
    match types.get(ty) {
        Type::Tensor(_, shape) => Some(match types.get_index(*shape) {
            radix_types::IndexExpr::Tuple(axes) => axes.len(),
            _ => 1,
        }),
        _ => None,
    }
}

/// Recover a tensor local behind a shift-view construction, limes wrapper, or whole-value copy.
///
/// Searches the builder's open-block statements, not a validated dominance/use-def graph. `None`
/// means no recognized chain reaches a tensor local, a required argument/definition is missing,
/// or the bounded search is exhausted. A direct arbitrary local is not accepted just as a base;
/// the recognized tensor-shift call must expose an unprojected local operand.
fn view_base_place(blocks: &[OpenBlock], base: &MirPlaceBase) -> Option<(MirLocalId, Option<Symbol>)> {
    view_base_chain(blocks, base, 0)
}

/// Follow the first whole-storage definition of a view base in block/statement vector order.
///
/// Depths zero through eight are inspected; a deeper chain fails closed. This is tailored to
/// fresh materialized view temporaries, not reaching-definition analysis for reassigned locals.
fn view_base_chain(blocks: &[OpenBlock], base: &MirPlaceBase, depth: u32) -> Option<(MirLocalId, Option<Symbol>)> {
    if depth > 8 {
        return None;
    }
    let definition = blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find(|statement| defines(statement, base))?;
    match &definition.kind {
        MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
            MirIntrinsic::TensorEdgePolicy(_) => view_base_operand(blocks, call.args.first()?, depth),
            // The shift's base is the tensor parameter itself.
            MirIntrinsic::Collection(MirCollectionOp::TensorShift) => match call.args.first()? {
                MirOperand::Place(place) if place.projections.is_empty() => match &place.base {
                    MirPlaceBase::Local(local) => Some((*local, None)),
                    MirPlaceBase::Temp(_) => None,
                },
                MirOperand::Place(_) => None,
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

/// Continue view-base lookup through an unprojected place, a class field place, or a temporary,
/// consuming one hop.
fn view_base_operand(blocks: &[OpenBlock], operand: &MirOperand, depth: u32) -> Option<(MirLocalId, Option<Symbol>)> {
    match operand {
        MirOperand::Place(place) => match (&place.base, place.projections.as_slice()) {
            (MirPlaceBase::Local(local), [MirProjection::Field(field)]) => Some((*local, Some(*field))),
            (_, []) => view_base_chain(blocks, &place.base, depth + 1),
            _ => None,
        },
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

/// A lane loop that is exactly a matrix product written per output:
///
/// ```text
/// for from Y at [a, b] thread lane {
///     Y[[a, b]] ← reduce via sum from 0 ‥ K let k { return X[[a, k]] * W[[k, b]] }
/// }
/// ```
///
/// over three rank-2 tensors of one float element with `Y: [A, B]`, `X: [A, K]` and
/// `W: [K, B]`, where `K` is the range's own end. Such a loop computes `Y ⇇ X ⋅ W`, so device
/// lowering gives it the product's body instead of one serial dot per lane. The summation order
/// is the product body's, which a float sum is free to choose.
pub(super) struct Contraction<'h> {
    /// The written tensor, as the lane loop's source path.
    pub(super) y: &'h HirExpression,
    /// The left factor, indexed `[a, k]`.
    pub(super) x: &'h HirExpression,
    /// The right factor, indexed `[k, b]`.
    pub(super) w: &'h HirExpression,
}

impl FunctionBuilder<'_> {
    /// Recognize a lane loop that is a matrix product; see [`Contraction`].
    pub(super) fn contraction<'h>(&self, expr: &'h HirExpression) -> Option<Contraction<'h>> {
        use radix_hir::{HirArrayElement, HirLiteral, HirRangeKind, HirReductionOp, HirStatementKind};
        let HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates,
            filum: Some(_),
            iter,
            guard: None,
            filter: None,
            body,
            ..
        } = &expr.kind
        else {
            return None;
        };
        let [(row_index, _), (column_index, _)] = coordinates.as_slice() else {
            return None;
        };
        let path = |expr: &HirExpression| match &expr.kind {
            HirExpressionKind::Path(def) => Some(*def),
            _ => None,
        };
        // `T[[p, q]]` read or written at exactly the coordinate names `p` and `q`.
        let indexed = |expr: &'h HirExpression, first_index: DefId, second_index: DefId| -> Option<&'h HirExpression> {
            let HirExpressionKind::Index(object, index) = &expr.kind else {
                return None;
            };
            let HirExpressionKind::Array(items) = &index.kind else {
                return None;
            };
            let [HirArrayElement::Expr(first), HirArrayElement::Expr(second)] = items.as_slice() else {
                return None;
            };
            (path(first)? == first_index && path(second)? == second_index).then_some(&**object)
        };
        let y_def = path(iter)?;
        if body.expr.is_some() {
            return None;
        }
        // Both forms end in a single store; only the accumulator form has preceding statements.
        let (store, accumulator) = match body.statements.as_slice() {
            [store] => (store, None),
            [local, loop_stmt, store] => {
                let HirStatementKind::Local(local) = &local.kind else {
                    return None;
                };
                if !local.mutable || local.is_await || local.runtime_provided || local.await_store.is_some() {
                    return None;
                }
                let init = local.init.as_ref()?;
                if !matches!(init.kind, HirExpressionKind::Literal(HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. }) if v.to_bits() == 0.0f64.to_bits())
                {
                    return None;
                }
                let HirStatementKind::Expr(loop_expr) = &loop_stmt.kind else {
                    return None;
                };
                let HirExpressionKind::For {
                    mode: HirForMode::Range,
                    coordinates,
                    filum: None,
                    binding,
                    iter,
                    guard_prelude_len: 0,
                    guard: None,
                    filter: None,
                    body: loop_body,
                    mutable: false,
                    ..
                } = &loop_expr.kind
                else {
                    return None;
                };
                if !coordinates.is_empty() || loop_body.expr.is_some() || loop_body.statements.len() != 1 {
                    return None;
                }
                let HirStatementKind::Expr(update) = &loop_body.statements[0].kind else {
                    return None;
                };
                let HirExpressionKind::Assign(target, value) = &update.kind else {
                    return None;
                };
                if path(target)? != local.def_id {
                    return None;
                }
                let HirExpressionKind::Binary(HirBinOp::Add, acc, term) = &value.kind else {
                    return None;
                };
                if path(acc)? != local.def_id {
                    return None;
                }
                (store, Some((local.def_id, *binding, &**iter, &**term, init, local.ty)))
            }
            _ => return None,
        };
        let HirStatementKind::Expr(store) = &store.kind else {
            return None;
        };
        let HirExpressionKind::Assign(target, value) = &store.kind else {
            return None;
        };
        if path(indexed(target, *row_index, *column_index)?)? != y_def {
            return None;
        }
        let (inner_index, source, term, init) = if let Some((acc, inner, source, term, init, local_ty)) = accumulator {
            if path(value)? != acc {
                return None;
            }
            (inner, source, term, Some((init, local_ty, value.ty)))
        } else {
            let HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source,
                coordinates: reduce_coordinates,
                group: None,
                filum: None,
                binding: Some((inner, _)),
                body: Some(term_body),
                identity: None,
                prelude,
                raw_binding,
                ..
            } = &value.kind
            else {
                return None;
            };
            if !prelude.is_empty()
                || raw_binding.is_some()
                || !reduce_coordinates.is_empty()
                || term_body.expr.is_some()
                || term_body.statements.len() != 1
            {
                return None;
            }
            let HirStatementKind::Return(Some(term)) = &term_body.statements[0].kind else {
                return None;
            };
            (*inner, &**source, term, None)
        };
        let HirExpressionKind::Range { start, end, step: None, kind: HirRangeKind::Exclusive, .. } = &source.kind
        else {
            return None;
        };
        if !matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0))) {
            return None;
        }
        let HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) = &term.kind else {
            return None;
        };
        let factors = |left: &'h HirExpression, right: &'h HirExpression| {
            Some((
                indexed(left, *row_index, inner_index)?,
                indexed(right, inner_index, *column_index)?,
            ))
        };
        let (left_factor, right_factor) = factors(lhs, rhs).or_else(|| factors(rhs, lhs))?;
        let (left_def, right_def) = (path(left_factor)?, path(right_factor)?);
        if left_def == y_def || right_def == y_def {
            return None;
        }
        // Shapes: Y [A, B], X [A, K], W [K, B], one float element.
        let matrix = |expr: &HirExpression| -> Option<(TypeId, radix_types::IndexId, radix_types::IndexId)> {
            let ty = self.types.peel_access_marker(expr.ty?).1;
            let radix_types::Type::Tensor(element, shape) = self.normalized_type(ty) else {
                return None;
            };
            let radix_types::IndexExpr::Tuple(dims) = self.types.get_index(*shape) else {
                return None;
            };
            let [rows, columns] = dims.as_slice() else {
                return None;
            };
            Some((*element, *rows, *columns))
        };
        let (y_element, y_rows, y_columns) = matrix(iter)?;
        let (left_element, left_rows, inner) = matrix(left_factor)?;
        let (right_element, right_inner, right_columns) = matrix(right_factor)?;
        let float = matches!(
            self.normalized_type(y_element),
            radix_types::Type::Primitive(Primitive::Float) | radix_types::Type::SizedNumeric(Primitive::Float, _)
        );
        if !float
            || left_element != y_element
            || right_element != y_element
            || init.is_some_and(|(init, local_ty, value_ty)| {
                init.ty != Some(y_element) || value_ty != Some(y_element) || local_ty.is_some_and(|ty| ty != y_element)
            })
        {
            return None;
        }
        // Extents are compared by value: one size parameter or one literal, however many
        // times its index node was interned.
        let same = |left_dimension: radix_types::IndexId, right_dimension: radix_types::IndexId| {
            left_dimension == right_dimension
                || matches!(
                    (
                        self.types.get_index(left_dimension),
                        self.types.get_index(right_dimension)
                    ),
                    (radix_types::IndexExpr::Param(left_param), radix_types::IndexExpr::Param(right_param)) if left_param == right_param
                )
                || matches!(
                    (
                        self.types.get_index(left_dimension),
                        self.types.get_index(right_dimension)
                    ),
                    (radix_types::IndexExpr::Literal(left_extent), radix_types::IndexExpr::Literal(right_extent)) if left_extent == right_extent
                )
        };
        if !same(inner, right_inner) || !same(left_rows, y_rows) || !same(right_columns, y_columns) {
            return None;
        }
        // The range walks exactly the shared extent K.
        let walks_inner = match (&end.kind, self.types.get_index(inner)) {
            (HirExpressionKind::Literal(HirLiteral::Int(end_value)), radix_types::IndexExpr::Literal(inner_extent)) => {
                end_value == inner_extent
            }
            (HirExpressionKind::Path(def), radix_types::IndexExpr::Param(name)) => {
                self.signature.size_params.get(def) == Some(name)
            }
            _ => false,
        };
        walks_inner.then_some(Contraction { y: iter, x: left_factor, w: right_factor })
    }

    /// Lower a recognized [`Contraction`] as `Y ⇇ X ⋅ W`: the same runtime product the
    /// whole-tensor form lowers to, so device planning gives it the matrix-product body.
    pub(super) fn lower_contraction(
        &mut self,
        contraction: &Contraction<'_>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let product_ty = self.types.peel_access_marker(contraction.y.ty?).1;
        // The loop's own identity is free: the loop itself is not lowered.
        let product = HirExpression {
            id: expr.id,
            kind: HirExpressionKind::Binary(
                HirBinOp::Dot,
                Box::new(contraction.x.clone()),
                Box::new(contraction.w.clone()),
            ),
            ty: Some(product_ty),
            span: expr.span,
        };
        self.visit_copy_into_expr(contraction.y, &product, expr)
    }
}

#[cfg(test)]
#[path = "lane_form_test.rs"]
mod tests;
