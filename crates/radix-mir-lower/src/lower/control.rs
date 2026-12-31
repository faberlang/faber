//! Control-flow construction within one analyzed HIR-to-MIR function builder.
//!
//! Owns destination-based joins, conditionals, loops, reductions, error/capture
//! boundaries, and edge-specific resource, eligibility, and device-region cleanup.
//! `expr.rs` and `stmt.rs` dispatch HIR here; pattern matches live in `discerne.rs`,
//! call/error-edge construction in `runtime.rs`, and device-region admission in
//! `lane_form.rs`. The parent `lower.rs` assembles and validates complete programs
//! through `lower_analyzed_unit`; these helpers do not produce a validation token.
//!
//! HIR definition/type/symbol IDs must match the builder's arenas and context maps
//! for variants, error channels, proven indexes, and device facts. Required types
//! must already exist. Storage and block IDs are function-local, with block IDs
//! indexing the builder's allocation vector. Helpers normally enter at an open
//! emission frontier, allocate storage and blocks, then move or seal that frontier.
//! Values cross branches in places, not block-local value IDs. Destination joins
//! need stores only on surviving paths; unused blocks become `Unreachable` here or
//! in `finish_blocks`. Reduction helpers may also append synthetic functions,
//! closure environments, and device metadata that must accompany the program.
//!
//! Lexical context stacks describe the HIR being visited, not one runtime path:
//! emitting cleanup on an exit edge must preserve records needed by sibling arms.
//! Rejections generally accumulate `MirError`, not rendered diagnostics. Some
//! lookups propagate `None` without recording an error; `lower_iace` also returns
//! `None` on successful divergence, while some unit-valued helpers return `Some`
//! even on a sealed frontier. Partial mutation is not rolled back, so callers must
//! inspect errors and complete outer validation before using produced MIR. Runtime
//! calls and panic edges are constructed, never executed; no files or processes
//! are accessed here.
//!
//! This file keeps the destination, block, conditional and loop dispatchers and loop
//! exits; children in `control/` extend `FunctionBuilder` by concern: `error_boundary`,
//! `checked_access`, `reduction`, `grouped_reduction`, `conditional`, `range_loop`,
//! `collection_loop`, `shaped_loop`, and `regions`.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::visit::HirVisitor;
use radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP;
use radix_types::i64s_from_literal_index;

mod carried_reduce;
pub(in crate::lower) use carried_reduce::ensure_carried_stop_flag_type;
mod checked_access;
mod collection_loop;
pub(super) use collection_loop::lazy_cursor_bindings;
mod conditional;
mod error_boundary;
mod grouped_reduction;
mod host_lane;
mod range_lockstep_length;
mod range_loop;
mod range_wide_stride;
pub(in crate::lower) mod reduction;
mod regions;
mod shaped_loop;
mod space_loop;

/// Read the last visited valued `redde` type, including nested HIR.
/// `None` means no valued return or an untyped last one; not return-path analysis.
fn filum_term_type(body: &HirBlock) -> Option<MirType> {
    // Walking nested HIR records visitation order, not a join of return-path types.
    struct TermType(Option<TypeId>);
    impl HirVisitor for TermType {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                self.0 = value.ty;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
    let mut term = TermType(None);
    term.visit_block(body);
    Some(MirType::semantic(term.0?))
}

/// Detect direct indexed assignments to `def`, optionally behind value `NonNull`.
/// Used to decide whether map iteration needs a size guard; not alias analysis.
fn body_bracket_stores_into(body: &HirBlock, def: DefId) -> bool {
    struct Stores {
        def: DefId,
        found: bool,
    }
    impl Stores {
        /// Match direct indexed paths, allowing a value non-null wrapper.
        fn is_target(&self, target: &HirExpression) -> bool {
            let HirExpressionKind::Index(object, _) = &target.kind else {
                return false;
            };
            let object = match &object.kind {
                HirExpressionKind::NonNull(inner, radix_hir::HirNonNullKind::Value) => inner,
                _ => object,
            };
            matches!(&object.kind, HirExpressionKind::Path(def) if *def == self.def)
        }
    }
    impl HirVisitor for Stores {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _) | HirExpressionKind::ConversionAssign { target, .. }
                    if self.is_target(target) =>
                {
                    self.found = true;
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut stores = Stores { def, found: false };
    stores.visit_block(body);
    stores.found
}

/// Find the first typed path use of `def` in `body`, or `None` if absent/untyped.
/// The returned arena-local type is a use-site fact, not a declaration lookup.
pub(super) fn coordinate_type(body: &HirBlock, def: DefId) -> Option<TypeId> {
    reduction_coordinate_type(Some(body), None, def)
}

/// Find the first typed path use of `def`, searching `body` before `group`.
/// Either optional input may be absent; `None` means neither supplies a typed use.
/// Traversal includes nested HIR and does not check that all uses agree.
pub(super) fn reduction_coordinate_type(
    body: Option<&HirBlock>,
    group: Option<&HirExpression>,
    def: DefId,
) -> Option<TypeId> {
    struct Find {
        def: DefId,
        ty: Option<TypeId>,
    }
    impl HirVisitor for Find {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(id) if id == self.def) {
                self.ty = self.ty.or(expr.ty);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut find = Find { def, ty: None };
    if let Some(body) = body {
        find.visit_block(body);
    }
    if let Some(group) = group {
        find.visit_expr(group);
    }
    find.ty
}

/// Recognize a path or array of paths as coordinate IDs, preserving axis order.
/// Empty arrays yield an empty vector; spreads, inferred entries, and arithmetic fail.
fn group_index_coordinates(index: &HirExpression) -> Option<Vec<DefId>> {
    match &index.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .map(|element| match element {
                radix_hir::HirArrayElement::Expr(expr) => match &expr.kind {
                    HirExpressionKind::Path(def_id) => Some(*def_id),
                    _ => None,
                },
                radix_hir::HirArrayElement::Spread(_) | radix_hir::HirArrayElement::Infer(_) => None,
            })
            .collect(),
        HirExpressionKind::Path(def_id) => Some(vec![*def_id]),
        _ => None,
    }
}

/// Expand tuple shapes one level; treat any non-tuple shape as a single axis.
/// The shape ID and all component IDs must belong to `types`.
fn shape_axes(types: &TypeTable, shape: IndexId) -> Vec<IndexExpr> {
    match types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes
            .iter()
            .map(|axis| types.get_index(*axis).clone())
            .collect(),
        other => vec![other.clone()],
    }
}

/// Check recognized tensor reads in a grouping key against source-coordinate axes.
///
/// Requires a typed tensor source in `types`. Each typed tensor index found in
/// `group` must consist of coordinate paths whose source axes structurally equal
/// the corresponding target axes. No tensor reads is vacuously safe; this is not
/// a general bounds proof, and untyped/non-tensor receivers are not checked.
/// Returns `false` for an unsuitable source or any unproven recognized read;
/// records no diagnostic. Shared with device scan admission.
pub(super) fn grouped_key_tensor_reads_are_proven(
    types: &TypeTable,
    source: &HirExpression,
    coordinates: &[(DefId, Symbol)],
    group: &HirExpression,
) -> bool {
    struct Reads<'a> {
        types: &'a TypeTable,
        coordinates: &'a [(DefId, Symbol)],
        source_axes: &'a [IndexExpr],
        safe: bool,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Index(receiver, index) = &expr.kind
                && let Some(receiver_ty) = receiver.ty.map(|ty| self.types.peel_access_marker(ty).1)
                && let Type::Tensor(_, shape) = self.types.get(receiver_ty)
            {
                let target_axes = shape_axes(self.types, *shape);
                let Some(index_ids) = group_index_coordinates(index) else {
                    self.safe = false;
                    radix_hir::visit::walk_expr(self, expr);
                    return;
                };
                if target_axes.len() == index_ids.len() {
                    for (axis, coordinate) in target_axes.iter().zip(index_ids) {
                        let Some(source_axis) = self
                            .coordinates
                            .iter()
                            .position(|(id, _)| *id == coordinate)
                        else {
                            self.safe = false;
                            continue;
                        };
                        if self.source_axes.get(source_axis) != Some(axis) {
                            self.safe = false;
                        }
                    }
                } else {
                    self.safe = false;
                }
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let Some(source_ty) = source.ty.map(|ty| types.peel_access_marker(ty).1) else {
        return false;
    };
    let source_axes = match types.get(source_ty) {
        Type::Tensor(_, source_shape) => shape_axes(types, *source_shape),
        Type::Space(space_def) => {
            let Some(domain) = types.space_domain(*space_def) else {
                return false;
            };
            domain
                .axes
                .iter()
                .map(|axis| types.get_index(axis.extent).clone())
                .collect()
        }
        _ => return false,
    };
    let mut reads = Reads { types, coordinates, source_axes: &source_axes, safe: true };
    reads.visit_expr(group);
    reads.safe
}

/// Translate an operator to its device recipe; `First` has no recipe (`None`).
fn mir_reduce_op(op: radix_hir::HirReductionOp) -> Option<MirReduceOp> {
    Some(match op {
        radix_hir::HirReductionOp::Sum => MirReduceOp::Sum,
        radix_hir::HirReductionOp::Product => MirReduceOp::Product,
        radix_hir::HirReductionOp::Max => MirReduceOp::Max,
        radix_hir::HirReductionOp::Min => MirReduceOp::Min,
        radix_hir::HirReductionOp::ArgMax => MirReduceOp::ArgMax,
        radix_hir::HirReductionOp::ArgMin => MirReduceOp::ArgMin,
        radix_hir::HirReductionOp::All => MirReduceOp::All,
        radix_hir::HirReductionOp::Any => MirReduceOp::Any,
        radix_hir::HirReductionOp::Count => MirReduceOp::Count,
        radix_hir::HirReductionOp::First | radix_hir::HirReductionOp::Param(_) => return None,
    })
}

/// Grid/nested term-helper request with operands already lowered in the enclosing flow.
/// `args` holds source/extents/optional identity; captures and the helper function
/// are appended before `group_args`. All borrowed HIR and arena IDs share the caller's context.
struct FilumTermFunction<'a> {
    /// Concrete virtual source, absent for a tensor reduction.
    virtual_domain: Option<&'a crate::lower::virtual_space_lane::VirtualSpacePlan>,
    /// Optional source filter, evaluated only after virtual membership succeeds.
    virtual_filter: Option<&'a HirExpression>,
    op: MirReduceOp,
    form: MirFilumForm,
    coordinates: &'a [(DefId, Symbol)],
    /// Authored directive, or none for a plain fold helper.
    filum: Option<radix_hir::HirFilumDirective>,
    /// Absent for an unnamed element parameter; a local is still allocated.
    binding: Option<&'a (DefId, Symbol)>,
    /// Binder-conversion prelude with its raw element binder; the parameter carries
    /// the raw binding and the prelude declares the authored binder inside.
    conversion: Option<(&'a [HirStatement], Option<&'a (DefId, Symbol)>)>,
    body: &'a HirBlock,
    element_ty: TypeId,
    /// Already-lowered source, axis extents, and optional identity operands.
    args: Vec<MirOperand>,
    /// Absent for an ungrouped result; `group_args` otherwise carries key helpers.
    group: Option<MirFilumGroupOp>,
    /// Key-helper capture/function operands in the order described by `group`.
    /// Empty when there is no grouping plan.
    group_args: Vec<MirOperand>,
    /// Whole reduction result type, distinct from the helper term type.
    result_mir_ty: MirType,
    expr: &'a HirExpression,
}

/// Extract `(guard_prelude_len, guard, filter)` from a `For` or `ForLockstep` HIR node.
pub(super) fn loop_guards(expr: &HirExpression) -> (usize, Option<&radix_hir::HirLoopGuard>, Option<&HirExpression>) {
    match &expr.kind {
        HirExpressionKind::For { guard_prelude_len, guard, filter, .. }
        | HirExpressionKind::ForLockstep { guard_prelude_len, guard, filter, .. } => {
            (*guard_prelude_len, guard.as_ref(), filter.as_deref())
        }
        _ => (0, None, None),
    }
}

/// One prevalidated aligned range axis, with a signed stride.
struct RangeLockstepExtra {
    binding: DefId,
    name: Symbol,
    kind: RangeLockstepExtraKind,
}

enum RangeLockstepExtraKind {
    Range {
        start: MirLocalId,
        end: MirLocalId,
        stride: MirLocalId,
        kind: HirRangeKind,
        implied: bool,
        descending: bool,
        ty: TypeId,
    },
    Tensor {
        base: MirPlace,
        element: TypeId,
        flat: bool,
    },
}

/// One inline numeric range, with an analyzed binder and source-ordered bound expressions.
/// The counter carrier comes from typed body uses or bound/step types; `mutable`
/// changes binder storage, not the hidden counter's progression.
struct RangeIteraLowering<'a> {
    /// Prevalidated aligned axes from a joined reduction head.
    extras: &'a [RangeLockstepExtra],
    binding: Option<DefId>,
    name: Option<Symbol>,
    /// Copy the counter into a body-local binder so assignment cannot steer the loop.
    mutable: bool,
    start: &'a HirExpression,
    end: &'a HirExpression,
    /// Absent selects a positive unit stride.
    step: Option<&'a HirExpression>,
    /// An optional reduction identity evaluated after the authored bounds and stride.
    identity: Option<&'a HirExpression>,
    /// Whether this head uses the implied zero start.
    implied_start: bool,
    descending: bool,
    kind: HirRangeKind,
    guard_prelude_len: usize,
    guard: Option<&'a radix_hir::HirLoopGuard>,
    filter: Option<&'a HirExpression>,
    body: Option<&'a HirBlock>,
    /// Binder-conversion prelude for a range reduction: one initialized local per
    /// statement, run per iteration between the binder copy and the filter, whose
    /// last local rebinds the authored binder from the raw counter. `binding` then
    /// names that raw counter binder, and the authored binder stays unbound until
    /// the prelude installs it at the leaf.
    prelude: Option<&'a [HirStatement]>,
    /// Fold each counter value directly when the reduction has no authored term body.
    fold_counter: bool,
    /// Enclosing `Itera` HIR id when this range walk came from a loop expression.
    hir_id: Option<HirId>,
    /// Logical control destination for targeted `break`/`continue`.
    target_id: Option<radix_hir::ControlTargetId>,
    span: Span,
}

/// Materialized result of a range walk setup, preserving its evaluated identity when present.
pub(super) struct RangeIteraOutcome {
    /// Value evaluated between source bounds/stride and the loop body.
    pub(super) identity: Option<MirOperand>,
}

/// One materialized Cartesian axis; all storage IDs are local to this function.
struct RangeProductAxis {
    index: MirLocalId,
    /// Counter for immutable bindings; separate per-iteration copy for mutable ones.
    binder: MirLocalId,
    /// Loop-invariant restart value, reused on each enclosing-axis pass.
    start: MirLocalId,
    bound: MirLocalId,
    step: MirLocalId,
    /// The increment guard's loop-invariant parts, hoisted out of the walk
    /// once with the axis's extents where the guard applies; `None` walks
    /// the axis unguarded (the plain add).
    guard: Option<RangeGuardParts>,
    kind: HirRangeKind,
    /// Whether this axis walks its interval `[start, bound)`/`[start, bound]` downward.
    descending: bool,
    /// The axis is proven to ascend with a positive stride, so it walks one
    /// direction only: no per-iteration sign test, no descending arm.
    ascending: bool,
    /// Shared counter/bound/step carrier selected from analyzed uses or bound types.
    index_ty: MirType,
}

/// The range increment guard's loop-invariant parts, computed once before the walk
/// by `FunctionBuilder::lower_range_guard_parts`. Every back edge reads the settled
/// stride's sign and the carrier brink rather than recomputing them.
struct RangeGuardParts {
    /// Whether the settled stride is positive (`bivalens`); `None` when the
    /// walk is proven ascending, so only the top edge is guarded.
    sign: Option<MirOperand>,
    /// The carrier brink (`index_ty` mutable local): `max` when the stride is
    /// positive, `min` when negative, then minus the stride — an in-carrier
    /// value under either sign, unlike either edge reduced blind.
    brink: MirLocalId,
}

/// Collection iteration strategy, not a runtime carrier or admission certificate.
/// Payload type IDs belong to the builder arena; tuple payloads name the element
/// type unless stated otherwise. `Unsupported` is a classifier result, not an error.
#[derive(Clone)]
pub(super) enum CollectionIteraKind {
    /// Indexed list values, or numeric positions for `de` mode.
    Array(TypeId),
    /// Opaque byte carrier with u8 elements and runtime length.
    Bytes(TypeId),
    /// Queue values in FIFO insertion order via runtime indexing.
    Queue(TypeId),
    /// Stack values in top-first removal order via reverse runtime indexing.
    Stack(TypeId),
    /// Snapshotted map keys; payload is the key type, order unspecified here.
    MapKeys(TypeId),
    /// Snapshotted map values; payload is the value type, order unspecified here.
    MapValues(TypeId),
    /// Snapshotted set elements, with no order promised by this lowering.
    SetElements(TypeId),
    /// Snapshot keys, bind key coordinates, and read values back from the live map.
    MapEntries {
        /// Key type; tuples bind one coordinate name per part.
        key: TypeId,
        /// Value type of the ordinary element binder.
        value: TypeId,
    },
    /// Synchronous cursor: stepped direct producer or drained list snapshot.
    Cursor(TypeId),
    /// Asynchronous cursor with the same stepped/snapshot choice; errors settle later.
    AsyncCursor(TypeId),
    /// Rank-one tensor without coordinates; optional extent is `None` when dynamic.
    Tensor(TypeId, Option<i64>),
    /// Rank-N coordinate loops for tensors or literal-dimension register matrices.
    Shaped {
        /// Semantic type of each bound element.
        element: TypeId,
        /// Known axis count, required to match the coordinate binder count.
        rank: usize,
        /// All axis extents when literal; `None` requires runtime shape reads.
        literal: Option<Vec<i64>>,
        /// Select static matrix-cell dispatch rather than tensor runtime reads.
        matrix: bool,
    },
    /// Element type and literal capacity (0..=10) for a runtime-length static split.
    BoundedArray(TypeId, i64),
    /// Unicode-scalar iteration through one text-cursor snapshot, not byte indexing.
    Text(TypeId),
    /// No represented strategy for this type, mode, or coordinate combination.
    Unsupported,
}

/// Analyzed reduction request shared by control and device-lane lowering.
/// All borrowed HIR and IDs must match the builder context; construction alone
/// does not establish device eligibility. `lower_filum_reduce_expr` checks its subset.
pub(super) struct FilumReduceLowering<'a> {
    /// Source reduction operator; device `First` is rejected rather than substituted.
    pub(super) op: radix_hir::HirReductionOp,
    /// Declared recipe, whole-grid node, or nested lane-region collective.
    pub(super) form: MirFilumForm,
    /// Typed tensor source, evaluated in the enclosing flow.
    pub(super) source: &'a HirExpression,
    /// Optional key expression/list; `None` selects an ungrouped scalar result.
    pub(super) group: Option<&'a HirExpression>,
    /// Axis binders in source-coordinate order; empty means none were provided.
    pub(super) coordinates: &'a [(DefId, Symbol)],
    /// Authored directive, or none for a plain reduction.
    pub(super) filum: Option<radix_hir::HirFilumDirective>,
    /// Optional named element binder; `None` still gives the node an internal local.
    pub(super) binding: Option<&'a (DefId, Symbol)>,
    /// Optional filter guard (`si <cond>`), combined from repeatable clauses.
    pub(super) filter: Option<&'a HirExpression>,
    /// Optional term block with valued `redde`; `None` uses the element directly.
    pub(super) body: Option<&'a HirBlock>,
    /// Explicit identity operand for grid/nested forms; not read by declared form.
    /// `None` adds no explicit identity argument to the runtime node.
    pub(super) identity: Option<&'a HirExpression>,
    /// Binder-conversion prelude with its raw element binder; `None` for an ordinary
    /// reduction whose authored binder is the element itself. The prelude runs per
    /// element ahead of the term: the node's element parameter is the raw binder, and
    /// the prelude's local initializes the authored binder the term reads.
    pub(super) conversion: Option<(&'a [HirStatement], Option<&'a (DefId, Symbol)>)>,
}

/// One analyzed collection walk; coordinate interpretation depends on its classified kind.
/// Source and body IDs/types must agree with the builder. Ordinary collection
/// binders are mutable MIR locals refreshed on each visit; range binder mutability
/// is handled separately by `RangeIteraLowering`.
struct ArrayIteraLowering<'a> {
    mode: HirForMode,
    coordinates: &'a [(DefId, Symbol)],
    binding: DefId,
    name: Symbol,
    iter: &'a HirExpression,
    guard_prelude_len: usize,
    guard: Option<&'a radix_hir::HirLoopGuard>,
    filter: Option<&'a HirExpression>,
    body: &'a HirBlock,
    span: Span,
    /// Optional list operand and element type supplied by interval-value lowering.
    /// Use this operand instead of evaluating `iter` again.
    materialized: Option<(MirOperand, TypeId)>,
    /// Enclosing `Itera` HIR id for carried-reduction `ReduceNext` targeting.
    hir_id: Option<HirId>,
    /// Logical control destination for targeted `break`/`continue`.
    target_id: Option<radix_hir::ControlTargetId>,
    capture: Option<&'a [(&'a HirExpression, MirType)]>,
}

impl FunctionBuilder<'_> {
    /// Lower an expression into caller-provided storage of semantic type `ty`.
    ///
    /// The destination must be valid in this function. Blocks and `si` write their
    /// values on each surviving path; other forms produce an operand then assign it,
    /// recording closure destinations and shader vec3-to-vec4 widening as needed.
    /// A divergent path need not initialize the destination.
    ///
    /// # Errors
    /// Returns `None` for failed nested lowering or an expression-valued `si` with
    /// `cape`; errors may already have mutated the builder. Success is not validation.
    pub fn lower_expr_to_destination(
        &mut self,
        expr: &HirExpression,
        destination: MirPlace,
        ty: MirType,
    ) -> Option<()> {
        if expr
            .ty
            .is_some_and(|ty| self.is_never(MirType::semantic(ty)))
        {
            self.lower_expr_value(expr);
            return (!self.current_is_open()).then_some(());
        }
        // Keep unresolved point-store obligations routed through `lower_expr_value` so the
        // source is evaluated once into a temp and checked before writing to `destination`.
        let has_point_membership_check = self
            .context
            .shapes
            .point_membership_checks
            .contains_key(&expr.id);
        match &expr.kind {
            HirExpressionKind::Block(block) if !has_point_membership_check => {
                self.lower_block_to_destination(block, destination, ty, expr.span)
            }
            HirExpressionKind::If { cond, then_block, then_catch, else_block } if !has_point_membership_check => {
                if then_catch.is_some() {
                    self.errors.push(MirError::not_yet(
                        expr.span,
                        "expression-valued si with cape before handler value MIR lowering",
                    ));
                    return None;
                }
                self.lower_si_to_destination(cond, then_block, else_block.as_ref(), destination, ty, expr.span)
            }
            _ => {
                let value = self.lower_expr_value(expr);
                if !self.current_is_open() {
                    return Some(());
                }
                let value = value?;
                self.record_closure_destination(&destination, &value);
                if self.needs_vec3_to_vec4_widen(ty, expr) {
                    self.emit_vec3_to_vec4_construct(destination, value, ty, expr.span);
                } else {
                    self.assign(destination, value, ty, expr.span);
                }
                Some(())
            }
        }
    }

    /// Recognize f32 vec3-to-vec4 assignment in vertex or fragment shader bodies.
    /// Missing type/width facts disable widening; other shader stages never use it.
    fn needs_vec3_to_vec4_widen(&self, dest_ty: MirType, expr: &HirExpression) -> bool {
        if !matches!(
            self.device.shader_stage,
            Some(MirKernelShaderStage::Vertex | MirKernelShaderStage::Fragment)
        ) {
            return false;
        }
        let Some(f32_id) = self
            .types
            .find_sized_numeric(Primitive::Float, NumericWidth::F32)
        else {
            return false;
        };
        let is_vec4 = matches!(
            self.types.get(dest_ty.semantic_id()),
            Type::Vector(elem, width) if *elem == f32_id && matches!(self.types.get_index(*width), IndexExpr::Literal(4))
        );
        if !is_vec4 {
            return false;
        }
        let Some(value_ty) = expr.ty else {
            return false;
        };
        matches!(
            self.types.get(value_ty),
            Type::Vector(elem, width) if *elem == f32_id && matches!(self.types.get_index(*width), IndexExpr::Literal(3))
        )
    }

    /// Widen a known f32 vec3 as three scalar projections plus a `1.0` w lane.
    /// The vector aggregate validator expects scalar-per-lane fields, not `[vec3, scalar]`.
    fn emit_vec3_to_vec4_construct(&mut self, destination: MirPlace, value: MirOperand, ty: MirType, span: Span) {
        let f32_id = self
            .types
            .find_sized_numeric(Primitive::Float, NumericWidth::F32)
            .unwrap_or_else(|| self.types.primitive(Primitive::Float));
        let elem_ty = MirType::semantic(f32_id);

        let src_place = match value {
            MirOperand::Place(place) => place,
            MirOperand::Temp(temp) => MirPlace::temp(temp),
            other => {
                let temp = self.push_temp(elem_ty, span);
                self.assign(MirPlace::temp(temp), other, elem_ty, span);
                MirPlace::temp(temp)
            }
        };
        let one = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
            elem_ty,
            span,
        );
        let aggregate = MirAggregate {
            kind: MirAggregateKind::Vector,
            ty,
            fields: MirAggregateFields::Ordered(vec![
                Self::vec3_lane_operand(&src_place, 0),
                Self::vec3_lane_operand(&src_place, 1),
                Self::vec3_lane_operand(&src_place, 2),
                MirAggregateItem::Operand(one),
            ]),
        };
        self.append_stmt(MirStatement { kind: MirStatementKind::Construct { destination, aggregate }, span });
    }

    /// Preserve projections while appending a scalar lane.
    fn vec3_lane_operand(src: &MirPlace, lane: u8) -> MirAggregateItem {
        let mut projections = src.projections.clone();
        projections.push(MirProjection::VectorLane(lane));
        MirAggregateItem::Operand(MirOperand::Place(MirPlace { base: src.base.clone(), projections }))
    }

    /// Lower a block expression to unit or a fresh result temporary.
    /// Non-`vacuum` fallthrough needs a tail value; early termination needs no store.
    ///
    /// # Errors
    /// Missing expression types or failed destination lowering return `None`;
    /// `vacuum` visitor errors accumulate even when a unit operand is returned.
    pub(super) fn lower_block_expr(&mut self, block: &HirBlock, expr: &HirExpression) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if self.is_vacuum(ty) || self.is_never(ty) {
            self.visit_block(block);
            return self
                .current_is_open()
                .then_some(MirOperand::Constant(MirConstant::Unit));
        }

        let temp = self.push_temp(ty, expr.span);
        self.lower_block_to_destination(block, MirPlace::temp(temp), ty, expr.span)?;
        self.current_is_open().then_some(MirOperand::Temp(temp))
    }

    /// Lower `si` to unit or a shared result temp on surviving branch paths.
    /// `then_catch == None` means no local handler; `else_block == None` is allowed
    /// only for the statement-like `vacuum` path.
    ///
    /// The shared result temp is storage, so a `ref`-view result keeps the payload
    /// like a `ref` local's slot does: the marker is ABI intent, and a value-shaped
    /// `si` feeding a declared `ref` return must match the payload return slot MIR
    /// signatures describe. A checked byte-view `ref` keeps its one-word view type.
    ///
    /// # Errors
    /// Returns `None` for missing types, non-`vacuum` handlers, absent value-producing
    /// else arms, or failed nested lowering. Statement-path errors accumulate.
    pub(super) fn lower_si_expr(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if self.is_vacuum(ty) || self.is_never(ty) {
            self.lower_si_stmt(cond, then_block, then_catch, else_block, expr.span);
            return self
                .current_is_open()
                .then_some(MirOperand::Constant(MirConstant::Unit));
        }

        if then_catch.is_some() {
            self.errors.push(MirError::not_yet(
                expr.span,
                "expression-valued si with cape before handler value MIR lowering",
            ));
            return None;
        }

        let storage_ty = self.ref_view_storage_ty(ty);
        let temp = self.push_temp(storage_ty, expr.span);
        self.lower_si_to_destination(cond, then_block, else_block, MirPlace::temp(temp), storage_ty, expr.span)?;
        self.current_is_open().then_some(MirOperand::Temp(temp))
    }

    /// Storage type for a `si` result temp: a plain `ref` view stores its payload
    /// (the marker is ABI intent), while a checked byte-view `ref` keeps the
    /// one-word view type its reads compose through. Unmarked types are unchanged.
    fn ref_view_storage_ty(&self, ty: MirType) -> MirType {
        let id = ty.semantic_id();
        if self.types.is_ref_view(id) && !super::is_borrowed_byte_list_ref(self.types, id) {
            MirType::semantic(self.types.peel_access_marker(id).1)
        } else {
            ty
        }
    }

    /// Dispatch one iteration source to lane, range, or collection lowering.
    ///
    /// A preselected lane region delegates before the ordinary `vacuum` check.
    /// `ab` range syntax builds a counter loop; interval values materialize a list.
    /// `ex`/`de` use the collection classifier. Coordinate and element definition IDs
    /// must match analyzed body uses; `mutable` controls range-binder copying.
    ///
    /// # Errors
    /// Returns `None` for missing types, non-`vacuum` ordinary results, unsupported
    /// sources, or failed nested lowering; successful ordinary loops return unit.
    pub fn lower_itera_expr(
        &mut self,
        mode: HirForMode,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        mutable: bool,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_lane_region(expr) {
            if iter
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
            {
                return self.lower_virtual_space_lane(coordinates, binding, iter, body, expr);
            }
            if radix_codegen_shared::lane_region::lockstep_lane_head(expr)
                || radix_codegen_shared::lane_region::generic_exclusive_lane_range(expr).is_some()
            {
                return self.lower_lockstep_lane_head(expr);
            }
            return self.lower_lane_form_itera(coordinates, binding, name, iter, body, expr);
        }
        // A lane-marked head nested in a group region is its authored suffix pass; an
        // unsupported site is refused there by name, never iterated ordinarily.
        if self.is_device_lowering()
            && self
                .device
                .lane
                .is_some_and(|region| region.mode == radix_hir::HirFilumMode::Group)
            && radix_codegen_shared::lane_region::iteration_thread(expr)
                .is_some_and(|thread| thread.mode == radix_hir::HirFilumMode::Lane)
        {
            return self.lower_group_suffix_pass(coordinates, binding, name, iter, body, expr);
        }
        if self.is_device_lowering()
            && let Some(contraction) = self.contraction(expr)
        {
            return self.lower_contraction(&contraction, expr);
        }
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::not_yet(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        if !self.is_device_lowering()
            && radix_codegen_shared::lane_region::iteration_thread(expr)
                .is_some_and(|mode| mode.mode == radix_hir::HirFilumMode::Group)
            && let Some((span, feature)) = super::lane_form::group_nested_lane_site(body, true)
        {
            self.errors.push(MirError::not_yet(span, feature));
            return None;
        }
        let filum = match &expr.kind {
            HirExpressionKind::For { filum, .. } => *filum,
            _ => None,
        };
        self.with_lane_owner(filum, expr.id, |builder, target_id| {
            builder.lower_itera_expr_with_target(mode, coordinates, binding, name, mutable, iter, body, expr, target_id)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_itera_expr_with_target(
        &mut self,
        mode: HirForMode,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        mutable: bool,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<MirOperand> {
        if !self.is_device_lowering()
            && let Some(result) = self.try_lower_host_lane(expr, target_id)
        {
            return result;
        }
        let (guard_prelude_len, guard, filter) = loop_guards(expr);
        match mode {
            HirForMode::Range => {
                if let HirExpressionKind::Range { start, end, step, kind, implied_start, descending, .. } = &iter.kind {
                    self.lower_range_itera(&RangeIteraLowering {
                        extras: &[],
                        binding: Some(binding),
                        name: Some(name),
                        mutable,
                        start,
                        end,
                        step: step.as_deref(),
                        identity: None,
                        implied_start: *implied_start,
                        descending: *descending,
                        kind: *kind,
                        guard_prelude_len,
                        guard,
                        filter,
                        body: Some(body),
                        prelude: None,
                        fold_counter: false,
                        hir_id: Some(expr.id),
                        target_id,
                        span: expr.span,
                    })?;
                } else {
                    // Interval values lack the inline bounds carried by range syntax.
                    let Some(iter_ty) = iter.ty else {
                        self.errors
                            .push(MirError::missing_type(iter.span, "itera ab source"));
                        return None;
                    };
                    let interval_element = match self.normalized_type(iter_ty) {
                        Type::Range(element, _) => Some(*element),
                        _ => None,
                    };
                    let Some(element) = interval_element else {
                        self.errors
                            .push(MirError::not_yet(iter.span, "itera ab source before range MIR lowering"));
                        return None;
                    };
                    let array_ty = self.require_array(element, iter.span, "itera ab interval source list")?;
                    let source = self.lower_expr_value(iter)?;
                    let materialized = self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::IntervalMaterialize),
                        vec![source],
                        MirType::semantic(array_ty),
                        iter.span,
                    );
                    self.lower_array_itera(&ArrayIteraLowering {
                        mode,
                        coordinates,
                        binding,
                        name,
                        iter,
                        guard_prelude_len,
                        guard,
                        filter,
                        body,
                        span: expr.span,
                        materialized: Some((materialized, element)),
                        hir_id: Some(expr.id),
                        target_id,
                        capture: None,
                    })?;
                }
            }
            HirForMode::From | HirForMode::Ref => {
                if matches!(mode, HirForMode::From)
                    && iter
                        .ty
                        .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
                {
                    if self.is_dependent_sum_expr(iter) {
                        self.lower_dependent_sum_itera(coordinates, binding, name, iter, body, expr, target_id)?;
                    } else if self.is_dependent_space_expr(iter) {
                        self.lower_dependent_space_itera(coordinates, binding, name, iter, body, expr, target_id)?;
                    } else {
                        self.lower_space_itera(coordinates, binding, name, iter, body, expr, target_id, None)?;
                    }
                    return Some(MirOperand::Constant(MirConstant::Unit));
                }
                let captures =
                    if !self.is_device_lowering() && matches!(&expr.kind, HirExpressionKind::For { filum: None, .. }) {
                        let previous = std::iter::once(binding)
                            .chain(coordinates.iter().map(|(id, _)| *id))
                            .collect();
                        self.collect_comma_range_captures(expr, body, previous)
                    } else {
                        Vec::new()
                    };
                let saved = self.captured_head_values.clone();
                let result = self.lower_array_itera(&ArrayIteraLowering {
                    mode,
                    coordinates,
                    binding,
                    name,
                    iter,
                    guard_prelude_len,
                    guard,
                    filter,
                    body,
                    span: expr.span,
                    materialized: None,
                    hir_id: Some(expr.id),
                    target_id,
                    capture: (!captures.is_empty()).then_some(captures.as_slice()),
                });
                self.captured_head_values = saved;
                result?;
            }
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Lower a block into a destination while giving its temporaries and locals a lexical
    /// resource scope. Normal fallthrough releases the scope after the destination store;
    /// sealed trap/handler edges retain its records until their edge-specific cleanup runs.
    /// The caller rebalances the retained records after finishing the capture context.
    fn lower_block_to_destination_in_resource_scope(
        &mut self,
        block: &HirBlock,
        destination: MirPlace,
        ty: MirType,
        span: Span,
    ) -> Option<()> {
        let resource_depth = self.resource_scope_depth();
        self.begin_resource_scope();
        let lowered = self.lower_block_to_destination(block, destination, ty, span);
        if self.current_is_open() {
            self.release_inner_resource_scopes(resource_depth, span);
        }
        lowered
    }

    /// Lower a block into a destination place, preserving early terminators.
    ///
    /// The caller supplies a valid place of `ty`. `Some(())` can mean divergence:
    /// a sealed prefix requires no tail store. A missing tail supplies unit only for
    /// `vacuum`; breakable blocks delegate to their own resource-scope lowering.
    ///
    /// # Errors
    /// Returns `None` for failed tail lowering, missing non-`vacuum` tails, or a
    /// value destination on a fallthrough breakable block. Statement errors accumulate.
    /// Ordinary blocks here do not open the lexical resource scope used by `visit_block`.
    pub(super) fn lower_block_to_destination(
        &mut self,
        block: &HirBlock,
        destination: MirPlace,
        ty: MirType,
        span: Span,
    ) -> Option<()> {
        if block.breakable.is_some() {
            self.lower_breakable_block(block, block.span);
            if !self.current_is_open() {
                return Some(());
            }
            if self.is_vacuum(ty) {
                self.assign(destination, MirOperand::Constant(MirConstant::Unit), ty, span);
                return Some(());
            }
            self.errors.push(MirError::not_yet(
                block.span,
                "breakable block with value destination requires redde or a tail expression after epilogue",
            ));
            return None;
        }

        for stmt in &block.statements {
            if !self.current_is_open() {
                return Some(());
            }
            self.visit_stmt(stmt);
        }

        if !self.current_is_open() {
            return Some(());
        }

        let Some(expr) = &block.expr else {
            if self.is_vacuum(ty) {
                self.assign(destination, MirOperand::Constant(MirConstant::Unit), ty, span);
                return Some(());
            }
            self.errors.push(MirError::not_yet(
                block.span,
                "expression-valued block without a tail expression",
            ));
            return None;
        };

        self.lower_expr_to_destination(expr, destination, ty)
    }

    /// Make an operand addressable, reusing places/temps or assigning a fresh temp.
    /// Caller supplies the correct `ty` and an open block. Existing storage is not
    /// validated or snapshotted against later mutation. A sealed frontier records
    /// an error if a store is needed, but still returns the newly allocated place;
    /// callers must not treat a returned place as a success or initialization proof.
    pub(super) fn materialize_operand_place(&mut self, operand: MirOperand, ty: MirType, span: Span) -> MirPlace {
        match operand {
            MirOperand::Place(place) => place,
            MirOperand::Temp(temp) => MirPlace::temp(temp),
            other => {
                let temp = self.push_temp(ty, span);
                self.assign(MirPlace::temp(temp), other, ty, span);
                MirPlace::temp(temp)
            }
        }
    }

    /// Emit a binary computation into a fresh temp of result type `ty`.
    /// Caller supplies an open frontier, correctly typed operands, and the matching
    /// semantic arena. Unlike block-local value IDs, the returned temp is addressable
    /// across successor edges. Sealed-frontier errors accumulate; an operand is still
    /// returned, so its existence is not proof that an assignment was emitted.
    pub(super) fn binary_temp(
        &mut self,
        op: MirBinOp,
        lhs: MirOperand,
        rhs: MirOperand,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        self.assign_temp(MirValueKind::Binary { op, lhs, rhs }, ty, span)
    }

    /// Release inner resources and jump to the nearest or targeted breakable exit.
    /// Marks that exit live before terminating the current block; absent or invalid
    /// context records an unsupported error rather than guessing a target.
    pub(super) fn lower_rumpe(&mut self, target: Option<&radix_hir::HirControlTarget>, span: Span) {
        let Some(target) = target else {
            let Some(context) = self.scopes.breakables.last_mut() else {
                self.errors
                    .push(MirError::unsupported(span, "rumpe without an enclosing breakable block"));
                return;
            };
            context.rumpe_used = true;
            let exit = context.rumpe_target;
            let resource_depth = context.resource_depth;
            let target_len = self.scopes.breakables.len();
            // Break releases scopes opened inside its target, not scopes retained by the loop.
            self.emit_inner_resource_scope_releases(resource_depth, span);
            self.emit_device_exits_to(target_len, span);
            self.emit_eligibility_exits_to(target_len, span);
            self.terminate_current(MirTerminatorKind::Goto(exit), span);
            return;
        };
        let Some(target_id) = target.target_id else {
            self.errors
                .push(MirError::unsupported(span, "unresolved_targeted_control"));
            return;
        };
        if matches!(target_id, radix_hir::ControlTargetId::Lane(_)) {
            self.errors
                .push(MirError::unsupported(span, "targeted_break_lane_refused"));
            return;
        }
        let Some(idx) = self
            .scopes
            .breakables
            .iter()
            .rposition(|ctx| ctx.target_id == Some(target_id))
        else {
            self.errors
                .push(MirError::unsupported(span, "targeted_control_destination_not_enclosing"));
            return;
        };
        self.scopes.breakables[idx].rumpe_used = true;
        let exit = self.scopes.breakables[idx].rumpe_target;
        let resource_depth = self.scopes.breakables[idx].resource_depth;
        self.emit_inner_resource_scope_releases(resource_depth, span);
        self.emit_device_exits_to(idx + 1, span);
        self.emit_eligibility_exits_to(idx + 1, span);
        self.terminate_current(MirTerminatorKind::Goto(exit), span);
    }

    /// Lower a loop body with optional head-binding prelude statements,
    /// termination guard (`while` / `dum` or `until` / `donec`), and `if` (`si`)
    /// filter guard inside the active `BreakableContext`.
    pub(in crate::lower) fn lower_guarded_loop_body(
        &mut self,
        body: &HirBlock,
        guard_prelude_len: usize,
        guard: Option<&radix_hir::HirLoopGuard>,
        filter: Option<&HirExpression>,
    ) -> Option<()> {
        if guard.is_none() && filter.is_none() {
            self.visit_block(body);
            return Some(());
        }
        let prelude_end = guard_prelude_len.min(body.statements.len());
        if prelude_end == 0 {
            if self.current_is_open()
                && let Some(guard) = guard
            {
                let cond = self.lower_expr_value(&guard.cond)?;
                if self.current_is_open() {
                    if let Some(context) = self.scopes.breakables.last_mut() {
                        context.rumpe_used = true;
                        let target = context.rumpe_target;
                        let cont_id = self.fresh_block(body.span);
                        let (then_block, else_block) = match guard.polarity {
                            radix_hir::HirLoopGuardPolarity::While => (cont_id, target),
                            radix_hir::HirLoopGuardPolarity::Until => (target, cont_id),
                        };
                        self.terminate_current(
                            MirTerminatorKind::Branch { condition: cond, then_block, else_block },
                            guard.cond.span,
                        );
                        self.switch_to(cont_id);
                    } else {
                        self.lower_rumpe(None, guard.cond.span);
                    }
                }
            }
            if self.current_is_open()
                && let Some(filter_expr) = filter
            {
                let cond = self.lower_expr_value(filter_expr)?;
                if self.current_is_open() {
                    if let Some(perge_target) = self
                        .scopes
                        .breakables
                        .last()
                        .and_then(|ctx| ctx.perge_target)
                    {
                        let body_eval_id = self.fresh_block(body.span);
                        self.terminate_current(
                            MirTerminatorKind::Branch {
                                condition: cond,
                                then_block: body_eval_id,
                                else_block: perge_target,
                            },
                            filter_expr.span,
                        );
                        self.switch_to(body_eval_id);
                    } else {
                        self.lower_perge(None, filter_expr.span);
                    }
                }
            }
            if self.current_is_open() {
                self.visit_block(body);
            }
            return Some(());
        }

        let resource_depth = self.scopes.resource_scopes.len();
        self.begin_resource_scope();

        for stmt in &body.statements[..prelude_end] {
            if !self.current_is_open() {
                break;
            }
            self.visit_stmt(stmt);
        }

        if self.current_is_open()
            && let Some(guard) = guard
        {
            let cond = self.lower_expr_value(&guard.cond)?;
            if self.current_is_open() {
                let break_id = self.fresh_block(guard.cond.span);
                let cont_id = self.fresh_block(body.span);
                let (then_block, else_block) = match guard.polarity {
                    radix_hir::HirLoopGuardPolarity::While => (cont_id, break_id),
                    radix_hir::HirLoopGuardPolarity::Until => (break_id, cont_id),
                };
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: cond, then_block, else_block },
                    guard.cond.span,
                );
                self.switch_to(break_id);
                self.lower_rumpe(None, guard.cond.span);
                self.switch_to(cont_id);
            }
        }

        if self.current_is_open()
            && let Some(filter_expr) = filter
        {
            let cond = self.lower_expr_value(filter_expr)?;
            if self.current_is_open() {
                let body_eval_id = self.fresh_block(body.span);
                let skip_id = self.fresh_block(filter_expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: cond, then_block: body_eval_id, else_block: skip_id },
                    filter_expr.span,
                );
                self.switch_to(skip_id);
                self.lower_perge(None, filter_expr.span);
                self.switch_to(body_eval_id);
            }
        }

        for stmt in &body.statements[prelude_end..] {
            if !self.current_is_open() {
                break;
            }
            self.visit_stmt(stmt);
        }
        if let Some(expr) = &body.expr
            && self.current_is_open()
        {
            self.visit_expr(expr);
        }
        if self.current_is_open() {
            self.release_inner_resource_scopes(resource_depth, body.span);
        } else if self.scopes.has_active_capture() {
            // Preserve this block's scopes for edge-specific handler/trap cleanup.
        } else {
            self.drop_inner_resource_scopes(resource_depth);
        }
        Some(())
    }

    /// Release loop-body resources and jump to its continue target.
    /// Breakable non-loop blocks inherit that target; matching outer contexts identify
    /// the resource depth to retain. The target may be a test, increment, or body head.
    /// Missing contexts/targets record unsupported errors without emitting a jump.
    pub(super) fn lower_perge(&mut self, target: Option<&radix_hir::HirControlTarget>, span: Span) {
        let Some(target) = target else {
            let Some(context) = self.scopes.breakables.last().copied() else {
                self.errors
                    .push(MirError::unsupported(span, "perge without an active loop"));
                return;
            };
            let Some(perge_target) = context.perge_target else {
                self.errors
                    .push(MirError::unsupported(span, "perge outside a loop"));
                return;
            };
            let mut loop_index = self.scopes.breakables.len() - 1;
            while loop_index > 0 && self.scopes.breakables[loop_index - 1].perge_target == Some(perge_target) {
                loop_index -= 1;
            }
            let resource_depth = self.scopes.breakables[loop_index].resource_depth;
            self.emit_inner_resource_scope_releases(resource_depth, span);
            self.emit_device_exits_to(loop_index + 1, span);
            self.emit_eligibility_exits_to(loop_index + 1, span);
            self.terminate_current(MirTerminatorKind::Goto(perge_target), span);
            return;
        };
        let Some(target_id) = target.target_id else {
            self.errors
                .push(MirError::unsupported(span, "unresolved_targeted_control"));
            return;
        };
        let Some(idx) = self
            .scopes
            .breakables
            .iter()
            .rposition(|ctx| ctx.target_id == Some(target_id))
        else {
            self.errors
                .push(MirError::unsupported(span, "targeted_control_destination_not_enclosing"));
            return;
        };
        let Some(perge_target) = self.scopes.breakables[idx].perge_target else {
            self.errors
                .push(MirError::unsupported(span, "targeted_continue_missing_target"));
            return;
        };
        let resource_depth = self.scopes.breakables[idx].resource_depth;
        self.emit_inner_resource_scope_releases(resource_depth, span);
        self.emit_device_exits_to(idx + 1, span);
        self.emit_eligibility_exits_to(idx + 1, span);
        self.terminate_current(MirTerminatorKind::Goto(perge_target), span);
    }

    /// Lower a local break exit, inheriting continue from an enclosing loop.
    /// Unmarked blocks visit contents only. Marked blocks open a resource scope,
    /// preserving it for active error boundaries on sealed paths. Select the exit only
    /// for live fallthrough/break; otherwise `finish_blocks` seals it.
    pub(super) fn lower_breakable_block(&mut self, block: &HirBlock, span: Span) {
        if block.breakable.is_none() {
            self.visit_block_statements(block);
            return;
        }

        let after_id = self.fresh_block(span);
        let exit_id = after_id;

        // Keep the predecessor active while lowering the body. Break exits this block;
        // continue passes through to an enclosing loop, if any.
        let perge_target = self
            .scopes
            .breakables
            .last()
            .and_then(|outer| outer.perge_target);
        let resource_depth = self.scopes.resource_scopes.len();
        let context = BreakableContext {
            lane_exit: None,
            perge_target,
            rumpe_target: exit_id,
            rumpe_used: false,
            resource_depth,
            hir_id: None,
            target_id: None,
        };
        self.scopes.breakables.push(context);
        let eligibility = self.open_eligibility_scope(block, span);
        self.begin_resource_scope();
        self.visit_block_statements(block);
        if self.current_is_open() {
            self.release_inner_resource_scopes(resource_depth, span);
        } else if !self.scopes.handlers.is_empty() || !self.scopes.traps.is_empty() {
            // Capture/handler edges own cleanup of the scopes preserved on this path.
        } else {
            // Return/frame teardown owns releases; discard only this block's lexical records.
            self.drop_inner_resource_scopes(resource_depth);
        }
        self.close_eligibility_scope(eligibility, span);
        // Read back the context so `rumpe_used` includes breaks seen while visiting
        // the body. An entry-time copy would miss those updates after nested scopes.
        let Some(context) = self.scopes.breakables.pop() else {
            return;
        };
        let body_reaches = self.terminate_open_current(MirTerminatorKind::Goto(exit_id), span);

        // Select only a live exit, or later code could be emitted with no predecessors.
        // `finish_blocks` seals an unused exit left open here.
        if body_reaches || context.rumpe_used {
            self.switch_to(after_id);
        }
    }

    /// Visit statements/tail until sealed, without scopes or breakable dispatch.
    fn visit_block_statements(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            if !self.current_is_open() {
                break;
            }
            self.visit_stmt(stmt);
        }
        if let Some(expr) = &block.expr
            && self.current_is_open()
        {
            self.visit_expr(expr);
        }
    }
}

/// Recognize the deliberately small pure-reduction subset that can safely run through every
/// bounded-list lane. The accumulator is read exactly once and the other operand is the iteration
/// binding; calls, control flow, and unrelated effects are rejected by omission.
fn bounded_kernel_reduction_identity<'a>(
    iter: &ArrayIteraLowering<'a>,
    binding_ty: MirType,
    types: &TypeTable,
) -> Option<(DefId, MirConstant, &'a HirExpression)> {
    let [statement] = iter.body.statements.as_slice() else {
        return None;
    };
    if iter.body.expr.is_some() {
        return None;
    }
    let radix_hir::HirStatementKind::Expr(expression) = &statement.kind else {
        return None;
    };
    let HirExpressionKind::Assign(target, value) = &expression.kind else {
        return None;
    };
    let HirExpressionKind::Path(accumulator) = target.kind else {
        return None;
    };
    let HirExpressionKind::Binary(op, lhs, rhs) = &value.kind else {
        return None;
    };
    let reduction_shape_matches = matches!(
        (&lhs.kind, &rhs.kind),
        (HirExpressionKind::Path(left), HirExpressionKind::Path(right))
            if *left == accumulator && *right == iter.binding
    ) || matches!(
        (&lhs.kind, &rhs.kind),
        (HirExpressionKind::Path(left), HirExpressionKind::Path(right))
            if *right == accumulator && *left == iter.binding
    );
    if !reduction_shape_matches {
        return None;
    }
    let (float_identity, integer_identity) = match op {
        HirBinOp::Add => (0.0, 0),
        HirBinOp::Mul => (1.0, 1),
        _ => return None,
    };
    Some((
        accumulator,
        match types.get(binding_ty.semantic_id()) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                MirConstant::Float(float_identity)
            }
            Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _) => {
                MirConstant::Int(integer_identity)
            }
            _ => return None,
        },
        value.as_ref(),
    ))
}

/// Recognize deferred-fault markers on the body or its immediate block tail.
/// Both deferred block kinds use the same marker policy here; this is not a walk.
fn handled_body_is_omnia(body: &HirBlock) -> bool {
    let omnia_block = |block: &HirBlock| {
        block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::defers_faults)
    };
    omnia_block(body)
        || matches!(
            body.expr.as_deref().map(|expr| &expr.kind),
            Some(HirExpressionKind::Block(inner)) if omnia_block(inner)
        )
}

#[cfg(test)]
#[path = "control/apud_admission_test.rs"]
mod apud_admission_test;

#[cfg(test)]
#[path = "control_test.rs"]
mod control_tests;

#[cfg(test)]
#[path = "range_wide_bound_pipeline_test.rs"]
mod range_wide_bound_pipeline_test;
