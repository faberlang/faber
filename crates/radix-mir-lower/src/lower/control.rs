//! Control-flow construction within one HIR-to-MIR function builder.
//!
//! Owns destination-based joins, matches, loops, reductions, and error/capture
//! boundaries. `expr.rs`/`stmt.rs` dispatch analyzed HIR here; `runtime.rs` owns
//! call error edges and `lane_form.rs` device-region admission. `lower.rs` owns
//! assembly and final validation through `lower_analyzed_unit`.
//!
//! HIR IDs/types/symbols must match the builder's arenas and context maps for
//! variants, error channels, proven indexes, and device facts. Storage/block IDs
//! are function-local. Helpers normally enter at an open block, allocate storage
//! and blocks, then move or seal that frontier. Values cross branches in places,
//! not block-local value IDs. Only open arms get join edges; unused blocks are
//! sealed here or by `finish_blocks`. Reduction helpers also append synthetic
//! functions, closure environments, and device metadata.
//!
//! Rejections generally accumulate `MirError`, not rendered diagnostics. Some
//! lookups propagate `None` without recording an error; `lower_iace` also returns
//! `None` on successful divergence. Partial mutation is not rolled back; only
//! outer validation accepts a program. Runtime calls/panic edges are constructed,
//! never executed here. There is no file I/O or process launch.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::visit::HirVisitor;
use radix_mir::kernel_plan::GRID_REDUCE_WORKGROUP;
use radix_types::i64s_from_literal_index;

/// Read the last visited valued `redde` type, including nested HIR.
/// `None` means no valued return or an untyped last one; not return-path analysis.
fn filum_term_type(body: &HirBlock) -> Option<MirType> {
    struct TermType(Option<TypeId>);
    impl HirVisitor for TermType {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Redde(Some(value)) = &stmt.kind {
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
                HirExpressionKind::Assign(target, _) | HirExpressionKind::ConversioAssign { target, .. }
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
    let Type::Tensor(_, source_shape) = types.get(source_ty) else {
        return false;
    };
    let source_axes = shape_axes(types, *source_shape);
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
        radix_hir::HirReductionOp::First => return None,
    })
}

/// Grid-term request; source/extents/identity precede capture/function/key operands.
struct FilumTermFunction<'a> {
    op: MirReduceOp,
    coordinates: &'a [(DefId, Symbol)],
    filum: &'a (DefId, Symbol),
    /// Absent for an unnamed element parameter; a local is still allocated.
    binding: Option<&'a (DefId, Symbol)>,
    body: &'a HirBlock,
    element_ty: TypeId,
    /// Already-lowered source, axis extents, and optional identity operands.
    args: Vec<MirOperand>,
    /// Absent for an ungrouped result; `group_args` otherwise carries key helpers.
    group: Option<MirFilumGroupOp>,
    group_args: Vec<MirOperand>,
    /// Whole reduction result type, distinct from the helper term type.
    result_mir_ty: MirType,
    expr: &'a HirExpression,
}

/// Detect a top-level arm `redde` to omit the type-test result destination.
fn arm_body_returns(arm: &HirCasuArm) -> bool {
    matches!(
        &arm.body.kind,
        HirExpressionKind::Block(block)
            if block
                .statements
                .iter()
                .any(|statement| matches!(statement.kind, HirStatementKind::Redde(_)))
    )
}

/// Recognize nonempty literal/negated-literal alternatives.
fn is_literal_alternatives(alternatives: &[HirPattern]) -> bool {
    !alternatives.is_empty()
        && alternatives
            .iter()
            .all(|alternative| matches!(alternative, HirPattern::Literal(_) | HirPattern::NegatedLiteral(_)))
}

/// Recognize nonempty variant alternatives, allowing one alias wrapper.
fn is_variant_alternatives(alternatives: &[HirPattern]) -> bool {
    !alternatives.is_empty()
        && alternatives.iter().all(|alternative| match alternative {
            HirPattern::Variant(_, _) => true,
            HirPattern::Alias(_, _, inner) => matches!(inner.as_ref(), HirPattern::Variant(_, _)),
            _ => false,
        })
}

/// Collect binding/alias IDs through variant fields before sharing alternative locals.
fn collect_pattern_binding_defs(pattern: &HirPattern, defs: &mut Vec<DefId>) {
    match pattern {
        HirPattern::Binding(def_id, _) => defs.push(*def_id),
        HirPattern::Alias(def_id, _, inner) => {
            defs.push(*def_id);
            collect_pattern_binding_defs(inner, defs);
        }
        HirPattern::Variant(_, fields) => {
            for field in fields {
                collect_pattern_binding_defs(field, defs);
            }
        }
        _ => {}
    }
}

/// Analyzed single-range walk; bounds/step are evaluated once before its body.
struct RangeIteraLowering<'a> {
    binding: DefId,
    name: Symbol,
    /// Copy the counter into a body-local binder so assignment cannot steer the loop.
    mutable: bool,
    start: &'a HirExpression,
    end: &'a HirExpression,
    /// Absent selects a unit stride whose sign comes from the bounds.
    step: Option<&'a HirExpression>,
    kind: HirRangeKind,
    body: &'a HirBlock,
    span: Span,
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
    /// Shared counter/bound/step carrier selected from analyzed uses or bound types.
    index_ty: MirType,
}

/// The range increment guard's loop-invariant parts, computed once before
/// the walk (see [`FunctionBuilder::lower_range_guard_parts`]): the stride's
/// sign and the carrier brink, the carrier edge the settled stride advances
/// toward reduced by the stride. The guard on every back edge only reads
/// them.
struct RangeGuardParts {
    /// Whether the settled stride is positive (`bivalens`).
    sign: MirOperand,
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
    /// Declared recipe or grid node; determines helper and operand representation.
    pub(super) form: MirFilumForm,
    /// Typed tensor source, evaluated in the enclosing flow.
    pub(super) source: &'a HirExpression,
    /// Optional key expression/list; `None` selects an ungrouped scalar result.
    pub(super) group: Option<&'a HirExpression>,
    /// Axis binders in source-coordinate order; empty means none were provided.
    pub(super) coordinates: &'a [(DefId, Symbol)],
    /// Thread binder identity/name; the name is retained in MIR node metadata.
    pub(super) filum: &'a (DefId, Symbol),
    /// Optional named element binder; `None` still gives the node an internal local.
    pub(super) binding: Option<&'a (DefId, Symbol)>,
    /// Optional term block with valued `redde`; `None` uses the element directly.
    pub(super) body: Option<&'a HirBlock>,
    /// Optional explicit identity operand, used on the grid route; not read by declared form.
    pub(super) identity: Option<&'a HirExpression>,
}

/// One analyzed collection walk; coordinate interpretation depends on its classified kind.
struct ArrayIteraLowering<'a> {
    mode: HirIteraMode,
    coordinates: &'a [(DefId, Symbol)],
    binding: DefId,
    name: Symbol,
    iter: &'a HirExpression,
    body: &'a HirBlock,
    span: Span,
    /// Optional list operand and element type supplied by interval-value lowering.
    /// Use this operand instead of evaluating `iter` again.
    materialized: Option<(MirOperand, TypeId)>,
}

impl FunctionBuilder<'_> {
    /// Transfer a thrown value to the innermost capture/handler or `ReturnError`.
    ///
    /// Capture depth decides between a trap and a `cape`; a trap stores a wrapped or
    /// raw payload according to its carrier. Successful lowering seals the current
    /// block and returns `None`, never a value operand.
    ///
    /// # Errors
    /// Missing value types/failed payload lowering propagate `None`; an unhandled
    /// throw without a declared alternate-exit type records an unsupported error.
    pub(super) fn lower_iace(&mut self, value: &HirExpression, span: Span) -> Option<MirOperand> {
        if let Some(trap) = self.take_innermost_trap() {
            let error_ty = self.expr_ty(value)?;
            let operand = self.lower_transfer_expr(value)?;
            self.store_trapped_error(&trap, operand, error_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(trap.join_block), span);
            return None;
        }

        if let Some(handler) = self.handlers.last().cloned() {
            let error_ty = self.expr_ty(value)?;
            let value = self.lower_transfer_expr(value)?;
            let place = handler.error_place;
            self.assign(place, value, error_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(handler.error_block), span);
            return None;
        }

        if self.error_ty.is_none() {
            self.errors
                .push(MirError::unsupported(span, "iace without a declared alternate-exit type"));
            return None;
        }

        let value = self.lower_transfer_expr(value)?;
        self.terminate_current(MirTerminatorKind::ReturnError(value), span);
        None
    }

    /// Lower a `vacuum` handled expression and return the unit operand.
    /// The catch executes outside its own handler context, so its errors route outward.
    ///
    /// # Errors
    /// Rejects non-`vacuum` results or missing expression types. Block/handler errors
    /// accumulate in the builder even when this returns `Some(Unit)`.
    pub(super) fn lower_handled_expr(
        &mut self,
        body: &HirBlock,
        catch: &HirCape,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors.push(MirError::unsupported(
                expr.span,
                "expression-valued cape handler before value-join MIR lowering",
            ));
            return None;
        }

        self.lower_handled_block(body, catch, expr.span);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Install a typed `cape` context around `body`, not around the catch itself.
    /// Release body resources before catch execution; join only surviving paths.
    /// A missing catch binding type records an error before creating the context.
    fn lower_handled_block(&mut self, body: &HirBlock, catch: &HirCape, span: Span) {
        let Some(error_ty) = catch.binding_ty.map(MirType::semantic) else {
            self.errors
                .push(MirError::missing_type(catch.span, "cape handler binding"));
            return;
        };

        let handler_id = self.fresh_block(catch.body.span);
        let after_id = self.fresh_block(span);
        let handler_local = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: handler_local,
            name: Some(catch.binding_name),
            ty: error_ty,
            mutable: false,
            span: catch.span,
        });
        let handler_binding = LocalBinding { local: handler_local, ty: error_ty };
        self.bindings.insert(catch.binding_def_id, handler_binding);

        self.capture_depth += 1;
        let resource_depth = self.resource_scope_depth();
        self.handlers.push(HandlerContext {
            error_place: MirPlace::local(handler_local),
            error_ty,
            error_block: handler_id,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: self.capture_depth,
        });
        let omnia = handled_body_is_omnia(body);
        self.open_device_block(omnia, handler_id, MirPlace::local(handler_local), span);
        self.visit_block(body);
        let handler = self.handlers.pop();
        self.close_device_block(span);
        let body_reaches = self.terminate_open_current(MirTerminatorKind::Goto(after_id), span);

        // A diverging body with no handler edge makes the catch dead.
        // Keep other no-edge shapes visible to validation as lowering defects.
        let handler_entered = self.blocks.iter().any(|block| {
            block
                .terminator
                .as_ref()
                .is_some_and(|terminator| terminator_successors(&terminator.kind).contains(&handler_id))
        });
        let body_diverges = self.last_terminated.is_some_and(|block| {
            self.block(block)
                .terminator
                .as_ref()
                .is_some_and(|terminator| matches!(terminator.kind, MirTerminatorKind::Unreachable))
        });
        let handler_reaches = if handler_entered || !body_diverges {
            self.switch_to(handler_id);
            self.emit_device_handler_exit(catch.span);
            if let Some(handler) = handler.as_ref() {
                // Release preserved body scopes before the catch reads the error.
                self.release_handler_resources(handler, resource_depth, catch.span);
            }
            self.visit_block(&catch.body);
            self.terminate_open_current(MirTerminatorKind::Goto(after_id), catch.span)
        } else {
            self.seal_unreachable(handler_id, catch.span);
            false
        };

        if body_reaches || handler_reaches {
            self.switch_to(after_id);
        } else {
            self.seal_unreachable(after_id, span);
        }
    }

    /// Lower `capta` into a tagged `trapped<R, T>` result temporary.
    /// Normal fallthrough wraps the body's destination as `returned`; captured error
    /// edges write `thrown` to the same result. A join with no incoming path is sealed.
    ///
    /// # Errors
    /// Returns `None` for missing result/success types, carrier metadata, or failed
    /// body lowering; unexpected carrier/context state records a validation error.
    pub(super) fn lower_trap_expr(&mut self, body: &HirBlock, expr: &HirExpression) -> Option<MirOperand> {
        let mir_ty = self.expr_ty(expr)?;
        let span = expr.span;
        let carrier = self.trapped_carrier(mir_ty, span)?;
        let (trapped_ty, returned_variant) = match &carrier {
            TrapCarrier::Tagged { ty, returned_variant, thrown_variant: _ } => (*ty, *returned_variant),
            TrapCarrier::RawError => {
                self.errors.push(MirError::validation(
                    span,
                    "trapped_carrier returns the tagged carrier for a capta boundary",
                ));
                return None;
            }
        };

        let destination_temp = self.push_temp(trapped_ty, span);
        let destination = MirPlace::temp(destination_temp);
        let join = self.fresh_block(span);
        let success_ty = self.trapped_success_slot(mir_ty, span)?;
        let success_temp = self.push_temp(MirType::semantic(success_ty), span);
        let resource_depth = self.resource_scope_depth();

        self.capture_depth += 1;
        self.traps.push(TrapContext {
            destination: destination.clone(),
            join_block: join,
            error_paths: false,
            depth: self.capture_depth,
            carrier,
            resource_depth,
        });
        self.lower_block_to_destination(body, MirPlace::temp(success_temp), MirType::semantic(success_ty), span)?;
        let Some(trap) = self.traps.pop() else {
            self.errors.push(MirError::validation(
                span,
                "capture trap context was popped before its body finished",
            ));
            return None;
        };

        let body_reaches = self.current_is_open();
        self.drop_inner_resource_scopes(trap.resource_depth);
        if body_reaches {
            let value = MirOperand::Temp(success_temp);
            let returned_fields = self.variant_payload(returned_variant, vec![value], span);
            let wrapped = self.construct_temp(
                MirAggregateKind::EnumVariant(returned_variant),
                returned_fields,
                trapped_ty,
                span,
            );
            self.assign(destination.clone(), wrapped, trapped_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
        }
        if body_reaches || trap.error_paths {
            self.switch_to(join);
        } else {
            self.seal_unreachable(join, span);
        }
        Some(MirOperand::Temp(destination_temp))
    }

    /// Resolve a `trapped<R, T>` application to its `returned`/`thrown` variant IDs.
    /// Requires the matching interner and enum-name map; malformed applications or
    /// missing metadata record an error and return `None`.
    fn trapped_carrier(&mut self, ty: MirType, span: Span) -> Option<TrapCarrier> {
        let ty = ty.semantic_id();
        let Type::Applied(base, _) = self.types.get(ty).clone() else {
            self.errors.push(MirError::unsupported(
                span,
                "capta trap result is not the tagged trapped<R, T> application",
            ));
            return None;
        };
        let Type::Enum(trapped_def) = self.types.get(base).clone() else {
            self.errors.push(MirError::unsupported(
                span,
                "capta trap result base is not the builtin trapped genus",
            ));
            return None;
        };
        let Some(interner) = self.context.interner else {
            self.errors.push(MirError::missing_type(
                span,
                "capta trap carrier resolution requires the interner",
            ));
            return None;
        };
        let variant = |name: &'static str| {
            interner.lookup(name).and_then(|symbol| {
                self.context
                    .enum_variant_by_name
                    .get(&(trapped_def, symbol))
                    .copied()
            })
        };
        let (Some(returned_variant), Some(thrown_variant)) = (variant("returned"), variant("thrown")) else {
            self.errors.push(MirError::unsupported(
                span,
                "capta trap carrier is missing the builtin trapped variant metadata",
            ));
            return None;
        };
        Some(TrapCarrier::Tagged { ty: MirType::semantic(ty), returned_variant, thrown_variant })
    }

    /// Read the first type argument of a trap application, or diagnose a missing slot.
    fn trapped_success_slot(&mut self, ty: MirType, span: Span) -> Option<TypeId> {
        let Type::Applied(_, args) = self.types.get(ty.semantic_id()).clone() else {
            self.errors
                .push(MirError::missing_type(span, "capta trap success slot"));
            return None;
        };
        match args.first() {
            Some(radix_types::AppliedArg::Type(success)) => Some(*success),
            _ => {
                self.errors
                    .push(MirError::missing_type(span, "capta trap success slot"));
                None
            }
        }
    }

    /// Assign a captured payload according to `trap`'s tagged or raw-error carrier.
    /// `payload_ty` describes the unwrapped value; tagged traps use their carrier type.
    /// Does not jump to the trap join: the caller must emit that edge after the store.
    /// Operands, destination, and variant metadata must belong to this builder.
    pub(super) fn store_trapped_error(
        &mut self,
        trap: &TrapContext,
        payload: MirOperand,
        payload_ty: MirType,
        span: Span,
    ) {
        self.emit_inner_resource_scope_releases(trap.resource_depth, span);
        match &trap.carrier {
            TrapCarrier::Tagged { ty, thrown_variant, returned_variant: _ } => {
                let thrown_fields = self.variant_payload(*thrown_variant, vec![payload], span);
                let wrapped =
                    self.construct_temp(MirAggregateKind::EnumVariant(*thrown_variant), thrown_fields, *ty, span);
                self.assign(trap.destination.clone(), wrapped, *ty, span);
            }
            TrapCarrier::RawError => {
                self.assign(trap.destination.clone(), payload, payload_ty, span);
            }
        }
    }

    /// Join a call block's success value with a lazily evaluated failure default.
    /// Host error payloads go to a discarded raw-error temp; panics are not caught.
    /// Kernel bodies instead use the restricted checked-tensor-read path below.
    ///
    /// # Errors
    /// Returns `None` for missing result/error-channel types, failed default lowering,
    /// or unsupported kernel calls. `err_ty == None` is invalid on the host path;
    /// body errors can accumulate without changing the returned result operand.
    pub(super) fn lower_call_default_expr(
        &mut self,
        body: &HirBlock,
        default: &HirExpression,
        err_ty: Option<TypeId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.device_role.is_some() {
            return self.lower_kernel_call_default(body, default, expr);
        }
        let ty = self.expr_ty(expr)?;
        let span = expr.span;
        let Some(err_ty) = err_ty else {
            self.errors
                .push(MirError::missing_type(span, "call default error channel"));
            return None;
        };
        let destination_temp = self.push_temp(ty, span);
        let destination = MirPlace::temp(destination_temp);
        let error_temp = self.push_temp(MirType::semantic(err_ty), span);
        let fail_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        let resource_depth = self.resource_scope_depth();

        self.capture_depth += 1;
        self.traps.push(TrapContext {
            destination: MirPlace::temp(error_temp),
            join_block: fail_block,
            error_paths: false,
            depth: self.capture_depth,
            carrier: TrapCarrier::RawError,
            resource_depth,
        });
        self.lower_block_to_destination(body, destination.clone(), ty, span);
        let error_paths = self.traps.pop().is_some_and(|trap| {
            self.drop_inner_resource_scopes(trap.resource_depth);
            trap.error_paths
        });
        let body_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join), span);

        let mut default_reaches = false;
        if error_paths {
            self.switch_to(fail_block);
            self.lower_expr_to_destination(default, destination, ty)?;
            default_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join), default.span);
        } else {
            self.seal_unreachable(fail_block, span);
        }

        if body_reaches || default_reaches {
            self.switch_to(join);
        } else {
            self.seal_unreachable(join, span);
        }
        Some(MirOperand::Temp(destination_temp))
    }

    /// Lower one kernel tensor-read default to a bounds branch, without `TryCall`.
    /// The device read uses a linear projection; the host arm re-lowers `body` with
    /// the function error channel removed. Only the other arm evaluates `default`.
    /// Unrecognized call/rank shapes, missing types, or failed lowering yield `None`.
    fn lower_kernel_call_default(
        &mut self,
        body: &HirBlock,
        default: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let ty = self.expr_ty(expr)?;
        let Some((receiver, index)) = self.kernel_default_tensor_read(body) else {
            self.errors.push(MirError {
                message: "device lowering of `⊥` is pending for this call: a kernel admits only the checked \
                          tensor read `t.get([i, ..]) ⊥ d`"
                    .to_owned(),
                issue: super::lane_form::KERNEL_CALL_DEFAULT_PENDING_ISSUE.to_owned(),
                span,
                definition_span: None,
            });
            return None;
        };
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        let rank = index.len();
        let CollectionIteraKind::Shaped { rank: tensor_rank, literal, matrix: false, .. } =
            self.classify_collection_itera(receiver_ty, HirIteraMode::Ex, rank)
        else {
            self.errors
                .push(MirError::unsupported(span, "`⊥` read of a source that is not a ranked tensor"));
            return None;
        };
        if tensor_rank != rank {
            self.errors
                .push(MirError::unsupported(span, "`⊥` read coordinate count differs from rank"));
            return None;
        }
        let lowered = self.lower_expr_value(receiver)?;
        let tensor = self.materialize_operand_place(lowered, MirType::semantic(receiver_ty), receiver.span);
        let extents = self.tensor_axis_extents(&tensor, literal.as_deref(), rank, span)?;
        let mut values = Vec::with_capacity(rank);
        for coordinate in &index {
            values.push(self.lower_expr_value(coordinate)?);
        }
        let condition = self.tensor_in_range_condition(&values, &extents, span)?;

        let destination_temp = self.push_temp(ty, span);
        let destination = MirPlace::temp(destination_temp);
        let read_block = self.fresh_block(span);
        let default_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: read_block, else_block: default_block },
            span,
        );

        self.switch_to(read_block);
        if self.is_device_lowering() {
            // Device reads need linear places; `TensorGet` uses a host index list.
            let linear = if rank == 1 {
                self.lower_expr_value(index[0])?
            } else {
                let extents: Vec<Option<i64>> = match literal.as_deref() {
                    Some(dimensions) => dimensions.iter().copied().map(Some).collect(),
                    None => vec![None; rank],
                };
                self.lower_row_major_linear_index(&tensor, &index, &extents, span)?
            };
            let mut read = tensor;
            read.projections.push(MirProjection::Index(linear));
            self.assign(destination.clone(), MirOperand::Place(read), ty, span);
        } else {
            // The explicit branch already checked bounds; do not create a second fault site.
            let channel = self.error_ty.take();
            self.lower_block_to_destination(body, destination.clone(), ty, span);
            self.error_ty = channel;
        }
        self.terminate_open_current(MirTerminatorKind::Goto(join), span);

        self.switch_to(default_block);
        self.lower_expr_to_destination(default, destination, ty)?;
        self.terminate_open_current(MirTerminatorKind::Goto(join), default.span);

        self.switch_to(join);
        Some(MirOperand::Temp(destination_temp))
    }

    /// Produce `rank` constant or `TensorExtent` operands for a tensor.
    /// A literal slice must have at least `rank` entries (otherwise indexing panics);
    /// without it, an axis outside `u32` returns `None` without a diagnostic.
    fn tensor_axis_extents(
        &mut self,
        tensor: &MirPlace,
        literal: Option<&[i64]>,
        rank: usize,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        (0..rank)
            .map(|axis| match literal {
                Some(dimensions) => Some(MirOperand::Constant(MirConstant::Int(dimensions[axis]))),
                None => Some(self.assign_temp(
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(tensor.clone()),
                        axis: u32::try_from(axis).ok()?,
                    },
                    numerus,
                    span,
                )),
            })
            .collect()
    }

    /// Conjoin `0 <= coordinate < extent` for each paired axis, without short-circuiting.
    /// Callers supply equally sized slices; `zip` ignores excess entries. No paired
    /// axes yields `None`, not a constant-true condition.
    fn tensor_in_range_condition(
        &mut self,
        values: &[MirOperand],
        extents: &[MirOperand],
        span: Span,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let mut within: Option<MirOperand> = None;
        for (value, extent) in values.iter().zip(extents) {
            let low = self.binary_temp(
                MirBinOp::GtEq,
                value.clone(),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            let high = self.binary_temp(MirBinOp::Lt, value.clone(), extent.clone(), bivalens, span);
            let axis_in = self.binary_temp(MirBinOp::And, low, high, bivalens, span);
            within = Some(match within {
                Some(previous) => self.binary_temp(MirBinOp::And, previous, axis_in, bivalens, span),
                None => axis_in,
            });
        }
        within
    }

    /// Try explicit bounds/error lowering of an unhandled kernel tensor get/set.
    ///
    /// Requires a text alternate-exit channel, no active handlers/traps, and a
    /// nonempty literal coordinate list matching tensor rank. `lowered_receiver`
    /// is the already-evaluated receiver. An out-of-range access returns the stored
    /// diagnostic text via `ReturnError`, not `TryCall`; valid device accesses use
    /// linear places and host accesses use collection intrinsics.
    ///
    /// # Errors
    /// Outer `None` declines this specialization so the caller can try ordinary
    /// lowering. `Some(None)` means it was selected but emission failed; `Some(Some)`
    /// contains the read result or the unit store result. Emission errors accumulate.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_kernel_checked_tensor_access(
        &mut self,
        op: MirCollectionOp,
        lowered_receiver: &MirOperand,
        receiver: &HirExpression,
        method_name: &str,
        args: &[radix_hir::HirCallArg],
        expr_ty: MirType,
        span: Span,
    ) -> Option<Option<MirOperand>> {
        if self.device_role.is_none() || !self.handlers.is_empty() || !self.traps.is_empty() {
            return None;
        }
        let channel = self.error_ty?;
        if !matches!(self.types.get(channel.semantic_id()), Type::Primitive(Primitive::Textus)) {
            return None;
        }
        let is_set = op == MirCollectionOp::TensorSet;
        if args.len() != if is_set { 2 } else { 1 } || !self.is_failable_tensor_method(receiver, method_name, args) {
            return None;
        }
        let HirExpressionKind::Array(items) = &args[0].expr.kind else {
            return None;
        };
        let coordinates: Vec<&HirExpression> = items
            .iter()
            .map(|item| match item {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect::<Option<_>>()?;
        let rank = coordinates.len();
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        let CollectionIteraKind::Shaped { rank: tensor_rank, literal, matrix: false, .. } =
            self.classify_collection_itera(receiver_ty, HirIteraMode::Ex, rank)
        else {
            return None;
        };
        if rank == 0 || tensor_rank != rank {
            return None;
        }
        Some(self.emit_kernel_checked_tensor_access(
            is_set,
            lowered_receiver,
            MirType::semantic(receiver_ty),
            args,
            &coordinates,
            literal.as_deref(),
            expr_ty,
            span,
        ))
    }

    /// Emit bounds/error edges, evaluating coordinates and store arguments before branching.
    /// Requires nonempty coordinates and matching extents; missing types yield `None`.
    /// The failure returns immediately rather than rejoining the access.
    #[allow(clippy::too_many_arguments)]
    fn emit_kernel_checked_tensor_access(
        &mut self,
        is_set: bool,
        lowered_receiver: &MirOperand,
        receiver_ty: MirType,
        args: &[radix_hir::HirCallArg],
        coordinates: &[&HirExpression],
        literal: Option<&[i64]>,
        expr_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let rank = coordinates.len();
        let tensor = self.materialize_operand_place(lowered_receiver.clone(), receiver_ty, span);
        let extents = self.tensor_axis_extents(&tensor, literal, rank, span)?;
        let mut values = Vec::with_capacity(rank);
        for coordinate in coordinates {
            values.push(self.lower_expr_value(coordinate)?);
        }
        let stored = if is_set {
            Some(self.lower_call_arg_value(&args[1].expr)?)
        } else {
            None
        };
        let condition = self.tensor_in_range_condition(&values, &extents, span)?;

        let ok_block = self.fresh_block(span);
        let fail_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: ok_block, else_block: fail_block },
            span,
        );
        self.switch_to(fail_block);
        let text = if is_set {
            self.context.diagnostic_ponde_invalid_index
        } else {
            self.context.diagnostic_accipe_invalid_index
        };
        self.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(text))),
            span,
        );
        self.switch_to(ok_block);

        if self.is_device_lowering() {
            // Device accesses need linear places; tensor intrinsics use host index lists.
            let mut linear = values[0].clone();
            for (value, extent) in values.iter().zip(&extents).skip(1) {
                let scaled = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Mul, lhs: linear, rhs: extent.clone() },
                    numerus,
                    span,
                );
                linear = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: scaled, rhs: value.clone() },
                    numerus,
                    span,
                );
            }
            let mut place = tensor;
            place.projections.push(MirProjection::Index(linear));
            return Some(if let Some(value) = stored {
                let value_ty = MirType::semantic(args[1].expr.ty?);
                self.assign(place, value, value_ty, span);
                MirOperand::Constant(MirConstant::Unit)
            } else {
                let destination = self.push_temp(expr_ty, span);
                self.assign(MirPlace::temp(destination), MirOperand::Place(place), expr_ty, span);
                MirOperand::Temp(destination)
            });
        }

        let list_ty = MirType::semantic(args[0].expr.ty?);
        let items = values.into_iter().map(MirAggregateItem::Operand).collect();
        let list = self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(items), list_ty, span);
        let receiver = MirOperand::Place(tensor);
        Some(match stored {
            Some(value) => {
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![receiver, list, value],
                    expr_ty,
                    span,
                );
                MirOperand::Constant(MirConstant::Unit)
            }
            None => self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![receiver, list],
                expr_ty,
                span,
            ),
        })
    }

    /// Recognize exactly one failable tensor method call with nonempty array indices.
    /// Accept a tail expression or one expression statement, not additional work.
    /// Returns borrowed receiver/coordinates, or `None` without recording an error.
    fn kernel_default_tensor_read<'h>(
        &self,
        body: &'h HirBlock,
    ) -> Option<(&'h HirExpression, Vec<&'h HirExpression>)> {
        let call = match (body.statements.as_slice(), body.expr.as_deref()) {
            ([], Some(call)) => call,
            ([statement], None) => match &statement.kind {
                HirStatementKind::Expr(call) => call,
                _ => return None,
            },
            _ => return None,
        };
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &call.kind else {
            return None;
        };
        let method_name = self.resolve_method_name(*method)?;
        let payload = self
            .types
            .get(self.method_receiver_payload_id(receiver.ty?));
        let entry = radix_intrinsics::lookup_method_for_type(payload, method_name, args.len())?;
        if !entry.failable || args.len() != 1 || !matches!(payload, Type::Tensor(..)) {
            return None;
        }
        let HirExpressionKind::Array(items) = &args[0].expr.kind else {
            return None;
        };
        let coordinates: Vec<&HirExpression> = items
            .iter()
            .map(|item| match item {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect::<Option<_>>()?;
        (!coordinates.is_empty()).then_some((receiver.as_ref(), coordinates))
    }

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
        match &expr.kind {
            HirExpressionKind::Block(block) => self.lower_block_to_destination(block, destination, ty, expr.span),
            HirExpressionKind::Si { cond, then_block, then_catch, else_block } => {
                if then_catch.is_some() {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "expression-valued si with cape before handler value MIR lowering",
                    ));
                    return None;
                }
                self.lower_si_to_destination(cond, then_block, else_block.as_ref(), destination, ty, expr.span)
            }
            _ => {
                let value = self.lower_expr_value(expr)?;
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
            self.shader_stage,
            Some(MirKernelShaderStage::Vertex | MirKernelShaderStage::Fragment)
        ) {
            return false;
        }
        let Some(f32_id) = self
            .types
            .find_sized_numeric(Primitive::Fractus, NumericWidth::F32)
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
            .find_sized_numeric(Primitive::Fractus, NumericWidth::F32)
            .unwrap_or_else(|| self.types.primitive(Primitive::Fractus));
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
        if self.is_vacuum(ty) {
            self.visit_block(block);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        let temp = self.push_temp(ty, expr.span);
        self.lower_block_to_destination(block, MirPlace::temp(temp), ty, expr.span)?;
        Some(MirOperand::Temp(temp))
    }

    /// Lower `si` to unit or a shared result temp on surviving branch paths.
    /// `then_catch == None` means no local handler; `else_block == None` is allowed
    /// only for the statement-like `vacuum` path.
    ///
    /// # Errors
    /// Returns `None` for missing types, non-`vacuum` handlers, absent value-producing
    /// else arms, or failed nested lowering. Statement-path errors accumulate.
    pub(super) fn lower_si_expr(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCape>,
        else_block: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if self.is_vacuum(ty) {
            self.lower_si_stmt(cond, then_block, then_catch, else_block, expr.span);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        if then_catch.is_some() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "expression-valued si with cape before handler value MIR lowering",
            ));
            return None;
        }

        let temp = self.push_temp(ty, expr.span);
        self.lower_si_to_destination(cond, then_block, else_block, MirPlace::temp(temp), ty, expr.span)?;
        Some(MirOperand::Temp(temp))
    }

    /// Lower a `vacuum` while expression to unit and loop control flow.
    ///
    /// # Errors
    /// Missing types or non-`vacuum` results return `None`; errors from the loop
    /// visitor accumulate even when this returns a unit operand.
    pub(super) fn lower_dum_expr(
        &mut self,
        cond: &HirExpression,
        block: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::unsupported(expr.span, "dum expression with non-vacuum result"));
            return None;
        }

        self.lower_dum(cond, block, expr.span);
        Some(MirOperand::Constant(MirConstant::Unit))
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
        mode: HirIteraMode,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        mutable: bool,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_lane_region(expr) {
            return self.lower_lane_form_itera(coordinates, binding, name, iter, body, expr);
        }
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::unsupported(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        match mode {
            HirIteraMode::Ab => {
                if let HirExpressionKind::Intervallum { start, end, step, kind } = &iter.kind {
                    self.lower_range_itera(&RangeIteraLowering {
                        binding,
                        name,
                        mutable,
                        start,
                        end,
                        step: step.as_deref(),
                        kind: *kind,
                        body,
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
                        Type::Intervallum(element, _) => Some(*element),
                        _ => None,
                    };
                    let Some(element) = interval_element else {
                        self.errors
                            .push(MirError::unsupported(iter.span, "itera ab source before range MIR lowering"));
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
                        body,
                        span: expr.span,
                        materialized: Some((materialized, element)),
                    })?;
                }
            }
            HirIteraMode::Ex | HirIteraMode::De => {
                self.lower_array_itera(&ArrayIteraLowering {
                    mode,
                    coordinates,
                    binding,
                    name,
                    iter,
                    body,
                    span: expr.span,
                    materialized: None,
                })?;
            }
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Lower a typed tensor/matrix reduction, choosing sequential or `filum` form.
    ///
    /// Absent `body` folds source elements; a body yields terms through valued
    /// `redde`, intercepted by `stmt.rs` rather than returning from the function.
    /// Absent `group` uses one bucket; grouping requires literal result dimensions.
    /// Absent `identity` uses operator-specific initial/optional-result behavior.
    /// Sequential traversal is row-major. Device lane regions build grid reductions;
    /// ungrouped non-host-kernel `filum` sums use the declared form instead.
    ///
    /// # Errors
    /// Unsupported source/rank/device placement records errors. Missing metadata,
    /// unsupported result shapes, or failed nested lowering can return `None`.
    /// Bindings and fold state are restored on the normal completion path only.
    pub(super) fn lower_reduction_expr(
        &mut self,
        op: radix_hir::HirReductionOp,
        source: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        group: Option<&HirExpression>,
        filum: Option<&(DefId, Symbol)>,
        binding: Option<&(DefId, Symbol)>,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        // Device lane regions need reduction nodes; host kernels keep sequential folds.
        // Outside grid regions, only ungrouped sums select the declared recipe.
        if let Some(filum) = filum
            && self.is_device_lowering()
            && (group.is_none() || matches!(op, Op::Sum | Op::Count))
        {
            if self.is_lane_region(expr) {
                return self.lower_filum_reduce_expr(
                    &FilumReduceLowering {
                        op,
                        form: MirFilumForm::Grid,
                        source,
                        group,
                        coordinates,
                        filum,
                        binding,
                        body,
                        identity,
                    },
                    expr,
                );
            }
            if self.lane_region.is_some() {
                self.errors.push(MirError {
                    message: "lane kernel: nested reduce is not lowered yet (C4-8 nested)".to_owned(),
                    issue: super::lane_form::LANE_FORM_NESTED_REDUCE_ISSUE.to_owned(),
                    span: expr.span,
                    definition_span: self.lane_region.map(|region| region.span),
                });
                return None;
            }
        }
        if self.is_device_lowering() && filum.is_some() && group.is_some() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "grouped grid reduction must be the top-level lane region",
            ));
            return None;
        }
        if let Some(filum) = filum
            && op == Op::Sum
            && group.is_none()
            && !self.is_host_kernel_lowering()
        {
            return self.lower_filum_reduce_expr(
                &FilumReduceLowering {
                    op,
                    form: MirFilumForm::Declared,
                    source,
                    group: None,
                    coordinates,
                    filum,
                    binding,
                    body,
                    identity: None,
                },
                expr,
            );
        }
        let source_ty = self.types.peel_access_marker(source.ty?).1;
        let (element, shape, matrix) = match self.normalized_type(source_ty) {
            Type::Tensor(element, shape) => (*element, *shape, false),
            Type::Matrix(element, shape) => (*element, *shape, true),
            _ => {
                self.errors.push(MirError::unsupported(
                    source.span,
                    "reduction source before tensor or matrix MIR lowering",
                ));
                return None;
            }
        };
        let dimensions = i64s_from_literal_index(shape, self.types);
        let rank = match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => dims.len(),
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::Param(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Divide { .. } => 1,
            _ => {
                self.errors
                    .push(MirError::unsupported(expr.span, "reducta_source_rank_unknown"));
                return None;
            }
        };
        if group.is_none() && body.is_none() {
            let collection = match op {
                Op::Max => Some(MirCollectionOp::TensorMax),
                Op::Min => Some(MirCollectionOp::TensorMin),
                _ => None,
            };
            if let Some(collection) = collection {
                let mut args = vec![self.lower_expr_value(source)?];
                if let Some(identity) = identity {
                    args.push(self.lower_expr_value(identity)?);
                }
                return Some(self.runtime_call_value(
                    MirIntrinsic::Collection(collection),
                    args,
                    MirType::semantic(expr.ty?),
                    expr.span,
                ));
            }
        }
        let result_ty = MirType::semantic(expr.ty?);
        let term = if let Some(body) = body {
            struct TermType(Option<TypeId>);
            impl HirVisitor for TermType {
                fn visit_stmt(&mut self, stmt: &HirStatement) {
                    if let HirStatementKind::Redde(Some(value)) = &stmt.kind {
                        self.0 = value.ty;
                    }
                    radix_hir::visit::walk_stmt(self, stmt);
                }
            }
            let mut term = TermType(None);
            term.visit_block(body);
            term.0?
        } else {
            element
        };
        let term_ty = MirType::semantic(term);
        // Count/arg-extrema need the checked result width, not a default counter width.
        let mut payload = expr.ty?;
        loop {
            payload = match self.types.get(payload) {
                Type::Option(inner) | Type::Tensor(inner, _) => *inner,
                Type::Tuple(elements) if !elements.is_empty() => elements[0],
                _ => break,
            };
        }
        let result_integer = matches!(op, Op::Count | Op::ArgMax | Op::ArgMin).then_some(payload);
        let integer = MirType::semantic(
            result_integer
                .or_else(|| {
                    coordinates
                        .iter()
                        .find_map(|(id, _)| reduction_coordinate_type(body, group, *id))
                })
                .unwrap_or_else(|| self.types.primitive(Primitive::Numerus)),
        );
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let accumulator_ty = match op {
            Op::Sum | Op::Product if group.is_some() => match self.normalized_type(expr.ty?) {
                Type::Tensor(element, _) => MirType::semantic(*element),
                _ => return None,
            },
            Op::Sum | Op::Product => result_ty,
            Op::Count => integer,
            Op::All | Op::Any => boolean,
            Op::First => MirType::semantic(element),
            _ => term_ty,
        };
        let source_value = self.lower_expr_value(source)?;
        let source_place = self.materialize_operand_place(source_value, MirType::semantic(source_ty), expr.span);
        let identity = match identity {
            Some(identity) => Some(self.lower_expr_value(identity)?),
            None => None,
        };
        let group_dims: Vec<usize> = if group.is_some() {
            let Type::Tensor(_, shape) = self.normalized_type(expr.ty?) else {
                return None;
            };
            i64s_from_literal_index(*shape, self.types)?
                .into_iter()
                .map(|dim| usize::try_from(dim).ok())
                .collect::<Option<_>>()?
        } else {
            Vec::new()
        };
        let bucket_count = if group.is_some() {
            group_dims.iter().product()
        } else {
            1
        };
        let zero = match self.types.get(accumulator_ty.semantic_id()) {
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => MirConstant::Float(0.0),
            Type::Primitive(Primitive::Bivalens) => MirConstant::Bool(false),
            _ => MirConstant::Int(0),
        };
        let initial = match op {
            Op::Product => match zero {
                MirConstant::Float(_) => MirConstant::Float(1.0),
                _ => MirConstant::Int(1),
            },
            Op::All => MirConstant::Bool(true),
            _ => zero.clone(),
        };
        let mut buckets = Vec::with_capacity(bucket_count);
        for _ in 0..bucket_count {
            let accumulator = self.push_temp(accumulator_ty, expr.span);
            self.assign(
                MirPlace::temp(accumulator),
                MirOperand::Constant(initial.clone()),
                accumulator_ty,
                expr.span,
            );
            let score = self.push_temp(term_ty, expr.span);
            let score_zero = match self.types.get(term) {
                Type::Primitive(Primitive::Bivalens) => MirConstant::Bool(false),
                Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
                    MirConstant::Float(0.0)
                }
                _ => MirConstant::Int(0),
            };
            self.assign(MirPlace::temp(score), MirOperand::Constant(score_zero), term_ty, expr.span);
            let seen = self.push_temp(boolean, expr.span);
            self.assign(
                MirPlace::temp(seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                boolean,
                expr.span,
            );
            let mut winner = Vec::new();
            if matches!(op, Op::ArgMax | Op::ArgMin) {
                for _ in 0..rank {
                    let temp = self.push_temp(integer, expr.span);
                    self.assign(
                        MirPlace::temp(temp),
                        MirOperand::Constant(MirConstant::Int(0)),
                        integer,
                        expr.span,
                    );
                    winner.push(temp);
                }
            }
            buckets.push(ReductionBucket { accumulator, score, seen, coordinates: winner });
        }
        let error_tensor = if group.is_some() {
            Some(self.reduction_tensor(&buckets, result_ty, accumulator_ty, &group_dims, expr.span)?)
        } else {
            None
        };
        let mut coordinate_locals = Vec::new();
        let saved_bindings = self.bindings.clone();
        for axis in 0..rank {
            let local = self.next_local_id();
            self.locals.push(MirLocalDecl {
                id: local,
                name: coordinates.get(axis).map(|(_, name)| *name),
                ty: integer,
                mutable: true,
                span: expr.span,
            });
            if let Some((id, _)) = coordinates.get(axis) {
                self.bindings
                    .insert(*id, LocalBinding { local, ty: integer });
            }
            coordinate_locals.push(local);
        }
        let element_local = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: element_local,
            name: binding.map(|(_, name)| *name),
            ty: MirType::semantic(element),
            mutable: true,
            span: expr.span,
        });
        if let Some((id, _)) = binding {
            self.bindings
                .insert(*id, LocalBinding { local: element_local, ty: MirType::semantic(element) });
        }
        let bounds = self.tensor_axis_bounds(&source_place, dimensions.as_deref(), rank, expr.span)?;
        let fold = ReductionFoldContext {
            op,
            term_ty,
            accumulator_ty,
            buckets: buckets.clone(),
            coordinates: coordinate_locals.clone(),
            coordinate_ty: integer,
            group: group.cloned(),
            group_dims: group_dims.clone(),
            error_tensor,
            element: Some(element_local),
        };
        let previous = self.reduction_fold.replace(fold);
        let after = self.fresh_block(expr.span);
        self.lower_reduction_axis(
            &source_place,
            &bounds,
            &coordinate_locals,
            element_local,
            element,
            matrix,
            dimensions.as_deref(),
            body,
            0,
            after,
            expr.span,
        )?;
        self.switch_to(after);
        self.reduction_fold = previous;
        self.bindings = saved_bindings;
        if group.is_some() {
            if matches!(op, Op::Max | Op::Min) {
                for bucket in &buckets {
                    self.reduction_empty_identity(bucket, identity.clone()?, accumulator_ty, expr.span);
                }
            }
            return self.reduction_tensor(&buckets, result_ty, accumulator_ty, &group_dims, expr.span);
        }
        let bucket = &buckets[0];
        let result = if matches!(op, Op::ArgMax | Op::ArgMin) {
            if rank == 1 {
                MirOperand::Temp(bucket.coordinates[0])
            } else {
                let inner = match self.types.get(result_ty.semantic_id()) {
                    Type::Option(inner) => *inner,
                    _ => result_ty.semantic_id(),
                };
                self.construct_temp(
                    MirAggregateKind::Tuple,
                    MirAggregateFields::Ordered(
                        bucket
                            .coordinates
                            .iter()
                            .map(|t| MirAggregateItem::Operand(MirOperand::Temp(*t)))
                            .collect(),
                    ),
                    MirType::semantic(inner),
                    expr.span,
                )
            }
        } else {
            MirOperand::Temp(bucket.accumulator)
        };
        if matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::First) {
            if op != Op::First
                && identity.is_none()
                && dimensions
                    .as_ref()
                    .is_some_and(|d| !d.is_empty() && d.iter().all(|n| *n > 0))
            {
                return Some(result);
            }
            let destination = self.push_temp(result_ty, expr.span);
            let nonempty = self.fresh_block(expr.span);
            let empty = self.fresh_block(expr.span);
            let join = self.fresh_block(expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(bucket.seen),
                    then_block: nonempty,
                    else_block: empty,
                },
                expr.span,
            );
            self.switch_to(nonempty);
            let result = if matches!(self.types.get(result_ty.semantic_id()), Type::Option(_)) {
                self.assign_temp(MirValueKind::Option(MirOptionOp::Some(result)), result_ty, expr.span)
            } else {
                result
            };
            self.assign(MirPlace::temp(destination), result, result_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(join), expr.span);
            self.switch_to(empty);
            let empty_result = identity.unwrap_or(MirOperand::Constant(MirConstant::Nil));
            self.assign(MirPlace::temp(destination), empty_result, result_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(join), expr.span);
            self.switch_to(join);
            return Some(MirOperand::Temp(destination));
        }
        Some(result)
    }

    /// Materialize bucket accumulators in row-major order with `TensorFromFlat`.
    /// `dims` describes `result_ty`; missing element/dimension list types are errors.
    fn reduction_tensor(
        &mut self,
        buckets: &[ReductionBucket],
        result_ty: MirType,
        element_ty: MirType,
        dims: &[usize],
        span: Span,
    ) -> Option<MirOperand> {
        let flat_ty =
            MirType::semantic(self.require_array(element_ty.semantic_id(), span, "reduction tensor element list")?);
        let integer = self.types.primitive(Primitive::Numerus);
        let dimensions_ty = MirType::semantic(self.require_array(integer, span, "reduction tensor dimension list")?);
        let flat = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(
                buckets
                    .iter()
                    .map(|b| MirAggregateItem::Operand(MirOperand::Temp(b.accumulator)))
                    .collect(),
            ),
            flat_ty,
            span,
        );
        let dimensions = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(
                dims.iter()
                    .map(|dim| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(*dim as i64))))
                    .collect(),
            ),
            dimensions_ty,
            span,
        );
        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            result_ty,
            span,
        );
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![seed, flat, dimensions],
            result_ty,
            span,
        ))
    }

    /// Replace an unseen bucket's accumulator with the already-evaluated identity.
    /// The `seen` guard preserves a real extremum even when it equals the initial zero.
    fn reduction_empty_identity(&mut self, bucket: &ReductionBucket, identity: MirOperand, ty: MirType, span: Span) {
        let empty = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: MirOperand::Temp(bucket.seen), then_block: join, else_block: empty },
            span,
        );
        self.switch_to(empty);
        self.assign(MirPlace::temp(bucket.accumulator), identity, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
    }

    /// Build one row-major loop axis, ending at `continuation` when exhausted.
    /// Requires matching nonzero-rank bounds/coordinate slices and an active fold.
    /// The innermost axis reads an element, runs/folds its term, and owns break/continue.
    /// Matrices require two literal dimensions fitting `u8`; tensor reads unwrap only
    /// after loop bounds establish valid coordinates. Missing facts return `None`.
    fn lower_reduction_axis(
        &mut self,
        source: &MirPlace,
        bounds: &[MirOperand],
        coordinates: &[MirLocalId],
        element_local: MirLocalId,
        element: TypeId,
        matrix: bool,
        dimensions: Option<&[i64]>,
        body: Option<&HirBlock>,
        axis: usize,
        continuation: MirBlockId,
        span: Span,
    ) -> Option<()> {
        if axis >= coordinates.len() {
            self.errors
                .push(MirError::unsupported(span, "reducta_rank_zero_not_lowered"));
            return None;
        }
        let coordinate = coordinates[axis];
        let integer = self.locals.iter().find(|local| local.id == coordinate)?.ty;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        self.assign(
            MirPlace::local(coordinate),
            MirOperand::Constant(MirConstant::Int(0)),
            integer,
            span,
        );
        let condition_block = self.fresh_block(span);
        let body_block = self.fresh_block(span);
        let increment = self.fresh_block(span);
        let after = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition_block), span);
        self.switch_to(condition_block);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(coordinate)),
            bounds[axis].clone(),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_block, else_block: after },
            span,
        );
        self.switch_to(body_block);
        if axis + 1 < coordinates.len() {
            self.lower_reduction_axis(
                source,
                bounds,
                coordinates,
                element_local,
                element,
                matrix,
                dimensions,
                body,
                axis + 1,
                increment,
                span,
            )?;
        } else {
            let element_ty = MirType::semantic(element);
            if matrix {
                let dimensions = dimensions?;
                let columns = u8::try_from(dimensions[1]).ok()?;
                let rows = u8::try_from(dimensions[0]).ok()?;
                let offset = self.binary_temp(
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(coordinates[0])),
                    MirOperand::Constant(MirConstant::Int(i64::from(columns))),
                    integer,
                    span,
                );
                let offset = self.binary_temp(
                    MirBinOp::Add,
                    offset,
                    MirOperand::Place(MirPlace::local(coordinates[1])),
                    integer,
                    span,
                );
                let ready = self.fresh_block(span);
                let cases = (0..u16::from(rows) * u16::from(columns))
                    .map(|offset| MirSwitchCase {
                        value: MirConstant::Int(i64::from(offset)),
                        target: self.fresh_block(span),
                    })
                    .collect::<Vec<_>>();
                let blocks = cases.iter().map(|c| c.target).collect::<Vec<_>>();
                self.terminate_current(MirTerminatorKind::Switch { value: offset, cases, default: increment }, span);
                for (offset, block) in blocks.into_iter().enumerate() {
                    self.switch_to(block);
                    let mut cell = source.clone();
                    cell.projections.push(MirProjection::MatrixCell {
                        row: (offset / usize::from(columns)) as u8,
                        column: (offset % usize::from(columns)) as u8,
                    });
                    self.assign(MirPlace::local(element_local), MirOperand::Place(cell), element_ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(ready), span);
                }
                self.switch_to(ready);
            } else {
                let indices = self.reduction_indices(
                    coordinates
                        .iter()
                        .map(|c| MirOperand::Place(MirPlace::local(*c)))
                        .collect(),
                    integer.semantic_id(),
                    span,
                )?;
                let option_ty = MirType::semantic(self.types.find_equal(&Type::Option(element))?);
                let value = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![MirOperand::Place(source.clone()), indices],
                    option_ty,
                    span,
                );
                let value = self.assign_temp(
                    MirValueKind::Option(MirOptionOp::Unwrap { value, mode: MirOptionUnwrapMode::Assume }),
                    element_ty,
                    span,
                );
                self.assign(MirPlace::local(element_local), value, element_ty, span);
            }
            self.breakables.push(BreakableContext {
                perge_target: Some(increment),
                rumpe_target: after,
                rumpe_used: false,
                resource_depth: self.resource_scopes.len(),
            });
            if let Some(body) = body {
                self.visit_block(body);
            } else {
                self.fold_reduction_value(MirOperand::Place(MirPlace::local(element_local)), span);
            }
            self.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(increment), span);
        }
        self.switch_to(increment);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(coordinate)),
            MirOperand::Constant(MirConstant::Int(1)),
            integer,
            span,
        );
        self.assign(MirPlace::local(coordinate), next, integer, span);
        self.terminate_current(MirTerminatorKind::Goto(condition_block), span);
        self.switch_to(after);
        self.terminate_current(MirTerminatorKind::Goto(continuation), span);
        Some(())
    }

    /// Find the existing list type for `element` in this builder's arena.
    /// This does not intern a type: analysis must already have supplied the row.
    ///
    /// # Errors
    /// Returns `None` and appends `MirError::missing_type` at `span`, using `what`
    /// to identify the missing lowering fact instead of silently dropping the caller.
    pub fn require_array(&mut self, element: TypeId, span: Span, what: &str) -> Option<TypeId> {
        let found = self.types.find_array(element);
        if found.is_none() {
            self.errors.push(MirError::missing_type(span, what));
        }
        found
    }

    /// Construct an ordered index list using the existing list-of-`integer` type.
    fn reduction_indices(&mut self, indices: Vec<MirOperand>, integer: TypeId, span: Span) -> Option<MirOperand> {
        let ty = MirType::semantic(self.require_array(integer, span, "reduction index list")?);
        Some(self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(indices.into_iter().map(MirAggregateItem::Operand).collect()),
            ty,
            span,
        ))
    }

    /// Fold a yielded term into the active reduction; no active fold is a no-op.
    /// Grouped keys are evaluated here and select exactly one row-major bucket.
    /// Invalid keys use a tensor write to preserve runtime failure, then seal the path.
    /// Does not emit the iteration continuation; `stmt.rs` supplies that edge.
    /// Failures accumulate or return early without rolling back emitted key probes.
    pub(super) fn fold_reduction_value(&mut self, value: MirOperand, span: Span) {
        let Some(fold) = self.reduction_fold.clone() else {
            return;
        };
        if let Some(group) = &fold.group {
            // Compare keys per axis: flattening unchecked keys could alias a valid bucket.
            let mut keys = Vec::new();
            for key_expr in radix_hir::reduction_group_keys(group) {
                let Some(key) = self.lower_expr_value(key_expr) else {
                    return;
                };
                keys.push(key);
            }
            let boolean = MirType::semantic(self.types.primitive(Primitive::Bivalens));
            let join = self.fresh_block(span);
            for (index, bucket) in fold.buckets.iter().enumerate() {
                let selected = self.fresh_block(span);
                let next = self.fresh_block(span);
                let mut remainder = index;
                let mut coordinates = vec![0usize; keys.len()];
                for (axis, key_dim) in fold.group_dims.iter().enumerate().take(keys.len()).rev() {
                    coordinates[axis] = remainder % (*key_dim).max(1);
                    remainder /= (*key_dim).max(1);
                }
                let mut condition: Option<MirOperand> = None;
                for (key, coordinate) in keys.iter().zip(coordinates) {
                    let matches = self.binary_temp(
                        MirBinOp::Eq,
                        key.clone(),
                        MirOperand::Constant(MirConstant::Int(coordinate as i64)),
                        boolean,
                        span,
                    );
                    condition = Some(match condition {
                        Some(previous) => self.binary_temp(MirBinOp::And, previous, matches, boolean, span),
                        None => matches,
                    });
                }
                let Some(condition) = condition else {
                    return;
                };
                self.terminate_current(
                    MirTerminatorKind::Branch { condition, then_block: selected, else_block: next },
                    span,
                );
                self.switch_to(selected);
                self.combine_reduction_bucket(&fold, bucket, value.clone(), span);
                self.terminate_open_current(MirTerminatorKind::Goto(join), span);
                self.switch_to(next);
            }
            let Some(key_ty) = radix_hir::reduction_group_keys(group)
                .first()
                .and_then(|key| key.ty)
            else {
                return;
            };
            if let (Some(tensor), Some(indices)) =
                (fold.error_tensor.clone(), self.reduction_indices(keys, key_ty, span))
            {
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![tensor, indices, MirOperand::Constant(MirConstant::Int(0))],
                    MirType::semantic(self.types.primitive(Primitive::Vacuum)),
                    span,
                );
            }
            self.terminate_open_current(MirTerminatorKind::Unreachable, span);
            self.switch_to(join);
        } else if let Some(bucket) = fold.buckets.first() {
            self.combine_reduction_bucket(&fold, bucket, value, span);
        }
    }

    /// Update one bucket using the fold's term, accumulator, and coordinate types.
    ///
    /// Extrema retain the first tie and replace a NaN score with a numeric score.
    /// `First` stores the source element at the first true predicate, while `Count`
    /// increments for true terms. Logical folds do not skip term evaluation. The
    /// caller owns iteration continuation; this helper may add internal branch joins.
    pub(super) fn combine_reduction_bucket(
        &mut self,
        fold: &ReductionFoldContext,
        bucket: &ReductionBucket,
        value: MirOperand,
        span: Span,
    ) {
        use radix_hir::HirReductionOp as Op;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        if matches!(fold.op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin) {
            let absent = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                boolean,
                span,
            );
            let comparison = if matches!(fold.op, Op::Max | Op::ArgMax) {
                MirBinOp::Gt
            } else {
                MirBinOp::Lt
            };
            let better = self.binary_temp(comparison, value.clone(), MirOperand::Temp(bucket.score), boolean, span);
            let score_nan = self.binary_temp(
                MirBinOp::NotEq,
                MirOperand::Temp(bucket.score),
                MirOperand::Temp(bucket.score),
                boolean,
                span,
            );
            let value_number = self.binary_temp(MirBinOp::Eq, value.clone(), value.clone(), boolean, span);
            let replaces_nan = self.binary_temp(MirBinOp::And, score_nan, value_number, boolean, span);
            let better = self.binary_temp(MirBinOp::Or, better, replaces_nan, boolean, span);
            let take = self.binary_temp(MirBinOp::Or, absent, better, boolean, span);
            let selected = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: take, then_block: selected, else_block: join },
                span,
            );
            self.switch_to(selected);
            self.assign(MirPlace::temp(bucket.score), value.clone(), fold.term_ty, span);
            self.assign(MirPlace::temp(bucket.accumulator), value, fold.accumulator_ty, span);
            for (winner, coordinate) in bucket.coordinates.iter().zip(&fold.coordinates) {
                let integer = fold.coordinate_ty;
                self.assign(
                    MirPlace::temp(*winner),
                    MirOperand::Place(MirPlace::local(*coordinate)),
                    integer,
                    span,
                );
            }
            self.assign(
                MirPlace::temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(true)),
                boolean,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return;
        }
        if fold.op == Op::First {
            let unseen = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                boolean,
                span,
            );
            let take = self.binary_temp(MirBinOp::And, value, unseen, boolean, span);
            let selected = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: take, then_block: selected, else_block: join },
                span,
            );
            self.switch_to(selected);
            if let Some(element) = fold.element {
                self.assign(
                    MirPlace::temp(bucket.accumulator),
                    MirOperand::Place(MirPlace::local(element)),
                    fold.accumulator_ty,
                    span,
                );
            }
            self.assign(
                MirPlace::temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(true)),
                boolean,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return;
        }
        if fold.op == Op::Count {
            let selected = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: value, then_block: selected, else_block: join },
                span,
            );
            self.switch_to(selected);
            let next = self.new_value(
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Temp(bucket.accumulator),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                fold.accumulator_ty,
                span,
            );
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(bucket.accumulator), value: next },
                span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return;
        }
        let op = match fold.op {
            Op::Sum => MirBinOp::Add,
            Op::Product => MirBinOp::Mul,
            Op::All => MirBinOp::And,
            Op::Any => MirBinOp::Or,
            _ => return,
        };
        let next = self.new_value(
            MirValueKind::Binary { op, lhs: MirOperand::Temp(bucket.accumulator), rhs: value },
            fold.accumulator_ty,
            span,
        );
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Assign { place: MirPlace::temp(bucket.accumulator), value: next },
            span,
        });
    }

    /// Lane width recorded by declared-form distributed reduction nodes.
    const FILUM_LANE_WIDTH: u32 = 32;

    /// Construct a typed `FilumReduce` runtime node, not an executable loop here.
    ///
    /// `request` and `expr` must share analyzed types and binder identities. Grid
    /// form carries extents/identity and may reference a synthetic term function;
    /// declared form captures term statements with function-local binder metadata.
    /// The returned place materializes the node result for later consumers.
    ///
    /// # Errors
    /// Rejects `First`, unsupported source/result types, unproven grouping reads, and
    /// shared captures. Missing facts or failed term/key lowering return `None`;
    /// synthetic-function metadata may already have been appended.
    pub(super) fn lower_filum_reduce_expr(
        &mut self,
        request: &FilumReduceLowering<'_>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let FilumReduceLowering { op, form, source, group, coordinates, filum, binding, body, identity } = *request;
        let Some(reduce_op) = mir_reduce_op(op) else {
            self.errors.push(MirError {
                message: "a `thread` first reduction has no device lowering yet".to_owned(),
                issue: super::lane_form::FIRST_REDUCE_DEVICE_ISSUE.to_owned(),
                span: expr.span,
                definition_span: None,
            });
            return None;
        };
        let grid = form == MirFilumForm::Grid;
        let Some(result_ty) = expr.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "filum reduce result type"));
            return None;
        };
        let result_mir_ty = MirType::semantic(result_ty);
        let (group_payload, group_args) = match group {
            Some(group) => {
                let (group_payload, group_args) =
                    self.lower_filum_group_keys(group, source, coordinates, result_ty, expr.span)?;
                (Some(group_payload), group_args)
            }
            None => (None, Vec::new()),
        };
        match self.types.get(result_ty) {
            Type::Primitive(Primitive::Fractus | Primitive::Numerus)
            | Type::SizedNumeric(Primitive::Fractus | Primitive::Numerus, _) => {}
            Type::Primitive(Primitive::Bivalens) if grid => {}
            Type::Tensor(_, _) if grid && group.is_some() && matches!(op, Op::Sum | Op::Count) => {}
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "filum reduce before numeric scalar MIR lowering",
                ));
                return None;
            }
        }
        let Some(source_ty) = source.ty.map(|ty| self.types.peel_access_marker(ty).1) else {
            self.errors
                .push(MirError::missing_type(source.span, "filum reduce source type"));
            return None;
        };
        let element_ty = if let Type::Tensor(element, _) = self.normalized_type(source_ty) {
            *element
        } else {
            self.errors.push(MirError::unsupported(
                source.span,
                "filum reduce source before tensor MIR lowering",
            ));
            return None;
        };
        // Evaluate the source in real flow, not in disposable term-capture blocks.
        let source_operand = self.lower_expr_value(source)?;
        let source_operand = self.materialize_operand_place(source_operand, MirType::semantic(source_ty), source.span);
        let mut args = vec![MirOperand::Place(source_operand.clone())];
        if grid {
            args.extend(self.lane_form_extents(&source_operand, source_ty, coordinates.len(), source.span)?);
            if let Some(identity) = identity {
                args.push(self.lower_expr_value(identity)?);
            }
            if let Some(body) = body {
                return self.lower_filum_term_function(FilumTermFunction {
                    op: reduce_op,
                    coordinates,
                    filum,
                    binding,
                    body,
                    element_ty,
                    args,
                    group: group_payload,
                    group_args,
                    result_mir_ty,
                    expr,
                });
            }
        }

        let numerus_ty = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let mut saved_bindings: Vec<(DefId, Option<LocalBinding>)> = Vec::new();
        let mut coordinate_facts = Vec::with_capacity(coordinates.len());
        for (def_id, name) in coordinates {
            let numerus_ty =
                MirType::semantic(reduction_coordinate_type(body, None, *def_id).unwrap_or(numerus_ty.semantic_id()));
            let local = self.next_local_id();
            self.locals.push(MirLocalDecl {
                id: local,
                name: Some(*name),
                ty: numerus_ty,
                mutable: false,
                span: expr.span,
            });
            saved_bindings.push((
                *def_id,
                self.bindings
                    .insert(*def_id, LocalBinding { local, ty: numerus_ty }),
            ));
            coordinate_facts.push(MirFilumCoordinate { local, name: Some(*name) });
        }
        let binder_local = self.next_local_id();
        let binder_ty = MirType::semantic(element_ty);
        let binder_name = binding.map(|(_, name)| *name);
        self.locals.push(MirLocalDecl {
            id: binder_local,
            name: binder_name,
            ty: binder_ty,
            mutable: false,
            span: expr.span,
        });
        if let Some((def_id, _)) = binding {
            saved_bindings.push((
                *def_id,
                self.bindings
                    .insert(*def_id, LocalBinding { local: binder_local, ty: binder_ty }),
            ));
        }

        let term_mir_ty = if grid {
            match body {
                Some(body) => filum_term_type(body)?,
                None => binder_ty,
            }
        } else {
            result_mir_ty
        };
        let (term_body, term_result) = match body {
            Some(body) => {
                let term_result = self.next_local_id();
                self.locals.push(MirLocalDecl {
                    id: term_result,
                    name: None,
                    ty: term_mir_ty,
                    mutable: true,
                    span: expr.span,
                });
                (
                    self.capture_filum_term_body(body, term_result, term_mir_ty, expr.span),
                    term_result,
                )
            }
            None => (Vec::new(), binder_local),
        };
        for (def_id, binding) in saved_bindings {
            match binding {
                Some(previous) => {
                    self.bindings.insert(def_id, previous);
                }
                None => {
                    self.bindings.remove(&def_id);
                }
            }
        }

        let declaration = MirFilumReduceOp {
            op: reduce_op,
            form,
            filum_binder: Some(filum.1),
            term_binder: binder_local,
            term_binder_name: binder_name,
            coordinates: coordinate_facts,
            lane_width: if grid {
                GRID_REDUCE_WORKGROUP
            } else {
                Self::FILUM_LANE_WIDTH
            },
            term_body,
            term_captures: None,
            term_result,
            term_ty: term_mir_ty,
            group: group_payload,
        };
        args.extend(group_args);
        let call = self.runtime_call_value(MirIntrinsic::FilumReduce(declaration), args, result_mir_ty, expr.span);
        let result = self.materialize_operand_place(call, result_mir_ty, expr.span);
        Some(MirOperand::Place(result))
    }

    /// Build key-helper plans and capture/function operands in key order.
    /// Diagnose nonliteral/negative result axes, key-rank mismatch, unproven reads,
    /// or shared captures. Missing key types and failed helper lowering yield `None`.
    fn lower_filum_group_keys(
        &mut self,
        group: &HirExpression,
        source: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        result_ty: TypeId,
        span: Span,
    ) -> Option<(MirFilumGroupOp, Vec<MirOperand>)> {
        let (result_element_ty, shape) = if let Type::Tensor(element, shape) = self.normalized_type(result_ty) {
            (*element, *shape)
        } else {
            self.errors.push(MirError::unsupported(
                span,
                "grouped grid reduction result before tensor lowering",
            ));
            return None;
        };
        let Some(literal_dimensions) = i64s_from_literal_index(shape, self.types) else {
            self.errors.push(MirError::unsupported(
                span,
                "grouped grid reduction requires literal result extents",
            ));
            return None;
        };
        let Ok(dimensions) = literal_dimensions
            .into_iter()
            .map(u64::try_from)
            .collect::<Result<Vec<_>, _>>()
        else {
            self.errors.push(MirError::unsupported(
                span,
                "grouped grid reduction result extent is outside u64",
            ));
            return None;
        };
        let keys = radix_hir::reduction_group_keys(group);
        if dimensions.len() != keys.len() {
            self.errors
                .push(MirError::unsupported(span, "grouped grid reduction shape/key rank mismatch"));
            return None;
        }
        if !grouped_key_tensor_reads_are_proven(self.types, source, coordinates, group) {
            self.errors.push(MirError {
                message: "a grouped reduction key tensor read is not proven in range for every source coordinate"
                    .to_owned(),
                issue: "grouped_grid_reduction_key_index_unproven".to_owned(),
                span,
                definition_span: None,
            });
            return None;
        }
        let excluded = coordinates.iter().map(|(def_id, _)| *def_id).collect();
        let captures = self.collect_expression_captures(excluded, group);
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::unsupported(span, "grouped grid reduction key captures shared state"));
            return None;
        }
        let mut args = Vec::new();
        let mut key_plans = Vec::with_capacity(keys.len());
        for key in keys {
            let key_ty = MirType::semantic(key.ty?);
            let function = self.lower_filum_group_key_function(key, group, coordinates, &captures, key_ty, span)?;
            args.extend(
                captures
                    .iter()
                    .map(|capture| MirOperand::Place(capture.source_place.clone())),
            );
            args.push(MirOperand::Constant(MirConstant::Function(function)));
            key_plans.push(MirFilumGroupKey { captures: u32::try_from(captures.len()).ok()?, key_ty });
        }
        Some((
            MirFilumGroupOp { dimensions, result_element_ty: MirType::semantic(result_element_ty), keys: key_plans },
            args,
        ))
    }

    /// Build a private key helper with capture parameters before coordinates.
    /// Carry caller-proven tensor index IDs into its context. On success merge nested
    /// functions, environments, and device facts; on failure propagate nested errors.
    fn lower_filum_group_key_function(
        &mut self,
        key: &HirExpression,
        group: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        captures: &[MirClosureCapture],
        key_ty: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        // The helper has no lane context; carry admission-proven index IDs explicitly.
        struct ProvenReads<'a> {
            types: &'a TypeTable,
            ids: Vec<radix_hir::HirId>,
        }
        impl HirVisitor for ProvenReads<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Index(receiver, _) = &expr.kind
                    && receiver.ty.is_some_and(|ty| {
                        matches!(self.types.get(self.types.peel_access_marker(ty).1), Type::Tensor(..))
                    })
                {
                    self.ids.push(expr.id);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut reads = ProvenReads { types: self.types, ids: Vec::new() };
        reads.visit_expr(key);
        Arc::make_mut(&mut nested.context.proven_indexes).extend(reads.ids);
        for capture in captures {
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                HirParamMode::Owned,
                span,
            );
        }
        for (def_id, name) in coordinates {
            let ty = reduction_coordinate_type(None, Some(group), *def_id)
                .unwrap_or_else(|| self.types.primitive(Primitive::Numerus));
            nested.add_param(*def_id, *name, ty, HirParamMode::Owned, span);
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        nested.emit_copy_param_entries();
        let Some(value) = nested.lower_expr_value(key) else {
            self.errors.extend(nested.errors);
            return None;
        };
        nested.terminate_current(MirTerminatorKind::Return(Some(value)), span);
        let blocks = nested.finish_blocks();
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        let nested_error_count = nested.errors.len();
        self.errors.extend(nested.errors);
        if nested_error_count > 0 {
            return None;
        }
        self.synthetic_functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.params,
            locals: nested.locals,
            temps: nested.temps,
            blocks,
            return_ty: key_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        });
        self.synthetic_functions.extend(nested_synthetics);
        self.closure_environments.extend(nested_environments);
        self.device_function_metadata.extend(nested_metadata);
        self.device_function_metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity {
                    parent: self.parent_function_id,
                    ordinal: id.0 - self.parent_function_id.0,
                },
                role: MirDeviceRole::Kernel,
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: MirFunctionOrigin::SyntheticKernelClosure,
                lane_domain_local: None,
                refused_backends: Default::default(),
                tier: radix_mir::device::KernelTier::Default,
            },
        );
        Some(id)
    }

    /// Build a grid term helper with captures, coordinates, then element parameters.
    /// Reject shared captures; append capture/function operands before group operands.
    /// Register private device metadata, not an inferred source-less entry role.
    fn lower_filum_term_function(&mut self, request: FilumTermFunction<'_>) -> Option<MirOperand> {
        let FilumTermFunction {
            op,
            coordinates,
            filum,
            binding,
            body,
            element_ty,
            mut args,
            group,
            group_args,
            result_mir_ty,
            expr,
        } = request;
        let span = expr.span;
        let term_ty = filum_term_type(body)?;
        let mut excluded = FxHashSet::default();
        excluded.extend(coordinates.iter().map(|(def_id, _)| *def_id));
        excluded.extend(binding.map(|(def_id, _)| *def_id));
        let captures = self.collect_block_captures(excluded, body);
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::unsupported(span, "filum reduce term capturing a shared binding"));
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        for capture in &captures {
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                HirParamMode::Owned,
                span,
            );
        }
        let numerus = self.types.primitive(Primitive::Numerus);
        let coordinate_start = nested.params.len();
        for (def_id, name) in coordinates {
            nested.add_param(*def_id, *name, numerus, HirParamMode::Owned, span);
        }
        let coordinate_facts: Vec<MirFilumCoordinate> = coordinates
            .iter()
            .enumerate()
            .map(|(axis, (_, name))| MirFilumCoordinate {
                local: nested.params[coordinate_start + axis].local,
                name: Some(*name),
            })
            .collect();
        let binder_name = binding.map(|(_, name)| *name);
        if let Some((def_id, name)) = binding {
            nested.add_param(*def_id, *name, element_ty, HirParamMode::Owned, span);
        } else {
            let local = nested.next_local_id();
            let ty = MirType::semantic(element_ty);
            nested
                .params
                .push(MirParam { local, name: None, ty, mode: MirParamMode::Owned, span });
            nested
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
        }
        let binder_local = nested.params.last()?.local;
        let blocks = nested.lower_body(body);
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        let nested_error_count = nested.errors.len();
        self.errors.extend(nested.errors);
        if nested_error_count > 0 {
            return None;
        }
        args.extend(
            captures
                .iter()
                .map(|capture| MirOperand::Place(capture.source_place.clone())),
        );
        args.push(MirOperand::Constant(MirConstant::Function(id)));
        args.extend(group_args);
        self.synthetic_functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.params,
            locals: nested.locals,
            temps: nested.temps,
            blocks,
            return_ty: term_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        });
        self.synthetic_functions.extend(nested_synthetics);
        self.closure_environments.extend(nested_environments);
        self.device_function_metadata.extend(nested_metadata);
        self.device_function_metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity {
                    parent: self.parent_function_id,
                    ordinal: id.0 - self.parent_function_id.0,
                },
                role: MirDeviceRole::Kernel,
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: MirFunctionOrigin::SyntheticKernelClosure,
                lane_domain_local: None,
                refused_backends: Default::default(),
                tier: radix_mir::device::KernelTier::Default,
            },
        );
        let declaration = MirFilumReduceOp {
            op,
            form: MirFilumForm::Grid,
            filum_binder: Some(filum.1),
            term_binder: binder_local,
            term_binder_name: binder_name,
            coordinates: coordinate_facts,
            lane_width: GRID_REDUCE_WORKGROUP,
            term_body: Vec::new(),
            term_captures: Some(u32::try_from(captures.len()).ok()?),
            term_result: binder_local,
            term_ty,
            group,
        };
        let call = self.runtime_call_value(MirIntrinsic::FilumReduce(declaration), args, result_mir_ty, span);
        let result = self.materialize_operand_place(call, result_mir_ty, span);
        Some(MirOperand::Place(result))
    }

    /// Capture declared-form term statements; `stmt.rs` redirects `redde` to `term_result`.
    /// Only statements survive; the body must not need the discarded scratch edges.
    /// Restore the current block and discard scratch blocks, but keep storage/errors.
    /// If no scratch block terminates, record a missing-term error.
    fn capture_filum_term_body(
        &mut self,
        body: &HirBlock,
        term_result: MirLocalId,
        term_mir_ty: MirType,
        span: Span,
    ) -> Vec<MirStatement> {
        let blocks_mark = self.blocks.len();
        let saved_current = self.current;
        let capture_entry = self.fresh_block(span);
        let capture_exit = self.fresh_block(span);
        self.current = Some(capture_entry);
        self.breakables.push(BreakableContext {
            perge_target: Some(capture_exit),
            rumpe_target: capture_exit,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        let previous_capture = self
            .filum_capture
            .replace(FilumCapture { term_result, ty: term_mir_ty });
        self.visit_block(body);
        self.filum_capture = previous_capture;
        self.breakables.pop();
        if !self.blocks[blocks_mark..]
            .iter()
            .any(|block| block.terminator.is_some())
        {
            self.errors
                .push(MirError::unsupported(span, "filum reduce term body without a valued redde"));
        }
        let term_body: Vec<MirStatement> = self.blocks[blocks_mark..]
            .iter()
            .flat_map(|block| block.statements.iter().cloned())
            .collect();
        self.blocks.truncate(blocks_mark);
        self.current = saved_current;
        term_body
    }

    /// Lower matching to literal switches, variant probes, or type-test branches.
    ///
    /// Scrutinees, patterns, and variant metadata must come from the same analysis.
    /// Literal alternatives share a body; an all-wildcard switch becomes a jump to
    /// avoid an invalid empty switch. Type-test matching can use a result destination;
    /// other matches are `vacuum`-only. Coverage determines dead default edges.
    ///
    /// # Errors
    /// Returns `None` for unsupported patterns/result shapes or failed lowering.
    /// Some variant paths also return `None` when no arm reaches the join; it is not
    /// an unambiguous error signal. Arm visitor errors accumulate in the builder.
    pub(super) fn lower_discerne_expr(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirCasuArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if arms
            .iter()
            .flat_map(|arm| arm.patterns.iter())
            .any(|pattern| matches!(pattern, HirPattern::TypeTest { .. }))
        {
            let [scrutinee] = scrutinees else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "multi-subject type-test discerne before MIR lowering",
                ));
                return None;
            };
            return self.lower_type_test_discerne_expr(scrutinee, arms, expr);
        }
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors.push(MirError::unsupported(
                expr.span,
                "value-producing discerne before switch MIR lowering",
            ));
            return None;
        }
        let [scrutinee] = scrutinees else {
            return self.lower_multi_subject_discerne(scrutinees, arms, expr);
        };

        let value = self.lower_expr_value(scrutinee)?;
        let join_id = self.fresh_block(expr.span);
        let mut cases = Vec::new();
        let mut bodies = Vec::new();
        let mut default_id = join_id;
        let mut default_body = None;

        for arm in arms {
            let pattern = self.discerne_switch_arm_pattern(arm)?;
            match pattern {
                HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {
                    let scrutinee_ty = self.expr_ty(scrutinee).map(radix_mir::MirType::semantic_id);
                    let constant = self.literal_pattern_switch_constant(pattern, scrutinee_ty, arm.span)?;
                    let target = self.fresh_block(arm.span);
                    cases.push(MirSwitchCase { value: constant, target });
                    bodies.push((target, &arm.body, arm.span));
                }
                HirPattern::Or(alternatives) if is_literal_alternatives(alternatives) => {
                    let scrutinee_ty = self.expr_ty(scrutinee).map(radix_mir::MirType::semantic_id);
                    let target = self.fresh_block(arm.span);
                    for alternative in alternatives {
                        let constant = self.literal_pattern_switch_constant(alternative, scrutinee_ty, arm.span)?;
                        cases.push(MirSwitchCase { value: constant, target });
                    }
                    bodies.push((target, &arm.body, arm.span));
                }
                HirPattern::Wildcard if default_body.is_none() => {
                    default_id = self.fresh_block(arm.span);
                    default_body = Some((&arm.body, arm.span));
                }
                HirPattern::Wildcard => {
                    self.errors.push(MirError::unsupported(
                        arm.span,
                        "multiple discerne defaults before switch MIR lowering",
                    ));
                    return None;
                }
                _ => {
                    return self.lower_unit_variant_discerne(&value, scrutinee, arms, expr);
                }
            }
        }

        // Validation rejects empty switches; a wildcard-only match needs just a jump.
        if cases.is_empty() {
            let (body, span) = default_body?;
            self.terminate_current(MirTerminatorKind::Goto(default_id), expr.span);
            self.switch_to(default_id);
            self.lower_expr_value(body);
            let reaches_join = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            if reaches_join {
                self.switch_to(join_id);
            } else {
                self.seal_unreachable(join_id, expr.span);
            }
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        // A covered switch must not gain a spurious no-value return via its default.
        let default_is_dead = default_body.is_none() && self.discerne_is_total(scrutinees, arms);
        if default_is_dead {
            default_id = self.fresh_block(expr.span);
            self.seal_unreachable(default_id, expr.span);
        }

        self.terminate_current(MirTerminatorKind::Switch { value, cases, default: default_id }, expr.span);

        let mut reaches_join = default_body.is_none() && !default_is_dead;

        for (target, body, span) in bodies {
            self.switch_to(target);
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        }

        if let Some((body, span)) = default_body {
            self.switch_to(default_id);
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        }

        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Ask semantic coverage whether a no-default match has no live fallthrough.
    /// Uses the builder's enum-variant map rather than inferring coverage from CFG.
    fn discerne_is_total(&self, scrutinees: &[HirExpression], arms: &[HirCasuArm]) -> bool {
        radix_semantic::passes::exhaustive::discerne_definitely_covered(
            scrutinees,
            arms,
            self.types,
            &self.context.enum_variants,
        )
    }

    /// Probe one subject in arm order, storing block-arm results when needed.
    /// Same-type/catch-all arms end the chain; coverage can seal the final miss.
    /// The syntactic return check suppresses the destination for returning arms.
    /// Missing types or unsupported patterns/value arms yield `None`.
    fn lower_type_test_discerne_expr(
        &mut self,
        scrutinee: &HirExpression,
        arms: &[HirCasuArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let scrutinee_ty = scrutinee.ty?;
        let value = self.lower_expr_value(scrutinee)?;
        let scrutinee_place =
            self.materialize_operand_place(value.clone(), MirType::semantic(scrutinee_ty), scrutinee.span);
        let result_ty = expr.ty?;
        let all_arms_return = arms.iter().all(arm_body_returns);
        let destination = if all_arms_return || self.is_vacuum(MirType::semantic(result_ty)) {
            None
        } else {
            Some(MirPlace::temp(self.push_temp(MirType::semantic(result_ty), expr.span)))
        };
        let join_id = self.fresh_block(expr.span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let mut reaches_join = false;
        let mut has_default = false;

        for arm in arms {
            let [pattern] = arm.patterns.as_slice() else {
                self.errors.push(MirError::unsupported(
                    arm.span,
                    "multi-pattern type-test discerne arm before MIR lowering",
                ));
                return None;
            };
            let HirPattern::TypeTest { ty, binding, .. } = pattern else {
                if matches!(pattern, HirPattern::Wildcard | HirPattern::Binding(_, _)) {
                    has_default = true;
                    self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                    reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                    break;
                }
                self.errors
                    .push(MirError::unsupported(arm.span, "non-type-test pattern in type-test discerne"));
                return None;
            };

            if self.types.equals(*ty, scrutinee_ty) {
                has_default = true;
                if let Some((def_id, name)) = binding {
                    self.bind_type_test_family(*def_id, *name, &scrutinee_place, scrutinee_ty, arm.span);
                }
                self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                break;
            }

            let condition = self.runtime_call_value(
                MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: true, ty: MirType::semantic(*ty) }),
                vec![value.clone()],
                bool_ty,
                arm.span,
            );
            let then_id = self.fresh_block(arm.span);
            let else_id = self.fresh_block(arm.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                arm.span,
            );

            self.switch_to(then_id);
            if let Some((def_id, name)) = binding {
                self.bind_type_test_family(*def_id, *name, &scrutinee_place, *ty, arm.span);
            }
            self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
            self.switch_to(else_id);
        }

        if !has_default {
            // Coverage, not source order alone, determines whether the final miss is dead.
            if self.discerne_is_total(std::slice::from_ref(scrutinee), arms) {
                if let Some(current) = self.current {
                    self.seal_unreachable(current, expr.span);
                }
            } else {
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);
            }
        }
        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        destination
            .map(MirOperand::Place)
            .or(Some(MirOperand::Constant(MirConstant::Unit)))
    }

    /// Copy the matched subject into a fresh local with the arm's narrowed type.
    /// Requires the caller's successful type probe (or exact-type match) on this path.
    fn bind_type_test_family(
        &mut self,
        def_id: DefId,
        name: Symbol,
        scrutinee_place: &MirPlace,
        bound_ty: TypeId,
        span: Span,
    ) {
        let binding_ty = MirType::semantic(bound_ty);
        let local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty: binding_ty, mutable: false, span });
        self.bindings
            .insert(def_id, LocalBinding { local, ty: binding_ty });
        self.assign(
            MirPlace::local(local),
            MirOperand::Place(scrutinee_place.clone()),
            binding_ty,
            span,
        );
    }

    /// Store a value arm's block result, or lower the arm only for control effects.
    /// `destination == None` means no joined value; non-block value arms are rejected.
    fn lower_type_test_arm_body(
        &mut self,
        arm: &HirCasuArm,
        destination: Option<MirPlace>,
        result_ty: TypeId,
    ) -> Option<()> {
        if let Some(destination) = destination {
            let HirExpressionKind::Block(block) = &arm.body.kind else {
                self.errors
                    .push(MirError::unsupported(arm.span, "type-test value arm is not a block"));
                return None;
            };
            self.lower_block_to_destination(block, destination, MirType::semantic(result_ty), arm.span)?;
        } else {
            self.lower_expr_value(&arm.body)?;
        }
        Some(())
    }

    /// Probe an already-evaluated subject, binding payloads on hit edges.
    /// A wildcard ends the chain; without one, seal the last miss. Alternatives share
    /// one body. `None` means rejection or no arm surviving to the join.
    fn lower_unit_variant_discerne(
        &mut self,
        value: &MirOperand,
        scrutinee: &HirExpression,
        arms: &[HirCasuArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let scrutinee_ty = self.expr_ty(scrutinee)?;
        let scrutinee_place = self.materialize_operand_place(value.clone(), scrutinee_ty, scrutinee.span);
        let join_id = self.fresh_block(expr.span);
        let mut default_body = None;
        let mut reaches_join = false;

        for arm in arms {
            let pattern = self.discerne_switch_arm_pattern(arm)?;
            match pattern {
                HirPattern::Variant(variant, fields) => {
                    self.lower_unit_variant_arm(
                        *variant,
                        fields,
                        pattern,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Alias(_, _, inner) if let HirPattern::Variant(variant, fields) = inner.as_ref() => {
                    self.lower_unit_variant_arm(
                        *variant,
                        fields,
                        pattern,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Or(alternatives) if is_variant_alternatives(alternatives) => {
                    self.lower_variant_alternatives_arm(
                        alternatives,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Wildcard if default_body.is_none() => {
                    default_body = Some((&arm.body, arm.span));
                    break;
                }
                HirPattern::Wildcard => {
                    self.errors.push(MirError::unsupported(
                        arm.span,
                        "multiple discerne defaults before switch MIR lowering",
                    ));
                    return None;
                }
                _ => {
                    self.errors.push(MirError::unsupported(
                        arm.span,
                        "non-literal discerne pattern before switch MIR lowering",
                    ));
                    return None;
                }
            }
        }

        if let Some((body, span)) = default_body {
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        } else if let Some(current) = self.current {
            self.seal_unreachable(current, expr.span);
        }

        if reaches_join {
            self.switch_to(join_id);
            Some(MirOperand::Constant(MirConstant::Unit))
        } else {
            self.seal_unreachable(join_id, expr.span);
            None
        }
    }

    /// Evaluate subjects once; probe columns left to right and bind only after full hits.
    /// An all-wildcard arm ends the chain; coverage can seal the final miss.
    /// Arity/pattern errors or no surviving join return `None`.
    fn lower_multi_subject_discerne(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirCasuArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut subjects = Vec::with_capacity(scrutinees.len());
        for scrutinee in scrutinees {
            let ty = self.expr_ty(scrutinee)?;
            let value = self.lower_expr_value(scrutinee)?;
            let place = self.materialize_operand_place(value.clone(), ty, scrutinee.span);
            subjects.push((value, place, ty));
        }
        let join_id = self.fresh_block(expr.span);
        let mut default_body = None;
        let mut reaches_join = false;

        for arm in arms {
            if arm.patterns.len() != subjects.len() {
                self.errors.push(MirError::unsupported(
                    arm.span,
                    "multi-subject discerne arm pattern count differs from subject count",
                ));
                return None;
            }
            if arm
                .patterns
                .iter()
                .all(|pattern| matches!(pattern, HirPattern::Wildcard))
            {
                default_body = Some((&arm.body, arm.span));
                break;
            }
            let else_id = self.fresh_block(arm.span);
            let mut hits = Vec::new();
            for (pattern, (value, place, ty)) in arm.patterns.iter().zip(&subjects) {
                let variant_pattern = match pattern {
                    HirPattern::Alias(_, _, inner) => inner.as_ref(),
                    other => other,
                };
                match variant_pattern {
                    HirPattern::Wildcard => {
                        if matches!(pattern, HirPattern::Alias(..)) {
                            hits.push((pattern, place, *ty));
                        }
                    }
                    HirPattern::Variant(variant, fields) => {
                        let then_id = self.fresh_block(arm.span);
                        let condition = self.variant_probe_condition(*variant, fields, value, place, *ty, arm.span)?;
                        self.terminate_current(
                            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                            arm.span,
                        );
                        self.switch_to(then_id);
                        hits.push((pattern, place, *ty));
                    }
                    _ => {
                        self.errors.push(MirError::unsupported(
                            arm.span,
                            "non-variant pattern in multi-subject discerne before MIR lowering",
                        ));
                        return None;
                    }
                }
            }
            for (pattern, place, ty) in hits {
                if let HirPattern::Alias(alias_def, alias_name, inner) = pattern
                    && matches!(inner.as_ref(), HirPattern::Wildcard)
                {
                    let alias = self.pattern_binding_local(*alias_def, *alias_name, ty, arm.span);
                    self.assign(MirPlace::local(alias), MirOperand::Place(place.clone()), ty, arm.span);
                } else {
                    self.bind_variant_payload(pattern, place, ty, arm.span)?;
                }
            }
            self.lower_expr_value(&arm.body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
            self.switch_to(else_id);
        }

        if let Some((body, span)) = default_body {
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        } else if let Some(current) = self.current {
            if self.discerne_is_total(scrutinees, arms) {
                self.seal_unreachable(current, expr.span);
            } else {
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);
            }
        }

        if reaches_join {
            self.switch_to(join_id);
            Some(MirOperand::Constant(MirConstant::Unit))
        } else {
            self.seal_unreachable(join_id, expr.span);
            None
        }
    }

    /// Require one arm pattern, diagnosing multiple columns.
    fn discerne_switch_arm_pattern<'a>(&mut self, arm: &'a HirCasuArm) -> Option<&'a HirPattern> {
        let [pattern] = arm.patterns.as_slice() else {
            self.errors.push(MirError::unsupported(
                arm.span,
                "multi-pattern discerne arm before switch MIR lowering",
            ));
            return None;
        };
        Some(pattern)
    }

    /// Probe one variant, bind its whole pattern on a hit, and lower the arm body.
    /// `payload_pattern` retains any whole-value alias. Update `reaches_join` only
    /// for a live arm exit, and leave the current block at the miss continuation.
    fn lower_unit_variant_arm(
        &mut self,
        variant: DefId,
        fields: &[HirPattern],
        payload_pattern: &HirPattern,
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        join_id: MirBlockId,
        arm: &HirCasuArm,
        reaches_join: &mut bool,
    ) -> Option<()> {
        let then_id = self.fresh_block(arm.span);
        let else_id = self.fresh_block(arm.span);
        let condition =
            self.variant_probe_condition(variant, fields, value, scrutinee_place, scrutinee_ty, arm.span)?;
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
            arm.span,
        );

        self.switch_to(then_id);
        self.bind_variant_payload(payload_pattern, scrutinee_place, scrutinee_ty, arm.span)?;
        self.lower_expr_value(&arm.body);
        *reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);

        self.switch_to(else_id);
        Some(())
    }

    /// Probe alternatives into one body using shared locals initialized on every hit.
    /// Remove stale bindings first. Normal completion restores sharing mode and leaves
    /// the frontier at the miss continuation; analysis supplies identical binding types.
    fn lower_variant_alternatives_arm(
        &mut self,
        alternatives: &[HirPattern],
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        join_id: MirBlockId,
        arm: &HirCasuArm,
        reaches_join: &mut bool,
    ) -> Option<()> {
        let body_id = self.fresh_block(arm.span);
        let else_id = self.fresh_block(arm.span);
        let mut stale = Vec::new();
        for alternative in alternatives {
            collect_pattern_binding_defs(alternative, &mut stale);
        }
        for def_id in stale {
            self.bindings.remove(&def_id);
        }
        let previous_shared = std::mem::replace(&mut self.shared_pattern_bindings, true);
        for (index, alternative) in alternatives.iter().enumerate() {
            let variant_pattern = match alternative {
                HirPattern::Alias(_, _, inner) => inner.as_ref(),
                other => other,
            };
            let HirPattern::Variant(variant, fields) = variant_pattern else {
                self.errors.push(MirError::unsupported(
                    arm.span,
                    "variant alternative that is not a variant pattern",
                ));
                return None;
            };
            let hit_id = self.fresh_block(arm.span);
            let miss_id = if index + 1 == alternatives.len() {
                else_id
            } else {
                self.fresh_block(arm.span)
            };
            let condition =
                self.variant_probe_condition(*variant, fields, value, scrutinee_place, scrutinee_ty, arm.span)?;
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: hit_id, else_block: miss_id },
                arm.span,
            );
            self.switch_to(hit_id);
            self.bind_variant_payload(alternative, scrutinee_place, scrutinee_ty, arm.span)?;
            self.terminate_current(MirTerminatorKind::Goto(body_id), arm.span);
            self.switch_to(miss_id);
        }
        self.shared_pattern_bindings = previous_shared;

        self.switch_to(body_id);
        self.lower_expr_value(&arm.body);
        *reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);

        self.switch_to(else_id);
        Some(())
    }

    /// Compare the subject with a reconstructed variant of its own semantic type.
    /// Payload variants re-read declared fields: runtime enum equality compares payloads
    /// as well as identity, so an empty aggregate cannot stand for a populated variant.
    fn variant_probe_condition(
        &mut self,
        variant: DefId,
        fields: &[HirPattern],
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let fields = if fields.is_empty()
            && self
                .context
                .variant_fields
                .get(&variant)
                .is_none_or(Vec::is_empty)
        {
            MirAggregateFields::Ordered(Vec::new())
        } else {
            self.variant_pattern_probe_fields(variant, scrutinee_place, span)?
        };
        let variant = self.construct_temp(MirAggregateKind::EnumVariant(variant), fields, scrutinee_ty, span);
        Some(self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Eq, lhs: value.clone(), rhs: variant },
            bool_ty,
            span,
        ))
    }

    /// Build named payload operands in declared order for a variant probe.
    /// Requires variant field metadata; missing metadata records an unsupported error.
    fn variant_pattern_probe_fields(
        &mut self,
        variant: DefId,
        scrutinee: &MirPlace,
        span: Span,
    ) -> Option<MirAggregateFields> {
        let Some(field_names) = self.context.variant_fields.get(&variant).cloned() else {
            self.errors
                .push(MirError::unsupported(span, "variant payload pattern is missing field metadata"));
            return None;
        };

        Some(MirAggregateFields::Named(
            field_names
                .into_iter()
                .map(|field| {
                    let mut place = scrutinee.clone();
                    place
                        .projections
                        .push(MirProjection::VariantField { variant, field });
                    MirNamedOperand { name: field, value: MirOperand::Place(place) }
                })
                .collect(),
        ))
    }

    /// Bind a matched variant's payload, preserving outer whole-value aliases.
    /// Only variant/alias wrappers are accepted; caller must already be on a hit edge.
    fn bind_variant_payload(
        &mut self,
        pattern: &HirPattern,
        scrutinee: &MirPlace,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<()> {
        match pattern {
            HirPattern::Variant(variant, fields) => {
                self.bind_variant_fields(*variant, fields, scrutinee, scrutinee_ty, span)
            }
            HirPattern::Alias(alias_def, alias_name, inner) => {
                let alias = self.pattern_binding_local(*alias_def, *alias_name, scrutinee_ty, span);
                self.assign(MirPlace::local(alias), MirOperand::Place(scrutinee.clone()), scrutinee_ty, span);
                self.bind_variant_payload(inner, scrutinee, scrutinee_ty, span)
            }
            _ => {
                self.errors
                    .push(MirError::unsupported(span, "non-variant discerne payload binding"));
                None
            }
        }
    }

    /// Bind declared payload fields using instantiated types and positional patterns.
    /// Empty patterns bind nothing. Wildcards skip fields; bindings/aliases copy them.
    /// Missing metadata, arity mismatch, or nested destructuring records an error.
    fn bind_variant_fields(
        &mut self,
        variant: DefId,
        fields: &[HirPattern],
        scrutinee: &MirPlace,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let Some(field_names) = self.context.variant_fields.get(&variant).cloned() else {
            self.errors
                .push(MirError::unsupported(span, "variant payload pattern is missing field metadata"));
            return None;
        };
        let Some(field_tys) = self.context.variant_field_tys.get(&variant).cloned() else {
            self.errors
                .push(MirError::missing_type(span, "variant payload pattern fields"));
            return None;
        };
        if fields.is_empty() {
            return Some(());
        }
        if fields.len() != field_names.len() {
            self.errors
                .push(MirError::unsupported(span, "variant payload pattern arity mismatch"));
            return None;
        }

        for (field, subpattern) in field_names.into_iter().zip(fields) {
            let field_ty = field_tys
                .get(&field)
                .copied()
                .and_then(|ty| self.instantiate_variant_field_ty(variant, ty, scrutinee_ty, span));
            match subpattern {
                HirPattern::Binding(def_id, name) | HirPattern::Alias(def_id, name, _) => {
                    self.bind_variant_field_payload(*def_id, *name, variant, field, scrutinee, field_ty, span)?;
                }
                HirPattern::Wildcard => {}
                _ => {
                    self.errors.push(MirError::unsupported(
                        span,
                        "nested variant payload patterns before MIR lowering",
                    ));
                    return None;
                }
            }
        }
        Some(())
    }

    /// Substitute matching applied-enum type arguments into a generic field type.
    /// Returns an unchanged type for nongeneric or unmatched applications; missing
    /// parent/parameter facts or size arguments yield `None`. Existing-type
    /// instantiation errors become validation errors; no new types are interned.
    fn instantiate_variant_field_ty(
        &mut self,
        variant: DefId,
        field_ty: MirType,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<MirType> {
        if !type_contains_param(self.types, field_ty.semantic_id()) {
            return Some(field_ty);
        }
        let parent = *self.context.variant_parents.get(&variant)?;
        let params = self.context.enum_type_params.get(&parent)?;
        let Type::Applied(base, args) = self.types.get(scrutinee_ty.semantic_id()) else {
            return Some(field_ty);
        };
        if !matches!(self.types.get(*base), Type::Enum(def_id) if *def_id == parent) || params.len() != args.len() {
            return Some(field_ty);
        }
        let type_args = args
            .iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let bindings = params
            .iter()
            .copied()
            .zip(type_args.into_iter().map(MirType::semantic))
            .collect::<MirGenericBindings>();
        instantiate_existing_generic_type(self.types, field_ty, &bindings, span)
            .map_err(|error| {
                self.errors
                    .push(MirError::validation(error.span, error.message));
            })
            .ok()
    }

    /// Allocate a pattern local, or reuse it while lowering shared alternatives.
    /// The analysis must give each alternative's shared definition the same type.
    fn pattern_binding_local(&mut self, def_id: DefId, name: Symbol, ty: MirType, span: Span) -> MirLocalId {
        if self.shared_pattern_bindings
            && let Some(existing) = self.bindings.get(&def_id)
        {
            return existing.local;
        }
        let local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty, mutable: false, span });
        self.bindings.insert(def_id, LocalBinding { local, ty });
        local
    }

    /// Bind a matched payload projection; diagnose an absent field type.
    fn bind_variant_field_payload(
        &mut self,
        def_id: DefId,
        name: Symbol,
        variant: DefId,
        field: Symbol,
        scrutinee: &MirPlace,
        ty: Option<MirType>,
        span: Span,
    ) -> Option<()> {
        let Some(ty) = ty else {
            self.errors
                .push(MirError::missing_type(span, "variant payload pattern field"));
            return None;
        };
        let local = self.pattern_binding_local(def_id, name, ty, span);
        let mut place = scrutinee.clone();
        place
            .projections
            .push(MirProjection::VariantField { variant, field });
        self.assign(MirPlace::local(local), MirOperand::Place(place), ty, span);
        Some(())
    }

    /// Convert a literal/negated literal pattern using the subject's type when known.
    /// Other patterns are rejected; `None` subject type disables decimal-width selection.
    fn literal_pattern_switch_constant(
        &mut self,
        pattern: &HirPattern,
        scrutinee_ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirConstant> {
        let (HirPattern::Literal(literal) | HirPattern::NegatedLiteral(literal)) = pattern else {
            self.errors
                .push(MirError::unsupported(span, "literal alternative that is not a literal pattern"));
            return None;
        };
        let constant = self.literal_switch_constant(literal, scrutinee_ty, span)?;
        if matches!(pattern, HirPattern::NegatedLiteral(_)) {
            self.negated_switch_constant(constant, span)
        } else {
            Some(constant)
        }
    }

    /// Preserve exact integer/decimal carriers when constructing switch cases.
    /// Unsigned magnitudes above `i64` stay unsigned; decimal text uses the subject's
    /// width and interner. Unsupported literal kinds or unrepresentable decimals fail.
    fn literal_switch_constant(
        &mut self,
        literal: &HirLiteral,
        scrutinee_ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirConstant> {
        match literal {
            HirLiteral::Int(value) => match i64::try_from(*value) {
                Ok(value) => Some(MirConstant::Int(value)),
                Err(_) => Some(MirConstant::UInt(*value)),
            },
            // Decimal cases must use the same exact scaled carrier as the subject.
            HirLiteral::FloatText { text, .. } if let Some(width) = self.decimal_literal_width(scrutinee_ty) => {
                let carrier = self.context.interner.and_then(|interner| {
                    radix_codegen_shared::decimal::decimal_text_to_carrier(interner.resolve(*text), width)
                });
                let Some(carrier) = carrier else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "decimal literal pattern carrier is outside the declared width",
                    ));
                    return None;
                };
                Some(MirConstant::Int(carrier))
            }
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => Some(MirConstant::Float(*value)),
            HirLiteral::String(symbol) => Some(MirConstant::String(*symbol)),
            HirLiteral::Ascii(symbol) => Some(MirConstant::Ascii(*symbol)),
            HirLiteral::Bool(value) => Some(MirConstant::Bool(*value)),
            HirLiteral::Nil => Some(MirConstant::Nil),
            HirLiteral::BigInt(digits) => Some(super::inf_literal_constant(digits)),
            HirLiteral::Octeti(_) | HirLiteral::JsonValor(_) | HirLiteral::Regex(_, _) => {
                self.errors
                    .push(MirError::unsupported(span, "literal pattern before switch MIR lowering"));
                None
            }
        }
    }

    /// Negate a numeric case exactly, diagnosing unsupported/overflowing carriers.
    /// Unsigned magnitude subtraction admits `i64::MIN`; arbitrary integers are
    /// recanonicalized after negation rather than narrowed to a machine integer.
    fn negated_switch_constant(&mut self, constant: MirConstant, span: Span) -> Option<MirConstant> {
        let negated = match constant {
            MirConstant::Int(value) => value.checked_neg().map(MirConstant::Int),
            MirConstant::UInt(magnitude) => 0i64.checked_sub_unsigned(magnitude).map(MirConstant::Int),
            MirConstant::Float(value) => Some(MirConstant::Float(-value)),
            MirConstant::Magnus(digits) => handroll::Magnus::parse_decimal(&digits)
                .ok()
                .map(|value| super::inf_literal_constant(&(-value).to_string())),
            _ => None,
        };
        if negated.is_none() {
            self.errors.push(MirError::unsupported(
                span,
                "negated literal pattern outside the signed carrier",
            ));
        }
        negated
    }

    /// Lower statements before assigning a surviving block tail to `destination`.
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
            self.errors.push(MirError::unsupported(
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
            self.errors.push(MirError::unsupported(
                block.span,
                "expression-valued block without a tail expression",
            ));
            return None;
        };

        self.lower_expr_to_destination(expr, destination, ty)
    }

    /// Lower a conditional for effects, with an optional then-handler and else block.
    /// Without an else, the false edge reaches the join. Only live arm exits join;
    /// when both arms terminate, the join is sealed. Condition/visitor failures are
    /// recorded in builder state; this helper has no separate success result.
    pub(super) fn lower_si_stmt(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCape>,
        else_block: Option<&HirBlock>,
        span: Span,
    ) {
        if let Some(catch) = then_catch {
            self.lower_handled_si_stmt(cond, then_block, catch, else_block, span);
            return;
        }

        let Some(condition) = self.lower_expr_value(cond) else {
            return;
        };

        let then_id = self.fresh_block(then_block.span);
        let (else_id, join_id) = if let Some(block) = else_block {
            let else_id = self.fresh_block(block.span);
            let join_id = self.fresh_block(span);
            (else_id, join_id)
        } else {
            let join_id = self.fresh_block(span);
            (join_id, join_id)
        };

        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
            span,
        );

        self.switch_to(then_id);
        self.visit_block(then_block);
        let then_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        let else_reaches = if let Some(block) = else_block {
            self.switch_to(else_id);
            self.visit_block(block);
            self.terminate_open_current(MirTerminatorKind::Goto(join_id), span)
        } else {
            true
        };

        if then_reaches || else_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
    }

    /// Handle errors from the condition and then arm, but not the else/catch arms.
    /// The false edge closes its device region separately; catch entry releases
    /// then-scope resources before reading the payload. Missing binding types or
    /// condition failures accumulate errors rather than returning a value.
    fn lower_handled_si_stmt(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        catch: &HirCape,
        else_block: Option<&HirBlock>,
        span: Span,
    ) {
        let Some(error_ty) = catch.binding_ty.map(MirType::semantic) else {
            self.errors
                .push(MirError::missing_type(catch.span, "cape handler binding"));
            return;
        };

        let then_id = self.fresh_block(then_block.span);
        let (else_id, join_id) = if let Some(block) = else_block {
            let else_id = self.fresh_block(block.span);
            let join_id = self.fresh_block(span);
            (else_id, join_id)
        } else {
            let join_id = self.fresh_block(span);
            (join_id, join_id)
        };
        let handler_id = self.fresh_block(catch.body.span);

        let handler_local = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: handler_local,
            name: Some(catch.binding_name),
            ty: error_ty,
            mutable: false,
            span: catch.span,
        });
        self.bindings
            .insert(catch.binding_def_id, LocalBinding { local: handler_local, ty: error_ty });

        self.capture_depth += 1;
        let resource_depth = self.resource_scope_depth();
        self.handlers.push(HandlerContext {
            error_place: MirPlace::local(handler_local),
            error_ty,
            error_block: handler_id,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: self.capture_depth,
        });
        self.open_device_block(false, handler_id, MirPlace::local(handler_local), span);
        let Some(condition) = self.lower_expr_value(cond) else {
            self.handlers.pop();
            self.close_device_block(span);
            self.seal_unreachable(handler_id, catch.span);
            self.switch_to(join_id);
            return;
        };

        // The false edge leaves the device region without executing the then arm.
        let else_edge = if self.context.fault_delivery {
            self.fresh_block(span)
        } else {
            else_id
        };
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_edge },
            span,
        );
        if else_edge != else_id {
            self.switch_to(else_edge);
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: false }, Vec::new(), span);
            self.terminate_current(MirTerminatorKind::Goto(else_id), span);
        }

        self.switch_to(then_id);
        self.visit_block(then_block);
        let handler = self.handlers.pop();
        self.close_device_block(span);
        let then_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        self.switch_to(handler_id);
        self.emit_device_handler_exit(catch.span);
        if let Some(handler) = handler.as_ref() {
            // Release then-scope resources before catch payload access.
            self.release_handler_resources(handler, resource_depth, catch.span);
        }
        self.visit_block(&catch.body);
        let handler_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), catch.span);

        let else_reaches = if let Some(block) = else_block {
            self.switch_to(else_id);
            self.visit_block(block);
            self.terminate_open_current(MirTerminatorKind::Goto(join_id), span)
        } else {
            true
        };

        if then_reaches || handler_reaches || else_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
    }

    /// Join conditional values through caller-provided storage of type `ty`.
    /// Tensor/register masks delegate to select lowering rather than scalar branches.
    /// Only surviving arms store; divergence does not initialize the destination.
    ///
    /// # Errors
    /// Missing `else_block` is rejected, never treated as an implicit value.
    /// Condition, select, or arm failures return `None` with partial mutation retained.
    pub(super) fn lower_si_to_destination(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: Option<&HirBlock>,
        destination: MirPlace,
        ty: MirType,
        span: Span,
    ) -> Option<()> {
        let Some(else_block) = else_block else {
            self.errors
                .push(MirError::unsupported(span, "expression-valued si without secus destination"));
            return None;
        };

        if self.is_tensor_select(cond) {
            return self.lower_tensor_select(cond, then_block, else_block, destination, ty, span);
        }
        if self.is_register_select(cond) {
            return self.lower_register_select(cond, (then_block, else_block), destination, ty, span);
        }
        let condition = self.lower_expr_value(cond)?;
        let then_id = self.fresh_block(then_block.span);
        let else_id = self.fresh_block(else_block.span);
        let join_id = self.fresh_block(span);

        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
            span,
        );

        self.switch_to(then_id);
        self.lower_block_to_destination(then_block, destination.clone(), ty, then_block.span)?;
        let then_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        self.switch_to(else_id);
        self.lower_block_to_destination(else_block, destination, ty, else_block.span)?;
        let else_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        if then_reaches || else_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }

        Some(())
    }

    /// Lower an unconditional or normalized post-test loop and return unit.
    /// `fac_dum_parts` selects the post-test form: continue goes to its test; otherwise
    /// continue returns to the body. Break exits the loop. Literal-true post-tests
    /// without user breaks seal the exit rather than acquiring an implicit return.
    ///
    /// # Errors
    /// Missing expression types or non-`vacuum` results return `None`; body errors
    /// accumulate even when unit is returned.
    pub(super) fn lower_loop_expr(&mut self, block: &HirBlock, expr: &HirExpression) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::unsupported(expr.span, "loop expression with non-vacuum result"));
            return None;
        }

        let body_id = self.fresh_block(block.span);
        let after_id = self.fresh_block(expr.span);

        self.terminate_current(MirTerminatorKind::Goto(body_id), expr.span);
        self.switch_to(body_id);
        let Some((body, test, cond)) = block.fac_dum_parts() else {
            self.breakables.push(BreakableContext {
                perge_target: Some(body_id),
                rumpe_target: after_id,
                rumpe_used: false,
                resource_depth: self.resource_scopes.len(),
            });
            self.visit_block(block);
            self.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(body_id), expr.span);
            self.switch_to(after_id);
            return Some(MirOperand::Constant(MirConstant::Unit));
        };

        let test_id = self.fresh_block(test.span);
        self.breakables.push(BreakableContext {
            perge_target: Some(test_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        for stmt in body {
            if !self.current_is_open() {
                break;
            }
            self.visit_stmt(stmt);
        }
        // Snapshot user breaks before lowering the synthesized test break.
        let body_rumpe_used = self
            .breakables
            .last()
            .is_some_and(|context| context.rumpe_used);
        self.terminate_open_current(MirTerminatorKind::Goto(test_id), test.span);
        self.switch_to(test_id);
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_loop_marker)
            && self.context.fault_delivery
        {
            // Deferred loop faults synchronize at the back edge.
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Deliver { sync: true }, Vec::new(), test.span);
        }
        self.visit_stmt(test);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(body_id), expr.span);
        if hir_cond_is_literal_true(cond) && !body_rumpe_used {
            self.seal_unreachable(after_id, expr.span);
        } else {
            self.switch_to(after_id);
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Build a pre-test loop: continue retests the condition and break exits.
    /// The condition must lower to a boolean operand. A literal-true condition with
    /// no break seals the exit; its structural branch edge remains. Lowering errors
    /// accumulate; a failed condition seals its block and selects the after block.
    pub(super) fn lower_dum(&mut self, cond: &HirExpression, body: &HirBlock, span: Span) {
        let cond_id = self.fresh_block(cond.span);
        let body_id = self.fresh_block(body.span);
        let after_id = self.fresh_block(span);

        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.switch_to(cond_id);
        let Some(condition) = self.lower_expr_value(cond) else {
            self.seal_unreachable(cond_id, cond.span);
            self.switch_to(after_id);
            return;
        };
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: after_id },
            cond.span,
        );

        self.breakables.push(BreakableContext {
            perge_target: Some(cond_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.switch_to(body_id);
        self.visit_block(body);
        let loop_rumpe_used = self.breakables.pop().is_some_and(|ctx| ctx.rumpe_used);
        self.terminate_open_current(MirTerminatorKind::Goto(cond_id), span);

        // Keep the structural false edge, but exclude implicit returns from the dead exit.
        if hir_cond_is_literal_true(cond) && !loop_rumpe_used {
            self.seal_unreachable(after_id, span);
        } else {
            self.switch_to(after_id);
        }
    }

    /// Evaluate start/end/step once and build a sign-split numeric range walk.
    /// Use the body's binder type if found, otherwise infer the counter carrier from
    /// bounds. Mutable binders copy the counter; continue increments, break exits.
    /// Failed bound/step lowering stops before constructing the loop body.
    fn lower_range_itera(&mut self, range: &RangeIteraLowering<'_>) -> Option<()> {
        let index_ty = coordinate_type(range.body, range.binding).map_or_else(
            || self.range_index_ty(&[Some(range.start), Some(range.end), range.step]),
            MirType::semantic,
        );
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));

        let index = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: index,
            name: (!range.mutable).then_some(range.name),
            ty: index_ty,
            mutable: true,
            span: range.span,
        });
        let binder = self.range_binder_local(index, range.mutable, range.name, index_ty, range.span);
        self.bindings
            .insert(range.binding, LocalBinding { local: binder, ty: index_ty });

        let end_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: end_local, name: None, ty: index_ty, mutable: false, span: range.span });
        let step_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: step_local, name: None, ty: index_ty, mutable: false, span: range.span });

        self.lower_expr_to_destination(range.start, MirPlace::local(index), index_ty)?;
        self.lower_expr_to_destination(range.end, MirPlace::local(end_local), index_ty)?;
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(range.span);
        // The increment guard's loop-invariant parts (the stride's sign and
        // the carrier brink) are computed once, before the walk, wherever the
        // guard applies: the stride settling falls into a guard setup block
        // rather than the walk's condition block, and the guard on every
        // back edge only reads the hoisted parts.
        let carrier_edges = self.range_carrier_edges(index_ty);
        let guard_setup_id = carrier_edges.map(|_| self.fresh_block(range.span));
        let stride_settling_exit = guard_setup_id.unwrap_or(cond_id);
        match range.step {
            Some(step) => {
                self.lower_expr_to_destination(step, MirPlace::local(step_local), index_ty)?;
                if !self.current_is_open() {
                    return None;
                }
                self.lower_range_stride(
                    index,
                    end_local,
                    step_local,
                    stride_settling_exit,
                    bivalens,
                    index_ty,
                    range.span,
                );
            }
            None => {
                self.lower_default_range_step(
                    index,
                    end_local,
                    step_local,
                    stride_settling_exit,
                    bivalens,
                    index_ty,
                    range.span,
                );
            }
        }
        let guard = match (carrier_edges, guard_setup_id) {
            (Some((carrier_min, carrier_max)), Some(setup_id)) => {
                self.switch_to(setup_id);
                Some(self.lower_range_guard_parts(
                    step_local,
                    carrier_min,
                    carrier_max,
                    cond_id,
                    bivalens,
                    index_ty,
                    range.span,
                ))
            }
            _ => None,
        };

        let positive_check_id = self.fresh_block(range.span);
        let negative_or_zero_id = self.fresh_block(range.span);
        let negative_check_id = self.fresh_block(range.span);
        let body_id = self.fresh_block(range.body.span);
        let increment_id = self.fresh_block(range.span);
        let after_id = self.fresh_block(range.span);

        self.switch_to(cond_id);
        let step_is_positive = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(step_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_positive,
                then_block: positive_check_id,
                else_block: negative_or_zero_id,
            },
            range.span,
        );

        self.switch_to(positive_check_id);
        let positive_op = match range.kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let positive_continues = self.binary_temp(
            positive_op,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(end_local)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: positive_continues, then_block: body_id, else_block: after_id },
            range.span,
        );

        self.switch_to(negative_or_zero_id);
        let step_is_negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(step_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_negative,
                then_block: negative_check_id,
                else_block: after_id,
            },
            range.span,
        );

        self.switch_to(negative_check_id);
        let negative_op = match range.kind {
            HirRangeKind::Exclusive => MirBinOp::Gt,
            HirRangeKind::Inclusive => MirBinOp::GtEq,
        };
        let negative_continues = self.binary_temp(
            negative_op,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(end_local)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: negative_continues, then_block: body_id, else_block: after_id },
            range.span,
        );

        self.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.switch_to(body_id);
        self.copy_range_binder(binder, index, index_ty, range.span);
        self.visit_block(range.body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), range.span);

        self.switch_to(increment_id);
        self.lower_guarded_range_increment(
            index,
            step_local,
            guard.as_ref(),
            cond_id,
            after_id,
            bivalens,
            index_ty,
            range.span,
        );

        self.switch_to(after_id);
        Some(())
    }

    /// Lower a nonempty Cartesian range product, first range outermost.
    ///
    /// Evaluate each range's bounds/step once in source order before nesting loops.
    /// Analysis must keep extents outside binder scope. Each axis retains its own
    /// inclusion and signed stride; this is not a zip. Continue increments the
    /// innermost axis; break leaves that axis for its enclosing increment.
    ///
    /// # Errors
    /// Returns `None` for non-`vacuum` results, empty/mismatched range/binder lists,
    /// non-range members, missing types, or failed bound/body lowering; else unit.
    pub(super) fn lower_itera_range_expr(
        &mut self,
        ranges: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        mutable: bool,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::unsupported(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        if ranges.len() != bindings.len() || ranges.is_empty() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "itera range product with unequal range and binder counts",
            ));
            return None;
        }
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let span = expr.span;

        let mut members = Vec::with_capacity(ranges.len());
        for range in ranges {
            let HirExpressionKind::Intervallum { start, end, step, kind } = &range.kind else {
                self.errors.push(MirError::unsupported(
                    range.span,
                    "itera range product member before range MIR lowering",
                ));
                return None;
            };
            members.push((start, end, step.as_deref(), *kind));
        }

        // Allocate extent-chain exits before filling the nested walk.
        let axis_count = members.len();
        let nest_entry = self.fresh_block(span);
        let mut extent_entries = Vec::with_capacity(axis_count);
        for _ in 0..axis_count {
            extent_entries.push(self.fresh_block(span));
        }

        let mut axes = Vec::with_capacity(axis_count);
        for (position, ((start, end, step, kind), (binding, name))) in members.iter().zip(bindings).enumerate() {
            let index_ty = coordinate_type(body, *binding)
                .map_or_else(|| self.range_index_ty(&[Some(*start), Some(*end), *step]), MirType::semantic);
            let index = self.next_local_id();
            self.locals.push(MirLocalDecl {
                id: index,
                name: (!mutable).then_some(*name),
                ty: index_ty,
                mutable: true,
                span,
            });
            let binder = self.range_binder_local(index, mutable, *name, index_ty, span);
            self.bindings
                .insert(*binding, LocalBinding { local: binder, ty: index_ty });
            // Reset from saved extents on each pass; never re-evaluate bound expressions.
            let start_local = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: start_local, name: None, ty: index_ty, mutable: false, span });
            let bound = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: bound, name: None, ty: index_ty, mutable: false, span });
            let step_local = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: step_local, name: None, ty: index_ty, mutable: false, span });

            if position > 0 {
                self.switch_to(extent_entries[position]);
            }
            self.lower_expr_to_destination(start, MirPlace::local(start_local), index_ty)?;
            self.lower_expr_to_destination(end, MirPlace::local(bound), index_ty)?;
            if !self.current_is_open() {
                return None;
            }
            let exit = if position + 1 < axis_count {
                extent_entries[position + 1]
            } else {
                nest_entry
            };
            // The axis's increment-guard parts are hoisted once with its
            // extents (the stride settles here, before the nested walk),
            // wherever the guard applies; the guard on every back edge only
            // reads them.
            let carrier_edges = self.range_carrier_edges(index_ty);
            let guard_setup_id = carrier_edges.map(|_| self.fresh_block(span));
            let stride_settling_exit = guard_setup_id.unwrap_or(exit);
            match step {
                Some(step) => {
                    self.lower_expr_to_destination(step, MirPlace::local(step_local), index_ty)?;
                    if !self.current_is_open() {
                        return None;
                    }
                    self.lower_range_stride(
                        start_local,
                        bound,
                        step_local,
                        stride_settling_exit,
                        bivalens,
                        index_ty,
                        span,
                    );
                }
                None => self.lower_default_range_step(
                    start_local,
                    bound,
                    step_local,
                    stride_settling_exit,
                    bivalens,
                    index_ty,
                    span,
                ),
            }
            let guard = match (carrier_edges, guard_setup_id) {
                (Some((carrier_min, carrier_max)), Some(setup_id)) => {
                    self.switch_to(setup_id);
                    Some(self.lower_range_guard_parts(
                        step_local,
                        carrier_min,
                        carrier_max,
                        exit,
                        bivalens,
                        index_ty,
                        span,
                    ))
                }
                _ => None,
            };
            axes.push(RangeProductAxis {
                index,
                binder,
                start: start_local,
                bound,
                step: step_local,
                guard,
                kind: *kind,
                index_ty,
            });
        }

        let after_id = self.fresh_block(span);
        self.lower_range_product_level(&axes, body, 0, nest_entry, after_id, span)?;
        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Build axis `level`, resetting its counter from its saved start on each entry.
    /// Requires `level < axes.len()`. Sign-split comparisons preserve range inclusion;
    /// exhaustion jumps to `continuation` (the outer increment or overall exit).
    fn lower_range_product_level(
        &mut self,
        axes: &[RangeProductAxis],
        body: &HirBlock,
        level: usize,
        entry: MirBlockId,
        continuation: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let range_axis = &axes[level];
        let innermost = level + 1 == axes.len();
        let numerus = range_axis.index_ty;
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));

        let cond_id = self.fresh_block(span);
        let positive_check_id = self.fresh_block(span);
        let negative_or_zero_id = self.fresh_block(span);
        let negative_check_id = self.fresh_block(span);
        let then_target = if innermost {
            self.fresh_block(body.span)
        } else {
            self.fresh_block(span)
        };
        let increment_id = self.fresh_block(span);
        let loop_after_id = self.fresh_block(span);

        self.switch_to(entry);
        self.assign(
            MirPlace::local(range_axis.index),
            MirOperand::Place(MirPlace::local(range_axis.start)),
            numerus,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.switch_to(cond_id);
        let step_is_positive = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(range_axis.step)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_positive,
                then_block: positive_check_id,
                else_block: negative_or_zero_id,
            },
            span,
        );

        self.switch_to(positive_check_id);
        let positive_op = match range_axis.kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let positive_continues = self.binary_temp(
            positive_op,
            MirOperand::Place(MirPlace::local(range_axis.index)),
            MirOperand::Place(MirPlace::local(range_axis.bound)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: positive_continues,
                then_block: then_target,
                else_block: loop_after_id,
            },
            span,
        );

        self.switch_to(negative_or_zero_id);
        let step_is_negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(range_axis.step)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_negative,
                then_block: negative_check_id,
                else_block: loop_after_id,
            },
            span,
        );

        self.switch_to(negative_check_id);
        let negative_op = match range_axis.kind {
            HirRangeKind::Exclusive => MirBinOp::Gt,
            HirRangeKind::Inclusive => MirBinOp::GtEq,
        };
        let negative_continues = self.binary_temp(
            negative_op,
            MirOperand::Place(MirPlace::local(range_axis.index)),
            MirOperand::Place(MirPlace::local(range_axis.bound)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: negative_continues,
                then_block: then_target,
                else_block: loop_after_id,
            },
            span,
        );

        self.switch_to(then_target);
        self.copy_range_binder(range_axis.binder, range_axis.index, numerus, span);
        if innermost {
            self.breakables.push(BreakableContext {
                perge_target: Some(increment_id),
                rumpe_target: loop_after_id,
                rumpe_used: false,
                resource_depth: self.resource_scopes.len(),
            });
            self.visit_block(body);
            self.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);
        } else {
            let next_entry = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(next_entry), span);
            self.lower_range_product_level(axes, body, level + 1, next_entry, increment_id, span)?;
        }

        self.switch_to(increment_id);
        self.lower_guarded_range_increment(
            range_axis.index,
            range_axis.step,
            range_axis.guard.as_ref(),
            cond_id,
            loop_after_id,
            bivalens,
            numerus,
            span,
        );

        self.switch_to(loop_after_id);
        self.terminate_open_current(MirTerminatorKind::Goto(continuation), span);
        Some(())
    }

    /// Mark a direct `ex` cursor producer as stepped instead of drained up front.
    /// Only the open block's last `CursorStream` writing the operand temp qualifies.
    /// Retype its result/temp to the existing element-list type. Return the generator
    /// callee if marked, or `None` without a diagnostic if the shape/type is absent.
    fn mark_stepped_cursor_stream(
        &mut self,
        collection: &MirOperand,
        kind: &CollectionIteraKind,
        mode: HirIteraMode,
    ) -> Option<DefId> {
        let element = match kind {
            CollectionIteraKind::Array(element)
            | CollectionIteraKind::Cursor(element)
            | CollectionIteraKind::AsyncCursor(element) => *element,
            _ => return None,
        };
        let (HirIteraMode::Ex, MirOperand::Temp(temp), Some(current)) = (mode, collection, self.current) else {
            return None;
        };
        let array = self.types.find_array(element)?;
        let array_ty = MirType::semantic(array);
        let Some(MirStatement {
            kind:
                MirStatementKind::RuntimeCall {
                    destination: Some(destination),
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::CursorStream(stream), return_ty, .. },
                },
            ..
        }) = self.block_mut(current).statements.last_mut()
        else {
            return None;
        };
        if *destination != MirPlace::temp(*temp) {
            return None;
        }
        let callee = stream.callee;
        stream.stepped = true;
        *return_ty = array_ty;
        self.temps[temp.0 as usize].ty = array_ty;
        Some(callee)
    }

    /// Recognize cursor elements whose struct identity matches the content-frame type.
    /// These walks refresh length at each condition because frames may arrive on demand.
    fn is_frame_cursor_walk(&self, kind: &CollectionIteraKind) -> bool {
        let (CollectionIteraKind::Cursor(element) | CollectionIteraKind::AsyncCursor(element)) = kind else {
            return false;
        };
        let frame = match self.normalized_type(*element) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Applied(base, _) => match self.normalized_type(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        };
        frame.is_some() && frame == self.context.scrinium_def
    }

    /// Select a collection walk from its analyzed type, mode, and coordinate count.
    ///
    /// Peels reference markers recursively. Tensor rank must be known; coordinates
    /// must match it, or be absent for rank one. Matrices need two literal `u8` axes.
    /// Small bounded lists/buffers may split by length; maps/sets use snapshots,
    /// cursors use their dedicated path. Does not allocate or diagnose: `Unsupported`
    /// means this type/mode/coordinate combination has no represented route here.
    pub(super) fn classify_collection_itera(
        &self,
        ty: TypeId,
        mode: HirIteraMode,
        coordinate_count: usize,
    ) -> CollectionIteraKind {
        let has_coordinates = coordinate_count > 0;
        let normalized = self.normalized_type(ty);
        match normalized {
            Type::Tensor(elem, shape) => {
                let literal = i64s_from_literal_index(*shape, self.types);
                let rank = literal
                    .as_ref()
                    .map(Vec::len)
                    .or_else(|| self.tensor_shape_rank(*shape));
                match rank {
                    Some(rank) if matches!(mode, HirIteraMode::Ex) && has_coordinates && rank == coordinate_count => {
                        CollectionIteraKind::Shaped { element: *elem, rank, literal, matrix: false }
                    }
                    Some(1) if matches!(mode, HirIteraMode::Ex) && !has_coordinates => {
                        CollectionIteraKind::Tensor(*elem, literal.and_then(|dims| dims.first().copied()))
                    }
                    _ => CollectionIteraKind::Unsupported,
                }
            }
            Type::Matrix(elem, shape) => {
                let dimensions = i64s_from_literal_index(*shape, self.types);
                let literal_matrix = dimensions
                    .as_ref()
                    .is_some_and(|dims| dims.len() == 2 && dims.iter().all(|dim| u8::try_from(*dim).is_ok()));
                if matches!(mode, HirIteraMode::Ex) && has_coordinates && coordinate_count == 2 && literal_matrix {
                    CollectionIteraKind::Shaped { element: *elem, rank: 2, literal: dimensions, matrix: true }
                } else {
                    CollectionIteraKind::Unsupported
                }
            }
            // Index iteration needs no split. Value splits cost N(N+1)/2 lanes; cap them
            // at ten and fall back to runtime loops for larger or unknown list capacities.
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. }
                if matches!(mode, HirIteraMode::De) =>
            {
                CollectionIteraKind::Array(*element)
            }
            Type::BoundedArray { element, capacity } => {
                let literal_n = if matches!(mode, HirIteraMode::Ex) {
                    i64s_from_literal_index(*capacity, self.types).and_then(|dims| dims.first().copied())
                } else {
                    None
                };
                match literal_n {
                    Some(n) if (0..=10).contains(&n) => CollectionIteraKind::BoundedArray(*element, n),
                    Some(_) => CollectionIteraKind::Array(*element),
                    None if matches!(mode, HirIteraMode::Ex) => CollectionIteraKind::Array(*element),
                    None => CollectionIteraKind::Unsupported,
                }
            }
            Type::BoundedOcteti { capacity } | Type::BoundedAscii { capacity } | Type::BoundedTextus { capacity } => {
                let literal_n = if matches!(mode, HirIteraMode::Ex) {
                    i64s_from_literal_index(*capacity, self.types)
                        .and_then(|dims| dims.first().copied())
                        .filter(|n| (0..=10).contains(n))
                } else {
                    None
                };
                match literal_n {
                    Some(n) => match self.scalar_buffer_element(normalized) {
                        Some(element) => CollectionIteraKind::BoundedArray(element, n),
                        None => CollectionIteraKind::Unsupported,
                    },
                    None => CollectionIteraKind::Unsupported,
                }
            }
            Type::Array(item) | Type::RangedArray { element: item, .. } => CollectionIteraKind::Array(*item),
            // Keep bytes opaque rather than inventing a list carrier.
            Type::Primitive(Primitive::Octeti) if matches!(mode, HirIteraMode::Ex) => {
                match self.scalar_buffer_element(normalized) {
                    Some(element) => CollectionIteraKind::Bytes(element),
                    None => CollectionIteraKind::Unsupported,
                }
            }
            Type::Primitive(Primitive::Textus | Primitive::Ascii) if matches!(mode, HirIteraMode::Ex) => {
                CollectionIteraKind::Text(self.types.primitive(Primitive::Littera))
            }
            // Queue/stack walks expose values only; no index iteration is invented here.
            Type::Queue(item) | Type::BoundedQueue { element: item, .. } if matches!(mode, HirIteraMode::Ex) => {
                CollectionIteraKind::Queue(*item)
            }
            Type::Stack(item) | Type::BoundedStack { element: item, .. } if matches!(mode, HirIteraMode::Ex) => {
                CollectionIteraKind::Stack(*item)
            }
            Type::Map(key, value) | Type::Ledger(key, value) if matches!(mode, HirIteraMode::Ex) && has_coordinates => {
                CollectionIteraKind::MapEntries { key: *key, value: *value }
            }
            Type::Set(element) if matches!(mode, HirIteraMode::Ex) => CollectionIteraKind::SetElements(*element),
            Type::Map(key, _) | Type::Ledger(key, _) if matches!(mode, HirIteraMode::De) => {
                CollectionIteraKind::MapKeys(*key)
            }
            Type::Map(_, value) | Type::Ledger(_, value) if matches!(mode, HirIteraMode::Ex) => {
                CollectionIteraKind::MapValues(*value)
            }
            Type::Ref(_, inner) => self.classify_collection_itera(*inner, mode, coordinate_count),
            Type::Cursor(value) if matches!(mode, HirIteraMode::Ex) => CollectionIteraKind::Cursor(*value),
            Type::AsyncCursor(value, _) if matches!(mode, HirIteraMode::Ex) => CollectionIteraKind::AsyncCursor(*value),
            _ => CollectionIteraKind::Unsupported,
        }
    }

    /// Read a rank without requiring literal extents; a bare size parameter is unknown.
    /// A tuple gives its arity, while scalar literal/runtime/affine/divided axes give one.
    fn tensor_shape_rank(&self, shape: IndexId) -> Option<usize> {
        match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => Some(dims.len()),
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Divide { .. } => Some(1),
            _ => None,
        }
    }

    /// Produce tensor bounds, folding a literal shape or reading `TensorShape` once.
    ///
    /// A literal slice is returned in full: callers must ensure its length is `rank`.
    /// Without literals, reads/unwraps the first `rank` shape entries using existing
    /// list and option types. Rank zero yields no dynamic bounds.
    ///
    /// # Errors
    /// Missing dynamic shape list/option rows record a missing-type error and return
    /// `None`. Shape rank and the validity of assumed unwraps remain caller obligations.
    pub(super) fn tensor_axis_bounds(
        &mut self,
        tensor: &MirPlace,
        literal: Option<&[i64]>,
        rank: usize,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        if let Some(dimensions) = literal {
            return Some(
                dimensions
                    .iter()
                    .map(|n| MirOperand::Constant(MirConstant::Int(*n)))
                    .collect(),
            );
        }
        let integer = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let Some(array) = self.types.find_array(integer.semantic_id()) else {
            self.errors
                .push(MirError::missing_type(span, "tensor shape extent list"));
            return None;
        };
        let Some(option) = self.types.find_equal(&Type::Option(integer.semantic_id())) else {
            self.errors
                .push(MirError::missing_type(span, "tensor shape extent option"));
            return None;
        };
        let (array_ty, option_ty) = (MirType::semantic(array), MirType::semantic(option));
        let shape_value = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorShape),
            vec![MirOperand::Place(tensor.clone())],
            array_ty,
            span,
        );
        let mut bounds = Vec::with_capacity(rank);
        for axis in 0..rank {
            let bound = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![shape_value.clone(), MirOperand::Constant(MirConstant::Int(axis as i64))],
                option_ty,
                span,
            );
            bounds.push(self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: bound, mode: MirOptionUnwrapMode::Assume }),
                integer,
                span,
            ));
        }
        Some(bounds)
    }

    /// Read declared variants for a bare enum-path `ex` source, or return `None`.
    /// An empty vector means the metadata records no variants, not a failed lookup.
    fn enum_member_variants(&self, source: &HirExpression, mode: HirIteraMode) -> Option<Vec<DefId>> {
        if !matches!(mode, HirIteraMode::Ex) {
            return None;
        }
        let HirExpressionKind::Path(def_id) = &source.kind else {
            return None;
        };
        self.context.enum_variants.get(def_id).cloned()
    }

    /// Construct empty-payload enum members in declaration order as a list operand.
    /// Caller must supply unit variants and their enum type; no payload check occurs
    /// here. Missing list type is diagnosed. Returns the operand and its list type.
    fn construct_enum_member_list(
        &mut self,
        enum_ty: TypeId,
        variants: &[DefId],
        span: Span,
    ) -> Option<(MirOperand, TypeId)> {
        let array_ty = self.require_array(enum_ty, span, "itera enum member list")?;
        let mir_enum_ty = MirType::semantic(enum_ty);
        let fields = variants
            .iter()
            .map(|variant| {
                MirAggregateItem::Operand(self.construct_temp(
                    MirAggregateKind::EnumVariant(*variant),
                    MirAggregateFields::Ordered(Vec::new()),
                    mir_enum_ty,
                    span,
                ))
            })
            .collect();
        let operand = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(fields),
            MirType::semantic(array_ty),
            span,
        );
        Some((operand, array_ty))
    }

    /// Lower collections through indexed, shaped, or bounded-split strategies.
    /// Materialize enum members/intervals; snapshot maps, sets, and text as required.
    /// Mark direct generators before materialization, refresh growing cursor lengths,
    /// and settle failable generators afterward. Unsupported/missing facts yield `None`.
    fn lower_array_itera(&mut self, iter: &ArrayIteraLowering<'_>) -> Option<()> {
        let Some(iter_ty) = iter.iter.ty else {
            self.errors
                .push(MirError::missing_type(iter.iter.span, "itera collection source"));
            return None;
        };
        // A bare enum path names a member series, not a runtime enum value.
        let enum_member_array = match self.enum_member_variants(iter.iter, iter.mode) {
            Some(variants) => Some(self.construct_enum_member_list(iter_ty, &variants, iter.iter.span)?),
            None => None,
        };
        let interval_element = iter.materialized.as_ref().map(|(_, element)| *element);
        let collection_kind = match &enum_member_array {
            Some(_) => CollectionIteraKind::Array(iter_ty),
            None => match interval_element {
                Some(element) => CollectionIteraKind::Array(element),
                None => self.classify_collection_itera(iter_ty, iter.mode, iter.coordinates.len()),
            },
        };
        if matches!(&collection_kind, CollectionIteraKind::Unsupported) {
            let is_map = matches!(self.normalized_type(iter_ty), Type::Map(_, _) | Type::Ledger(_, _));
            self.errors.push(MirError::unsupported(
                iter.iter.span,
                if matches!(iter.mode, HirIteraMode::Ex) && is_map {
                    "itera ex over tabula before map value iteration MIR lowering"
                } else {
                    "itera collection before iterator MIR lowering"
                },
            ));
            return None;
        }

        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        // Materialized sources use list storage; borrowed sources use their payload type.
        let collection_semantic = match &enum_member_array {
            Some((_, array_ty)) => *array_ty,
            None => match interval_element {
                Some(element) => self.require_array(element, iter.iter.span, "itera ab interval source list")?,
                None => match self.normalized_type(iter_ty) {
                    Type::Ref(_, inner) => *inner,
                    _ => iter_ty,
                },
            },
        };
        let collection = match enum_member_array {
            Some((operand, _)) => operand,
            None => match &iter.materialized {
                Some((operand, _)) => operand.clone(),
                None => self.lower_expr_value(iter.iter)?,
            },
        };
        let stepped_callee = self.mark_stepped_cursor_stream(&collection, &collection_kind, iter.mode);
        let stepped = stepped_callee.is_some();
        let (collection, collection_ty) = match &collection_kind {
            CollectionIteraKind::Cursor(element) | CollectionIteraKind::AsyncCursor(element) if stepped => (
                collection,
                MirType::semantic(self.require_array(*element, iter.iter.span, "itera cursor element list")?),
            ),
            CollectionIteraKind::Text(element) => {
                let snapshot = self.text_scalar_snapshot(collection, *element, iter.iter.span)?;
                let array_ty =
                    MirType::semantic(self.require_array(*element, iter.iter.span, "itera text scalar list")?);
                (MirOperand::Place(snapshot), array_ty)
            }
            CollectionIteraKind::Cursor(element) | CollectionIteraKind::AsyncCursor(element) => {
                let array = self.require_array(*element, iter.iter.span, "itera cursor snapshot list")?;
                let array_ty = MirType::semantic(array);
                let snapshot = self.runtime_call_value(
                    MirIntrinsic::Sermo(radix_mir::MirSermoOp::DrainCursor),
                    vec![collection],
                    array_ty,
                    iter.iter.span,
                );
                (snapshot, array_ty)
            }
            _ => (collection, MirType::semantic(collection_semantic)),
        };
        let settle = stepped_callee.and_then(|callee| {
            self.context
                .function_errors
                .get(&callee)
                .copied()
                .map(|err_ty| (collection.clone(), err_ty))
        });
        let collection = self.materialize_operand_place(collection, collection_ty, iter.iter.span);
        if let CollectionIteraKind::Shaped { element, rank, literal, matrix } = &collection_kind {
            return self.lower_shaped_itera(iter, collection, *element, *rank, literal.as_deref(), *matrix);
        }

        let entries_map =
            matches!(&collection_kind, CollectionIteraKind::MapEntries { .. }).then(|| collection.clone());
        // Direct bracket stores may insert keys; detect size changes at every loop test.
        let size_guard_map = (matches!(
            &collection_kind,
            CollectionIteraKind::MapKeys(_)
                | CollectionIteraKind::MapValues(_)
                | CollectionIteraKind::MapEntries { .. }
        ) && {
            let source = match &iter.iter.kind {
                HirExpressionKind::NonNull(inner, radix_hir::HirNonNullKind::Value) => inner,
                _ => iter.iter,
            };
            matches!(&source.kind, HirExpressionKind::Path(def) if body_bracket_stores_into(iter.body, *def))
        })
        .then(|| collection.clone());
        let (iteration_place, binding_ty, array_de) = match &collection_kind {
            CollectionIteraKind::Array(item) => {
                let item_ty = MirType::semantic(*item);
                let binding_ty = if matches!(iter.mode, HirIteraMode::De) {
                    numerus
                } else {
                    item_ty
                };
                (collection, binding_ty, matches!(iter.mode, HirIteraMode::De))
            }
            CollectionIteraKind::Queue(item) | CollectionIteraKind::Stack(item) => {
                (collection, MirType::semantic(*item), false)
            }
            CollectionIteraKind::MapKeys(key) => {
                let (snapshot_place, binding_ty) =
                    self.lower_map_itera_snapshot(collection, *key, MirCollectionOp::Keys, iter.iter.span)?;
                (snapshot_place, binding_ty, false)
            }
            CollectionIteraKind::SetElements(element) => {
                let (snapshot_place, binding_ty) =
                    self.lower_set_itera_snapshot(collection, collection_semantic, *element, iter.iter.span)?;
                (snapshot_place, binding_ty, false)
            }
            CollectionIteraKind::MapValues(value) => {
                let (snapshot_place, binding_ty) =
                    self.lower_map_itera_snapshot(collection, *value, MirCollectionOp::Values, iter.iter.span)?;
                (snapshot_place, binding_ty, false)
            }
            CollectionIteraKind::MapEntries { key, value } => {
                let (snapshot_place, _) =
                    self.lower_map_itera_snapshot(collection, *key, MirCollectionOp::Keys, iter.iter.span)?;
                (snapshot_place, MirType::semantic(*value), false)
            }
            CollectionIteraKind::Cursor(value) | CollectionIteraKind::AsyncCursor(value) => {
                (collection, MirType::semantic(*value), false)
            }
            CollectionIteraKind::Tensor(elem, _) => {
                // Bounds prove each projected lane live.
                (collection, MirType::semantic(*elem), false)
            }
            CollectionIteraKind::BoundedArray(elem, _) => (collection, MirType::semantic(*elem), false),
            CollectionIteraKind::Bytes(element) | CollectionIteraKind::Text(element) => {
                (collection, MirType::semantic(*element), false)
            }
            // Shaped kinds returned above; unsupported kinds must not reach index emission.
            CollectionIteraKind::Shaped { .. } | CollectionIteraKind::Unsupported => {
                self.errors.push(MirError::unsupported(
                    iter.iter.span,
                    "itera collection before iterator MIR lowering",
                ));
                return None;
            }
        };

        let size_guard = size_guard_map.map(|map_place| {
            let start = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(map_place.clone())],
                numerus,
                iter.span,
            );
            (map_place, start)
        });
        if let CollectionIteraKind::BoundedArray(_, capacity) = &collection_kind {
            let text = matches!(
                self.normalized_type(collection_semantic),
                Type::BoundedAscii { .. } | Type::BoundedTextus { .. }
            );
            return self.lower_bounded_array_itera_split(iter, iteration_place, binding_ty, *capacity, text);
        }

        let index = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: index, name: None, ty: numerus, mutable: true, span: iter.span });
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            iter.span,
        );

        // Stepped/content-frame cursors can grow on demand, so their length cannot be hoisted.
        let hoisted_length = if stepped || self.is_frame_cursor_walk(&collection_kind) {
            None
        } else if let CollectionIteraKind::Tensor(_, literal_lanes) = &collection_kind {
            let literal = literal_lanes.map(|lanes| [lanes]);
            let bounds =
                self.tensor_axis_bounds(&iteration_place, literal.as_ref().map(<[i64; 1]>::as_slice), 1, iter.span)?;
            bounds.into_iter().next()
        } else {
            Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(iteration_place.clone())],
                numerus,
                iter.span,
            ))
        };
        if !self.current_is_open() {
            return None;
        }

        let binding = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: binding_ty,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: binding_ty });
        if let (CollectionIteraKind::Array(_), [(coordinate, _)]) = (&collection_kind, iter.coordinates) {
            self.bindings
                .insert(*coordinate, LocalBinding { local: index, ty: numerus });
        }

        let cond_id = self.fresh_block(iter.span);
        let body_id = self.fresh_block(iter.body.span);
        let increment_id = self.fresh_block(iter.span);
        let after_id = self.fresh_block(iter.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), iter.span);

        self.switch_to(cond_id);
        if let Some((map_place, start)) = size_guard {
            let current = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(map_place)],
                numerus,
                iter.span,
            );
            let changed = self.binary_temp(MirBinOp::NotEq, current, start, bivalens, iter.span);
            let trap_id = self.fresh_block(iter.span);
            let step_id = self.fresh_block(iter.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: changed, then_block: trap_id, else_block: step_id },
                iter.span,
            );
            self.switch_to(trap_id);
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostic_map_changed_size));
            let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
                },
                span: iter.span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, iter.span);
            self.switch_to(step_id);
        }
        let length = match hoisted_length {
            Some(length) => length,
            None => self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(iteration_place.clone())],
                numerus,
                iter.span,
            ),
        };
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            length.clone(),
            bivalens,
            iter.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: after_id },
            iter.span,
        );

        self.switch_to(body_id);
        let stack_reverse = matches!(&collection_kind, CollectionIteraKind::Stack(_));
        let source_index = if stack_reverse {
            // Stacks reverse the source index, not the zero-based visit counter.
            let from_end = self.binary_temp(
                MirBinOp::Sub,
                length.clone(),
                MirOperand::Place(MirPlace::local(index)),
                numerus,
                iter.span,
            );
            self.binary_temp(
                MirBinOp::Sub,
                from_end,
                MirOperand::Constant(MirConstant::Int(1)),
                numerus,
                iter.span,
            )
        } else {
            MirOperand::Place(MirPlace::local(index))
        };
        let value = if let (CollectionIteraKind::MapEntries { key, .. }, Some(map_place)) =
            (&collection_kind, entries_map.clone())
        {
            let mut key_place = iteration_place;
            key_place
                .projections
                .push(MirProjection::Index(source_index));
            self.lower_map_entry_key_binding(iter, *key, key_place, map_place)
        } else if matches!(&collection_kind, CollectionIteraKind::Queue(_) | CollectionIteraKind::Stack(_)) {
            // Opaque queue/stack handles need runtime indexing, not physical projections.
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![MirOperand::Place(iteration_place.clone()), source_index],
                binding_ty,
                iter.span,
            )
        } else if array_de {
            source_index
        } else {
            let mut indexed = iteration_place;
            indexed.projections.push(MirProjection::Index(source_index));
            MirOperand::Place(indexed)
        };
        self.assign(MirPlace::local(binding), value, binding_ty, iter.span);
        self.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.visit_block(iter.body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), iter.span);

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            iter.span,
        );
        self.assign(MirPlace::local(index), next, numerus, iter.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), iter.span);

        self.switch_to(after_id);
        if let Some((operand, err_ty)) = settle {
            let unit = MirType::semantic(self.types.primitive(Primitive::Vacuum));
            self.lower_failable_call(MirCallee::Value(operand), Vec::new(), unit, err_ty, None, iter.span)?;
        }
        Some(())
    }

    /// Lower aligned list sources using one shared index and no truncation.
    ///
    /// Requires nonempty `sources`, one binder per source, and at most one coordinate
    /// from analysis; the coordinate, if present, names the shared counter. Sources
    /// are materialized left to right, then every length is compared with the first.
    /// Mismatch emits a runtime panic edge before any iteration executes.
    ///
    /// # Errors
    /// Missing types, non-list sources, non-`vacuum` results, or failed lowering return
    /// `None`; successful construction returns unit, not proof of runtime lengths.
    ///
    /// # Panics
    /// An empty `sources` slice indexes a missing first collection; counts are assumed,
    /// not validated here, and extra binders/coordinates are not all consumed.
    pub(super) fn lower_itera_lockstep_expr(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::unsupported(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));

        let mut collections = Vec::with_capacity(sources.len());
        for source in sources {
            let Some(source_ty) = source.ty else {
                self.errors
                    .push(MirError::missing_type(source.span, "itera lockstep collection source"));
                return None;
            };
            let semantic = match self.normalized_type(source_ty) {
                Type::Ref(_, inner) => *inner,
                _ => source_ty,
            };
            let element = match self.types.get(semantic) {
                Type::Array(inner)
                | Type::BoundedArray { element: inner, .. }
                | Type::RangedArray { element: inner, .. } => *inner,
                _ => {
                    self.errors.push(MirError::unsupported(
                        source.span,
                        "itera lockstep source before lista MIR lowering",
                    ));
                    return None;
                }
            };
            let collection = self.lower_expr_value(source)?;
            let collection_ty = MirType::semantic(semantic);
            let place = self.materialize_operand_place(collection, collection_ty, source.span);
            collections.push((place, MirType::semantic(element)));
        }

        let first_length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collections[0].0.clone())],
            numerus,
            expr.span,
        );
        if !self.current_is_open() {
            return None;
        }
        let mismatch_message =
            MirOperand::Constant(MirConstant::String(self.context.diagnostic_lockstep_length_mismatch));
        for (place, _) in &collections[1..] {
            let length = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(place.clone())],
                numerus,
                expr.span,
            );
            let equal = self.binary_temp(MirBinOp::Eq, first_length.clone(), length, bivalens, expr.span);
            let ok_id = self.fresh_block(expr.span);
            let mismatch_id = self.fresh_block(expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: equal, then_block: ok_id, else_block: mismatch_id },
                expr.span,
            );
            self.switch_to(mismatch_id);
            let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![mismatch_message.clone()],
                        return_ty: numquam,
                    },
                },
                span: expr.span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, expr.span);
            self.switch_to(ok_id);
        }

        let index = self.next_local_id();
        let coordinate_name = coordinates.first().map(|(_, name)| *name);
        self.locals.push(MirLocalDecl {
            id: index,
            name: coordinate_name,
            ty: numerus,
            mutable: true,
            span: expr.span,
        });
        if let Some((coordinate_def, _)) = coordinates.first() {
            self.bindings
                .insert(*coordinate_def, LocalBinding { local: index, ty: numerus });
        }
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            numerus,
            expr.span,
        );

        let mut binder_locals = Vec::with_capacity(bindings.len());
        for ((binding_def, binding_name), (_, element_ty)) in bindings.iter().zip(collections.iter()) {
            let binding = self.next_local_id();
            self.locals.push(MirLocalDecl {
                id: binding,
                name: Some(*binding_name),
                ty: *element_ty,
                mutable: true,
                span: expr.span,
            });
            self.bindings
                .insert(*binding_def, LocalBinding { local: binding, ty: *element_ty });
            binder_locals.push((binding, *element_ty));
        }

        let cond_id = self.fresh_block(expr.span);
        let body_id = self.fresh_block(body.span);
        let increment_id = self.fresh_block(expr.span);
        let after_id = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(cond_id);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            first_length,
            bivalens,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: after_id },
            expr.span,
        );

        self.switch_to(body_id);
        for ((place, _), (binder_local, binder_ty)) in collections.iter().zip(binder_locals.iter()) {
            let mut indexed = place.clone();
            indexed
                .projections
                .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index))));
            self.assign(
                MirPlace::local(*binder_local),
                MirOperand::Place(indexed),
                *binder_ty,
                expr.span,
            );
        }
        self.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.visit_block(body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), expr.span);

        self.switch_to(increment_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            numerus,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, numerus, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), expr.span);

        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Build a rank-N coordinate walk with hoisted bounds and an element local.
    /// Requires nonzero rank matching coordinate count; matrix dimensions must be
    /// literal. Tensor bodies use checked runtime reads plus assumed unwraps;
    /// matrices dispatch dynamic coordinates to static cell projections.
    fn lower_shaped_itera(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        element: TypeId,
        rank: usize,
        literal: Option<&[i64]>,
        matrix: bool,
    ) -> Option<()> {
        if rank == 0 || rank != iter.coordinates.len() || (matrix && literal.is_none()) {
            self.errors.push(MirError::unsupported(
                iter.iter.span,
                "itera shaped collection dimensions before nested loop MIR lowering",
            ));
            return None;
        }

        let element_ty = MirType::semantic(element);
        let binding = self.next_local_id();
        self.locals.push(MirLocalDecl {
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
    fn lower_shaped_level(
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
        let coordinate_ty = if self.device_role == Some(MirDeviceRole::Kernel) && !self.air_coordinates {
            let Some(coordinate) = self
                .types
                .find_sized_numeric(Primitive::Numerus, NumericWidth::I32)
            else {
                self.errors
                    .push(MirError::missing_type(iter.span, "kernel coordinate carrier"));
                return None;
            };
            coordinate
        } else {
            coordinate_type(iter.body, coordinate_def)
                .or_else(|| {
                    iter.coordinates
                        .iter()
                        .find_map(|(def, _)| coordinate_type(iter.body, *def))
                })
                .unwrap_or_else(|| self.types.primitive(Primitive::Numerus))
        };
        let numerus = MirType::semantic(coordinate_ty);
        let coordinate = self.next_local_id();
        self.locals.push(MirLocalDecl {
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
            MirType::semantic(self.types.primitive(Primitive::Bivalens)),
            iter.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: loop_after_id },
            iter.span,
        );

        self.switch_to(body_id);
        if level + 1 < bounds.len() {
            self.lower_shaped_level(iter, collection, element, binding, bounds, matrix, level + 1, increment_id)?;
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
            )?;
        } else {
            self.lower_shaped_tensor_body(iter, collection, element, binding, increment_id, loop_after_id)?;
        }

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
    /// Requires bound coordinate locals, their list type, and the element option type;
    /// missing facts return `None`. Continue/break target this innermost axis only.
    fn lower_shaped_tensor_body(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        element: TypeId,
        binding: MirLocalId,
        increment_id: MirBlockId,
        loop_after_id: MirBlockId,
    ) -> Option<()> {
        let numerus = self.bindings.get(&iter.coordinates.first()?.0)?.ty;
        let index_array = self.require_array(numerus.semantic_id(), iter.iter.span, "shaped itera coordinate list")?;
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
        self.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: loop_after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.visit_block(iter.body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), iter.span);
        Some(())
    }

    /// Switch a row-major offset into literal `MatrixCell` projections before one body.
    /// Requires two dimensions fitting `u8` and the row binding. The default skips to
    /// increment; loop bounds are responsible for keeping it dynamically unreachable.
    fn lower_shaped_matrix_body(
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
    ) -> Option<()> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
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
        self.switch_to(body_id);
        self.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: loop_after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.visit_block(iter.body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), iter.span);
        Some(())
    }

    /// Find a buffer's existing u8/scalar element type, or `None` if unavailable.
    fn scalar_buffer_element(&self, ty: &Type) -> Option<TypeId> {
        match ty {
            Type::Primitive(Primitive::Octeti) | Type::BoundedOcteti { .. } => self
                .types
                .find_sized_numeric(Primitive::Numerus, NumericWidth::U8),
            Type::BoundedAscii { .. } | Type::BoundedTextus { .. } => Some(self.types.primitive(Primitive::Littera)),
            _ => None,
        }
    }

    /// Drain a text cursor once into a list of Unicode scalars for indexed iteration.
    /// This avoids byte-index text projections. Missing cursor/list types are errors.
    fn text_scalar_snapshot(&mut self, text: MirOperand, element: TypeId, span: Span) -> Option<MirPlace> {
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
            MirIntrinsic::Sermo(radix_mir::MirSermoOp::DrainCursor),
            vec![cursor],
            array_ty,
            span,
        );
        Some(self.materialize_operand_place(snapshot, array_ty, span))
    }

    /// Split runtime length into `capacity + 1` unrolled arms; capacity must be 0..=10.
    /// Arm k reads k live lanes; continue skips a lane, break exits all arms. Text uses
    /// a scalar snapshot. Invalid lengths take default exit; valid length is assumed.
    /// Missing types/context yield `None`.
    fn lower_bounded_array_itera_split(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        binding_ty: MirType,
        capacity: i64,
        text: bool,
    ) -> Option<()> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            iter.iter.span,
        );
        if !self.current_is_open() {
            return None;
        }
        // Snapshot text as scalars; direct text indexing has a different access contract.
        let reads = if text {
            self.text_scalar_snapshot(MirOperand::Place(collection), binding_ty.semantic_id(), iter.iter.span)?
        } else {
            collection
        };

        let binding = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: binding_ty,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: binding_ty });

        let after_id = self.fresh_block(iter.span);
        let mut cases = Vec::new();
        for k in 0..=capacity {
            cases.push(MirSwitchCase { value: MirConstant::Int(k), target: self.fresh_block(iter.span) });
        }
        let arm_blocks = cases.iter().map(|case| case.target).collect::<Vec<_>>();
        self.terminate_current(
            MirTerminatorKind::Switch { value: length, cases, default: after_id },
            iter.iter.span,
        );

        let mut reaches_after = false;
        for (k, arm_id) in arm_blocks.into_iter().enumerate() {
            self.switch_to(arm_id);
            for lane in 0..k as i64 {
                // Length arm k proves this literal lane is live.
                let mut indexed = reads.clone();
                indexed
                    .projections
                    .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(lane))));
                self.assign(MirPlace::local(binding), MirOperand::Place(indexed), binding_ty, iter.span);
                let lane_end = self.fresh_block(iter.span);
                self.breakables.push(BreakableContext {
                    perge_target: Some(lane_end),
                    rumpe_target: after_id,
                    rumpe_used: false,
                    resource_depth: self.resource_scopes.len(),
                });
                self.visit_block(iter.body);
                let Some(ctx) = self.breakables.pop() else {
                    self.errors.push(MirError::validation(
                        iter.span,
                        "breakable context popped before its body finished",
                    ));
                    return None;
                };
                reaches_after |= ctx.rumpe_used;
                self.terminate_open_current(MirTerminatorKind::Goto(lane_end), iter.span);
                self.switch_to(lane_end);
            }
            reaches_after |= self.terminate_open_current(MirTerminatorKind::Goto(after_id), iter.span);
        }
        if reaches_after {
            self.switch_to(after_id);
        } else {
            self.seal_unreachable(after_id, iter.span);
        }
        Some(())
    }

    /// Bind a snapshotted map key, then return the live map's value projection.
    /// A tuple key is destructured even with one part, matching analyzed coordinate
    /// types. Analysis must establish coordinate/key-part arity; this helper uses zip.
    fn lower_map_entry_key_binding(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        key: TypeId,
        key_read: MirPlace,
        map_place: MirPlace,
    ) -> MirOperand {
        let key_ty = MirType::semantic(key);
        let key_local = self.next_local_id();
        let key_is_tuple = matches!(self.normalized_type(key), Type::Tuple(_));
        let single = match iter.coordinates {
            [(coordinate, name)] if !key_is_tuple => Some((*coordinate, *name)),
            _ => None,
        };
        self.locals.push(MirLocalDecl {
            id: key_local,
            name: single.map(|(_, name)| name),
            ty: key_ty,
            mutable: true,
            span: iter.span,
        });
        self.assign(MirPlace::local(key_local), MirOperand::Place(key_read), key_ty, iter.span);
        if let Some((coordinate, _)) = single {
            self.bindings
                .insert(coordinate, LocalBinding { local: key_local, ty: key_ty });
        } else {
            let parts = match self.normalized_type(key) {
                Type::Tuple(parts) => parts.clone(),
                _ => Vec::new(),
            };
            for (position, ((coordinate, name), part)) in iter.coordinates.iter().zip(parts).enumerate() {
                let part_ty = MirType::semantic(part);
                let part_local = self.next_local_id();
                self.locals.push(MirLocalDecl {
                    id: part_local,
                    name: Some(*name),
                    ty: part_ty,
                    mutable: true,
                    span: iter.span,
                });
                let mut part_read = MirPlace::local(key_local);
                part_read
                    .projections
                    .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(
                        i64::try_from(position).unwrap_or(i64::MAX),
                    ))));
                self.assign(MirPlace::local(part_local), MirOperand::Place(part_read), part_ty, iter.span);
                self.bindings
                    .insert(*coordinate, LocalBinding { local: part_local, ty: part_ty });
            }
        }
        let mut value_read = map_place;
        value_read
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(key_local))));
        MirOperand::Place(value_read)
    }

    /// Convert a set to a list snapshot and return its place and element type.
    /// No order is promised. Missing list metadata or terminated conversion yields `None`.
    fn lower_set_itera_snapshot(
        &mut self,
        collection: MirPlace,
        set_ty: TypeId,
        element: TypeId,
        span: Span,
    ) -> Option<(MirPlace, MirType)> {
        let element_ty = MirType::semantic(element);
        let Some(array) = self.types.find_array(element) else {
            self.errors
                .push(MirError::missing_type(span, "copia element list snapshot"));
            return None;
        };
        let array_ty = MirType::semantic(array);
        let snapshot = self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(set_ty),
                target_ty: array_ty,
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Place(collection)],
            array_ty,
            span,
        );
        if !self.current_is_open() {
            return None;
        }
        let snapshot_place = self.materialize_operand_place(snapshot, array_ty, span);
        Some((snapshot_place, element_ty))
    }

    /// Snapshot map keys or values into an existing list type and materialize it.
    /// No order is imposed here. Missing list types are errors; a terminated call
    /// returns `None`. Debug builds assert that `op` is `Keys` or `Values`.
    fn lower_map_itera_snapshot(
        &mut self,
        collection: MirPlace,
        element: TypeId,
        op: MirCollectionOp,
        span: Span,
    ) -> Option<(MirPlace, MirType)> {
        debug_assert!(matches!(op, MirCollectionOp::Keys | MirCollectionOp::Values));
        let element_ty = MirType::semantic(element);
        let array_id = self.require_array(element, span, "itera map snapshot list")?;
        let array_ty = MirType::semantic(array_id);
        let snapshot = self.runtime_call_value(
            MirIntrinsic::Collection(op),
            vec![MirOperand::Place(collection)],
            array_ty,
            span,
        );
        if !self.current_is_open() {
            return None;
        }
        let snapshot_place = self.materialize_operand_place(snapshot, array_ty, span);
        Some((snapshot_place, element_ty))
    }

    /// Make an operand addressable, reusing places/temps or assigning a fresh temp.
    /// Caller supplies the correct `ty` and an open block. Existing storage is not
    /// validated or snapshotted against later mutation.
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

    /// Use the first unbounded integer bound/step type, otherwise default to `numerus`.
    /// Absent/untyped entries are ignored and access markers peeled; this fallback
    /// does not compute a general numeric join or intern new types.
    fn range_index_ty(&self, bounds: &[Option<&HirExpression>]) -> MirType {
        bounds
            .iter()
            .flatten()
            .filter_map(|bound| bound.ty)
            .map(|ty| self.types.peel_access_marker(ty).1)
            .find(|&ty| radix_types::numeric_width::is_unbounded_integer_type(self.types, ty))
            .map_or_else(
                || MirType::semantic(self.types.primitive(Primitive::Numerus)),
                MirType::semantic,
            )
    }

    /// Reuse an immutable counter binder, or allocate a separate mutable body local.
    /// Refreshing the latter each iteration prevents user assignment steering the loop.
    fn range_binder_local(
        &mut self,
        counter: MirLocalId,
        mutable: bool,
        name: Symbol,
        ty: MirType,
        span: Span,
    ) -> MirLocalId {
        if !mutable {
            return counter;
        }
        let binder = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: binder, name: Some(name), ty, mutable: true, span });
        binder
    }

    /// Refresh a mutable binder from its hidden counter; identical locals need no copy.
    fn copy_range_binder(&mut self, binder: MirLocalId, counter: MirLocalId, ty: MirType, span: Span) {
        if binder != counter {
            self.assign(MirPlace::local(binder), MirOperand::Place(MirPlace::local(counter)), ty, span);
        }
    }

    /// Validate a positive explicit stride, negating it once for descending bounds.
    /// Emit a runtime panic for zero/negative strides. All locals use `index_ty`;
    /// normal paths jump to the preallocated `exit` block, not a new loop body.
    fn lower_range_stride(
        &mut self,
        start: MirLocalId,
        end: MirLocalId,
        step: MirLocalId,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        let positive = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(step)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        let direction_id = self.fresh_block(span);
        let trap_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: positive, then_block: direction_id, else_block: trap_id },
            span,
        );

        self.switch_to(trap_id);
        let message = MirOperand::Constant(MirConstant::String(self.context.diagnostic_range_step_not_positive));
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);

        self.switch_to(direction_id);
        let ascends = self.binary_temp(
            MirBinOp::LtEq,
            MirOperand::Place(MirPlace::local(start)),
            MirOperand::Place(MirPlace::local(end)),
            bivalens,
            span,
        );
        let descend_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: ascends, then_block: exit, else_block: descend_id },
            span,
        );

        self.switch_to(descend_id);
        let negated = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::Neg, operand: MirOperand::Place(MirPlace::local(step)) },
            index_ty,
            span,
        );
        self.assign(MirPlace::local(step), negated, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(exit), span);
    }

    /// Assign +1 for ascending/equal bounds or -1 for descending bounds.
    /// Both paths initialize `step` before jumping to the supplied condition block.
    fn lower_default_range_step(
        &mut self,
        index: MirLocalId,
        end: MirLocalId,
        step: MirLocalId,
        cond_id: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        let positive_step_id = self.fresh_block(span);
        let negative_step_id = self.fresh_block(span);
        let ascends = self.binary_temp(
            MirBinOp::LtEq,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(end)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: ascends,
                then_block: positive_step_id,
                else_block: negative_step_id,
            },
            span,
        );

        self.switch_to(positive_step_id);
        self.assign(MirPlace::local(step), MirOperand::Constant(MirConstant::Int(1)), index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.switch_to(negative_step_id);
        self.assign(
            MirPlace::local(step),
            MirOperand::Constant(MirConstant::Int(-1)),
            index_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
    }

    /// Inclusive edges of a range counter's integer carrier, at the counter's
    /// own width, when the guard can spell them as `i64` constants.
    ///
    /// A sized `numerus` width whose range fits the `i64` constant carrier
    /// guards at its own edges, so a device kernel coordinate (an `i32`
    /// carrier) never materializes a constant its width cannot represent.
    /// The default carrier (bare `numerus`, the `i64` walk) guards at the
    /// `i64` edges — the exact i64-edge corpus walk — unless this lowering
    /// runs for a target whose scalar cannot hold an `i64` constant (BASIC's
    /// 32-bit float mantissa), which walks unguarded: a float add cannot
    /// trap, and the edge constant would be refused at emit time. Every
    /// other carrier — the unbounded `inf` binder (its walk is exact past
    /// the 64-bit edges, so no edge guards it), `u64` (its top edge does not
    /// fit the `i64` constant carrier), and non-integer carriers — returns
    /// `None` and walks unguarded.
    fn range_carrier_edges(&self, ty: MirType) -> Option<(i64, i64)> {
        let (_, carrier) = self.types.peel_access_marker(ty.semantic_id());
        match self.types.get(carrier) {
            Type::SizedNumeric(Primitive::Numerus, width) => width
                .integer_range()
                .and_then(|(min, max)| Some((i64::try_from(min).ok()?, i64::try_from(max).ok()?))),
            Type::Primitive(Primitive::Numerus) if self.context.range_guard_i64_edges => Some((i64::MIN, i64::MAX)),
            _ => None,
        }
    }

    /// Advance a range counter by its stride without ever leaving the
    /// counter's own integer carrier.
    ///
    /// The admission test already accepted the current value, so at the
    /// increment the counter sits inside the bound. Adding the stride can
    /// still leave the carrier at an edge bound (past-the-end inclusive
    /// steps at the carrier's top edge) and every native backend traps that
    /// add even though the walk is about to exit — when the carrier's edges
    /// are spellable constants (see [`Self::range_carrier_edges`]). Split
    /// the advance by stride sign and test the carrier headroom first —
    /// `max - step` with a positive stride and `min - step` with a negative
    /// one never overflow, at the counter's own width — so the add runs only
    /// in range. Both loop-invariant parts of that test, the stride's sign
    /// and the carrier brink (the edge this sign advances toward, minus the
    /// stride), were hoisted out of the walk (see [`RangeGuardParts`]): the
    /// guard on every back edge only reads them. A carrier with no spellable
    /// edges (an `inf` binder, `u64`, a target without `i64` constants)
    /// advances by the plain add: its walk is exact (or approximate by
    /// target policy) and the admission bound ends it.
    /// A candidate past the carrier
    /// edge is also past the bound (the bound lives in the same carrier), so
    /// the walk leaves through `exit` without storing an out-of-carrier
    /// counter; the math stays unbounded and only in-carrier stores are
    /// observed.
    ///
    /// Ends with the current block terminated; callers continue from
    /// `exit`.
    fn lower_guarded_range_increment(
        &mut self,
        index: MirLocalId,
        step: MirLocalId,
        guard: Option<&RangeGuardParts>,
        cond_id: MirBlockId,
        exit_id: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        let Some(guard) = guard else {
            // No edge the guard can spell (an `inf` binder, `u64`, or a
            // target without `i64` constants): the advance is a plain add.
            // An exact carrier traps past its own edge exactly as the
            // unguarded walk always did; the admission bound still ends the
            // walk for every bound the carrier holds.
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Place(MirPlace::local(step)),
                index_ty,
                span,
            );
            self.assign(MirPlace::local(index), next, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
            return;
        };
        let ascending_id = self.fresh_block(span);
        let descending_id = self.fresh_block(span);
        let advance_id = self.fresh_block(span);

        // The stride's sign is loop-invariant and was computed once before
        // the walk; every back edge only reads it.
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: guard.sign.clone(),
                then_block: ascending_id,
                else_block: descending_id,
            },
            span,
        );

        self.switch_to(ascending_id);
        // The brink (the carrier edge this sign advances toward, minus the
        // stride) was computed once before the walk; the per-edge test only
        // reads it.
        let fits_ascending = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(guard.brink)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: fits_ascending, then_block: exit_id, else_block: advance_id },
            span,
        );

        self.switch_to(descending_id);
        let fits_descending = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(guard.brink)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: fits_descending, then_block: exit_id, else_block: advance_id },
            span,
        );

        self.switch_to(advance_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(step)),
            index_ty,
            span,
        );
        self.assign(MirPlace::local(index), next, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
    }

    /// Compute the increment guard's loop-invariant parts once, in the
    /// current (pre-walk) block, ending on `goto continuation`: the stride's
    /// sign and the carrier brink. The brink is the carrier edge the
    /// settled stride advances toward — `max` for a positive stride, `min`
    /// for a negative one — reduced by the stride: selecting the edge by the
    /// stride's sign first keeps `edge - stride` inside the carrier under
    /// either sign, where reducing either edge blind would wrap (a positive
    /// stride off `min`, a negative one off `max`). Lowered after the stride
    /// settles and before the walk's first admission, so
    /// [`Self::lower_guarded_range_increment`] only reads the parts on every
    /// back edge. The caller supplies edges the guard can spell (see
    /// [`Self::range_carrier_edges`]).
    fn lower_range_guard_parts(
        &mut self,
        step: MirLocalId,
        carrier_min: i64,
        carrier_max: i64,
        continuation: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) -> RangeGuardParts {
        let brink = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: brink, name: None, ty: index_ty, mutable: true, span });
        let sign = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(step)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        let descending_init_id = self.fresh_block(span);
        let reduce_id = self.fresh_block(span);
        self.assign(
            MirPlace::local(brink),
            MirOperand::Constant(MirConstant::Int(carrier_max)),
            index_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: sign.clone(),
                then_block: reduce_id,
                else_block: descending_init_id,
            },
            span,
        );
        self.switch_to(descending_init_id);
        self.assign(
            MirPlace::local(brink),
            MirOperand::Constant(MirConstant::Int(carrier_min)),
            index_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(reduce_id), span);
        self.switch_to(reduce_id);
        let reduced = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(brink)),
            MirOperand::Place(MirPlace::local(step)),
            index_ty,
            span,
        );
        self.assign(MirPlace::local(brink), reduced, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(continuation), span);
        RangeGuardParts { sign, brink }
    }

    /// Emit a binary computation into a temp with result type `ty` in the current block.
    /// Caller supplies correctly typed operands; unlike block-local value IDs, the
    /// returned temp can carry the result across successor edges.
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

    /// Emit a destination-less, `vacuum` device-block runtime marker.
    /// Caller supplies operands matching `op`; this unconditionally constructs MIR
    /// and does not itself check whether fault delivery is enabled.
    pub(super) fn emit_device_marker(&mut self, op: radix_mir::MirDeviceBlockOp, args: Vec<MirOperand>, span: Span) {
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        self.runtime_call_to_place(None, MirIntrinsic::DeviceBlock(op), args, vacuum, span);
    }

    /// When fault delivery is enabled, enter a handled region and remember loop depth.
    /// `omnia` controls deferred delivery; `error_place` receives runtime faults.
    fn open_device_block(&mut self, omnia: bool, handler: MirBlockId, error_place: MirPlace, span: Span) {
        if !self.context.fault_delivery {
            return;
        }
        self.emit_device_marker(
            radix_mir::MirDeviceBlockOp::Enter { omnia, handler },
            vec![MirOperand::Place(error_place)],
            span,
        );
        self.device_blocks
            .push(DeviceBlockContext { breakables_len: self.breakables.len(), omnia });
    }

    /// Pop one device-region context, emitting normal exit only on an open path.
    /// Terminated paths must already have emitted their own exit markers.
    fn close_device_block(&mut self, span: Span) {
        if self.device_blocks.pop().is_some() && self.current_is_open() {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: false }, Vec::new(), span);
        }
    }

    /// Mark an error-selected handler entry when fault delivery is enabled.
    fn emit_device_handler_exit(&mut self, span: Span) {
        if self.context.fault_delivery {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: true }, Vec::new(), span);
        }
    }

    /// Emit innermost-first exits for regions left by a break/continue/return edge.
    /// `breakables_len` is the target context depth; zero leaves every tracked region.
    /// The lexical stack is not popped, because sibling paths still need its contexts.
    pub(super) fn emit_device_exits_to(&mut self, breakables_len: usize, span: Span) {
        let leaving = self
            .device_blocks
            .iter()
            .rev()
            .take_while(|block| block.breakables_len >= breakables_len)
            .count();
        for _ in 0..leaving {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: false }, Vec::new(), span);
        }
    }

    /// Emit a nonsynchronizing delivery check on an open innermost `omnia` path.
    /// No enclosing deferred region or a sealed current block makes this a no-op.
    pub(super) fn deliver_after_statement(&mut self, span: Span) {
        if self.device_blocks.last().is_some_and(|block| block.omnia) && self.current_is_open() {
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Deliver { sync: false }, Vec::new(), span);
        }
    }

    /// Release inner resources and jump to the nearest breakable exit.
    /// Marks that exit live before terminating the current block; absent context
    /// records an unsupported error rather than guessing a target.
    pub(super) fn lower_rumpe(&mut self, span: Span) {
        let Some(context) = self.breakables.last_mut() else {
            self.errors
                .push(MirError::unsupported(span, "rumpe without an enclosing breakable block"));
            return;
        };
        context.rumpe_used = true;
        let target = context.rumpe_target;
        let resource_depth = context.resource_depth;
        let target_len = self.breakables.len();
        // Break releases scopes opened inside its target, not scopes retained by the loop.
        self.release_inner_resource_scopes(resource_depth, span);
        self.emit_device_exits_to(target_len, span);
        self.terminate_current(MirTerminatorKind::Goto(target), span);
    }

    /// Release loop-body resources and jump to its continue target.
    /// Breakable non-loop blocks inherit that target; matching outer contexts identify
    /// the resource depth to retain. The target may be a test, increment, or body head.
    /// Missing contexts/targets record unsupported errors without emitting a jump.
    pub(super) fn lower_perge(&mut self, span: Span) {
        let Some(context) = self.breakables.last().copied() else {
            self.errors
                .push(MirError::unsupported(span, "perge without an active loop"));
            return;
        };
        let Some(perge_target) = context.perge_target else {
            self.errors
                .push(MirError::unsupported(span, "perge outside a loop"));
            return;
        };
        let mut loop_index = self.breakables.len() - 1;
        while loop_index > 0 && self.breakables[loop_index - 1].perge_target == Some(perge_target) {
            loop_index -= 1;
        }
        let resource_depth = self.breakables[loop_index].resource_depth;
        self.release_inner_resource_scopes(resource_depth, span);
        self.emit_device_exits_to(loop_index + 1, span);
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
        let perge_target = self.breakables.last().and_then(|outer| outer.perge_target);
        let resource_depth = self.resource_scopes.len();
        let context = BreakableContext { perge_target, rumpe_target: exit_id, rumpe_used: false, resource_depth };
        self.breakables.push(context);
        self.begin_resource_scope();
        self.visit_block_statements(block);
        if self.current_is_open() {
            self.release_inner_resource_scopes(resource_depth, span);
        } else if !self.handlers.is_empty() || !self.traps.is_empty() {
            // Capture/handler edges own cleanup of the scopes preserved on this path.
        } else {
            // Return/frame teardown owns releases; discard only this block's lexical records.
            self.drop_inner_resource_scopes(resource_depth);
        }
        // Nested lowering can mark a break; an earlier context copy would miss it.
        let Some(context) = self.breakables.pop() else {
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

/// Recognize only literal true, without folding.
fn hir_cond_is_literal_true(expr: &HirExpression) -> bool {
    matches!(&expr.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(true)))
}

/// Recognize deferred-fault markers on the body or its immediate block/loop tail.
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
            Some(HirExpressionKind::Block(inner) | HirExpressionKind::Loop(inner)) if omnia_block(inner)
        )
}

#[cfg(test)]
#[path = "control_test.rs"]
mod control_tests;
