//! Collection loops: iteration classification, arrays, lockstep iteration, bounded
//! kernel reductions and splits, enum members, cursor walks, and map and set snapshots.

use handroll::FxHashMap;

use super::super::aggregate::NamedAggregateKind;
use radix_mir::MirNamedOperand;

use super::{
    ArrayIteraLowering, BreakableContext, CollectionIteraKind, DefId, FilumCapture, FunctionBuilder, HirBlock,
    HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, HirForMode, HirId, HirRangeKind, HirVisitor,
    IndexId, LocalBinding, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId, MirCallee,
    MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirError, MirIntrinsic, MirLiftOp, MirLocalDecl,
    MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode, MirPlace, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirSwitchCase, MirTerminatorKind, MirType, MirValueKind, Primitive, Span, Symbol, Type, TypeId,
    body_bracket_stores_into, bounded_kernel_reduction_identity, i64s_from_literal_index,
};

/// Find immutable bindings whose only possible read is a single ordinary cursor walk.
/// Argument evaluation remains at the declaration; only the cursor storage is elided.
pub(in crate::lower) fn lazy_cursor_bindings(
    body: &HirBlock,
    captured: &super::super::FxHashSet<DefId>,
) -> super::super::FxHashSet<DefId> {
    #[derive(Default)]
    struct Uses {
        declarations: FxHashMap<DefId, usize>,
        reads: FxHashMap<DefId, usize>,
        walks: FxHashMap<DefId, usize>,
        walk_depths: FxHashMap<DefId, usize>,
        loop_depth: usize,
    }
    impl HirVisitor for Uses {
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if !local.mutable
                && !local.is_await
                && local.await_store.is_none()
                && local.init.as_ref().is_some_and(|init| {
                    matches!(init.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..))
                })
            {
                self.declarations.insert(local.def_id, self.loop_depth);
            }
            radix_hir::visit::walk_local(self, local);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def) = &expr.kind {
                *self.reads.entry(*def).or_default() += 1;
            }
            if let HirExpressionKind::For { mode: HirForMode::From, filum: None, iter, .. } = &expr.kind
                && let HirExpressionKind::Path(def) = &iter.kind
            {
                *self.walks.entry(*def).or_default() += 1;
                let depth = self.walk_depths.entry(*def).or_default();
                *depth = (*depth).max(self.loop_depth);
            }
            let is_loop = matches!(
                expr.kind,
                HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::ForFields { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
            );
            self.loop_depth += usize::from(is_loop);
            radix_hir::visit::walk_expr(self, expr);
            self.loop_depth -= usize::from(is_loop);
        }
    }
    let mut uses = Uses::default();
    uses.visit_block(body);
    uses.declarations.retain(|def, depth| {
        !captured.contains(def)
            && uses.walk_depths.get(def).copied().unwrap_or(0) <= *depth
            && uses.reads.get(def).copied().unwrap_or(0) <= 1
            && uses.reads.get(def).copied().unwrap_or(0) == uses.walks.get(def).copied().unwrap_or(0)
    });
    uses.declarations.into_keys().collect()
}

impl FunctionBuilder<'_> {
    /// Mark a direct `ex` cursor producer as stepped instead of drained up front.
    /// Only the open block's last `CursorStream` writing the operand temp qualifies.
    /// Retype its result/temp to the existing element-list type. Return the generator
    /// callee if marked, or `None` without a diagnostic if the shape/type is absent.
    pub(super) fn mark_stepped_cursor_stream(
        &mut self,
        collection: &MirOperand,
        kind: &CollectionIteraKind,
        mode: HirForMode,
    ) -> Option<DefId> {
        let element = match kind {
            CollectionIteraKind::Array(element)
            | CollectionIteraKind::Cursor(element)
            | CollectionIteraKind::AsyncCursor(element) => *element,
            _ => return None,
        };
        let (HirForMode::From, MirOperand::Temp(temp), Some(current)) =
            (mode, collection, self.storage.frontier.current())
        else {
            return None;
        };
        if let Some((_, callee)) = self
            .lazy_cursor_temps
            .values()
            .find(|(candidate, _)| candidate == temp)
        {
            return Some(*callee);
        }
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
    pub(super) fn is_frame_cursor_walk(&self, kind: &CollectionIteraKind) -> bool {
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
        frame.is_some() && frame == self.context.frozen.channels.scrinium
    }

    /// Recognize a direct inbound sermo cursor over the builtin content frame and retain its live
    /// receive handle. Other cursor producers keep their ordinary collection path.
    fn inbound_frame_cursor(
        &self,
        collection: &MirOperand,
        kind: &CollectionIteraKind,
    ) -> Option<(DefId, TypeId, MirOperand)> {
        let (CollectionIteraKind::Cursor(element), MirOperand::Temp(temp), Some(current)) =
            (kind, collection, self.storage.frontier.current())
        else {
            return None;
        };
        let frame = match self.normalized_type(*element) {
            Type::Struct(definition) => *definition,
            Type::Applied(base, _) => match self.normalized_type(*base) {
                Type::Struct(definition) => *definition,
                _ => return None,
            },
            _ => return None,
        };
        if self.context.frozen.channels.scrinium != Some(frame) {
            return None;
        }
        let statement = self.block(current).statements.last()?;
        let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call:
                MirRuntimeCall {
                    intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::Cursor { frame: cursor_frame }),
                    args,
                    ..
                },
        } = &statement.kind
        else {
            return None;
        };
        let [handle] = args.as_slice() else {
            return None;
        };
        (*destination == MirPlace::temp(*temp) && *cursor_frame == frame).then(|| (frame, *element, handle.clone()))
    }

    /// Lower a live inbound frame cursor as one receive call at the loop condition. Keeping the
    /// pull in the back-edge block makes both a `break` and interleaved producer work observable.
    fn lower_inbound_frame_cursor_itera(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        frame: DefId,
        element: TypeId,
        handle: MirOperand,
    ) -> Option<()> {
        let span = iter.span;
        let option = self.types.find_equal(&Type::Option(element))?;
        let option_ty = MirType::semantic(option);
        let frame_ty = MirType::semantic(element);
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let index = if iter.coordinates.is_empty() {
            None
        } else {
            let index = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: index, name: None, ty: integer, mutable: true, span });
            self.assign(MirPlace::local(index), MirOperand::Constant(MirConstant::Int(0)), integer, span);
            Some(index)
        };

        let binding = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: frame_ty,
            mutable: true,
            span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: frame_ty });
        if let (Some(index), [(coordinate, _)]) = (index, iter.coordinates) {
            self.bindings
                .insert(*coordinate, LocalBinding { local: index, ty: integer });
        }

        let condition_id = self.fresh_block(span);
        let body_id = self.fresh_block(iter.body.span);
        let increment_id = self.fresh_block(span);
        let after_id = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition_id), span);

        self.switch_to(condition_id);
        let received = self.runtime_call_value(
            MirIntrinsic::Channel(radix_mir::MirSermoOp::Receive { frame }),
            vec![handle],
            option_ty,
            span,
        );
        let present = self.assign_temp(MirValueKind::Option(MirOptionOp::IsNotNil(received.clone())), boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: present, then_block: body_id, else_block: after_id },
            span,
        );

        self.switch_to(body_id);
        let item = self.assign_temp(
            MirValueKind::Option(MirOptionOp::Unwrap { value: received, mode: MirOptionUnwrapMode::Assume }),
            frame_ty,
            span,
        );
        self.assign(MirPlace::local(binding), item, frame_ty, span);
        self.scopes.breakables.push(BreakableContext {
            lane_exit: None,
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: iter.hir_id,
            target_id: iter.target_id,
        });
        self.lower_guarded_loop_body(iter.body, iter.guard_prelude_len, iter.guard, iter.filter)?;
        self.scopes.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);

        self.switch_to(increment_id);
        if let Some(index) = index {
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(1)),
                integer,
                span,
            );
            self.assign(MirPlace::local(index), next, integer, span);
        }
        self.terminate_current(MirTerminatorKind::Goto(condition_id), span);
        self.switch_to(after_id);
        Some(())
    }

    /// Select a collection walk from its analyzed type, mode, and coordinate count.
    ///
    /// Peels reference markers recursively. Arrays support value/index walks; bounded
    /// arrays also split small literal capacities, and bounded byte/text buffers split
    /// capacities through ten. Byte/text values, queues, stacks, sets, maps/ledgers,
    /// and sync/async cursors have their dedicated `ex`/`de` paths. Tensors support rank
    /// one or matching coordinates; matrices require two coordinates and literal `u8` axes.
    /// Unsupported type/mode/coordinate combinations return `Unsupported`; the caller
    /// rejects them with `MirError::unsupported` rather than emitting partial iteration MIR.
    pub(in crate::lower) fn classify_collection_itera(
        &self,
        ty: TypeId,
        mode: HirForMode,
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
                    Some(rank)
                        if matches!(mode, HirForMode::From | HirForMode::Ref)
                            && has_coordinates
                            && rank == coordinate_count =>
                    {
                        CollectionIteraKind::Shaped { element: *elem, rank, literal, matrix: false }
                    }
                    Some(1) if matches!(mode, HirForMode::From) && !has_coordinates => {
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
                if matches!(mode, HirForMode::From | HirForMode::Ref)
                    && has_coordinates
                    && coordinate_count == 2
                    && literal_matrix
                {
                    CollectionIteraKind::Shaped { element: *elem, rank: 2, literal: dimensions, matrix: true }
                } else {
                    CollectionIteraKind::Unsupported
                }
            }
            // Index iteration needs no split. Value splits cost N(N+1)/2 lanes; cap them
            // at ten and fall back to runtime loops for larger or unknown list capacities.
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. }
                if matches!(mode, HirForMode::Ref) =>
            {
                CollectionIteraKind::Array(*element)
            }
            Type::BoundedArray { element, capacity } => {
                let literal_n = if matches!(mode, HirForMode::From) {
                    i64s_from_literal_index(*capacity, self.types).and_then(|dims| dims.first().copied())
                } else {
                    None
                };
                match literal_n {
                    Some(n) if (0..=10).contains(&n) => CollectionIteraKind::BoundedArray(*element, n),
                    Some(_) => CollectionIteraKind::Array(*element),
                    None if matches!(mode, HirForMode::From) => CollectionIteraKind::Array(*element),
                    None => CollectionIteraKind::Unsupported,
                }
            }
            Type::BoundedBytes { capacity } | Type::BoundedAscii { capacity } | Type::BoundedString { capacity } => {
                let literal_n = if matches!(mode, HirForMode::From) {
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
            Type::Primitive(Primitive::Bytes) if matches!(mode, HirForMode::From) => {
                match self.scalar_buffer_element(normalized) {
                    Some(element) => CollectionIteraKind::Bytes(element),
                    None => CollectionIteraKind::Unsupported,
                }
            }
            Type::Primitive(Primitive::String) if matches!(mode, HirForMode::From) => self
                .types
                .find_bounded_string_one()
                .map_or(CollectionIteraKind::Unsupported, CollectionIteraKind::Text),
            Type::Primitive(Primitive::Ascii) if matches!(mode, HirForMode::From) => self
                .types
                .find_bounded_ascii_one()
                .map_or(CollectionIteraKind::Unsupported, CollectionIteraKind::Text),
            // Queue/stack walks expose values only; no index iteration is invented here.
            Type::Queue(item) | Type::BoundedQueue { element: item, .. } if matches!(mode, HirForMode::From) => {
                CollectionIteraKind::Queue(*item)
            }
            Type::Stack(item) | Type::BoundedStack { element: item, .. } if matches!(mode, HirForMode::From) => {
                CollectionIteraKind::Stack(*item)
            }
            Type::Map(key, value) | Type::Ledger(key, value) if matches!(mode, HirForMode::From) && has_coordinates => {
                CollectionIteraKind::MapEntries { key: *key, value: *value }
            }
            Type::Set(element) if matches!(mode, HirForMode::From) => CollectionIteraKind::SetElements(*element),
            Type::Map(key, _) | Type::Ledger(key, _) if matches!(mode, HirForMode::Ref) => {
                CollectionIteraKind::MapKeys(*key)
            }
            Type::Map(_, value) | Type::Ledger(_, value) if matches!(mode, HirForMode::From) => {
                CollectionIteraKind::MapValues(*value)
            }
            Type::Ref(_, inner) => self.classify_collection_itera(*inner, mode, coordinate_count),
            Type::Cursor(value) if matches!(mode, HirForMode::From) => CollectionIteraKind::Cursor(*value),
            Type::AsyncCursor(value, _) if matches!(mode, HirForMode::From) => CollectionIteraKind::AsyncCursor(*value),
            _ => CollectionIteraKind::Unsupported,
        }
    }

    /// Read a rank without requiring literal extents; a bare size parameter is unknown.
    /// A tuple gives its arity, while scalar literal/runtime/affine/divided axes give one.
    pub(in crate::lower) fn tensor_shape_rank(&self, shape: IndexId) -> Option<usize> {
        match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => Some(dims.len()),
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Divide { .. } => Some(1),
            _ => None,
        }
    }

    // Structural equality is evidence only for definite axes, never holes or
    // ranges that merely describe independent possible extents.
    pub(in crate::lower) fn device_lockstep_shape_is_definite(&self, shape: IndexId) -> bool {
        fn axis(types: &radix_types::TypeTable, id: IndexId) -> bool {
            use radix_types::IndexExpr;
            if radix_types::evaluate_index_dimension(id, types).is_err() {
                return false;
            }
            match types.get_index(id) {
                IndexExpr::Literal(_) | IndexExpr::Param(_) | IndexExpr::Runtime(_) => true,
                IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => axis(types, *base),
                IndexExpr::Divide { numerator, divisor } => *divisor != 0 && axis(types, *numerator),
                IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                    axis(types, *lhs) && axis(types, *rhs)
                }
                _ => false,
            }
        }
        match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => !dims.is_empty() && dims.iter().all(|id| axis(self.types, *id)),
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Divide { .. } => axis(self.types, shape),
            _ => false,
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
    pub(in crate::lower) fn tensor_axis_bounds(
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
        if self.is_device_lowering() {
            return self.tensor_axis_extents(tensor, None, rank, span);
        }
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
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
                vec![
                    shape_value.clone(),
                    MirOperand::Constant(MirConstant::Int(i64::try_from(axis).ok()?)),
                ],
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
    pub(super) fn enum_member_variants(&self, source: &HirExpression, mode: HirForMode) -> Option<Vec<DefId>> {
        if !matches!(mode, HirForMode::From) {
            return None;
        }
        let HirExpressionKind::Path(def_id) = &source.kind else {
            return None;
        };
        self.context.frozen.enums.enum_variants.get(def_id).cloned()
    }

    /// Construct empty-payload enum members in declaration order as a list operand.
    /// Caller must supply unit variants and their enum type; no payload check occurs
    /// here. Missing list type is diagnosed. Returns the operand and its list type.
    pub(super) fn construct_enum_member_list(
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
    pub(super) fn lower_array_itera(&mut self, iter: &ArrayIteraLowering<'_>) -> Option<()> {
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
        let collection_kind = match (&enum_member_array, interval_element) {
            (Some(_), _) => CollectionIteraKind::Array(iter_ty),
            (None, Some(element)) => CollectionIteraKind::Array(element),
            (None, None) => self.classify_collection_itera(iter_ty, iter.mode, iter.coordinates.len()),
        };
        if matches!(&collection_kind, CollectionIteraKind::Unsupported) {
            let is_map = matches!(self.normalized_type(iter_ty), Type::Map(_, _) | Type::Ledger(_, _));
            self.errors.push(MirError::not_yet(
                iter.iter.span,
                if matches!(iter.mode, HirForMode::From) && is_map {
                    "itera ex over tabula before map value iteration MIR lowering"
                } else {
                    "itera collection before iterator MIR lowering"
                },
            ));
            return None;
        }

        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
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
                None => {
                    if let Some(&(local, _)) = self.captured_head_values.get(&iter.iter.id) {
                        MirOperand::Place(MirPlace::local(local))
                    } else {
                        self.lower_expr_value(iter.iter)?
                    }
                }
            },
        };
        let inbound_frame = self.inbound_frame_cursor(&collection, &collection_kind);
        let inbound_walk = inbound_frame.is_some() && iter.coordinates.len() <= 1;
        let stepped_callee = if inbound_walk {
            None
        } else {
            self.mark_stepped_cursor_stream(&collection, &collection_kind, iter.mode)
        };
        if let Some(capture) = iter.capture {
            let next = self.fresh_block(iter.span);
            self.capture_comma_head_values(capture, next)?;
            self.switch_to(next);
        }
        if let Some((frame, element, handle)) = inbound_frame
            && inbound_walk
        {
            return self.lower_inbound_frame_cursor_itera(iter, frame, element, handle);
        }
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
                    MirIntrinsic::Channel(radix_mir::MirSermoOp::DrainCursor),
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
                .frozen
                .callables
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
                let binding_ty = if matches!(iter.mode, HirForMode::Ref) {
                    numerus
                } else {
                    item_ty
                };
                (collection, binding_ty, matches!(iter.mode, HirForMode::Ref))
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
                self.errors.push(MirError::not_yet(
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
                Type::BoundedAscii { .. } | Type::BoundedString { .. }
            );
            if self.is_device_lowering() {
                return self.lower_bounded_array_itera_kernel_reduction(
                    iter,
                    &iteration_place,
                    binding_ty,
                    *capacity,
                    text,
                );
            }
            return self.lower_bounded_array_itera_split(iter, iteration_place, binding_ty, *capacity, text);
        }

        let index = self.next_local_id();
        self.storage
            .locals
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
        self.storage.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: binding_ty,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: binding_ty });
        if let (
            CollectionIteraKind::Array(_)
            | CollectionIteraKind::Queue(_)
            | CollectionIteraKind::Stack(_)
            | CollectionIteraKind::SetElements(_)
            | CollectionIteraKind::Text(_)
            | CollectionIteraKind::Bytes(_)
            | CollectionIteraKind::Cursor(_)
            | CollectionIteraKind::AsyncCursor(_)
            | CollectionIteraKind::MapValues(_)
            | CollectionIteraKind::Tensor(_, _),
            [(coordinate, _)],
        ) = (&collection_kind, iter.coordinates)
        {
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
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostics.map_changed_size));
            let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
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
                length,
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
        let value =
            if let (CollectionIteraKind::MapEntries { key, .. }, Some(map_place)) = (&collection_kind, entries_map) {
                let mut key_place = iteration_place;
                key_place
                    .projections
                    .push(MirProjection::Index(source_index));
                self.lower_map_entry_key_binding(iter, *key, key_place, map_place)
            } else if let CollectionIteraKind::MapKeys(key) = &collection_kind
                && !iter.coordinates.is_empty()
            {
                let mut key_place = iteration_place;
                key_place
                    .projections
                    .push(MirProjection::Index(source_index));
                let key_local = self.bind_map_key_coordinates(iter, *key, key_place);
                MirOperand::Place(MirPlace::local(key_local))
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
        self.scopes.breakables.push(BreakableContext {
            lane_exit: None,
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: iter.hir_id,
            target_id: iter.target_id,
        });
        self.lower_guarded_loop_body(iter.body, iter.guard_prelude_len, iter.guard, iter.filter)?;
        self.scopes.breakables.pop();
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
            let unit = MirType::semantic(self.types.primitive(Primitive::Void));
            self.lower_failable_call(MirCallee::Value(operand), Vec::new(), unit, err_ty, None, iter.span);
        }
        Some(())
    }

    /// Lower aligned list sources using one shared index and no truncation.
    ///
    /// Requires nonempty `sources`, one binder per source, and at most one coordinate
    /// from analysis; the coordinate, if present, names the shared counter. Sources
    /// are materialized left to right, then every length is compared with the first.
    /// Mismatch emits a runtime panic edge before any iteration executes. A head of
    /// direct interval sources lowers as one aligned range walk
    /// ([`Self::lower_itera_lockstep_ranges`]); mixed direct ranges and collections
    /// use guarded cursors. Ranges held in bindings are refused before lowering.
    ///
    /// # Errors
    /// Empty or mismatched heads, multiple coordinates, missing types, non-list
    /// sources, non-`vacuum` results, or failed lowering return `None`; successful
    /// construction returns unit, not proof of runtime lengths.
    pub(in crate::lower) fn lower_itera_lockstep_expr(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_itera_lockstep_expr_with_capture(sources, coordinates, bindings, body, expr, None)
    }

    pub(in crate::lower) fn lower_itera_lockstep_expr_with_capture(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
        capture: Option<&[(&HirExpression, MirType)]>,
    ) -> Option<MirOperand> {
        if self.is_lane_region(expr) {
            return self.lower_lockstep_lane_head(expr);
        }
        if self.is_device_lowering() && matches!(&expr.kind, HirExpressionKind::ForLockstep { thread: Some(_), .. }) {
            return self.refuse_lockstep_lane(expr.span, "lockstep lane is not the selected launch region");
        }
        let thread = match &expr.kind {
            HirExpressionKind::ForLockstep { thread, .. } => *thread,
            _ => None,
        };
        self.with_lane_owner(thread, expr.id, |builder, target_id| {
            builder.lower_itera_lockstep_expr_with_target(
                sources,
                coordinates,
                bindings,
                body,
                expr,
                capture,
                target_id,
            )
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "lockstep entry threads optional capture and control target id"
    )]
    fn lower_itera_lockstep_expr_with_target(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
        capture: Option<&[(&HirExpression, MirType)]>,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::not_yet(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        // All direct range heads use the range cursor path.
        if sources.len() >= 2
            && sources.len() == bindings.len()
            && sources
                .iter()
                .all(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
        {
            return self.lower_itera_lockstep_ranges(sources, coordinates, bindings, body, expr, capture, target_id);
        }
        // Mixed direct range and collection heads share the guarded cursor path.
        if !self.is_device_lowering()
            && !matches!(&expr.kind, HirExpressionKind::ForLockstep { thread: Some(_), .. })
            && sources.len() >= 2
            && sources.len() == bindings.len()
            && sources
                .iter()
                .any(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
            && sources
                .iter()
                .any(|source| !matches!(source.kind, HirExpressionKind::Range { .. }))
        {
            return self.lower_mixed_lockstep(sources, coordinates, bindings, body, expr, capture, target_id);
        }
        // Inspect the entire head before evaluating any source, including
        // ranges held in bindings rather than written as literals.
        for source in sources {
            match &source.kind {
                HirExpressionKind::Range { step: Some(step), implied_start: true, .. } => {
                    self.errors.push(MirError::not_yet(
                        step.span,
                        "iteration implied range with authored step before MIR lowering",
                    ));
                    return None;
                }
                _ if matches!(source.kind, HirExpressionKind::Range { .. })
                    || source.ty.is_some_and(|ty| {
                        let ty = match self.normalized_type(ty) {
                            Type::Ref(_, inner) => *inner,
                            _ => ty,
                        };
                        matches!(self.normalized_type(ty), Type::Range(..))
                    }) =>
                {
                    self.errors
                        .push(MirError::not_yet(source.span, "iteration source before lista MIR lowering"));
                    return None;
                }
                _ => {}
            }
        }
        // Reject malformed or unsupported heads before emitting any source.
        if coordinates.len() > 1 {
            self.errors
                .push(MirError::not_yet(expr.span, "iteration coordinate arity before MIR lowering"));
            return None;
        }
        if sources.len() < 2 || sources.len() != bindings.len() {
            self.errors.push(MirError::not_yet(
                expr.span,
                "iteration source and binder arity before MIR lowering",
            ));
            return None;
        }
        for source in sources {
            let Some(source_ty) = source.ty else {
                self.errors
                    .push(MirError::missing_type(source.span, "iteration collection source"));
                return None;
            };
            let semantic = match self.normalized_type(source_ty) {
                Type::Ref(_, inner) => *inner,
                _ => source_ty,
            };
            if !matches!(
                self.types.get(semantic),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Tensor(..)
            ) {
                self.errors
                    .push(MirError::not_yet(source.span, "iteration source before lista MIR lowering"));
                return None;
            }
        }
        // Device loops cannot perform the host mismatch trap. Require explicit,
        // matching extent evidence before evaluating any source.
        if self.is_device_lowering() {
            let mut first_shape = None;
            for source in sources {
                let source_ty = source.ty?;
                let semantic = match self.normalized_type(source_ty) {
                    Type::Ref(_, inner) => *inner,
                    _ => source_ty,
                };
                let Type::Tensor(_, shape) = self.types.get(semantic) else {
                    self.errors
                        .push(MirError::not_yet(source.span, "device lockstep source before MIR lowering"));
                    return None;
                };
                if !self.device_lockstep_shape_is_definite(*shape) {
                    self.errors.push(MirError::not_yet(
                        source.span,
                        "device lockstep tensor rank before MIR lowering",
                    ));
                    return None;
                }
                if let Some(first) = first_shape {
                    if !self.types.index_equals(first, *shape) {
                        self.errors.push(MirError::not_yet(
                            source.span,
                            "device lockstep equal lengths before MIR lowering",
                        ));
                        return None;
                    }
                } else {
                    first_shape = Some(*shape);
                }
            }
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let mut collections = Vec::with_capacity(sources.len());
        // A device body has no `Length` or `TensorFlatten` lane form. A tensor source's element
        // count is the product of its axis extents instead, and its cells are read through one
        // linear `Index` projection, so no flatten copy is needed. Sources that are not tensors,
        // or whose rank is unknown or zero, are refused by name before any host intrinsic emits.
        let mut device_counts: Option<Vec<MirOperand>> = self.is_device_lowering().then(Vec::new);
        for source in sources {
            let Some(source_ty) = source.ty else {
                self.errors
                    .push(MirError::missing_type(source.span, "iteration collection source"));
                return None;
            };
            let semantic = match self.normalized_type(source_ty) {
                Type::Ref(_, inner) => *inner,
                _ => source_ty,
            };
            if device_counts.is_some() && !matches!(self.types.get(semantic), Type::Tensor(..)) {
                self.errors
                    .push(MirError::not_yet(source.span, "device lockstep source before MIR lowering"));
                return None;
            }
            let (element, needs_flatten, literal_shape, rank) = match self.types.get(semantic) {
                Type::Array(inner)
                | Type::BoundedArray { element: inner, .. }
                | Type::RangedArray { element: inner, .. } => (*inner, false, None, None),
                Type::Tensor(inner, shape) => {
                    let literal_shape = i64s_from_literal_index(*shape, self.types);
                    let rank = literal_shape
                        .as_ref()
                        .map(Vec::len)
                        .or_else(|| self.tensor_shape_rank(*shape));
                    if device_counts.is_some() {
                        // The extent product and the linear tensor read both need a known,
                        // non-empty rank; rank zero has no product and no cell read.
                        match rank {
                            Some(rank) if rank > 0 => (*inner, false, literal_shape, Some(rank)),
                            _ => {
                                self.errors.push(MirError::not_yet(
                                    source.span,
                                    "device lockstep tensor rank before MIR lowering",
                                ));
                                return None;
                            }
                        }
                    } else {
                        (*inner, rank != Some(1), literal_shape, rank)
                    }
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(source.span, "iteration source before lista MIR lowering"));
                    return None;
                }
            };
            let collection = if let Some(&(local, _)) = self.captured_head_values.get(&source.id) {
                MirOperand::Place(MirPlace::local(local))
            } else {
                self.lower_expr_value(source)?
            };
            let (collection, collection_ty) = if needs_flatten {
                let Some(flat_ty) = self.types.find_array(element) else {
                    self.errors.push(MirError::not_yet(
                        source.span,
                        "iteration tensor flatten requires interned list element type",
                    ));
                    return None;
                };
                let flat_ty = MirType::semantic(flat_ty);
                let flat = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                    vec![collection],
                    flat_ty,
                    source.span,
                );
                (flat, flat_ty)
            } else {
                (collection, MirType::semantic(semantic))
            };
            let place = self.materialize_operand_place(collection, collection_ty, source.span);
            if let Some(counts) = device_counts.as_mut() {
                let Some(rank) = rank else {
                    return None;
                };
                let bounds = self.tensor_axis_bounds(&place, literal_shape.as_deref(), rank, source.span)?;
                let mut count = bounds[0].clone();
                for bound in &bounds[1..] {
                    count = self.binary_temp(MirBinOp::Mul, count, bound.clone(), numerus, source.span);
                }
                counts.push(count);
            }
            collections.push((place, MirType::semantic(element)));
        }

        if let Some(capture) = capture {
            let next = self.fresh_block(expr.span);
            self.capture_comma_head_values(capture, next)?;
            self.switch_to(next);
        }
        let first_length = match &device_counts {
            Some(counts) => counts[0].clone(),
            None => self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(collections[0].0.clone())],
                numerus,
                expr.span,
            ),
        };
        if !self.current_is_open() {
            return None;
        }
        let mismatch_message =
            MirOperand::Constant(MirConstant::String(self.context.diagnostics.lockstep_length_mismatch));
        for (place, _) in if device_counts.is_some() {
            &collections[0..0]
        } else {
            &collections[1..]
        } {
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
            let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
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
        self.storage.locals.push(MirLocalDecl {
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
            self.storage.locals.push(MirLocalDecl {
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
        self.scopes.breakables.push(BreakableContext {
            lane_exit: matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))).then_some(increment_id),
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: Some(expr.id),
            target_id,
        });
        let (guard_prelude_len, guard, filter) = super::loop_guards(expr);
        self.lower_guarded_loop_body(body, guard_prelude_len, guard, filter)?;
        self.scopes.breakables.pop();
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

    /// Lower aligned range sources with one shared member index and no truncation.
    ///
    /// This static path requires direct intervals with constant bounds and
    /// strides. Each axis settles as constants in source order: `start`, `end`,
    /// and the stride magnitude. A non-positive literal authored stride traps
    /// `range step must be positive` at entry, even when the walk is empty. The
    /// shared index runs `0 .. length`; binder `k` takes its axis's `k`-th member
    /// `start ± k * stride`, with direction from the written head. The loop body
    /// runs once per shared member; `perge` advances and `rumpe` leaves.
    ///
    /// Nonliteral entries, large counts, and out-of-carrier endpoints use
    /// guarded cursors so entry evaluation and overflow checks are retained.
    /// The indexed path refuses unrepresentable literal starts or strides.
    #[expect(
        clippy::too_many_arguments,
        reason = "lockstep range lowering carries optional capture and target id"
    )]
    fn lower_itera_lockstep_ranges(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
        capture: Option<&[(&HirExpression, MirType)]>,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<MirOperand> {
        let span = expr.span;
        if coordinates.len() > 1 {
            self.errors
                .push(MirError::not_yet(span, "iteration coordinate arity before MIR lowering"));
            return None;
        }
        if sources.len() != bindings.len() {
            self.errors
                .push(MirError::not_yet(span, "iteration source and binder arity before MIR lowering"));
            return None;
        }
        // Constant folding is mathematical and may hide a trapping intermediate
        // operation (or a narrowing conversion). Only signed literals can be
        // elided safely; evaluate every other expression on the checked path.
        let literal = |value: &HirExpression| match &value.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_)) => true,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                matches!(inner.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Int(n)) if i64::try_from(n).is_ok())
            }
            _ => false,
        };
        if sources.iter().any(|source| match &source.kind {
            HirExpressionKind::Range { start, end, step, .. } => {
                !literal(start) || !literal(end) || step.as_deref().is_some_and(|step| !literal(step))
            }
            _ => false,
        }) {
            return self.lower_dynamic_lockstep_ranges(sources, coordinates, bindings, body, expr, capture, target_id);
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let mut axes = Vec::with_capacity(sources.len());
        for source in sources {
            let HirExpressionKind::Range { start, end, step, kind, descending, .. } = &source.kind else {
                self.errors
                    .push(MirError::not_yet(source.span, "iteration source before lista MIR lowering"));
                return None;
            };
            let start_value = radix_semantic_core::passes::const_int_value(start);
            let end_value = radix_semantic_core::passes::const_int_value(end);
            let (start_value, end_value) = match (start_value, end_value) {
                (Some(start), Some(end)) => (start, end),
                _ => {
                    self.errors.push(MirError::not_yet(
                        source.span,
                        "iteration lockstep range bound before MIR lowering",
                    ));
                    return None;
                }
            };
            let stride = match step.as_deref() {
                Some(step) => match radix_semantic_core::passes::const_int_value(step) {
                    Some(value) => value,
                    None => {
                        self.errors.push(MirError::not_yet(
                            step.span,
                            "iteration lockstep range stride before MIR lowering",
                        ));
                        return None;
                    }
                },
                None => 1,
            };
            let inclusive = matches!(kind, HirRangeKind::Inclusive);
            let authored = step.is_some();
            let length = literal_walk_length(start_value, end_value, stride, inclusive);
            let seed = if *descending && length.is_some_and(|length| length > 0) {
                match kind {
                    HirRangeKind::Exclusive => end_value - 1,
                    HirRangeKind::Inclusive => end_value,
                }
            } else {
                start_value
            };
            let (start, stride) = match (i64::try_from(seed), i64::try_from(stride)) {
                (Ok(start), Ok(stride)) => (start, stride),
                _ => {
                    self.errors.push(MirError::not_yet(
                        source.span,
                        "iteration lockstep range bound before MIR lowering",
                    ));
                    return None;
                }
            };
            // The indexed path elides constant endpoint evaluation. An endpoint
            // outside the walk carrier must instead take the checked entry path.
            if i64::try_from(end_value).is_err() {
                return self.lower_dynamic_lockstep_ranges(
                    sources,
                    coordinates,
                    bindings,
                    body,
                    expr,
                    capture,
                    target_id,
                );
            }
            axes.push(LockstepRangeAxis { start, stride, authored, ascending: !*descending, length });
            // Inspect every axis before emitting a trap. A later dynamic bound or
            // stride must not be silently skipped by the static-only path.
        }
        // An authored stride is validated positive at entry, even when the walk
        // is empty: the trap precedes the loop so no member is ever produced.
        if axes.iter().any(|axis| axis.authored && axis.stride <= 0) {
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostics.range_step_not_positive));
            let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
                },
                span,
            });
            // Keep the frontier sealed: later statements cannot execute after this trap.
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        // The checker rejects unequal literal extents. Defend this invariant
        // here as well rather than silently lowering an unequal-length walk.
        let Some(lengths) = axes
            .iter()
            .map(|axis| axis.length)
            .collect::<Option<Vec<_>>>()
        else {
            return self.lower_dynamic_lockstep_ranges(sources, coordinates, bindings, body, expr, capture, target_id);
        };
        if !lengths.iter().all(|length| *length == lengths[0]) {
            self.errors
                .push(MirError::not_yet(span, "iteration lockstep range length before MIR lowering"));
            return None;
        }
        let Ok(shared_length) = i64::try_from(lengths[0]) else {
            return self.lower_dynamic_lockstep_ranges(sources, coordinates, bindings, body, expr, capture, target_id);
        };
        // The indexed offset is multiplied in signed i64 before the start is
        // applied. A representable final member alone does not prove that
        // intermediate multiplication is representable.
        for axis in &axes {
            let offset = i128::from((shared_length - 1).max(0)) * i128::from(axis.stride);
            let last = if axis.ascending {
                i128::from(axis.start) + offset
            } else {
                i128::from(axis.start) - offset
            };
            if i64::try_from(offset).is_err() || (shared_length > 0 && i64::try_from(last).is_err()) {
                return self.lower_dynamic_lockstep_ranges(
                    sources,
                    coordinates,
                    bindings,
                    body,
                    expr,
                    capture,
                    target_id,
                );
            }
        }

        if let Some(capture) = capture {
            let next = self.fresh_block(span);
            self.capture_comma_head_values(capture, next)?;
            self.switch_to(next);
        }
        // An empty walk lowers no loop, except as an admitted carried fold's innermost loop:
        // its private step and zero-count marker still need the index, binder locals and blocks.
        if shared_length == 0 && !self.lockstep_is_carried_fold_innermost(expr.id) {
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        let index = self.next_local_id();
        let coordinate_name = coordinates.first().map(|(_, name)| *name);
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: coordinate_name, ty: numerus, mutable: true, span });
        if let Some((coordinate_def, _)) = coordinates.first() {
            self.bindings
                .insert(*coordinate_def, LocalBinding { local: index, ty: numerus });
        }
        self.assign(MirPlace::local(index), MirOperand::Constant(MirConstant::Int(0)), numerus, span);

        let mut binder_locals = Vec::with_capacity(bindings.len());
        for (binding_def, binding_name) in bindings {
            let binding = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: binding,
                name: Some(*binding_name),
                ty: numerus,
                mutable: true,
                span,
            });
            self.bindings
                .insert(*binding_def, LocalBinding { local: binding, ty: numerus });
            binder_locals.push(binding);
        }

        let cond_id = self.fresh_block(span);
        let body_id = self.fresh_block(body.span);
        let increment_id = self.fresh_block(span);
        let after_id = self.fresh_block(span);
        // A carried fold's innermost lockstep walk records its range for the step routes.
        self.record_carried_lockstep_range(
            MirOperand::Constant(MirConstant::Int(shared_length)),
            index,
            body_id,
            increment_id,
            after_id,
            expr.id,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        self.switch_to(cond_id);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(shared_length)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: after_id },
            span,
        );

        self.switch_to(body_id);
        for (axis, binder) in axes.iter().zip(binder_locals.iter()) {
            let scaled = self.binary_temp(
                MirBinOp::Mul,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(axis.stride)),
                numerus,
                span,
            );
            let member = if axis.ascending {
                self.binary_temp(
                    MirBinOp::Add,
                    MirOperand::Constant(MirConstant::Int(axis.start)),
                    scaled,
                    numerus,
                    span,
                )
            } else {
                self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Constant(MirConstant::Int(axis.start)),
                    scaled,
                    numerus,
                    span,
                )
            };
            self.assign(MirPlace::local(*binder), member, numerus, span);
        }
        self.scopes.breakables.push(BreakableContext {
            lane_exit: matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))).then_some(increment_id),
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: Some(expr.id),
            target_id,
        });
        let (guard_prelude_len, guard, filter) = super::loop_guards(expr);
        self.lower_guarded_loop_body(body, guard_prelude_len, guard, filter)?;
        self.scopes.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);

        if self.range_increment_has_predecessor(increment_id) {
            self.switch_to(increment_id);
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(1)),
                numerus,
                span,
            );
            self.assign(MirPlace::local(index), next, numerus, span);
            self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
        } else {
            self.seal_unreachable(increment_id, span);
        }

        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Whether `hir_id` is the active carried fold's innermost loop, lowered at the fold's own
    /// breakable depth.
    fn lockstep_is_carried_fold_innermost(&self, hir_id: HirId) -> bool {
        self.scopes.carried_reduces.last().is_some_and(|frame| {
            frame.innermost_loop_ids.as_slice() == [hir_id]
                && self.scopes.breakables.len() == frame.entry_breakables_len
        })
    }

    /// Record the aligned count and unit stride for a carried fold's lockstep loop.
    fn record_carried_lockstep_range(
        &mut self,
        count: MirOperand,
        index: MirLocalId,
        body_id: MirBlockId,
        increment_id: MirBlockId,
        after_id: MirBlockId,
        hir_id: HirId,
        span: Span,
    ) {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        if !self.lockstep_is_carried_fold_innermost(hir_id) {
            return;
        }
        let store = |builder: &mut Self, value: MirOperand| {
            let id = builder.next_local_id();
            builder
                .storage
                .locals
                .push(MirLocalDecl { id, name: None, ty: numerus, mutable: false, span });
            builder.assign(MirPlace::local(id), value, numerus, span);
            id
        };
        let stride = store(self, MirOperand::Constant(MirConstant::Int(1)));
        let bound = store(self, count);
        let Some(frame) = self.scopes.carried_reduces.last_mut() else {
            return;
        };
        frame.range = Some(radix_mir::validate::MirCarriedRange {
            entry: self.signature.parent_function_id,
            state: frame.state_local,
            start: index,
            bound,
            stride,
            inclusive: false,
            counter: index,
            body: body_id,
            latch: increment_id,
            exit: after_id,
            replacements: Vec::new(),
            step: None,
        });
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mixed lockstep lowering carries optional capture and target id"
    )]
    fn lower_mixed_lockstep(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
        capture: Option<&[(&HirExpression, MirType)]>,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<MirOperand> {
        enum Axis {
            Range(
                MirLocalId,
                MirLocalId,
                MirLocalId,
                HirRangeKind,
                Option<super::RangeGuardParts>,
                bool,
                bool,
                MirType,
                MirType,
            ),
            Collection(MirPlace, MirType),
        }
        let span = expr.span;
        if coordinates.len() > 1 || self.lockstep_is_carried_fold_innermost(expr.id) {
            self.errors.push(MirError::not_yet(
                span,
                "mixed lockstep coordinate or carried fold before MIR lowering",
            ));
            return None;
        }
        // Reject unsupported carriers before emitting any source effects.
        for source in sources {
            if matches!(source.kind, HirExpressionKind::Range { .. }) {
                if !source
                    .ty
                    .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Range(..)))
                {
                    self.errors
                        .push(MirError::missing_type(source.span, "iteration range element"));
                    return None;
                }
                continue;
            }
            let Some(ty) = source.ty else {
                self.errors
                    .push(MirError::missing_type(source.span, "iteration collection source"));
                return None;
            };
            let semantic = match self.normalized_type(ty) {
                Type::Ref(_, inner) => *inner,
                _ => ty,
            };
            if !matches!(
                self.types.get(semantic),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Tensor(..)
            ) {
                self.errors.push(MirError::not_yet(
                    source.span,
                    "iteration collection source before MIR lowering",
                ));
                return None;
            }
        }
        let number = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let local = |this: &mut Self| {
            let id = this.next_local_id();
            this.storage
                .locals
                .push(MirLocalDecl { id, name: None, ty: number, mutable: true, span });
            id
        };
        let mut axes = Vec::with_capacity(sources.len());
        for source in sources {
            if let HirExpressionKind::Range { start, end, step, kind, implied_start, descending, .. } = &source.kind {
                let step_ty = self.ascending_wide_step_ty(start, end, step.as_deref(), *descending, number);
                let index = local(self);
                let bound = local(self);
                let stride = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: stride, name: None, ty: step_ty, mutable: true, span });
                self.lower_range_bound(start, MirPlace::local(index), number)?;
                if !self.current_is_open() {
                    return None;
                }
                self.lower_range_bound(end, MirPlace::local(bound), number)?;
                if !self.current_is_open() {
                    return None;
                }
                let facts = self
                    .range_facts(start, end, step.as_deref(), number, *implied_start)
                    .with_ascending_only();
                let next = self.fresh_block(span);
                self.lower_range_step(index, bound, stride, step.as_deref(), facts, next, boolean, step_ty, span)?;
                self.switch_to(next);
                let guard_next = self.fresh_block(span);
                let guard = if *descending || step_ty != number {
                    None
                } else {
                    self.range_carrier_edges(number).map(|(min, max)| {
                        self.lower_range_guard_parts(
                            stride,
                            min,
                            max,
                            facts.ascending_walk(),
                            guard_next,
                            boolean,
                            number,
                            span,
                        )
                    })
                };
                if guard.is_none() {
                    self.terminate_current(MirTerminatorKind::Goto(guard_next), span);
                }
                self.switch_to(guard_next);
                let source_ty = source.ty?;
                let Type::Range(element, _) = self.normalized_type(source_ty) else {
                    return None;
                };
                let element = MirType::semantic(*element);
                axes.push(Axis::Range(
                    index,
                    bound,
                    stride,
                    *kind,
                    guard,
                    true,
                    *descending,
                    element,
                    step_ty,
                ));
            } else {
                let ty = source.ty?;
                let semantic = match self.normalized_type(ty) {
                    Type::Ref(_, inner) => *inner,
                    _ => ty,
                };
                let (element, flatten) = match self.types.get(semantic) {
                    Type::Array(inner)
                    | Type::BoundedArray { element: inner, .. }
                    | Type::RangedArray { element: inner, .. } => (*inner, false),
                    Type::Tensor(inner, shape) => (
                        *inner,
                        i64s_from_literal_index(*shape, self.types)
                            .as_ref()
                            .map(Vec::len)
                            .or_else(|| self.tensor_shape_rank(*shape))
                            != Some(1),
                    ),
                    _ => return None,
                };
                let value = if let Some(&(local, _)) = self.captured_head_values.get(&source.id) {
                    MirOperand::Place(MirPlace::local(local))
                } else {
                    self.lower_expr_value(source)?
                };
                let (value, ty) = if flatten {
                    let Some(flat_ty) = self.types.find_array(element) else {
                        self.errors.push(MirError::not_yet(
                            source.span,
                            "iteration tensor flatten requires interned list element type",
                        ));
                        return None;
                    };
                    let flat = MirType::semantic(flat_ty);
                    (
                        self.runtime_call_value(
                            MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                            vec![value],
                            flat,
                            source.span,
                        ),
                        flat,
                    )
                } else {
                    (value, MirType::semantic(semantic))
                };
                // Copy even a place into fresh storage before evaluating the next source.
                let temp = self.push_temp(ty, source.span);
                self.assign(MirPlace::temp(temp), value, ty, source.span);
                axes.push(Axis::Collection(MirPlace::temp(temp), MirType::semantic(element)));
            }
        }
        if let Some(capture) = capture {
            let next = self.fresh_block(span);
            self.capture_comma_head_values(capture, next)?;
            self.switch_to(next);
        }
        let mut keys = Vec::new();
        let mut length = None;
        for axis in &axes {
            let key = match axis {
                Axis::Range(index, bound, stride, kind, _, implied, _, _, step_ty) => {
                    if *step_ty != number {
                        self.wide_lockstep_extent_key(*index, *bound, *stride, *step_ty, *kind, span)
                    } else {
                        self.lockstep_extent_key(*index, *bound, *stride, *kind, *implied, span)
                    }
                }
                Axis::Collection(place, _) => {
                    let count = self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::Length),
                        vec![MirOperand::Place(place.clone())],
                        number,
                        span,
                    );
                    if length.is_none() {
                        length = Some(count.clone());
                    }
                    let start = local(self);
                    let end = local(self);
                    let step = local(self);
                    self.assign(MirPlace::local(start), MirOperand::Constant(MirConstant::Int(0)), number, span);
                    self.assign(MirPlace::local(end), count, number, span);
                    self.assign(MirPlace::local(step), MirOperand::Constant(MirConstant::Int(1)), number, span);
                    self.lockstep_extent_key(start, end, step, HirRangeKind::Exclusive, true, span)
                }
            };
            keys.push(key);
        }
        self.guard_lockstep_extent_keys(&keys, span);
        let coordinate = local(self);
        if let Some((def, _)) = coordinates.first() {
            self.bindings
                .insert(*def, LocalBinding { local: coordinate, ty: number });
        }
        self.assign(
            MirPlace::local(coordinate),
            MirOperand::Constant(MirConstant::Int(0)),
            number,
            span,
        );
        let mut binders = Vec::new();
        for ((def, name), axis) in bindings.iter().zip(&axes) {
            let ty = match axis {
                Axis::Range(_, _, _, _, _, _, _, ty, _) => *ty,
                Axis::Collection(_, ty) => *ty,
            };
            let id = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id, name: Some(*name), ty, mutable: true, span });
            self.bindings.insert(*def, LocalBinding { local: id, ty });
            binders.push((id, ty));
        }
        let cond = self.fresh_block(span);
        let body_id = self.fresh_block(body.span);
        let increment = self.fresh_block(span);
        let after = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(cond);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(coordinate)),
            length?,
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_id, else_block: after },
            span,
        );
        self.switch_to(body_id);
        for (axis, (binder, ty)) in axes.iter().zip(binders) {
            let value = match axis {
                Axis::Range(index, bound, stride, kind, _, _, descending, _, _) => {
                    if *descending {
                        let advance = self.binary_temp(
                            MirBinOp::Gt,
                            MirOperand::Place(MirPlace::local(coordinate)),
                            MirOperand::Constant(MirConstant::Int(0)),
                            boolean,
                            span,
                        );
                        let step_block = self.fresh_block(span);
                        let seed_block = self.fresh_block(span);
                        let ready_block = self.fresh_block(span);
                        self.terminate_current(
                            MirTerminatorKind::Branch {
                                condition: advance,
                                then_block: step_block,
                                else_block: seed_block,
                            },
                            span,
                        );
                        self.switch_to(seed_block);
                        let seeded = if matches!(kind, HirRangeKind::Exclusive) {
                            self.binary_temp(
                                MirBinOp::Sub,
                                MirOperand::Place(MirPlace::local(*bound)),
                                MirOperand::Constant(MirConstant::Int(1)),
                                number,
                                span,
                            )
                        } else {
                            MirOperand::Place(MirPlace::local(*bound))
                        };
                        self.assign(MirPlace::local(*index), seeded, number, span);
                        self.terminate_current(MirTerminatorKind::Goto(ready_block), span);
                        self.switch_to(step_block);
                        let stepped = self.binary_temp(
                            MirBinOp::Sub,
                            MirOperand::Place(MirPlace::local(*index)),
                            MirOperand::Place(MirPlace::local(*stride)),
                            number,
                            span,
                        );
                        self.assign(MirPlace::local(*index), stepped, number, span);
                        self.terminate_current(MirTerminatorKind::Goto(ready_block), span);
                        self.switch_to(ready_block);
                    }
                    let value = MirOperand::Place(MirPlace::local(*index));
                    if self.types.equals(ty.semantic_id(), number.semantic_id()) {
                        value
                    } else {
                        self.convert_operand_to(value, number, ty.semantic_id(), span)
                    }
                }
                Axis::Collection(place, _) => {
                    let mut place = place.clone();
                    place
                        .projections
                        .push(MirProjection::Index(MirOperand::Place(MirPlace::local(coordinate))));
                    MirOperand::Place(place)
                }
            };
            self.assign(MirPlace::local(binder), value, ty, span);
        }
        self.scopes.breakables.push(BreakableContext {
            lane_exit: matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))).then_some(increment),
            perge_target: Some(increment),
            rumpe_target: after,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: Some(expr.id),
            target_id,
        });
        let (guard_prelude_len, guard, filter) = super::loop_guards(expr);
        self.lower_guarded_loop_body(body, guard_prelude_len, guard, filter)?;
        self.scopes.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment), span);
        if self.range_increment_has_predecessor(increment) {
            self.switch_to(increment);
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(coordinate)),
                MirOperand::Constant(MirConstant::Int(1)),
                number,
                span,
            );
            self.assign(MirPlace::local(coordinate), next, number, span);
            let ranges: Vec<_> = axes
                .iter()
                .filter_map(|axis| match axis {
                    Axis::Range(index, bound, stride, kind, guard, _, false, _, step_ty) => {
                        Some((*index, *bound, *stride, *kind, guard, *step_ty))
                    }
                    _ => None,
                })
                .collect();
            if ranges.is_empty() {
                self.terminate_current(MirTerminatorKind::Goto(cond), span);
            } else {
                for (i, (index, bound, stride, kind, guard, step_ty)) in ranges.iter().enumerate() {
                    let next = if i + 1 == ranges.len() {
                        cond
                    } else {
                        self.fresh_block(span)
                    };
                    if *step_ty != number {
                        self.lower_ascending_wide_advance(
                            *bound, *index, *stride, *step_ty, *kind, next, after, boolean, number, span,
                        );
                    } else {
                        self.lower_guarded_range_increment(
                            *index,
                            *stride,
                            guard.as_ref(),
                            next,
                            after,
                            boolean,
                            number,
                            span,
                        );
                    }
                    if next != cond {
                        self.switch_to(next);
                    }
                }
            }
        } else {
            self.seal_unreachable(increment, span);
        }
        self.switch_to(after);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    // Compare exact extent keys before walking guarded cursors in parallel.
    // The keys avoid overflowing signed counts spanning the integer carrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "dynamic lockstep lowering carries optional capture and target id"
    )]
    fn lower_dynamic_lockstep_ranges(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
        capture: Option<&[(&HirExpression, MirType)]>,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<MirOperand> {
        use super::range_loop::RangeAdmission;
        let span = expr.span;
        let extract_step = self.lockstep_is_carried_fold_innermost(expr.id)
            && self
                .scopes
                .carried_reduces
                .last()
                .is_some_and(|frame| self.is_device_carried_record(frame.state_ty));
        if extract_step
            && !sources
                .iter()
                .all(super::carried_reduce::carried_step_range_admitted)
        {
            self.refuse_carried_step_range(span);
            return None;
        }
        let number = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut axes = Vec::with_capacity(sources.len());
        for source in sources {
            let HirExpressionKind::Range { start, end, step, kind, implied_start, descending, .. } = &source.kind
            else {
                return None;
            };
            let local = |builder: &mut Self| {
                let id = builder.next_local_id();
                builder
                    .storage
                    .locals
                    .push(MirLocalDecl { id, name: None, ty: number, mutable: true, span });
                id
            };
            let step_ty = self.ascending_wide_step_ty(start, end, step.as_deref(), *descending, number);
            let start_local = local(self);
            let index = local(self);
            let bound = local(self);
            let stride = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: stride, name: None, ty: step_ty, mutable: true, span });
            self.lower_range_bound(start, MirPlace::local(index), number)?;
            if !self.current_is_open() {
                return None;
            }
            self.assign(
                MirPlace::local(start_local),
                MirOperand::Place(MirPlace::local(index)),
                number,
                span,
            );
            self.lower_range_bound(end, MirPlace::local(bound), number)?;
            if !self.current_is_open() {
                return None;
            }
            let facts = self
                .range_facts(start, end, step.as_deref(), number, *implied_start)
                .with_ascending_only();
            let next = self.fresh_block(span);
            self.lower_range_step(index, bound, stride, step.as_deref(), facts, next, boolean, step_ty, span)?;
            self.switch_to(next);
            let guard_next = self.fresh_block(span);
            let guard = if *descending || step_ty != number {
                None
            } else {
                self.range_carrier_edges(number).map(|(min, max)| {
                    self.lower_range_guard_parts(
                        stride,
                        min,
                        max,
                        facts.ascending_walk(),
                        guard_next,
                        boolean,
                        number,
                        span,
                    )
                })
            };
            if guard.is_none() {
                self.terminate_current(MirTerminatorKind::Goto(guard_next), span);
            }
            self.switch_to(guard_next);
            axes.push((
                start_local,
                index,
                bound,
                stride,
                *kind,
                facts.ascending_walk(),
                guard,
                *descending,
                step_ty,
            ));
        }
        if let Some(capture) = capture {
            let next = self.fresh_block(span);
            self.capture_comma_head_values(capture, next)?;
            self.switch_to(next);
        }
        // Every axis has been evaluated and its step validated before any
        // length comparison, including when an earlier axis is empty.
        let keys: Vec<_> = axes
            .iter()
            .map(|(start_local, _, bound, stride, kind, _, _, _, step_ty)| {
                if *step_ty != number {
                    self.wide_lockstep_extent_key(*start_local, *bound, *stride, *step_ty, *kind, span)
                } else {
                    self.lockstep_extent_key(*start_local, *bound, *stride, *kind, true, span)
                }
            })
            .collect();
        self.guard_lockstep_extent_keys(&keys, span);
        let coordinate = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: coordinate,
            name: coordinates.first().map(|(_, n)| *n),
            ty: number,
            mutable: true,
            span,
        });
        if let Some((def, _)) = coordinates.first() {
            self.bindings
                .insert(*def, LocalBinding { local: coordinate, ty: number });
        }
        self.assign(
            MirPlace::local(coordinate),
            MirOperand::Constant(MirConstant::Int(0)),
            number,
            span,
        );
        let mut binders = Vec::new();
        for (def, name) in bindings {
            let id = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id, name: Some(*name), ty: number, mutable: true, span });
            self.bindings
                .insert(*def, LocalBinding { local: id, ty: number });
            binders.push(id);
        }
        let cond = self.fresh_block(span);
        let body_id = self.fresh_block(body.span);
        let increment = self.fresh_block(span);
        let after = self.fresh_block(span);
        if extract_step {
            // Alignment succeeded. For these zero-start, exclusive, unit-stride axes,
            // the shared count is the first evaluated endpoint, clamped at zero.
            let count = self.nonnegative_carried_count(axes[0].2, number, span);
            self.record_carried_lockstep_range(
                MirOperand::Place(MirPlace::local(count)),
                axes[0].1,
                body_id,
                increment,
                after,
                expr.id,
                span,
            );
        }
        let any_descending = axes.iter().any(|axis| axis.7);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        if any_descending {
            // All axes are already proven equal-length by `keys`. Check admission on
            // `axes[0]`, seed descending axes once on entry, and advance on `increment`.
            let seed_block = self.fresh_block(span);
            let (start0, index0, bound0, stride0, kind0, ascending0, _, descending0, _) = &axes[0];
            if *descending0 {
                self.lower_countdown_admission(
                    cond, *start0, *bound0, *index0, *kind0, seed_block, after, boolean, number, span,
                );
            } else {
                self.lower_range_admission(
                    RangeAdmission {
                        cond_id: cond,
                        index: *index0,
                        bound: *bound0,
                        step: *stride0,
                        kind: *kind0,
                        ascending: *ascending0,
                        body: seed_block,
                        exit: after,
                    },
                    boolean,
                    span,
                );
            }
            self.switch_to(seed_block);
            for (_, index, bound, _, kind, _, _, descending, _) in axes.iter().skip(1) {
                if *descending {
                    let seeded = if matches!(kind, HirRangeKind::Exclusive) {
                        self.binary_temp(
                            MirBinOp::Sub,
                            MirOperand::Place(MirPlace::local(*bound)),
                            MirOperand::Constant(MirConstant::Int(1)),
                            number,
                            span,
                        )
                    } else {
                        MirOperand::Place(MirPlace::local(*bound))
                    };
                    self.assign(MirPlace::local(*index), seeded, number, span);
                }
            }
            self.terminate_current(MirTerminatorKind::Goto(body_id), span);
        } else {
            let mut check = cond;
            for (i, (_, index, bound, stride, kind, ascending, _, _, _)) in axes.iter().enumerate() {
                let next = if i + 1 == axes.len() {
                    body_id
                } else {
                    self.fresh_block(span)
                };
                self.lower_range_admission(
                    RangeAdmission {
                        cond_id: check,
                        index: *index,
                        bound: *bound,
                        step: *stride,
                        kind: *kind,
                        ascending: *ascending,
                        body: next,
                        exit: after,
                    },
                    boolean,
                    span,
                );
                check = next;
            }
        }
        self.switch_to(body_id);
        for ((_, index, ..), binder) in axes.iter().zip(binders) {
            self.assign(
                MirPlace::local(binder),
                MirOperand::Place(MirPlace::local(*index)),
                number,
                span,
            );
        }
        self.scopes.breakables.push(BreakableContext {
            lane_exit: matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))).then_some(increment),
            perge_target: Some(increment),
            rumpe_target: after,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: Some(expr.id),
            target_id,
        });
        let (guard_prelude_len, guard, filter) = super::loop_guards(expr);
        self.lower_guarded_loop_body(body, guard_prelude_len, guard, filter)?;
        self.scopes.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment), span);
        if self.range_increment_has_predecessor(increment) {
            self.switch_to(increment);
            if !coordinates.is_empty() {
                let next_coordinate = self.binary_temp(
                    MirBinOp::Add,
                    MirOperand::Place(MirPlace::local(coordinate)),
                    MirOperand::Constant(MirConstant::Int(1)),
                    number,
                    span,
                );
                self.assign(MirPlace::local(coordinate), next_coordinate, number, span);
            }
            if any_descending {
                let advance_rest = self.fresh_block(span);
                let (start0, index0, bound0, stride0, kind0, ascending0, guard0, descending0, step_ty0) = &axes[0];
                if *descending0 {
                    self.lower_countdown_advance(
                        *start0,
                        *index0,
                        *stride0,
                        number,
                        advance_rest,
                        after,
                        boolean,
                        number,
                        span,
                    );
                } else if *step_ty0 != number {
                    self.lower_ascending_wide_advance(
                        *bound0,
                        *index0,
                        *stride0,
                        *step_ty0,
                        *kind0,
                        advance_rest,
                        after,
                        boolean,
                        number,
                        span,
                    );
                } else {
                    let check0 = self.fresh_block(span);
                    self.lower_guarded_range_increment(
                        *index0,
                        *stride0,
                        guard0.as_ref(),
                        check0,
                        after,
                        boolean,
                        number,
                        span,
                    );
                    self.lower_range_admission(
                        RangeAdmission {
                            cond_id: check0,
                            index: *index0,
                            bound: *bound0,
                            step: *stride0,
                            kind: *kind0,
                            ascending: *ascending0,
                            body: advance_rest,
                            exit: after,
                        },
                        boolean,
                        span,
                    );
                }
                self.switch_to(advance_rest);
                for (_, index, bound, stride, kind, _, _, descending, step_ty) in axes.iter().skip(1) {
                    if !*descending && *step_ty != number {
                        let next_rest = self.fresh_block(span);
                        self.lower_ascending_wide_advance(
                            *bound, *index, *stride, *step_ty, *kind, next_rest, after, boolean, number, span,
                        );
                        self.switch_to(next_rest);
                    } else {
                        let next_val = self.binary_temp(
                            if *descending { MirBinOp::Sub } else { MirBinOp::Add },
                            MirOperand::Place(MirPlace::local(*index)),
                            MirOperand::Place(MirPlace::local(*stride)),
                            number,
                            span,
                        );
                        self.assign(MirPlace::local(*index), next_val, number, span);
                    }
                }
                self.terminate_current(MirTerminatorKind::Goto(body_id), span);
            } else {
                for (i, (_, index, bound, stride, kind, _, guard, _, step_ty)) in axes.iter().enumerate() {
                    let next = if i + 1 == axes.len() {
                        cond
                    } else {
                        self.fresh_block(span)
                    };
                    if *step_ty != number {
                        self.lower_ascending_wide_advance(
                            *bound, *index, *stride, *step_ty, *kind, next, after, boolean, number, span,
                        );
                    } else {
                        self.lower_guarded_range_increment(
                            *index,
                            *stride,
                            guard.as_ref(),
                            next,
                            after,
                            boolean,
                            number,
                            span,
                        );
                    }
                    if next != cond {
                        self.switch_to(next);
                    }
                }
            }
        } else {
            self.seal_unreachable(increment, span);
        }
        self.switch_to(after);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Lower a concrete field walk as one straight-line step per unrolled field.
    ///
    /// The subject is evaluated once to a projectable place. Each step binds the
    /// field's spelling as text and that field's own value type, then runs its
    /// body; `continue` (perge) goes to the next step and `break` (rumpe) to the
    /// shared exit. Step order comes from typecheck and is not promised.
    pub(in crate::lower) fn lower_itera_campi_expr(
        &mut self,
        source: &HirExpression,
        name_binding: DefId,
        value_binding: DefId,
        steps: &[radix_hir::HirFieldStep],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::not_yet(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        let Some(source_ty) = source.ty else {
            self.errors
                .push(MirError::missing_type(source.span, "itera field-walk subject"));
            return None;
        };
        let semantic = match self.normalized_type(source_ty) {
            Type::Ref(_, inner) => *inner,
            _ => source_ty,
        };
        let mut fields: FxHashMap<Symbol, TypeId> = FxHashMap::default();
        match self.types.get(semantic) {
            Type::Record(members) => {
                fields.extend(members.iter().map(|(name, field)| (*name, *field)));
            }
            Type::Struct(def_id) => {
                let def_id = *def_id;
                if let Some(declared) = self.context.body_tables.structs.get(&def_id) {
                    fields.extend(declared.iter().map(|field| (field.name, field.ty)));
                } else if let Some(declared) = self.context.body_tables.struct_field_types.get(&def_id) {
                    fields.extend(
                        declared
                            .iter()
                            .map(|(name, field)| (*name, field.semantic_id())),
                    );
                }
            }
            _ => {}
        }
        if fields.is_empty() && !steps.is_empty() {
            self.errors.push(MirError::not_yet(
                source.span,
                "itera field-walk subject before record or genus MIR lowering",
            ));
            return None;
        }
        let value = self.lower_expr_value(source)?;
        let subject = self.materialize_operand_place(value, MirType::semantic(semantic), source.span);
        let text = MirType::semantic(self.types.primitive(Primitive::String));

        let after = self.fresh_block(expr.span);
        let entries: Vec<_> = steps.iter().map(|_| self.fresh_block(expr.span)).collect();
        // A walk with no instance fields has no step to enter: jump straight to
        // the shared exit so the entry block is still terminated.
        let first = entries.first().copied().unwrap_or(after);
        self.terminate_current(MirTerminatorKind::Goto(first), expr.span);
        for (index, step) in steps.iter().enumerate() {
            let entry = entries[index];
            let next = entries.get(index + 1).copied().unwrap_or(after);
            let Some(field_ty) = fields.get(&step.name).copied() else {
                self.errors
                    .push(MirError::missing_type(step.body.span, "itera field-walk step field type"));
                return None;
            };
            let value_ty = MirType::semantic(field_ty);
            self.switch_to(entry);
            let name_local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: name_local,
                name: None,
                ty: text,
                mutable: false,
                span: expr.span,
            });
            self.bindings
                .insert(name_binding, LocalBinding { local: name_local, ty: text });
            self.assign(
                MirPlace::local(name_local),
                MirOperand::Constant(MirConstant::String(step.name)),
                text,
                expr.span,
            );
            let value_local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: value_local,
                name: Some(step.name),
                ty: value_ty,
                mutable: false,
                span: expr.span,
            });
            self.bindings
                .insert(value_binding, LocalBinding { local: value_local, ty: value_ty });
            let mut field = subject.clone();
            field.projections.push(MirProjection::Field(step.name));
            self.assign(MirPlace::local(value_local), MirOperand::Place(field), value_ty, expr.span);
            self.scopes.breakables.push(BreakableContext {
                lane_exit: None,
                perge_target: Some(next),
                rumpe_target: after,
                rumpe_used: false,
                resource_depth: self.scopes.resource_scopes.len(),
                hir_id: Some(expr.id),
                target_id: Some(radix_hir::ControlTargetId::Sequential(expr.id, 0)),
            });
            self.visit_block(&step.body);
            self.scopes.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(next), expr.span);
            if index + 1 < entries.len() {
                self.switch_to(next);
            }
        }
        self.switch_to(after);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Evaluate each checked map term once and rebuild the complete source aggregate.
    pub(in crate::lower) fn lower_map_fields_expr(
        &mut self,
        source: &HirExpression,
        binder: DefId,
        additional: &[(HirExpression, DefId, Symbol)],
        name_binding: Option<(DefId, Symbol)>,
        steps: &[radix_hir::HirFieldStep],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(source_ty) = source.ty else {
            self.errors
                .push(MirError::missing_type(source.span, "field map source"));
            return None;
        };
        let result_ty = self.expr_ty(expr)?;
        let (source_kind, fields): (NamedAggregateKind, FxHashMap<Symbol, TypeId>) =
            match self.normalized_type(source_ty) {
                Type::Record(fields) => (NamedAggregateKind::Record, fields.iter().map(|(n, t)| (*n, *t)).collect()),
                Type::Struct(def) => {
                    let def = *def;
                    let Some(declared) = self.context.body_tables.structs.get(&def) else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "field map source cannot be rebuilt"));
                        return None;
                    };
                    (
                        NamedAggregateKind::Struct(def),
                        declared
                            .iter()
                            .filter(|f| !f.is_static())
                            .map(|f| (f.name, f.ty))
                            .collect(),
                    )
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "field map source cannot be rebuilt"));
                    return None;
                }
            };
        let (kind, result_fields) = match self.normalized_type(result_ty.semantic_id()) {
            Type::Record(fields) => (NamedAggregateKind::Record, fields.clone()),
            _ => (source_kind, fields.clone()),
        };
        let mut seen = handroll::FxHashSet::default();
        if steps.len() != fields.len()
            || steps
                .iter()
                .any(|step| !fields.contains_key(&step.name) || !seen.insert(step.name))
        {
            self.errors
                .push(MirError::not_yet(expr.span, "field map source cannot be rebuilt"));
            return None;
        }
        let source_value = self.lower_expr_value(source)?;
        let subject = self.materialize_operand_place(source_value, MirType::semantic(source_ty), source.span);
        let mut subjects = vec![(subject, fields, binder)];
        for (source, binder, _) in additional {
            let ty = source.ty?;
            let fields: FxHashMap<Symbol, TypeId> = match self.normalized_type(ty) {
                Type::Record(fields) => fields.iter().map(|(n, t)| (*n, *t)).collect(),
                Type::Struct(def) => self
                    .context
                    .body_tables
                    .structs
                    .get(def)?
                    .iter()
                    .filter(|f| !f.is_static())
                    .map(|f| (f.name, f.ty))
                    .collect(),
                _ => return None,
            };
            if steps.iter().any(|step| !fields.contains_key(&step.name)) {
                return None;
            }
            let value = self.lower_expr_value(source)?;
            let subject = self.materialize_operand_place(value, MirType::semantic(ty), source.span);
            subjects.push((subject, fields, *binder));
        }
        let mut saved = Vec::new();
        for (_, _, binder) in &subjects {
            saved.push((*binder, self.bindings.remove(binder)));
        }
        if let Some((binder, _)) = name_binding {
            saved.push((binder, self.bindings.remove(&binder)));
        }
        let mut values = Vec::with_capacity(steps.len());
        for step in steps {
            for (subject, fields, binder) in &subjects {
                let field_ty = MirType::semantic(fields[&step.name]);
                let input = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: input,
                    name: Some(step.name),
                    ty: field_ty,
                    mutable: false,
                    span: expr.span,
                });
                self.bindings
                    .insert(*binder, LocalBinding { local: input, ty: field_ty });
                let mut field = subject.clone();
                field.projections.push(MirProjection::Field(step.name));
                self.assign(MirPlace::local(input), MirOperand::Place(field), field_ty, expr.span);
            }
            if let Some((binder, _)) = name_binding {
                let text = MirType::semantic(self.types.primitive(Primitive::String));
                let local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: None,
                    ty: text,
                    mutable: false,
                    span: expr.span,
                });
                self.bindings
                    .insert(binder, LocalBinding { local, ty: text });
                self.assign(
                    MirPlace::local(local),
                    MirOperand::Constant(MirConstant::String(step.name)),
                    text,
                    expr.span,
                );
            }
            let result_ty = MirType::semantic(result_fields[&step.name]);
            let result = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: result,
                name: None,
                ty: result_ty,
                mutable: true,
                span: expr.span,
            });
            let exit = self.fresh_block(expr.span);
            self.with_breakable(Some(exit), exit, None, None, |builder| {
                builder.with_return_target(
                    super::super::ReturnTarget::ThreadCapture(FilumCapture { term_result: result, ty: result_ty }),
                    |builder| builder.visit_block(&step.body),
                );
            });
            self.terminate_open_current(MirTerminatorKind::Goto(exit), expr.span);
            self.switch_to(exit);
            values.push((step.name, result, result_ty));
        }
        for (binder, previous) in saved {
            self.bindings.remove(&binder);
            if let Some(binding) = previous {
                self.bindings.insert(binder, binding);
            }
        }
        let fields = values
            .into_iter()
            .map(|(name, local, _)| MirNamedOperand { name, value: MirOperand::Place(MirPlace::local(local)) })
            .collect();
        let ty = self.expr_ty(expr)?;
        Some(self.construct_named_aggregate(kind, fields, ty, expr.span))
    }

    /// Lower a supported bounded-list reduction in a device body as N straight-line steps.
    /// The lane value is selected against the reduction identity before the body runs, so dead
    /// slots cannot affect the accumulator. Other bodies fail closed until their effects can be
    /// represented safely without control flow.
    pub(super) fn lower_bounded_array_itera_kernel_reduction(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: &MirPlace,
        binding_ty: MirType,
        capacity: i64,
        text: bool,
    ) -> Option<()> {
        let Some((accumulator, identity, reduction)) = bounded_kernel_reduction_identity(iter, binding_ty, self.types)
        else {
            self.errors.push(MirError::not_yet(
                iter.span,
                "device bounded-list iteration requires a supported pure reduction body",
            ));
            return None;
        };
        if text || !(0..=10).contains(&capacity) {
            self.errors.push(MirError::not_yet(
                iter.span,
                "device bounded-list reduction capacity must be between 0 and 10",
            ));
            return None;
        }

        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let length = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(collection.clone())],
            numerus,
            iter.iter.span,
        );
        if !self.current_is_open() {
            return None;
        }

        let binding = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: binding_ty,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: binding_ty });

        for lane in 0..capacity {
            let live = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Constant(MirConstant::Int(lane)),
                length.clone(),
                boolean,
                iter.span,
            );
            let mut indexed = collection.clone();
            indexed
                .projections
                .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(lane))));
            let selected = self.runtime_call_value(
                MirIntrinsic::TensorLift(MirLiftOp::Select),
                vec![
                    live.clone(),
                    MirOperand::Place(indexed),
                    MirOperand::Constant(identity.clone()),
                ],
                binding_ty,
                iter.span,
            );
            self.assign(MirPlace::local(binding), selected, binding_ty, iter.span);

            // Input selection makes eager evaluation safe; selecting the result as well keeps the
            // accumulator unchanged for dead lanes, including signed-zero edge cases.
            let reduced = self.lower_expr_value(reduction)?;
            let Some(accumulator_binding) = self.bindings.get(&accumulator).copied() else {
                self.errors.push(MirError::validation(
                    iter.span,
                    "bounded-list reduction accumulator binding is unavailable",
                ));
                return None;
            };
            let selected_result = self.runtime_call_value(
                MirIntrinsic::TensorLift(MirLiftOp::Select),
                vec![
                    live,
                    reduced,
                    MirOperand::Place(MirPlace::local(accumulator_binding.local)),
                ],
                accumulator_binding.ty,
                iter.span,
            );
            self.assign(
                MirPlace::local(accumulator_binding.local),
                selected_result,
                accumulator_binding.ty,
                iter.span,
            );
            if !self.current_is_open() {
                return None;
            }
        }
        Some(())
    }

    /// Split runtime length into `capacity + 1` unrolled arms; capacity must be 0..=10.
    /// Arm k reads k live lanes; continue skips a lane, break exits all arms. Text uses
    /// a scalar snapshot. Invalid lengths take default exit; valid length is assumed.
    /// Missing types/context yield `None`.
    pub(super) fn lower_bounded_array_itera_split(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        collection: MirPlace,
        binding_ty: MirType,
        capacity: i64,
        text: bool,
    ) -> Option<()> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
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
        self.storage.locals.push(MirLocalDecl {
            id: binding,
            name: Some(iter.name),
            ty: binding_ty,
            mutable: true,
            span: iter.span,
        });
        self.bindings
            .insert(iter.binding, LocalBinding { local: binding, ty: binding_ty });
        let coordinate_local = match iter.coordinates {
            [(coordinate, coord_name)] => {
                let local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: Some(*coord_name),
                    ty: numerus,
                    mutable: false,
                    span: iter.span,
                });
                self.bindings
                    .insert(*coordinate, LocalBinding { local, ty: numerus });
                Some(local)
            }
            _ => None,
        };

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
            let arm_length = i64::try_from(k).ok()?;
            for lane in 0..arm_length {
                // Length arm k proves this literal lane is live.
                let mut indexed = reads.clone();
                indexed
                    .projections
                    .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(lane))));
                self.assign(MirPlace::local(binding), MirOperand::Place(indexed), binding_ty, iter.span);
                if let Some(coord_local) = coordinate_local {
                    self.assign(
                        MirPlace::local(coord_local),
                        MirOperand::Constant(MirConstant::Int(lane)),
                        numerus,
                        iter.span,
                    );
                }
                let lane_end = self.fresh_block(iter.span);
                self.scopes.breakables.push(BreakableContext {
                    lane_exit: None,
                    perge_target: Some(lane_end),
                    rumpe_target: after_id,
                    rumpe_used: false,
                    resource_depth: self.scopes.resource_scopes.len(),
                    hir_id: iter.hir_id,
                    target_id: iter.target_id,
                });
                self.lower_guarded_loop_body(iter.body, iter.guard_prelude_len, iter.guard, iter.filter)?;
                let Some(ctx) = self.scopes.breakables.pop() else {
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

    /// Bind a snapshotted map key into `iter.coordinates`, returning the local holding the key.
    /// A tuple key is destructured even with one part, matching analyzed coordinate
    /// types. Analysis must establish coordinate/key-part arity; this helper uses zip.
    fn bind_map_key_coordinates(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        key: TypeId,
        key_read: MirPlace,
    ) -> MirLocalId {
        let key_ty = MirType::semantic(key);
        let key_local = self.next_local_id();
        let key_is_tuple = matches!(self.normalized_type(key), Type::Tuple(_));
        let single = match iter.coordinates {
            [(coordinate, name)] if !key_is_tuple => Some((*coordinate, *name)),
            _ => None,
        };
        self.storage.locals.push(MirLocalDecl {
            id: key_local,
            name: single.map(|(_, name)| name),
            ty: key_ty,
            mutable: false,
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
                self.storage.locals.push(MirLocalDecl {
                    id: part_local,
                    name: Some(*name),
                    ty: part_ty,
                    mutable: false,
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
        key_local
    }

    /// Bind a snapshotted map key, then return the live map's value projection.
    /// A tuple key is destructured even with one part, matching analyzed coordinate
    /// types. Analysis must establish coordinate/key-part arity; this helper uses zip.
    pub(super) fn lower_map_entry_key_binding(
        &mut self,
        iter: &ArrayIteraLowering<'_>,
        key: TypeId,
        key_read: MirPlace,
        map_place: MirPlace,
    ) -> MirOperand {
        let key_local = self.bind_map_key_coordinates(iter, key, key_read);
        let mut value_read = map_place;
        value_read
            .projections
            .push(MirProjection::Index(MirOperand::Place(MirPlace::local(key_local))));
        MirOperand::Place(value_read)
    }

    /// Convert a set to a list snapshot and return its place and element type.
    /// No order is promised. Missing list metadata or terminated conversion yields `None`.
    pub(super) fn lower_set_itera_snapshot(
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
                recovery_block: None,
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
    pub(super) fn lower_map_itera_snapshot(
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
}

/// One settled axis of an aligned range lockstep head.
///
/// `stride` is the positive walk magnitude (an authored stride or the default
/// `1`), `ascending` fixes the member direction (`start + k * stride` against
/// `start - k * stride`), and `length` is the axis's literal member count.
/// `authored` marks a written stride, whose positivity the walk validates.
struct LockstepRangeAxis {
    start: i64,
    stride: i64,
    authored: bool,
    ascending: bool,
    length: Option<u64>,
}

/// Literal direct walks are ascending unless the written head is a countdown.
fn literal_walk_length(start: i128, end: i128, stride: i128, inclusive: bool) -> Option<u64> {
    if stride <= 0 {
        return None;
    }
    if end < start {
        return Some(0);
    }
    literal_range_distance_length(start, end, stride, inclusive)
}

/// Exact member count used by joined reduction lowering.
pub(super) fn lockstep_range_length(
    start: i128,
    end: i128,
    stride: i128,
    inclusive: bool,
    _implied_start: bool,
) -> Option<u64> {
    if stride <= 0 {
        return None;
    }
    if end < start {
        return Some(0);
    }
    literal_range_distance_length(start, end, stride, inclusive)
}

fn literal_range_distance_length(start: i128, end: i128, stride: i128, inclusive: bool) -> Option<u64> {
    let distance = start.abs_diff(end);
    let stride = stride as u128;
    let count = if inclusive {
        (distance / stride).checked_add(1)?
    } else {
        let quotient = distance / stride;
        quotient.checked_add(u128::from(distance % stride != 0))?
    };
    u64::try_from(count).ok()
}

#[cfg(test)]
#[path = "collection_loop_test.rs"]
mod lockstep_range_length_tests;
