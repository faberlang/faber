//! Conversions (`conversio`): sources, recovery regions, implicit checked stores,
//! struct defaults, and handled runtime conversion helpers.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Lower an analyzed conversion or implicit store to explicit MIR.
    ///
    /// `target`/symbols use the builder's arenas; `expr` supplies the result type. `implicit` marks
    /// a trapping store, bypassing handlers. `recovery` is a fallback except for padded snapshots,
    /// where it is an eager fill. Register/tensor and interval paths precede ordinary `Convert`.
    /// Recovery-free authored conversions under a handler use a helper; call-containing fallbacks
    /// use detached regions. Registered rows live in `conversio_route.rs`. Declared defaults for
    /// `valor`/`json` sources evaluate after source/shape lowering, before fallback/helper emission.
    /// Failed children or missing facts return `None` without rollback; final validation certifies
    /// the conversion, not this emitter.
    pub(in crate::lower) fn lower_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        implicit: Option<radix_hir::HirStoreSite>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if implicit.is_some()
            && let Some(folded) = self.fold_word_store_constant(source, target)
        {
            return Some(folded);
        }
        let source_ty = MirType::semantic(
            self.types
                .peel_access_marker(self.expr_ty(source)?.semantic_id())
                .1,
        );
        let source_type_id = source_ty.semantic_id();
        let ty = self.expr_ty(expr)?;
        let target = self.materialized_conversio_target(target, ty);
        // A record and a genus with the same fields convert field by field in
        // either direction. Lower the pair as an ordinary construction so every
        // MIR backend runs it instead of refusing a generic runtime conversion.
        match (
            self.normalized_type(source_type_id).clone(),
            self.normalized_type(target).clone(),
        ) {
            (Type::Record(_), Type::Struct(def_id)) => {
                return self.lower_record_to_genus_conversio(source, def_id, expr);
            }
            (Type::Struct(def_id), Type::Record(fields)) => {
                return self.lower_genus_to_record_conversio(source, def_id, &fields, expr);
            }
            _ => {}
        }
        if recovery.is_none()
            && matches!(self.normalized_type(source_type_id), Type::Intervallum(..))
            && matches!(self.normalized_type(target), Type::Array(_) | Type::Tensor(_, _))
        {
            let source = self.lower_expr_value(source)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::IntervalMaterialize),
                vec![source],
                ty,
                expr.span,
            ));
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Vector(_, _))
            && matches!(self.normalized_type(source_type_id), Type::Tensor(_, _))
        {
            return self.lower_tensor_to_vector_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Matrix(_, _))
            && matches!(self.normalized_type(source_type_id), Type::Tensor(_, _))
        {
            return self.lower_tensor_to_matrix_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Vector(_, _))
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_array(elements, expr, MirAggregateKind::Vector);
        }
        if recovery.is_none()
            && let Type::Matrix(_, shape) = self.normalized_type(target).clone()
            && let Some((rows, columns)) = radix_semantic::literal_matrix_shape(shape, self.types)
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_matrix_from_nested_lista(elements, rows, columns, ty, expr);
        }
        // Padded snapshots interpret recovery as an eager fill value, so they must precede the
        // ordinary fallback route even when a recovery expression is present.
        if self
            .padded_snapshot_elem(source, source_type_id, target)
            .is_some()
        {
            return self.lower_bounded_lista_to_padded_tensor_conversio(
                source,
                source_type_id,
                target,
                ty,
                recovery,
                expr.span,
            );
        }
        if recovery.is_none() && validate_lista_to_tensor_source(source_type_id, target, self.types).is_ok() {
            return self.lower_lista_to_tensor_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none() && analyze_rectangular_lista_literal(source, target, self.types).is_ok() {
            return self.lower_rectangular_lista_literal_to_tensor_conversio(source, target, ty, expr.span);
        }

        // Runtime axes come from the declared target, but result validation uses the expression's
        // solved type. Keep those identities separate when supplying an explicit shape operand.
        let declared_target = target;
        let runtime_extent_tensor = self.is_octeti_runtime_extent_tensor(source_type_id, declared_target);
        let target = if runtime_extent_tensor {
            ty.semantic_id()
        } else {
            declared_target
        };
        let conversion_source_ty = self.lowered_conversio_source_ty(source, source_type_id, target);
        let source = self.lower_conversio_source(source, target)?;
        let shape = if runtime_extent_tensor {
            Some(self.lower_octeti_tensor_shape(source.clone(), declared_target, expr.span)?)
        } else {
            None
        };
        let struct_defaults = self.valor_genus_struct_defaults(source_type_id, target, expr.span)?;
        let conversion_block = self.current;
        let lowered_recovery = match recovery {
            Some(recovery) => Some(self.lower_conversio_recovery(recovery, expr.span)?),
            None => None,
        };
        // Explicit runtime conversions have the same recoverable error edge as failable calls.
        // Give that edge the active capture's checker-selected error type, then let the common
        // failable-call router choose the innermost trap/handler by lexical depth.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && let Some(trap) = self.take_innermost_trap()
        {
            let error_ty = self.conversio_capture_error_ty(&trap, expr.span)?;
            let param_tys: Vec<MirType> = std::iter::once(conversion_source_ty)
                .chain(shape.as_ref().map(|(_, ty)| *ty))
                .collect();
            let (helper, default_args) =
                self.push_conversio_helper(&param_tys, target, params, ty, error_ty, &struct_defaults, expr.span)?;
            let args: Vec<MirOperand> = std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(default_args)
                .collect();
            return Some(self.lower_failable_call(MirCallee::Function(helper), args, ty, error_ty, None, expr.span));
        }
        // Implicit stores trap; only authored conversions take this recoverable handler route.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && let Some(handler) = self.handlers.last().cloned().filter(|handler| {
                self.traps
                    .last()
                    .is_none_or(|trap| handler.depth > trap.depth)
            })
        {
            return self.lower_handled_conversio(HandledConversio {
                source,
                shape,
                source_ty: conversion_source_ty,
                target,
                params,
                return_ty: ty,
                struct_defaults,
                handler,
                span: expr.span,
            });
        }
        // Conversation failure data is `valor`; adapt it on a helper error edge only when no
        // active capture owns the failure and a direct declared-channel conversion row exists.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && self.traps.is_empty()
            && let Some(row) = self.sermo_failure_row(source_type_id)
        {
            let param_tys: Vec<MirType> = std::iter::once(conversion_source_ty)
                .chain(shape.as_ref().map(|(_, ty)| *ty))
                .collect();
            let value_ty = MirType::semantic(self.types.primitive(Primitive::Valor));
            let (helper, default_args) =
                self.push_conversio_helper(&param_tys, target, params, ty, value_ty, &struct_defaults, expr.span)?;
            let args: Vec<MirOperand> = std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(default_args)
                .collect();
            return Some(self.lower_failable_call(
                MirCallee::Function(helper),
                args,
                ty,
                value_ty,
                Some(row),
                expr.span,
            ));
        }
        let witness_bounds = if implicit.is_some() {
            self.lower_witness_store_bounds(target, expr.span)?
        } else {
            Vec::new()
        };
        let result = self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: implicit,
                flavor: MirConversionFlavor::Runtime,
                source_ty: conversion_source_ty,
                target_ty: MirType::semantic(target),
                params: params.to_vec(),
                recovery: lowered_recovery
                    .as_ref()
                    .map(|(operand, _)| operand.clone()),
                recovery_block: lowered_recovery
                    .as_ref()
                    .and_then(|(_, region)| region.map(|(entry, _)| entry)),
                struct_defaults,
            }),
            std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(witness_bounds)
                .collect(),
            ty,
            expr.span,
        );
        self.wire_conversio_recovery_tail(lowered_recovery.as_ref(), conversion_block, &result, ty, expr.span);
        Some(result)
    }

    /// Materialize the inclusive ends of a witness-ended store target as `numerus` operands.
    ///
    /// Empty for every other target. Each end becomes a run-time scalar exactly as a shape extent
    /// does, so a store can apply the range without depending on the type table later.
    pub(in crate::lower) fn lower_witness_store_bounds(
        &mut self,
        target: TypeId,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let Some((_, _, lo, hi)) = self.types.witness_ranged_parts(target) else {
            return Some(Vec::new());
        };
        let lo = self.lower_witness_store_bound(lo, span)?;
        let hi = self.lower_witness_store_bound(hi, span)?;
        Some(vec![lo, hi])
    }

    /// One inclusive end of a witness-ended range as a run-time `numerus` operand.
    fn lower_witness_store_bound(&mut self, index: radix_types::IndexId, span: Span) -> Option<MirOperand> {
        if let IndexExpr::Literal(value) = self.types.get_index(index) {
            let value = i64::try_from(*value).ok()?;
            return Some(MirOperand::Constant(MirConstant::Int(value)));
        }
        let mut arguments = Vec::new();
        let expression = match self.lower_shape_expr(index, &mut arguments, None, ShapeRelationBoundary::Store, 0) {
            Ok(expression) => expression,
            Err(message) => {
                self.errors.push(MirError::not_yet(span, message));
                return None;
            }
        };
        let scalar = self.runtime_call_value(
            MirIntrinsic::TensorShapeSize(expression),
            arguments,
            MirType::semantic(self.types.primitive(Primitive::Fractus)),
            span,
        );
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        Some(self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(self.types.primitive(Primitive::Fractus)),
                target_ty: numerus,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![scalar],
            numerus,
            span,
        ))
    }

    /// Join a deferred recovery tail to its conversion; eager or absent recoveries require no
    /// wiring.
    ///
    /// A missing conversion frontier records an error rather than wiring a sealed block.
    pub(super) fn wire_conversio_recovery_tail(
        &mut self,
        lowered_recovery: Option<&(MirOperand, Option<(MirBlockId, MirBlockId)>)>,
        conversion_block: Option<MirBlockId>,
        result: &MirOperand,
        ty: MirType,
        span: Span,
    ) {
        if let Some((recovery_value, Some((_, tail_block)))) = lowered_recovery {
            let Some(conversion_block) = conversion_block else {
                self.errors
                    .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
                return;
            };
            self.wire_conversio_recovery_block(conversion_block, *tail_block, recovery_value.clone(), result, ty, span);
        }
    }

    /// Store an awaited success payload by implicit checked conversion into `destination`.
    ///
    /// `site` retains store posture; `slot_ty` must match storage. The promise wrapper is removed
    /// from the source type. Store failures trap despite handlers; child/type failure returns `None`.
    pub(in crate::lower) fn lower_await_store(
        &mut self,
        init: &HirExpression,
        destination: MirPlace,
        slot_ty: MirType,
        site: radix_hir::HirStoreSite,
        span: Span,
    ) -> Option<()> {
        let init_ty = self.expr_ty(init)?.semantic_id();
        let awaited = match self.normalized_type(init_ty) {
            Type::Promissum(inner) | Type::PromissumFailable(inner, _) => *inner,
            _ => init_ty,
        };
        let future = self.lower_expr_value(init)?;
        // Conversion validation must see the payload type rather than the promise wrapper.
        let source = self.assign_temp(MirValueKind::Operand(future), MirType::semantic(awaited), span);
        self.runtime_call_to_place(
            Some(destination),
            MirIntrinsic::Convert(MirConversion {
                store: Some(site),
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(awaited),
                target_ty: slot_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![source],
            slot_ty,
            span,
        );
        Some(())
    }

    /// Fold a constant implicit store under wrapping/saturating word or ranged-integer policy.
    ///
    /// Returns `None` for nonconstants, unsupported targets, or unrepresentable carriers. Wrapping
    /// uses the declared range's modulus; saturation clamps. The checker owns trapping constant
    /// stores.
    pub(super) fn fold_word_store_constant(&self, source: &HirExpression, target: TypeId) -> Option<MirOperand> {
        let value = radix_semantic::passes::const_int_value(source)?;
        let (width, saturating, lo, hi) = match self.normalized_type(target) {
            Type::ModularWord(width) => {
                let (lo, hi) = width.integer_range()?;
                (*width, false, lo, hi)
            }
            Type::SaturatingWord(width) => {
                let (lo, hi) = width.integer_range()?;
                (*width, true, lo, hi)
            }
            Type::RangedInt { policy: radix_types::IntPolicy::Wrapping, width, lo, hi } => (*width, false, *lo, *hi),
            Type::RangedInt { policy: radix_types::IntPolicy::Saturating, width, lo, hi } => (*width, true, *lo, *hi),
            _ => return None,
        };
        let folded = if saturating {
            value.clamp(lo, hi)
        } else {
            lo + (value - lo).rem_euclid(hi - lo + 1)
        };
        Some(MirOperand::Constant(if width.integer_range()?.0 >= 0 {
            MirConstant::UInt(u64::try_from(folded).ok()?)
        } else {
            MirConstant::Int(i64::try_from(folded).ok()?)
        }))
    }

    /// Use a literal-capacity ASCII result when inference left a hole in the authored target.
    ///
    /// Only this family is substituted; all other or still-symbolic targets remain unchanged.
    pub(super) fn materialized_conversio_target(&self, target: TypeId, return_ty: MirType) -> TypeId {
        let Type::BoundedAscii { capacity } = self.normalized_type(target) else {
            return target;
        };
        if matches!(self.types.get_index(*capacity), IndexExpr::Literal(_)) {
            return target;
        }

        let result = return_ty.semantic_id();
        let Type::BoundedAscii { capacity } = self.normalized_type(result) else {
            return target;
        };
        if matches!(self.types.get_index(*capacity), IndexExpr::Literal(_)) {
            result
        } else {
            target
        }
    }

    /// Present an admitted lane coordinate using the semantic `i32` carrier when an intrinsic's
    /// contract is expressed in the HIR numeric type rather than the device's `Numerus` storage.
    ///
    /// The lane-region identity and exact HIR type guards preserve the admission proof: arbitrary
    /// integer locals are not retyped, and the checked coordinate range fits the signed carrier.
    pub(super) fn adapt_lane_coordinate_operand(&mut self, operand: MirOperand, source: &HirExpression) -> MirOperand {
        let Some(source_ty) = source.ty else {
            return operand;
        };
        let is_coordinate = if let MirOperand::Place(place) = &operand
            && place.projections.is_empty()
            && let MirPlaceBase::Local(local) = place.base
            && self
                .lane_region
                .and_then(|region| region.coordinate_locals)
                .is_some_and(|(start, end)| local.0 >= start.0 && local.0 < end.0)
        {
            matches!(
                self.types.get(source_ty),
                Type::SizedNumeric(Primitive::Numerus, radix_types::NumericWidth::I32)
            )
        } else {
            false
        };
        if is_coordinate {
            self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(source_ty), source.span)
        } else {
            operand
        }
    }

    /// Preserve JSON literal target typing and admitted i32 lane-coordinate views at conversion
    /// sites.
    ///
    /// Ordinary source operands pass through; the typed coordinate temp makes the conversion's
    /// source contract agree with an otherwise integer-valued coordinate binder.
    pub(super) fn lower_conversio_source(&mut self, source: &HirExpression, target: TypeId) -> Option<MirOperand> {
        if let HirExpressionKind::Literal(HirLiteral::JsonValor(value)) = &source.kind
            && matches!(self.normalized_type(target), Type::Primitive(Primitive::Valor))
        {
            return self.lower_json_value_literal(value, Some(target), source.span);
        }
        let operand = self.lower_expr_value(source)?;
        Some(self.adapt_lane_coordinate_operand(operand, source))
    }

    /// Lower call-free fallbacks eagerly; isolate call-containing fallbacks from normal control
    /// flow.
    ///
    /// Returns the fallback operand and optional deferred tail block. `None` tail means eager;
    /// `Some(tail)` leaves a region for the caller to join after emitting `Convert`. A deferred
    /// fallback must leave an open frontier or a diagnostic is recorded. This uses only the call
    /// scan, not a general purity proof; deferral of other effectful forms is not verified.
    pub(super) fn lower_conversio_recovery(
        &mut self,
        recovery: &HirExpression,
        span: Span,
    ) -> Option<(MirOperand, Option<(MirBlockId, MirBlockId)>)> {
        if !recovery_contains_call(recovery) {
            return Some((self.lower_expr_value(recovery)?, None));
        }
        let Some(main_block) = self.current else {
            self.errors
                .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
            return None;
        };
        let recovery_entry = self.fresh_block(span);
        self.switch_to(recovery_entry);
        let operand = self.lower_expr_value(recovery)?;
        let Some(tail_block) = self.current else {
            self.errors
                .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
            return None;
        };
        self.switch_to(main_block);
        Some((operand, Some((recovery_entry, tail_block))))
    }

    /// Connect normal and recovery tails to one join, copying the fallback into a temp destination.
    ///
    /// The conversion carries its entry as the explicit failure CFG successor; this routine wires
    /// both successful conversion flow and the recovery tail to the same join.
    pub(super) fn wire_conversio_recovery_block(
        &mut self,
        conversion_block: MirBlockId,
        tail_block: MirBlockId,
        recovery_value: MirOperand,
        destination: &MirOperand,
        ty: MirType,
        span: Span,
    ) {
        let join_block = self.fresh_block(span);
        self.switch_to(tail_block);
        if let MirOperand::Temp(temp) = destination {
            let value = self.new_value(MirValueKind::Operand(recovery_value), ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(*temp), value },
                span,
            });
        }
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(conversion_block);
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(join_block);
    }

    /// Match a JSON literal materialized as `valor` to that type; preserve other source types.
    pub(super) fn lowered_conversio_source_ty(
        &self,
        source: &HirExpression,
        source_type_id: TypeId,
        target: TypeId,
    ) -> MirType {
        if matches!(
            (&source.kind, self.normalized_type(target)),
            (
                HirExpressionKind::Literal(HirLiteral::JsonValor(_)),
                Type::Primitive(Primitive::Valor)
            )
        ) {
            return MirType::semantic(target);
        }
        MirType::semantic(source_type_id)
    }

    /// Collect defaults for a `valor`/`json` source's target, once per struct definition.
    ///
    /// Other sources yield an empty vector. Defaults evaluate eagerly in the caller, not lazily per
    /// decoded instance or missing field. Child failure returns `None` without rollback.
    pub(super) fn valor_genus_struct_defaults(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: Span,
    ) -> Option<Vec<MirStructFieldDefaults>> {
        if !matches!(
            self.normalized_type(source),
            Type::Primitive(Primitive::Valor | Primitive::Json)
        ) {
            return Some(Vec::new());
        }
        let mut seen = FxHashSet::default();
        let mut defaults = Vec::new();
        self.collect_type_struct_defaults(target, &mut seen, &mut defaults, span)?;
        Some(defaults)
    }

    /// Walk target wrappers/containers, collecting defaults once per reachable struct.
    ///
    /// Peels aliases/references; visits nullable unions, elements, map/ledger values, and applied
    /// bases without argument substitution. Other families stop. `seen` cuts struct recursion, not
    /// wrapper cycles. Child failure returns `None`, retaining prior defaults and emission.
    pub(super) fn collect_type_struct_defaults(
        &mut self,
        ty: TypeId,
        seen: &mut FxHashSet<DefId>,
        defaults: &mut Vec<MirStructFieldDefaults>,
        span: Span,
    ) -> Option<()> {
        let mut ty = ty;
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        match self.types.get(ty).clone() {
            Type::Struct(def_id) => self.collect_struct_defaults(def_id, seen, defaults, span),
            Type::Union(_) => match self.types.nullable_inner(ty) {
                Some(inner) => self.collect_type_struct_defaults(inner, seen, defaults, span),
                None => Some(()),
            },
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Option(inner) => self.collect_type_struct_defaults(inner, seen, defaults, span),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => self.collect_type_struct_defaults(element, seen, defaults, span),
            Type::Map(_, value) | Type::Ledger(_, value) => {
                self.collect_type_struct_defaults(value, seen, defaults, span)
            }
            Type::Applied(base, _) => self.collect_type_struct_defaults(base, seen, defaults, span),
            _ => Some(()),
        }
    }

    /// Lower declared initializers once per struct, then visit field types for nested defaults.
    ///
    /// Local declarations override imported defaults. `seen` cuts cycles/duplicates; structs without
    /// initializers add no row. Missing field-type metadata stops recursion for that definition.
    /// Child failure returns `None` without rollback.
    pub(super) fn collect_struct_defaults(
        &mut self,
        def_id: DefId,
        seen: &mut FxHashSet<DefId>,
        defaults: &mut Vec<MirStructFieldDefaults>,
        span: Span,
    ) -> Option<()> {
        if !seen.insert(def_id) {
            return Some(());
        }
        // Optional absence already decodes to nil; it is not a declared default. Synthesizing an
        // untyped nil here would also lose the field type when defaults become helper arguments.
        let mut fields = Vec::new();
        if let Some(field_defs) = self.context.structs.get(&def_id).cloned() {
            for field in field_defs {
                if let Some(init) = &field.init {
                    let value = self.lower_expr_value(init)?;
                    fields.push(MirNamedOperand { name: field.name, value });
                }
            }
        } else if let Some(imported) = self.context.imported_struct_defaults.get(&def_id).cloned() {
            for (name, init) in imported {
                let value = self.lower_expr_value(&init)?;
                fields.push(MirNamedOperand { name, value });
            }
        }
        if !fields.is_empty() {
            defaults.push(MirStructFieldDefaults { def_id, fields });
        }
        let field_types = self
            .context
            .structs
            .get(&def_id)
            .map(|fields| fields.iter().map(|field| field.ty).collect::<Vec<_>>())
            .or_else(|| {
                self.context.struct_field_types.get(&def_id).map(|fields| {
                    fields
                        .values()
                        .map(|ty| ty.semantic_id())
                        .collect::<Vec<_>>()
                })
            })
            .unwrap_or_default();
        for field_ty in field_types {
            self.collect_type_struct_defaults(field_ty, seen, defaults, span)?;
        }
        Some(())
    }

    /// Resolve the error payload type selected by an active capture boundary.
    /// Tagged `trap` obtains its thrown slot from the checker-built `trapped<R, T>` carrier;
    /// raw-error capture uses the destination's declared type.
    fn conversio_capture_error_ty(&mut self, trap: &TrapContext, span: Span) -> Option<MirType> {
        let error_ty = match &trap.carrier {
            TrapCarrier::Tagged { ty, .. } => match self.types.get(ty.semantic_id()) {
                Type::Applied(_, args) => match args.get(1) {
                    Some(AppliedArg::Type(error_ty)) => Some(MirType::semantic(*error_ty)),
                    _ => None,
                },
                _ => None,
            },
            TrapCarrier::RawError => match trap.destination.base {
                MirPlaceBase::Local(local) => self
                    .locals
                    .iter()
                    .find(|decl| decl.id == local)
                    .map(|decl| decl.ty),
                MirPlaceBase::Temp(temp) => self
                    .temps
                    .iter()
                    .find(|decl| decl.id == temp)
                    .map(|decl| decl.ty),
            },
        };
        error_ty.or_else(|| {
            self.errors
                .push(MirError::missing_type(span, "conversion capture error payload"));
            None
        })
    }

    /// Call a conversion helper using the selected handler's error place and continuation.
    ///
    /// Source, optional shape, and defaults are already evaluated. Unlike `lower_failable_call`,
    /// this route does not select an innermost trap or declared error conversion. Success selects
    /// a fresh block and yields temp/unit; missing default field types diagnose and return `None`.
    pub(super) fn lower_handled_conversio(&mut self, request: HandledConversio<'_>) -> Option<MirOperand> {
        let HandledConversio { source, shape, source_ty, target, params, return_ty, struct_defaults, handler, span } =
            request;
        let param_tys: Vec<MirType> = std::iter::once(source_ty)
            .chain(shape.as_ref().map(|(_, ty)| *ty))
            .collect();
        let args: Vec<MirOperand> = std::iter::once(source)
            .chain(shape.map(|(operand, _)| operand))
            .collect();
        let (callee, default_args) = self.push_conversio_helper(
            &param_tys,
            target,
            params,
            return_ty,
            handler.error_ty,
            &struct_defaults,
            span,
        )?;
        let args: Vec<MirOperand> = args.into_iter().chain(default_args).collect();
        let ok_block = self.fresh_block(span);
        if self.is_vacuum(return_ty) {
            self.terminate_current(
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee: MirCallee::Function(callee),
                    args,
                    ok_block,
                    error_place: handler.error_place,
                    error_block: handler.error_block,
                },
                span,
            );
            self.switch_to(ok_block);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }

        let destination = self.push_temp(return_ty, span);
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: Some(MirPlace::temp(destination)),
                callee: MirCallee::Function(callee),
                args,
                ok_block,
                error_place: handler.error_place,
                error_block: handler.error_block,
            },
            span,
        );
        self.switch_to(ok_block);
        Some(MirOperand::Temp(destination))
    }

    /// Cache a failable function containing one `Convert`, returning its ID and default arguments.
    ///
    /// `param_tys` contains source then optional runtime shape; defaults follow as owned parameters
    /// in row/field order. Returned operands stay caller-scoped, even on cache hits. Equal keys
    /// reuse the first helper/span, never a caller's default values. Missing field type metadata
    /// diagnoses and returns `None`; helper errors merge into `errors`.
    ///
    /// # Panics
    /// Panics on a cache miss if `param_tys` is empty; callers must supply a source type.
    pub(super) fn push_conversio_helper(
        &mut self,
        param_tys: &[MirType],
        target: TypeId,
        params: &[Symbol],
        return_ty: MirType,
        error_ty: MirType,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Option<(MirFunctionId, Vec<MirOperand>)> {
        let mut default_signature = Vec::with_capacity(struct_defaults.len());
        let mut default_param_tys = Vec::new();
        for defaults in struct_defaults {
            let mut fields = Vec::with_capacity(defaults.fields.len());
            for field in &defaults.fields {
                let Some(ty) = self
                    .context
                    .struct_field_types
                    .get(&defaults.def_id)
                    .and_then(|fields| fields.get(&field.name))
                    .copied()
                else {
                    self.errors
                        .push(MirError::unsupported(span, "conversion default without field type metadata"));
                    return None;
                };
                fields.push((field.name, ty));
                default_param_tys.push(ty);
            }
            default_signature.push((defaults.def_id, fields));
        }
        let helper_param_tys: Vec<MirType> = param_tys
            .iter()
            .copied()
            .chain(default_param_tys.iter().copied())
            .collect();
        let default_args: Vec<MirOperand> = struct_defaults
            .iter()
            .flat_map(|defaults| defaults.fields.iter().map(|field| field.value.clone()))
            .collect();
        let key = SyntheticHelperKey::Conversio {
            params: helper_param_tys.clone(),
            target,
            conversion_params: params.to_vec(),
            struct_defaults: default_signature.clone(),
            return_ty,
            error_ty,
        };
        if let Some(&id) = self.synthetic_helpers.get(&key) {
            return Some((id, default_args));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.parent_function_id.0 + 1 + self.synthetic_functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device_role,
            None,
        );
        let mut nested_args = Vec::with_capacity(helper_param_tys.len());
        for ty in &helper_param_tys {
            let param = nested.next_local_id();
            nested
                .params
                .push(MirParam { local: param, name: None, ty: *ty, mode: MirParamMode::Owned, span });
            nested
                .locals
                .push(MirLocalDecl { id: param, name: None, ty: *ty, mutable: false, span });
            nested_args.push(MirOperand::Place(MirPlace::local(param)));
        }
        let source_ty = param_tys[0];
        // Caller temp/local IDs cannot appear in another function's metadata. Rebind each default
        // to its owned helper parameter while preserving the signature's row/field order.
        let mut default_param_index = param_tys.len();
        let nested_defaults = struct_defaults
            .iter()
            .zip(&default_signature)
            .map(|(defaults, (def_id, fields))| {
                let remapped_fields = defaults
                    .fields
                    .iter()
                    .zip(fields)
                    .map(|(_, (name, _))| {
                        let value = nested_args[default_param_index].clone();
                        default_param_index += 1;
                        MirNamedOperand { name: *name, value }
                    })
                    .collect();
                MirStructFieldDefaults { def_id: *def_id, fields: remapped_fields }
            })
            .collect();

        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let destination = nested.push_temp(return_ty, span);
        nested.runtime_call_to_place(
            Some(MirPlace::temp(destination)),
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty: MirType::semantic(target),
                params: params.to_vec(),
                recovery: None,
                recovery_block: None,
                struct_defaults: nested_defaults,
            }),
            nested_args[..param_tys.len()].to_vec(),
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Temp(destination))), span);
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetic_functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.params,
            locals: nested.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        });
        self.synthetic_helpers.insert(key, id);
        Some((id, default_args))
    }

    /// Lower `record<…> ↦ Genus` as a field-by-field construction.
    ///
    /// The source is evaluated once and every target field is read from that
    /// temporary by name, so field order is irrelevant. This pair is infallible
    /// once the checker has proved the field sets and types equal, so no
    /// conversion recovery is emitted; a genus `creo` hook still runs.
    fn lower_record_to_genus_conversio(
        &mut self,
        source: &HirExpression,
        def_id: DefId,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let source_ty = self.expr_ty(source)?;
        let operand = self.lower_expr_value(source)?;
        let temp = self.assign_new_temp(MirValueKind::Operand(operand), source_ty, expr.span);
        let target_ty = self.expr_ty(expr)?;
        let field_names = self.conversio_struct_field_names(def_id);
        let named: Vec<MirNamedOperand> = field_names
            .into_iter()
            .map(|name| MirNamedOperand {
                name,
                value: MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Temp(temp),
                    projections: vec![MirProjection::Field(name)],
                }),
            })
            .collect();
        let constructed = self.construct_temp(
            MirAggregateKind::Struct(def_id),
            MirAggregateFields::Named(named),
            target_ty,
            expr.span,
        );
        self.call_creo_hook(def_id, &constructed, expr.span);
        Some(constructed)
    }

    /// Lower `Genus ↦ record<…>` as a field-by-field construction.
    ///
    /// The record keeps the genus's declaration order as its written display
    /// order; any target label the declaration metadata lacks is appended from
    /// the target field set so construction stays complete.
    fn lower_genus_to_record_conversio(
        &mut self,
        source: &HirExpression,
        def_id: DefId,
        target_fields: &FxHashMap<Symbol, TypeId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let source_ty = self.expr_ty(source)?;
        let operand = self.lower_expr_value(source)?;
        let temp = self.assign_new_temp(MirValueKind::Operand(operand), source_ty, expr.span);
        let target_ty = self.expr_ty(expr)?;
        let mut field_names: Vec<Symbol> = self
            .conversio_struct_field_names(def_id)
            .into_iter()
            .filter(|name| target_fields.contains_key(name))
            .collect();
        for name in target_fields.keys() {
            if !field_names.contains(name) {
                field_names.push(*name);
            }
        }
        let named = field_names
            .into_iter()
            .map(|name| MirNamedOperand {
                name,
                value: MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Temp(temp),
                    projections: vec![MirProjection::Field(name)],
                }),
            })
            .collect();
        Some(self.construct_temp(MirAggregateKind::Record, MirAggregateFields::Named(named), target_ty, expr.span))
    }

    /// Declaration field order for a genus, falling back to the field/type map
    /// for imported genera whose ordered declaration list is not local.
    fn conversio_struct_field_names(&self, def_id: DefId) -> Vec<Symbol> {
        if let Some(fields) = self.context.structs.get(&def_id) {
            return fields.iter().map(|field| field.name).collect();
        }
        self.context
            .struct_field_types
            .get(&def_id)
            .map(|fields| fields.keys().copied().collect())
            .unwrap_or_default()
    }
}
