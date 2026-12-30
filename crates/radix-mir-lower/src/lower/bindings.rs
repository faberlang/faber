//! Local and constant bindings, including shared locals and referenced top-level constants.

use super::{
    DefId, FunctionBuilder, FxHashSet, HirBlock, HirConst, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirLocal, HirVisitor, LocalBinding, MirAggregate, MirAggregateFields,
    MirAggregateItem, MirAggregateKind, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace,
    MirProjection, MirShapeBinding, MirShapeCheck, MirShapeExpr, MirStatement, MirStatementKind, MirType, Primitive,
    Span, TopLevelConstCollector, Type, TypeId,
};

impl FunctionBuilder<'_> {
    /// Initialize referenced constants before branches/loops: a skipped first-use path must not
    /// leave cached locals unassigned.
    pub(super) fn materialize_referenced_top_level_consts(&mut self, body: &HirBlock) {
        let mut collector = TopLevelConstCollector {
            top_level_consts: &self.context.frozen.consts.top_level_consts,
            found: Vec::new(),
            seen: FxHashSet::default(),
        };
        collector.visit_block(body);

        for def_id in collector.found {
            let Some(konst) = self
                .context
                .frozen
                .consts
                .top_level_consts
                .get(&def_id)
                .copied()
            else {
                continue;
            };
            self.lower_top_level_const_binding(def_id, konst, body.span);
        }
    }

    /// Allocate and initialize a typed HIR local at the current frontier.
    ///
    /// Runtime-provided locals already bound here are reused. Mutable locals without initializers
    /// use type-shaped zero; immutable deferred bindings stay unassigned. Captured/rebound locals
    /// may use shared cells. The caller owns resource-scope registration.
    ///
    /// # Errors
    /// Returns `None` for missing facts, failure, or divergence. Diagnostics and partial
    /// storage may remain; `None` alone is not an error count. `Some(())` means the definition is
    /// bound, not that storage is initialized on all paths or that accumulated errors are clear.
    ///
    /// # Panics
    /// Can panic if supplied type/index IDs or symbols are outside the builder's matching arenas.
    pub fn lower_local(&mut self, local: &HirLocal, span: Span) -> Option<()> {
        if local.runtime_provided && self.bindings.contains_key(&local.def_id) {
            return Some(());
        }

        let Some(ty) = local.ty else {
            self.errors
                .push(MirError::missing_type(span, "local declaration"));
            return None;
        };

        // The candidate scan permits intervening statements only when crossing
        // them cannot reorder observable argument evaluation.
        if self.allowed_stored_async.contains(&local.def_id)
            && !local.is_await
            && !local.mutable
            && local.await_store.is_none()
            && let Type::PromiseFailable(_, _) = self.normalized_type(ty)
            && let Some(init) = &local.init
            && let HirExpressionKind::Call(callee, type_args, _, None) = &init.kind
            && let HirExpressionKind::Path(def) = callee.kind
            && type_args.is_empty()
            && self.context.frozen.callables.function_async.get(&def) == Some(&true)
            && self
                .context
                .frozen
                .callables
                .function_errors
                .contains_key(&def)
        {
            if super::async_surface::capture_deferred_call(init, &self.context.body_tables.function_params, self.types)
                && let HirExpressionKind::Call(_, _, args, None) = &init.kind
            {
                let mut captured = super::FxHashMap::default();
                for arg in args {
                    // The admission guard allows only effect-free integer-list literals
                    // here; leave those to be constructed at the await point.
                    if !super::async_surface::capture_async_arg(&arg.expr, self.types) {
                        continue;
                    }
                    let value = self.lower_expr_value(&arg.expr)?;
                    let ty = self.expr_ty(&arg.expr)?;
                    let snapshot = self.assign_temp(super::MirValueKind::Operand(value), ty, arg.span);
                    captured.insert(arg.expr.id, snapshot);
                }
                // Snapshot omitted defaults after explicit arguments, at the carrier site.
                if let Some(params) = self.context.body_tables.function_params.get(&def).cloned() {
                    for default in params
                        .iter()
                        .skip(args.len())
                        .filter_map(|param| param.default)
                    {
                        let value = self.lower_call_arg_value(default)?;
                        let ty = self.expr_ty(default)?;
                        let snapshot = self.assign_temp(super::MirValueKind::Operand(value), ty, default.span);
                        captured.insert(default.id, snapshot);
                    }
                }
                self.stored_async_args.insert(local.def_id, captured);
            }
            self.stored_async.insert(local.def_id, init.clone());
            return Some(());
        }

        // A synchronous producer returns an already materialized carrier. Keep it in
        // a slot so it can be forwarded after the producing frame has returned.
        // Direct async-call locals retain the stricter stored-await admission above.
        let returned_carrier = !local.mutable
            && local.await_store.is_none()
            && local.init.as_ref().is_some_and(|init| {
                matches!(&init.kind, HirExpressionKind::Call(callee, _, _, None)
                    if matches!(callee.kind, HirExpressionKind::Path(def)
                        if self.context.frozen.callables.function_async.get(&def) == Some(&false)))
            });
        if !local.is_await && !returned_carrier && matches!(self.normalized_type(ty), Type::PromiseFailable(_, _)) {
            self.errors
                .push(MirError::not_yet(span, "async value carrier"));
            return None;
        }

        // A kernel range-slice binding is an alias, not storage: record the
        // view its accesses compose through, and emit neither a local nor a
        // statement. The checker admits only fully proven slices here.
        if self.is_device_kernel_entry_lowering()
            && let Some(init) = &local.init
            && let Some(view) = self.device_slice_view_from_init(init)
        {
            self.device.slice_views.insert(local.def_id, view);
            return Some(());
        }

        // Local slots store access-marker payloads so projections and method receivers see values,
        // not wrappers.
        let copy_bind = self.types.is_copy_view(ty);
        // An immutable byte-list `ref` local (`ref list<b8>` / `ref list<b8, size N>`) always
        // preserves its reference wrapper so backends carry the two-word `(kind, handle)`
        // borrowed ABI regardless of whether the initializer is ordinary storage or a window.
        if !local.mutable
            && !local.is_await
            && local.await_store.is_none()
            && local.size != radix_hir::HirLocalSize::Runtime
            && super::is_borrowed_byte_list_ref(self.types, ty)
            && let Some(init) = &local.init
            && !matches!(init.kind, HirExpressionKind::ConversionAssign { .. })
            && !self.context.shapes.stores.contains_key(&init.id)
        {
            let value = self.lower_expr_value(init)?;
            let mir_ty = MirType::semantic(ty);
            let id = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id,
                name: Some(local.name),
                ty: mir_ty,
                mutable: local.mutable,
                span,
            });
            self.assign(MirPlace::local(id), value, mir_ty, span);
            self.bindings
                .insert(local.def_id, LocalBinding { local: id, ty: mir_ty });
            return Some(());
        }
        // A `ref` local reads a place: its storage type is the payload too — except immutable
        // byte-list references (`ref list<b8>` / `ref list<b8, size N>`), which keep their
        // reference wrapper for the borrowed two-word `(kind, handle)` carrier ABI even when
        // the binding itself can be repointed.
        let mir_ty = if !local.is_await
            && local.await_store.is_none()
            && local.size != radix_hir::HirLocalSize::Runtime
            && super::is_borrowed_byte_list_ref(self.types, ty)
        {
            MirType::semantic(ty)
        } else if copy_bind || self.types.is_own_view(ty) || self.types.is_ref_view(ty) {
            MirType::semantic(self.types.peel_access_marker(ty).1)
        } else if let Some(carrier_ty) = self.device_mapping_carrier_ty(ty) {
            MirType::semantic(carrier_ty)
        } else {
            MirType::semantic(super::async_surface::carrier_storage_type(self.types, ty))
        };
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: Some(local.name), ty: mir_ty, mutable: local.mutable, span });

        if local.mutable && self.closures.shared_bindings.contains(&local.def_id) {
            return self.lower_shared_local(local, id, ty, mir_ty, span);
        }

        if !local.mutable
            && let Some(source) = local.init.as_ref().and_then(extent_source_path)
        {
            let size_parameter = if self.signature.size_params.contains_key(&source) {
                Some(source)
            } else {
                self.signature.size_parameter_aliases.get(&source).copied()
            };
            if let Some(size_parameter) = size_parameter {
                self.signature
                    .size_parameter_aliases
                    .insert(local.def_id, size_parameter);
            }
        }

        if let Some(init) = &local.init {
            let previous = if local.is_await {
                Some(self.awaited_operand.replace(init.id))
            } else {
                None
            };
            let result = (|| {
                if let HirExpressionKind::ConversionAssign { source, recovery, .. }
                | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                    source,
                    recovery,
                    ..
                }) = &init.kind
                {
                    // The conversion target is this new binding, not a resolvable self-reference;
                    // convert into its slot.
                    self.lower_conversio_assign_to_destination(
                        source,
                        recovery.as_deref(),
                        MirPlace::local(id),
                        mir_ty,
                        span,
                        init,
                    )?;
                } else if let Some(site) = &local.await_store {
                    self.lower_await_store(init, MirPlace::local(id), mir_ty, site.clone(), span)?;
                } else if local.size == radix_hir::HirLocalSize::Runtime {
                    // A runtime `let size` is a lift store: evaluate its source once, check the
                    // scalar witness for non-negativity, then store.
                    let value = self.lower_expr_value(init)?;
                    self.runtime_call_to_place(
                        None,
                        MirIntrinsic::TensorShapeCheck(MirShapeCheck {
                            relations: Vec::new(),
                            size_bindings: vec![MirShapeBinding {
                                parameter: 0,
                                witness: MirShapeExpr::ScalarArgument { argument: 0 },
                            }],
                        }),
                        vec![value.clone()],
                        MirType::semantic(self.types.primitive(Primitive::Void)),
                        span,
                    );
                    self.assign(MirPlace::local(id), value, mir_ty, span);
                } else if self.context.shapes.stores.contains_key(&init.id)
                    && !matches!(init.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..))
                {
                    let value = if local.is_await
                        && (matches!(init.kind, HirExpressionKind::Path(def) if self.stored_async.contains_key(&def))
                            || (matches!(init.kind, HirExpressionKind::Path(_))
                                && init
                                    .ty
                                    .is_some_and(|ty| matches!(self.normalized_type(ty), Type::PromiseFailable(_, _)))))
                    {
                        self.lower_await_operand(init)?
                    } else {
                        self.lower_expr_value(init)?
                    };
                    self.emit_store_shape_check(init.id, value.clone(), span)?;
                    self.assign(MirPlace::local(id), value, mir_ty, span);
                } else if copy_bind {
                    // `copy` bind: deep-duplicate the initializer; the source stays live and shares
                    // nothing with the binding.
                    let source = self.lower_expr_value(init)?;
                    self.runtime_call_to_place(
                        Some(MirPlace::local(id)),
                        MirIntrinsic::Duplicate,
                        vec![source],
                        mir_ty,
                        span,
                    );
                } else if matches!(init.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..))
                    && let Type::Cursor(element) = self.normalized_type(ty)
                {
                    let element = *element;
                    let value = self.lower_expr_value(init)?;
                    let array = self.types.find_array(element);
                    let eligible = self.lazy_cursor_bindings.contains(&local.def_id);
                    let stream = match (&value, self.storage.frontier.current()) {
                        (MirOperand::Temp(temp), Some(block)) => match self.block_mut(block).statements.last_mut() {
                            Some(MirStatement {
                                kind:
                                    MirStatementKind::RuntimeCall {
                                        destination: Some(destination),
                                        call:
                                            super::MirRuntimeCall {
                                                intrinsic: MirIntrinsic::CursorStream(stream),
                                                return_ty,
                                                ..
                                            },
                                    },
                                ..
                            }) if *destination == MirPlace::temp(*temp) => {
                                let callee = stream.callee;
                                if eligible {
                                    stream.stepped = true;
                                    if let Some(array) = array {
                                        *return_ty = MirType::semantic(array);
                                    }
                                }
                                Some((*temp, callee))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((temp, callee)) = stream {
                        if !eligible {
                            self.errors
                                .push(MirError::not_yet(span, "stored generator requires lazy cursor suspension"));
                            return None;
                        }
                        if let Some(array) = array {
                            self.temps[temp.0 as usize].ty = MirType::semantic(array);
                        }
                        self.lazy_cursor_temps.insert(local.def_id, (temp, callee));
                    } else {
                        self.assign(MirPlace::local(id), value, mir_ty, span);
                    }
                } else if local.is_await
                    && (matches!(init.kind, HirExpressionKind::Path(def) if self.stored_async.contains_key(&def))
                        || (matches!(init.kind, HirExpressionKind::Path(_))
                            && init
                                .ty
                                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::PromiseFailable(_, _)))))
                {
                    let value = self.lower_await_operand(init)?;
                    self.assign(MirPlace::local(id), value, mir_ty, span);
                } else {
                    self.lower_expr_to_destination(init, MirPlace::local(id), mir_ty)?;
                }
                Some(())
            })();
            if let Some(previous) = previous {
                self.awaited_operand = previous;
            }
            result?;
        } else if local.runtime_provided && matches!(self.types.get(ty), Type::Record(_)) {
            self.lower_cli_record_initializer(id, ty, mir_ty, span);
        } else if local.runtime_provided {
            // Runtime-provided locals come from runtime setup, not an initializer or
            // zero-init.
        } else if local.mutable {
            let zero = self.type_zero_operand(ty, span)?;
            self.assign(MirPlace::local(id), zero, mir_ty, span);
        }
        // `fixum`/`sit` deferred-init (`!mutable`, no init`) stays unassigned until `←`.
        self.record_proven_local(local.def_id, id, local.mutable);
        self.bindings
            .insert(local.def_id, LocalBinding { local: id, ty: mir_ty });
        Some(())
    }

    /// Stage the initializer/zero, then construct a fresh shared cell each time the declaration
    /// runs. Body paths access the payload projection; nested closures capture the cell, preserving
    /// rebinding.
    pub(super) fn lower_shared_local(
        &mut self,
        local: &HirLocal,
        id: MirLocalId,
        ty: TypeId,
        mir_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let staging = self.push_temp(mir_ty, span);
        let staging_place = MirPlace::temp(staging);
        if let Some(init) = &local.init {
            let previous = if local.is_await {
                Some(self.awaited_operand.replace(init.id))
            } else {
                None
            };
            let result = (|| {
                if let HirExpressionKind::ConversionAssign { source, recovery, .. }
                | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                    source,
                    recovery,
                    ..
                }) = &init.kind
                {
                    self.lower_conversio_assign_to_destination(
                        source,
                        recovery.as_deref(),
                        staging_place.clone(),
                        mir_ty,
                        span,
                        init,
                    )?;
                } else if let Some(site) = &local.await_store {
                    self.lower_await_store(init, staging_place.clone(), mir_ty, site.clone(), span)?;
                } else {
                    self.lower_expr_to_destination(init, staging_place.clone(), mir_ty)?;
                }
                Some(())
            })();
            if let Some(previous) = previous {
                self.awaited_operand = previous;
            }
            result?;
        } else {
            let zero = self.type_zero_operand(ty, span)?;
            self.assign(staging_place.clone(), zero, mir_ty, span);
        }
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(id),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::SharedCell,
                    ty: mir_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Place(
                        staging_place,
                    ))]),
                },
            },
            span,
        });
        let cell = MirPlace::local(id);
        let mut content = cell.clone();
        content.projections.push(MirProjection::SharedCell);
        self.closures
            .captured_bindings
            .insert(local.def_id, content);
        self.closures
            .captured_binding_metadata
            .insert(local.def_id, (local.name, mir_ty));
        self.closures.shared_cells.insert(local.def_id, cell);
        self.bindings
            .insert(local.def_id, LocalBinding { local: id, ty: mir_ty });
        Some(())
    }

    /// Materialize a typed constant into an immutable local at the current frontier.
    ///
    /// `item_def_id` is the source binding identity. Unlike the cached top-level path, this always
    /// allocates, so callers must avoid duplicate materialization.
    ///
    /// # Errors
    /// Returns `None` on missing type, initializer failure, or divergence, without publishing this
    /// binding. Partial MIR and diagnostics may remain.
    ///
    /// # Panics
    /// Can panic on out-of-bounds type/index IDs or symbols in the constant or its initializer.
    pub fn lower_const_binding(&mut self, item_def_id: DefId, konst: &HirConst, span: Span) -> Option<()> {
        let Some(ty) = konst.ty else {
            self.errors
                .push(MirError::missing_type(span, "top-level const declaration"));
            return None;
        };

        let mir_ty = MirType::semantic(ty);
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: Some(konst.name), ty: mir_ty, mutable: false, span });
        if let HirExpressionKind::ConversionAssign { source, recovery, .. } = &konst.value.kind {
            // Typed `↤` initializer: the destination is the const binding just declared, so convert
            // the source to its declared type and store once.
            self.lower_conversio_assign_to_destination(
                source,
                recovery.as_deref(),
                MirPlace::local(id),
                mir_ty,
                span,
                &konst.value,
            )?;
        } else {
            self.lower_expr_to_destination(&konst.value, MirPlace::local(id), mir_ty)?;
        }
        self.bindings
            .insert(item_def_id, LocalBinding { local: id, ty: mir_ty });
        Some(())
    }

    /// Reuse cached constant locals; reject recursive materialization before publishing a new
    /// binding.
    pub(super) fn lower_top_level_const_binding(
        &mut self,
        item_def_id: DefId,
        konst: &HirConst,
        span: Span,
    ) -> Option<LocalBinding> {
        if let Some(binding) = self.bindings.get(&item_def_id).copied() {
            return Some(binding);
        }
        if !self.aux.materializing_consts.insert(item_def_id) {
            self.errors
                // language: a top-level const cannot depend on itself
                .push(MirError::impossible(span, "recursive top-level const before MIR lowering"));
            return None;
        }

        let Some(ty) = konst.ty else {
            self.errors
                .push(MirError::missing_type(span, "top-level const declaration"));
            self.aux.materializing_consts.remove(&item_def_id);
            return None;
        };

        let mir_ty = MirType::semantic(ty);
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: Some(konst.name), ty: mir_ty, mutable: false, span });
        let lowered = self.lower_expr_to_destination(&konst.value, MirPlace::local(id), mir_ty);
        self.aux.materializing_consts.remove(&item_def_id);
        lowered?;
        let binding = LocalBinding { local: id, ty: mir_ty };
        self.bindings.insert(item_def_id, binding);
        Some(binding)
    }
}

/// A path that preserves a size extent through the ordinary numeric wrappers
/// inserted by type checking.
fn extent_source_path(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Widen { operand, .. } | HirExpressionKind::Conversion { source: operand, .. } => {
            extent_source_path(operand)
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "bindings_test.rs"]
mod bindings_test;
