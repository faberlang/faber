//! Conversation (`sermo`) methods: open, sink, close and resource id, and the dying
//! failable calls they use.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Recognize conversation handles and send/receive views by their analyzed struct identities.
    ///
    /// Ordinary view operations become `Sermo` intrinsics; close and resource lookup need explicit
    /// failure branches. `None` can mean no matching identity/method or a failed child lowering.
    pub(super) fn lower_sermo_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_ty = receiver.ty?;
        let receiver_def = match self.normalized_type(receiver_ty) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Applied(base, _) => match self.normalized_type(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        }?;
        let op = if Some(receiver_def) == self.context.frozen.channels.sermo {
            match method_name {
                "meus" => radix_mir::MirSermoOp::SendView,
                "tuus" => radix_mir::MirSermoOp::ReceiveView,
                "close" if args.is_empty() => return self.lower_sermo_close(receiver, expr),
                "resource_id" if args.len() == 1 => {
                    return self.lower_sermo_resource_id(receiver, &args[0], expr);
                }
                _ => return None,
            }
        } else if Some(receiver_def) == self.context.frozen.channels.meus {
            match method_name {
                "sink" => radix_mir::MirSermoOp::Send,
                "flush" => radix_mir::MirSermoOp::Flush,
                "fini" => radix_mir::MirSermoOp::Finish,
                _ => return None,
            }
        } else if Some(receiver_def) == self.context.frozen.channels.tuus {
            match method_name {
                "accipe" => radix_mir::MirSermoOp::Receive { frame: self.context.frozen.channels.scrinium? },
                "cursor" => radix_mir::MirSermoOp::Cursor { frame: self.context.frozen.channels.scrinium? },
                "fini" => radix_mir::MirSermoOp::Finish,
                _ => return None,
            }
        } else {
            return None;
        };
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(self.lower_expr_value(receiver)?);
        lowered_args.extend(self.lower_hir_call_args(args)?);
        let return_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Channel(op), lowered_args, return_ty, expr.span))
    }

    /// Lower a sink write, making failures of checked collection/contract writes panic locally.
    ///
    /// Send views emit `Sermo::Send`; lists/sets append; bounded/ranged lists use checked helpers.
    /// Other sinks resolve their contract method. Operands evaluate before the local death trap,
    /// preserving ambient error routing. Missing types/names diagnose; child failures return
    /// `None`. Imported provider routes retain method-call behavior.
    /// Whether `sink ⇇ item` is the ruled direct encode `buf ⇇ (val ↦ list<b8, [K]>
    /// via le|be)`: the receiver payload is a dynamic `list<b8>` and the item is an
    /// authored endian conversion (no recovery, no implicit store) typed as a bounded
    /// byte buffer. The checker admits only this shape; other items keep the single
    /// append.
    fn is_direct_bytes_encode(&self, payload: &Type, item: &HirExpression) -> bool {
        let Type::Array(element) = payload else {
            return false;
        };
        if !matches!(self.types.get(*element), Type::Bits(radix_types::BitsWidth::B8)) {
            return false;
        }
        let Some(item_ty) = item.ty else {
            return false;
        };
        if !matches!(
            self.normalized_type(self.types.peel_access_marker(item_ty).1),
            Type::BoundedBytes { .. }
        ) {
            return false;
        }
        let HirExpressionKind::Conversion { source, params, recovery, implicit, .. } = &item.kind else {
            return false;
        };
        let Some(source_ty) = source.ty else {
            return false;
        };
        let scalar = matches!(
            self.normalized_type(self.types.peel_access_marker(source_ty).1),
            Type::SizedNumeric(_, w)
                if matches!(
                    w,
                    radix_types::NumericWidth::I16
                        | radix_types::NumericWidth::U16
                        | radix_types::NumericWidth::I32
                        | radix_types::NumericWidth::U32
                        | radix_types::NumericWidth::I64
                        | radix_types::NumericWidth::U64
                        | radix_types::NumericWidth::F32
                        | radix_types::NumericWidth::F64
                )
        );
        scalar
            && recovery.is_none()
            && implicit.is_none()
            && params.len() == 1
            && self
                .context
                .interner
                .is_some_and(|interner| matches!(interner.resolve(params[0]), "be" | "le"))
    }

    /// Lower the ruled direct encode as one fused op: the receiver, then the scalar,
    /// each lowered once and in that order, joined by `AppendEncodedBytes` in the
    /// authored byte order. No encoded list is ever built, and a dynamic `list<b8>`
    /// append never fails, so the ordinary sink failure routing is unchanged.
    fn lower_direct_bytes_encode(
        &mut self,
        sink: &HirExpression,
        item: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let vacuum = self.expr_ty(expr)?;
        let HirExpressionKind::Conversion { source, params, .. } = &item.kind else {
            return None;
        };
        let big = self
            .context
            .interner
            .is_some_and(|interner| interner.resolve(params[0]) == "be");
        let receiver = self.lower_expr_value(sink)?;
        let value = self.lower_expr_value(source)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(radix_mir::MirCollectionOp::AppendEncodedBytes { big }),
            vec![receiver, value],
            vacuum,
            span,
        ))
    }

    pub(in crate::lower) fn lower_sink_into(
        &mut self,
        sink: &HirExpression,
        item: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let vacuum = self.expr_ty(expr)?;
        let Some(sink_ty) = sink.ty else {
            self.errors
                .push(MirError::missing_type(span, "sink-into receiver"));
            return None;
        };

        if self
            .context
            .frozen
            .channels
            .meus
            .is_some_and(|meus| self.method_receiver_struct_def(sink_ty) == Some(meus))
        {
            let view = self.lower_expr_value(sink)?;
            let item = self.lower_expr_value(item)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Channel(radix_mir::MirSermoOp::Send),
                vec![view, item],
                vacuum,
                span,
            ));
        }

        let payload = self
            .types
            .get(self.method_receiver_payload_id(sink_ty))
            .clone();
        if self.is_direct_bytes_encode(&payload, item) {
            return self.lower_direct_bytes_encode(sink, item, expr);
        }
        match payload {
            Type::Heap { capacity, .. } => {
                let receiver_ty = MirType::semantic(self.method_receiver_payload_id(sink_ty));
                let receiver = self.lower_expr_value(sink)?;
                let value = self.lower_expr_value(item)?;
                let args = vec![receiver, value];
                return if capacity.is_some() {
                    let item_ty = self.expr_ty(item)?;
                    let error = MirType::semantic(self.types.primitive(Primitive::String));
                    let helper = self.push_bounded_append_helper(receiver_ty, item_ty, vacuum, error, span);
                    self.lower_failable_call(MirCallee::Function(helper), args, vacuum, error, None, span)
                } else {
                    Some(self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::HeapPush),
                        args,
                        vacuum,
                        span,
                    ))
                };
            }
            Type::Array(_) | Type::Set(_) | Type::RangedArray { max: None, .. } => {
                let receiver = self.lower_expr_value(sink)?;
                let item = self.lower_expr_value(item)?;
                return Some(self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Append),
                    vec![receiver, item],
                    vacuum,
                    span,
                ));
            }
            Type::RangedArray { max: Some(max), .. } => {
                let receiver_ty = MirType::semantic(self.method_receiver_payload_id(sink_ty));
                let item_ty = self.expr_ty(item)?;
                let textus = MirType::semantic(self.types.primitive(Primitive::String));
                let helper = self.push_ranged_list_helper(
                    MirCollectionOp::Append,
                    receiver_ty,
                    Some(item_ty),
                    max,
                    vacuum,
                    textus,
                    span,
                );
                let receiver = self.lower_expr_value(sink)?;
                let item = self.lower_expr_value(item)?;
                return Some(self.lower_dying_failable_call(
                    MirCallee::Function(helper),
                    vec![receiver, item],
                    vacuum,
                    textus,
                    span,
                ));
            }
            Type::BoundedArray { .. } => {
                let receiver_ty = MirType::semantic(self.method_receiver_payload_id(sink_ty));
                let item_ty = self.expr_ty(item)?;
                let textus = MirType::semantic(self.types.primitive(Primitive::String));
                let helper = self.push_bounded_append_helper(receiver_ty, item_ty, vacuum, textus, span);
                let receiver = self.lower_expr_value(sink)?;
                let item = self.lower_expr_value(item)?;
                return Some(self.lower_dying_failable_call(
                    MirCallee::Function(helper),
                    vec![receiver, item],
                    vacuum,
                    textus,
                    span,
                ));
            }
            _ => {}
        }

        let Some(method) = self
            .context
            .interner
            .and_then(|interner| interner.lookup(radix_semantic_core::radix_contract::SINKING_METHOD))
        else {
            self.errors.push(MirError::unsupported(
                span,
                "sink-into before the sinking contract's method name is interned",
            ));
            return None;
        };

        let target = self
            .genus_method_target(sink, method)
            .map(|target| target.def_id)
            .or_else(|| self.bound_method_target(sink, method))
            .and_then(|def_id| {
                self.context
                    .frozen
                    .callables
                    .function_errors
                    .get(&def_id)
                    .map(|err_ty| (def_id, *err_ty))
            });
        let Some((def_id, err_ty)) = target else {
            let argument = HirCallArg { name: None, spread: false, marker: None, expr: item.clone(), span: item.span };
            return self.lower_method_call(sink, method, &[], &[argument], None, expr);
        };

        // Do not capture failures from operand evaluation in the sink call's local death trap.
        let receiver = self.lower_expr_value(sink)?;
        let item = self.lower_expr_value(item)?;
        let call_ty = self.expr_ty(expr)?;
        Some(self.lower_dying_failable_call(MirCallee::definition(def_id), vec![receiver, item], call_ty, err_ty, span))
    }

    /// Install a deeper raw-error trap around a call so its failure panics, not an enclosing
    /// handler.
    ///
    /// Arguments must already be evaluated. Restores the trap stack and joins only reachable
    /// success flow; returns a unit operand on success.
    pub(super) fn lower_dying_failable_call(
        &mut self,
        callee: MirCallee,
        args: Vec<MirOperand>,
        ty: MirType,
        err_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let error_temp = self.push_temp(err_ty, span);
        let fail_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        let resource_depth = self.resource_scope_depth();
        let trap = self.scopes.next_trap_context(
            MirPlace::temp(error_temp),
            fail_block,
            TrapCarrier::RawError,
            resource_depth,
        );
        let (_, trap) = self.with_trap(trap, |builder| {
            builder.lower_failable_call(callee, args, ty, err_ty, None, span);
        });
        let error_paths = trap.is_some_and(|trap| {
            self.drop_inner_resource_scopes(trap.resource_depth);
            trap.error_paths
        });
        let call_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join), span);
        if error_paths {
            self.switch_to(fail_block);
            self.die_on_failure(MirOperand::Temp(error_temp), span);
        } else {
            self.seal_unreachable(fail_block, span);
        }
        if call_reaches {
            self.switch_to(join);
        } else {
            self.seal_unreachable(join, span);
        }
        MirOperand::Constant(MirConstant::Unit)
    }

    /// End this path with a panic carrying the failure operand, followed by `Unreachable`.
    pub(super) fn die_on_failure(&mut self, error: MirOperand, span: Span) {
        let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![error], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    /// Close once, inspect the close-failure flag, and route its text payload via
    /// `fail_with_textus`.
    ///
    /// The success path yields the close result; failures use the innermost alternate exit or
    /// panic.
    pub(super) fn lower_sermo_close(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let span = expr.span;
        let sermo = self.lower_expr_value(receiver)?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let sermo_op = |op| MirIntrinsic::Channel(op);
        let closed =
            self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::Close), vec![sermo.clone()], bool_ty, span);
        let failed =
            self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::CloseFailed), vec![sermo.clone()], bool_ty, span);
        let fail_id = self.fresh_block(span);
        let ok_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: failed, then_block: fail_id, else_block: ok_id },
            span,
        );
        self.switch_to(fail_id);
        let message = self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::CloseError), vec![sermo], textus, span);
        self.fail_with_textus(message, span);
        self.switch_to(ok_id);
        Some(closed)
    }

    /// Emit resource lookup, then branch on its failure flag before exposing the returned ID.
    ///
    /// The failure path retrieves the lease's error text and uses `fail_with_textus`; this lowerer
    /// does not authenticate native handles itself.
    pub(super) fn lower_sermo_resource_id(
        &mut self,
        receiver: &HirExpression,
        kind: &HirCallArg,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let sermo = self.lower_expr_value(receiver)?;
        let mut args = vec![sermo.clone()];
        args.extend(self.lower_hir_call_args(std::slice::from_ref(kind))?);
        let id_ty = self.expr_ty(expr)?;
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let sermo_op = |op| MirIntrinsic::Channel(op);
        let id = self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::ResourceId), args, id_ty, span);
        let failed = self.runtime_call_value(
            sermo_op(radix_mir::MirSermoOp::ResourceIdFailed),
            vec![sermo.clone()],
            bivalens,
            span,
        );
        let fail_id = self.fresh_block(span);
        let ok_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: failed, then_block: fail_id, else_block: ok_id },
            span,
        );
        self.switch_to(fail_id);
        let message =
            self.runtime_call_value(sermo_op(radix_mir::MirSermoOp::ResourceIdError), vec![sermo], textus, span);
        self.fail_with_textus(message, span);
        self.switch_to(ok_id);
        Some(id)
    }

    /// Emit a conversation open for an interned route, optionally followed by opener assignment.
    ///
    /// The open is emitted before evaluating `opener`; `None` leaves the new handle unchanged. An
    /// opener is converted to `valor` before `SermoSetOpener`. Returns the original handle operand,
    /// or `None` on missing types/child failure; opening and conversion execute only at runtime.
    pub(in crate::lower) fn lower_ad_expr(
        &mut self,
        route: Symbol,
        opener: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let return_ty = self.expr_ty(expr)?;
        let route_operand = MirOperand::Constant(MirConstant::String(route));
        let sermo = self.runtime_call_value(MirIntrinsic::ChannelOpen, vec![route_operand], return_ty, expr.span);
        let Some(opener) = opener else {
            return Some(sermo);
        };

        let opener_operand = self.lower_expr_value(opener)?;
        let opener_ty = self.expr_ty(opener)?;
        let valor_ty = self.types.primitive(Primitive::Value);
        // WHY: an integer constant's MIR carrier is plain `number` / `number<u64>`, not its
        // possibly narrower HIR contextual width (a fixed-width route opener), and the
        // validator checks the operand against the declared source. Route the opener
        // through the shared coercion so the call declares the carrier it receives.
        let opener_valor = self.convert_operand_to(opener_operand, opener_ty, valor_ty, opener.span);
        self.runtime_call_to_place(
            None,
            MirIntrinsic::ChannelSetOpener,
            vec![sermo.clone(), opener_valor],
            MirType::semantic(self.types.primitive(Primitive::Void)),
            expr.span,
        );
        Some(sermo)
    }
}
