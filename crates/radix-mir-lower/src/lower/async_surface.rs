//! Lower yield and await expressions using MIR's existing payload carriers.
//!
//! `expr.rs` dispatches analyzed HIR `Yield`, `Await`, and `ReturnAwait` here.
//! These helpers consume the inner expression plus the enclosing expression's
//! type/span and return an operand in the current function. Call and error-edge
//! construction belongs to `runtime.rs`; awaited local stores use its separate
//! `lower_await_store` path. No scheduler or suspension-state machine is built
//! here: await operations rely on the payload carriers produced upstream.
//!
//! HIR IDs/types must match the builder's semantic arenas and context. Emission
//! requires an open frontier, and child lowering may change that frontier.
//! `None` propagates a child failure/control transfer or a missing required
//! result type; missing types record `MirError`. `Some` can coexist with builder
//! errors, and neither outcome rolls back earlier statements or temps.
//! This module does not execute async work or perform file/process I/O.
//! `lower.rs` assembles and validates the function; `Cede` typing lives in
//! `radix-mir/src/validate/intrinsic.rs`, and execution in the MIR consumers.
//! This lowering shape is not a scheduling guarantee.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

/// Intern the callable storage contract for every failable promise before lowering.
pub(super) fn ensure_carrier_types(types: &mut TypeTable) {
    let promises: Vec<_> = types
        .types()
        .iter()
        .filter_map(|ty| match ty {
            Type::PromiseFailable(ok, err) => Some((*ok, *err)),
            _ => None,
        })
        .collect();
    for (ret, err) in promises {
        types.function(carrier_signature(ret, err));
    }
}

fn carrier_signature(ret: TypeId, err: TypeId) -> radix_types::FuncSig {
    radix_types::FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret,
        err: Some(err),
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

pub(super) fn carrier_storage_type(types: &TypeTable, ty: TypeId) -> TypeId {
    let mut resolved = ty;
    while let Type::Alias(_, inner) = types.get(resolved) {
        resolved = *inner;
    }
    if let Type::PromiseFailable(ok, err) = types.get(resolved) {
        types
            .find_equal(&Type::Func(carrier_signature(*ok, *err)))
            .unwrap_or(ty)
    } else {
        ty
    }
}

/// Rewrite struct field validation/lowering types so failable-promise fields use the
/// same deferred callable carrier as locals, parameters, and return slots.
pub(super) fn normalize_struct_field_carriers(
    struct_fields: &mut FxHashMap<DefId, FxHashMap<Symbol, MirType>>,
    types: &TypeTable,
) {
    for fields in struct_fields.values_mut() {
        for field_ty in fields.values_mut() {
            let carrier = carrier_storage_type(types, field_ty.semantic_id());
            *field_ty = MirType::semantic(carrier);
        }
    }
}

impl FunctionBuilder<'_> {
    /// Construct a deferred direct-call closure, snapshotting its arguments now.
    pub(super) fn lower_failable_carrier(
        &mut self,
        def: DefId,
        args: &[radix_hir::HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Type::PromiseFailable(ok, err) = *self.normalized_type(expr.ty?) else {
            return None;
        };
        let Some(params) = self.context.body_tables.function_params.get(&def).cloned() else {
            self.errors
                .push(MirError::not_yet(expr.span, "async value carrier"));
            return None;
        };
        if params.len() < args.len()
            || params
                .iter()
                .any(|p| !matches!(p.mode, HirParamMode::Owned) || p.ty.is_none() || p.name.is_none())
            || args
                .iter()
                .any(|a| a.spread || a.name.is_some() || a.marker.is_some())
            || params.iter().skip(args.len()).any(|p| p.default.is_none())
        {
            self.errors
                .push(MirError::not_yet(expr.span, "async value carrier"));
            return None;
        }
        // Evaluate and snapshot each argument before evaluating the next. Delaying
        // the copy until after the whole argument list would observe later mutations.
        let mut values = Vec::with_capacity(params.len());
        for (index, param) in params.iter().enumerate() {
            let value = if let Some(arg) = args.get(index) {
                self.lower_call_arg_value(&arg.expr)?
            } else {
                self.lower_call_arg_value(param.default?)?
            };
            let ty = MirType::semantic(param.ty?);
            values.push(self.assign_temp(MirValueKind::Operand(value), ty, expr.span));
        }
        let value_ty = MirType::semantic(carrier_storage_type(self.types, expr.ty?));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "synthetic function IDs are bounded by u32"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let env_id = MirClosureEnvironmentId(id.0);
        let mut captures = Vec::new();
        let mut fields = Vec::new();
        for (index, (param, value)) in params.iter().zip(values).enumerate() {
            let ty = MirType::semantic(param.ty?);
            let place = self.assign_temp_place(MirValueKind::Operand(value), ty, expr.span);
            let name = param.name?;
            let source = DefId(u32::MAX - u32::try_from(index).ok()?);
            captures.push(MirClosureCapture {
                source,
                name,
                ty,
                source_place: place.clone(),
                mode: MirCaptureMode::Value,
            });
            fields.push(MirNamedOperand { name, value: MirOperand::Place(place) });
        }
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(MirType::semantic(err)),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut call_args = Vec::new();
        if !captures.is_empty() {
            let local = nested.add_hidden_closure_environment_local(value_ty, expr.span);
            for capture in &captures {
                call_args.push(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(local),
                    projections: vec![MirProjection::ClosureCapture { environment: env_id, source: capture.source }],
                }));
            }
            self.closures.environments.push(MirClosureEnvironment {
                id: env_id,
                function: id,
                value_ty,
                environment_local: local,
                captures,
            });
        }
        let entry = nested.fresh_block(expr.span);
        nested.switch_to(entry);
        if let Some(value) = nested.lower_failable_call(
            MirCallee::definition_with_type_args(def, Vec::new()),
            call_args,
            MirType::semantic(ok),
            MirType::semantic(err),
            None,
            expr.span,
        ) {
            nested.terminate_current(MirTerminatorKind::Return(Some(value)), expr.span);
        }
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: MirType::semantic(ok),
            error_ty: Some(MirType::semantic(err)),
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: expr.span,
        });
        if fields.is_empty() {
            return Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(id))),
                value_ty,
                expr.span,
            ));
        }
        let environment = self.construct_temp(
            MirAggregateKind::ClosureEnvironment(env_id),
            MirAggregateFields::Named(fields),
            MirType::semantic(self.types.primitive(Primitive::Unknown)),
            expr.span,
        );
        Some(self.assign_temp(
            MirValueKind::Closure(MirClosureValue { function: id, environment, environment_id: env_id }),
            value_ty,
            expr.span,
        ))
    }

    pub(super) fn lower_await_operand(&mut self, inner: &HirExpression) -> Option<MirOperand> {
        if let HirExpressionKind::Path(def) = inner.kind
            && let Some(call) = self.stored_async.get(&def).cloned()
        {
            let args = self
                .stored_async_args
                .get(&def)
                .cloned()
                .unwrap_or_default();
            let previous = std::mem::replace(&mut self.active_async_args, args);
            let result = self.lower_await_operand(&call);
            self.active_async_args = previous;
            return result;
        }
        if let Some(ty) = inner.ty
            && let Type::PromiseFailable(ok, err) = *self.normalized_type(ty)
            && !matches!(&inner.kind, HirExpressionKind::Call(callee, ..) if matches!(callee.kind, HirExpressionKind::Path(def) if self.definition_call_is_async(def, inner)))
        {
            let carrier = self.lower_expr_value(inner)?;
            return self.lower_failable_call(
                MirCallee::Value(carrier),
                Vec::new(),
                MirType::semantic(ok),
                MirType::semantic(err),
                None,
                inner.span,
            );
        }
        let previous = self.awaited_operand.replace(inner.id);
        let result = self.lower_expr_value(inner);
        self.awaited_operand = previous;
        result
    }

    /// Emit `Cede` after evaluating `inner`, using `expr`'s analyzed result type.
    ///
    /// The enclosing MIR function's generator flag determines the validator's
    /// interpretation: a generator's argument is its yielded value, while a
    /// non-generator's argument must have `Promissum` type and is compared by
    /// payload type. The caller must preserve that function flag during assembly;
    /// this helper neither inspects it nor checks argument compatibility.
    /// Returns `Unit` for the canonical vacuum result or a typed result temp.
    /// `Cede` is a runtime-call statement, not a CFG suspension terminator.
    ///
    /// # Errors
    ///
    /// Returns `None` if `inner` fails to lower or `expr` has no type. Child
    /// diagnostics are retained; a missing result type is diagnosed here.
    pub(super) fn lower_cede_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        // Yielded async calls have an eager payload representation, but the
        // generator's yielded slot retains the checked promise type.
        let value = if let HirExpressionKind::Call(callee, ..) = &inner.kind
            && let HirExpressionKind::Path(def) = callee.kind
            && self.definition_call_is_async(def, inner)
            && !self.callable_is_generator(callee)
            && inner
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Promise(_)))
        {
            self.lower_call_arg_value(inner)?
        } else {
            self.lower_expr_value(inner)?
        };
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Suspend, vec![value], ty, expr.span))
    }

    /// Evaluate `Await`'s operand for effects and return the vacuum carrier.
    ///
    /// The inner expression is lowered once, including any call/error edges.
    /// Its successful payload is discarded; an alternate exit is not caught
    /// here. `expr`'s type is deliberately not read, and no return terminator
    /// or separate await operation is emitted.
    ///
    /// # Errors
    ///
    /// Returns `None` if operand lowering fails; otherwise returns constant
    /// `Unit`, even when the discarded payload had a non-vacuum type.
    pub(super) fn lower_await_expr(&mut self, inner: &HirExpression, _expr: &HirExpression) -> Option<MirOperand> {
        self.lower_await_operand(inner)?;
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Materialize `ReturnAwait`'s resolved payload at the analyzed expression type.
    ///
    /// The caller supplies a payload-typed `expr` and an `inner` whose lowered
    /// operand carries that payload. A typed temp exposes this type to validation
    /// of the enclosing return; the helper does not inspect or unwrap a promise
    /// type itself. The canonical vacuum result instead returns constant `Unit`,
    /// after lowering the operand. Statement lowering owns the return edge.
    ///
    /// # Errors
    ///
    /// Returns `None` for child failure or a diagnosed missing result type.
    pub(super) fn lower_return_await_expr(
        &mut self,
        inner: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let value = self.lower_await_operand(inner)?;
        let ty = self.expr_ty(expr)?;
        if self.is_vacuum(ty) {
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        // Keep the payload type on addressable storage: the inner HIR type may
        // still describe a promise, and this helper must not re-run its call.
        Some(self.assign_temp(MirValueKind::Operand(value), ty, expr.span))
    }
}

/// Scalar arguments are snapshotted at carrier creation; fresh integer-list
/// literals can safely be constructed later at the await point.
fn scalar_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(
            Primitive::Bool
                | Primitive::Int
                | Primitive::Signed
                | Primitive::Float
                | Primitive::String
                | Primitive::Ascii
        )
    )
}

fn literal_int_list(expr: &HirExpression, types: &TypeTable) -> bool {
    matches!(&expr.kind, HirExpressionKind::Array(items)
        if expr.ty.is_some_and(|ty| matches!(types.get(ty), Type::Array(element) if matches!(types.get(*element), Type::Primitive(Primitive::Int | Primitive::Signed))))
            && items.iter().all(|item| matches!(item, HirArrayElement::Expr(expr) if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(value)) if i64::try_from(value).is_ok()))))
}

pub(super) fn capture_async_arg(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| scalar_type(types, ty))
}

pub(super) fn capture_deferred_call(
    init: &HirExpression,
    function_params: &FxHashMap<DefId, Vec<context::CallableParamMeta<'_>>>,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::Call(callee, _, args, None) = &init.kind else {
        return false;
    };
    let HirExpressionKind::Path(def) = callee.kind else {
        return false;
    };
    function_params.get(&def).is_some_and(|params| {
        params.len() >= args.len()
            && params.iter().all(|param| {
                matches!(param.mode, HirParamMode::Owned)
                    && param.ty.is_some_and(|ty| scalar_type(types, ty) || matches!(types.get(ty), Type::Array(element) if matches!(types.get(*element), Type::Primitive(Primitive::Int | Primitive::Signed))))
            })
            && params.iter().skip(args.len()).all(|param| param.default.is_some_and(|default| capture_async_arg(default, types)))
    }) && args.iter().all(|arg| {
        !arg.spread && arg.marker.is_none() && arg.name.is_none()
            && (capture_async_arg(&arg.expr, types) || literal_int_list(&arg.expr, types))
    })
}

/// Literal scalar and fresh literal-list arguments have no observable evaluation
/// effects, so they may be constructed at await even across intervening effects.
fn pure_literal_call(
    init: &HirExpression,
    function_params: &FxHashMap<DefId, Vec<context::CallableParamMeta<'_>>>,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::Call(callee, _, args, None) = &init.kind else {
        return false;
    };
    let HirExpressionKind::Path(def) = callee.kind else {
        return false;
    };
    function_params.get(&def).is_some_and(|params| {
        params.len() >= args.len()
            && params.iter().all(|param| matches!(param.mode, HirParamMode::Owned) && param.ty.is_some_and(|ty| match types.get(ty) {
                Type::Primitive(Primitive::Bool) => true,
                Type::Array(element) => matches!(types.get(*element), Type::Primitive(Primitive::Int | Primitive::Signed)),
                _ => false,
            }))
            && params.iter().skip(args.len()).all(|param| param.default.is_some_and(|default| matches!(default.kind, HirExpressionKind::Literal(HirLiteral::Bool(_)))))
    }) && args.iter().all(|arg| {
        !arg.spread && arg.marker.is_none() && arg.name.is_none() && match &arg.expr.kind {
            HirExpressionKind::Literal(HirLiteral::Bool(_)) => true,
            HirExpressionKind::Array(items) => arg.expr.ty.is_some_and(|ty| matches!(types.get(ty), Type::Array(element) if matches!(types.get(*element), Type::Primitive(Primitive::Int | Primitive::Signed)))) && items.iter().all(|item| matches!(item, HirArrayElement::Expr(expr) if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(value)) if i64::try_from(value).is_ok()))),
            _ => false,
        }
    })
}

/// Admit a single later await. Crossing statements is safe only when the
/// arguments are captured scalars, pure literal lists, or the intervening
/// statements are inert scalar literal bindings; other shapes retain E1829.
pub(super) fn linear_stored_async(
    body: &HirBlock,
    function_params: &FxHashMap<DefId, Vec<context::CallableParamMeta<'_>>>,
    types: &TypeTable,
) -> FxHashSet<DefId> {
    struct Uses {
        def: DefId,
        count: usize,
    }
    impl HirVisitor for Uses {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(def) if def == self.def) {
                self.count += 1;
            }
            walk_expr(self, expr);
        }
    }
    // Only lexical statement blocks execute at most once; do not descend into
    // loops, conditionals, or value-producing expressions.
    fn block_awaits(body: &HirBlock, def: DefId) -> bool {
        body.statements.iter().any(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if local.is_await && local.await_store.is_none() => {
                matches!(local.init.as_ref().map(|init| &init.kind), Some(HirExpressionKind::Path(id)) if *id == def)
            }
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::Block(block) if block.breakable.is_none() => block_awaits(block, def),
                HirExpressionKind::Await(inner) => matches!(inner.kind, HirExpressionKind::Path(id) if id == def),
                _ => false,
            },
            HirStatementKind::Return(Some(expr)) => match &expr.kind {
                HirExpressionKind::ReturnAwait(inner) => matches!(inner.kind, HirExpressionKind::Path(id) if id == def),
                _ => false,
            },
            _ => false,
        })
    }
    fn block_starts_with_await(body: &HirBlock, def: DefId) -> bool {
        body.statements.first().is_some_and(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if local.is_await && local.await_store.is_none() => {
                matches!(local.init.as_ref().map(|init| &init.kind), Some(HirExpressionKind::Path(id)) if *id == def)
            }
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::Block(block) if block.breakable.is_none() => block_starts_with_await(block, def),
                HirExpressionKind::Await(inner) => matches!(inner.kind, HirExpressionKind::Path(id) if id == def),
                _ => false,
            },
            HirStatementKind::Return(Some(expr)) => matches!(&expr.kind, HirExpressionKind::ReturnAwait(inner) if matches!(inner.kind, HirExpressionKind::Path(id) if id == def)),
            _ => false,
        })
    }
    struct Candidates<'a, 'b> {
        allowed: FxHashSet<DefId>,
        function_params: &'a FxHashMap<DefId, Vec<context::CallableParamMeta<'b>>>,
        types: &'a TypeTable,
    }
    impl HirVisitor for Candidates<'_, '_> {
        fn visit_block(&mut self, body: &HirBlock) {
            for (index, statement) in body.statements.iter().enumerate() {
                let HirStatementKind::Local(local) = &statement.kind else {
                    continue;
                };
                for (distance, later) in body.statements[index + 1..].iter().enumerate() {
                    let awaited = match &later.kind {
                        HirStatementKind::Local(awaited) if awaited.is_await => awaited.init.as_ref(),
                        HirStatementKind::Expr(expr) => match &expr.kind {
                            HirExpressionKind::Await(inner) => Some(inner.as_ref()),
                            _ => None,
                        },
                        HirStatementKind::Return(Some(expr)) => match &expr.kind {
                            HirExpressionKind::ReturnAwait(inner) => Some(inner.as_ref()),
                            _ => None,
                        },
                        _ => None,
                    };
                    let nested = matches!(&later.kind, HirStatementKind::Expr(expr)
                        if matches!(&expr.kind, HirExpressionKind::Block(block) if block.breakable.is_none() && block_awaits(block, local.def_id)));
                    if !nested
                        && !matches!(awaited.map(|expr| &expr.kind), Some(HirExpressionKind::Path(def)) if *def == local.def_id)
                    {
                        continue;
                    }
                    let nested_immediate = distance == 0
                        && matches!(&later.kind, HirStatementKind::Expr(expr)
                        if matches!(&expr.kind, HirExpressionKind::Block(block) if block.breakable.is_none() && block_starts_with_await(block, local.def_id)));
                    // An adjacent nested block can itself contain effects;
                    // require creation-time capture or effect-free arguments.
                    if nested
                        && !nested_immediate
                        && !local.init.as_ref().is_some_and(|init| {
                            capture_deferred_call(init, self.function_params, self.types)
                                || pure_literal_call(init, self.function_params, self.types)
                        })
                    {
                        continue;
                    }
                    let inert_middle = body.statements[index + 1..index + distance + 1].iter().all(|stmt| {
                    matches!(&stmt.kind, HirStatementKind::Local(local) if !local.is_await && local.await_store.is_none() && local.ty.is_some_and(|ty| matches!(self.types.get(ty), Type::Primitive(Primitive::Bool | Primitive::Int | Primitive::Signed | Primitive::Float | Primitive::String | Primitive::Ascii))) && matches!(local.init.as_ref().map(|expr| &expr.kind), Some(HirExpressionKind::Literal(_))))
                });
                    if distance > 0
                        && !inert_middle
                        && !local.init.as_ref().is_some_and(|init| {
                            capture_deferred_call(init, self.function_params, self.types)
                                || pure_literal_call(init, self.function_params, self.types)
                        })
                    {
                        continue;
                    }
                    let mut uses = Uses { def: local.def_id, count: 0 };
                    uses.visit_block(body);
                    if uses.count == 1 {
                        self.allowed.insert(local.def_id);
                    }
                }
            }
            radix_hir::visit::walk_block(self, body);
        }
    }
    let mut candidates = Candidates { allowed: FxHashSet::default(), function_params, types };
    candidates.visit_block(body);
    candidates.allowed
}
