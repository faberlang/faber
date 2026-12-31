//! MIR walkers for closure-environment projection rewriting and synthetic
//! helper reference traversal, shared by intra-module (`monomorphize`) and
//! cross-module (`package_instantiate`) generic specialization.

use handroll::FxHashMap;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCallee,
    MirClosureEnvironment, MirClosureEnvironmentId, MirConstant, MirFunction, MirFunctionId,
    MirIntrinsic, MirOperand, MirOptionChainLink, MirOptionOp, MirPlace, MirProjection,
    MirRuntimeCall, MirStatementKind, MirTerminatorKind, MirValue, MirValueKind,
    type_contains_param,
};
use radix_semantic_core::TypeTable;

/// One reference to a synthetic helper function or its closure environment inside a MIR body.
pub(crate) enum SyntheticRef<'a> {
    Function(&'a mut MirFunctionId),
    Closure {
        function: &'a mut MirFunctionId,
        environment_id: &'a mut MirClosureEnvironmentId,
    },
    ClosureEnv(&'a mut MirClosureEnvironmentId),
}

/// Whether a closure environment's callable or capture types still name generic parameters.
pub(crate) fn closure_env_contains_param(types: &TypeTable, env: &MirClosureEnvironment) -> bool {
    type_contains_param(types, env.value_ty.semantic_id())
        || env
            .captures
            .iter()
            .any(|capture| type_contains_param(types, capture.ty.semantic_id()))
}

/// Whether `place` reads through any `ClosureCapture` projection whose environment ID is in `envs`.
pub(crate) fn place_references_any_env(
    place: &MirPlace,
    envs: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) -> bool {
    if envs.is_empty() {
        return false;
    }
    place.projections.iter().any(|projection| match projection {
        MirProjection::ClosureCapture { environment, .. } => envs.contains_key(environment),
        MirProjection::Index(MirOperand::Place(inner))
        | MirProjection::ProvenIndex(MirOperand::Place(inner)) => {
            place_references_any_env(inner, envs)
        }
        _ => false,
    })
}

/// Rewrite every `MirProjection::ClosureCapture { environment, .. }` in `place` via `env_remaps`.
pub(crate) fn rewrite_place_closure_envs(
    place: &mut MirPlace,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    if env_remaps.is_empty() {
        return;
    }
    for projection in &mut place.projections {
        match projection {
            MirProjection::ClosureCapture { environment, .. } => {
                if let Some(&updated) = env_remaps.get(environment) {
                    *environment = updated;
                }
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                rewrite_operand_closure_envs(operand, env_remaps);
            }
            MirProjection::Field(_)
            | MirProjection::VariantField { .. }
            | MirProjection::SharedCell
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::ComplexPart(_) => {}
        }
    }
}

fn rewrite_operand_closure_envs(
    operand: &mut MirOperand,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    if let MirOperand::Place(place) = operand {
        rewrite_place_closure_envs(place, env_remaps);
    }
}

fn rewrite_callee_closure_envs(
    callee: &mut MirCallee,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    match callee {
        MirCallee::Closure(closure) => {
            rewrite_operand_closure_envs(&mut closure.environment, env_remaps);
        }
        MirCallee::Value(operand) => rewrite_operand_closure_envs(operand, env_remaps),
        MirCallee::Function(_) | MirCallee::Definition { .. } => {}
    }
}

fn rewrite_option_op_closure_envs(
    op: &mut MirOptionOp,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    match op {
        MirOptionOp::None => {}
        MirOptionOp::Some(value)
        | MirOptionOp::IsNil(value)
        | MirOptionOp::IsNotNil(value)
        | MirOptionOp::Unwrap { value, .. } => rewrite_operand_closure_envs(value, env_remaps),
        MirOptionOp::Coalesce { value, fallback } => {
            rewrite_operand_closure_envs(value, env_remaps);
            rewrite_operand_closure_envs(fallback, env_remaps);
        }
        MirOptionOp::Chain { base, link } => {
            rewrite_operand_closure_envs(base, env_remaps);
            match link {
                MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
                MirOptionChainLink::Index(index) => rewrite_operand_closure_envs(index, env_remaps),
                MirOptionChainLink::Call { callee, args } => {
                    rewrite_callee_closure_envs(callee, env_remaps);
                    for arg in args {
                        rewrite_operand_closure_envs(arg, env_remaps);
                    }
                }
            }
        }
    }
}

fn rewrite_runtime_call_closure_envs(
    call: &mut MirRuntimeCall,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    for arg in &mut call.args {
        rewrite_operand_closure_envs(arg, env_remaps);
    }
    if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
        if let Some(recovery) = &mut conversion.recovery {
            rewrite_operand_closure_envs(recovery, env_remaps);
        }
        for defaults in &mut conversion.struct_defaults {
            for field in &mut defaults.fields {
                rewrite_operand_closure_envs(&mut field.value, env_remaps);
            }
        }
    }
}

fn rewrite_aggregate_closure_envs(
    aggregate: &mut MirAggregate,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(op) | MirAggregateItem::Spread(op) => {
                        rewrite_operand_closure_envs(op, env_remaps);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                rewrite_operand_closure_envs(&mut item.value, env_remaps);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                rewrite_operand_closure_envs(&mut item.key, env_remaps);
                rewrite_operand_closure_envs(&mut item.value, env_remaps);
            }
        }
    }
}

/// Rewrite every `ClosureCapture` projection across `function`'s blocks via `env_remaps`.
pub(crate) fn rewrite_function_closure_envs(
    function: &mut MirFunction,
    env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
) {
    if env_remaps.is_empty() {
        return;
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            match &mut statement.kind {
                MirStatementKind::Assign { place, value } => {
                    rewrite_place_closure_envs(place, env_remaps);
                    match &mut value.kind {
                        MirValueKind::Operand(op) | MirValueKind::Unary { operand: op, .. } => {
                            rewrite_operand_closure_envs(op, env_remaps);
                        }
                        MirValueKind::Closure(closure) => {
                            rewrite_operand_closure_envs(&mut closure.environment, env_remaps);
                        }
                        MirValueKind::TensorExtent { tensor, .. } => {
                            rewrite_operand_closure_envs(tensor, env_remaps);
                        }
                        MirValueKind::Binary { lhs, rhs, .. } => {
                            rewrite_operand_closure_envs(lhs, env_remaps);
                            rewrite_operand_closure_envs(rhs, env_remaps);
                        }
                        MirValueKind::Option(op) => rewrite_option_op_closure_envs(op, env_remaps),
                    }
                }
                MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } => {
                    if let Some(destination) = destination {
                        rewrite_place_closure_envs(destination, env_remaps);
                    }
                    rewrite_callee_closure_envs(callee, env_remaps);
                    for arg in args {
                        rewrite_operand_closure_envs(arg, env_remaps);
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    if let Some(destination) = destination {
                        rewrite_place_closure_envs(destination, env_remaps);
                    }
                    rewrite_runtime_call_closure_envs(call, env_remaps);
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    rewrite_place_closure_envs(destination, env_remaps);
                    rewrite_aggregate_closure_envs(aggregate, env_remaps);
                }
            }
        }
        match &mut block.terminator.kind {
            MirTerminatorKind::Return(Some(value))
            | MirTerminatorKind::ReturnError(value)
            | MirTerminatorKind::Switch { value, .. } => {
                rewrite_operand_closure_envs(value, env_remaps);
            }
            MirTerminatorKind::Branch { condition, .. } => {
                rewrite_operand_closure_envs(condition, env_remaps);
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                if let Some(destination) = destination {
                    rewrite_place_closure_envs(destination, env_remaps);
                }
                rewrite_callee_closure_envs(callee, env_remaps);
                for arg in args {
                    rewrite_operand_closure_envs(arg, env_remaps);
                }
                rewrite_place_closure_envs(error_place, env_remaps);
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => {}
        }
    }
}

fn rewrite_operand_refs<F>(operand: &mut MirOperand, rewrite: &mut F) -> bool
where
    F: FnMut(SyntheticRef<'_>) -> bool,
{
    match operand {
        MirOperand::Constant(MirConstant::Function(id)) => rewrite(SyntheticRef::Function(id)),
        MirOperand::Place(place) => rewrite_place_refs(place, rewrite),
        MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(_) => true,
    }
}

fn rewrite_place_refs<F>(place: &mut MirPlace, rewrite: &mut F) -> bool
where
    F: FnMut(SyntheticRef<'_>) -> bool,
{
    for projection in &mut place.projections {
        if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) = projection
            && !rewrite_operand_refs(op, rewrite)
        {
            return false;
        }
    }
    true
}

fn rewrite_callee_refs<F>(callee: &mut MirCallee, rewrite: &mut F) -> bool
where
    F: FnMut(SyntheticRef<'_>) -> bool,
{
    match callee {
        MirCallee::Function(id) => rewrite(SyntheticRef::Function(id)),
        MirCallee::Closure(closure) => {
            rewrite(SyntheticRef::Closure {
                function: &mut closure.function,
                environment_id: &mut closure.environment_id,
            }) && rewrite_operand_refs(&mut closure.environment, rewrite)
        }
        MirCallee::Value(op) => rewrite_operand_refs(op, rewrite),
        MirCallee::Definition { .. } => true,
    }
}

fn rewrite_value_refs<F>(value: &mut MirValue, rewrite: &mut F) -> bool
where
    F: FnMut(SyntheticRef<'_>) -> bool,
{
    match &mut value.kind {
        MirValueKind::Operand(op) | MirValueKind::Unary { operand: op, .. } => {
            rewrite_operand_refs(op, rewrite)
        }
        MirValueKind::Closure(closure) => {
            rewrite(SyntheticRef::Closure {
                function: &mut closure.function,
                environment_id: &mut closure.environment_id,
            }) && rewrite_operand_refs(&mut closure.environment, rewrite)
        }
        MirValueKind::TensorExtent { tensor, .. } => rewrite_operand_refs(tensor, rewrite),
        MirValueKind::Binary { lhs, rhs, .. } => {
            rewrite_operand_refs(lhs, rewrite) && rewrite_operand_refs(rhs, rewrite)
        }
        MirValueKind::Option(op) => match op {
            MirOptionOp::None => true,
            MirOptionOp::Some(v)
            | MirOptionOp::IsNil(v)
            | MirOptionOp::IsNotNil(v)
            | MirOptionOp::Unwrap { value: v, .. } => rewrite_operand_refs(v, rewrite),
            MirOptionOp::Coalesce { value: v, fallback } => {
                rewrite_operand_refs(v, rewrite) && rewrite_operand_refs(fallback, rewrite)
            }
            MirOptionOp::Chain { base, link } => {
                if !rewrite_operand_refs(base, rewrite) {
                    return false;
                }
                match link {
                    MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => true,
                    MirOptionChainLink::Index(index) => rewrite_operand_refs(index, rewrite),
                    MirOptionChainLink::Call { callee, args } => {
                        rewrite_callee_refs(callee, rewrite)
                            && args
                                .iter_mut()
                                .all(|arg| rewrite_operand_refs(arg, rewrite))
                    }
                }
            }
        },
    }
}

/// Visit every synthetic function/closure/environment reference in `function` mutably.
pub(crate) fn rewrite_synthetic_refs_in_function<F>(
    function: &mut MirFunction,
    mut rewrite: F,
) -> bool
where
    F: FnMut(SyntheticRef<'_>) -> bool,
{
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            let ok = match &mut statement.kind {
                MirStatementKind::Assign { place, value } => {
                    rewrite_place_refs(place, &mut rewrite)
                        && rewrite_value_refs(value, &mut rewrite)
                }
                MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } => {
                    destination
                        .as_mut()
                        .is_none_or(|place| rewrite_place_refs(place, &mut rewrite))
                        && rewrite_callee_refs(callee, &mut rewrite)
                        && args
                            .iter_mut()
                            .all(|arg| rewrite_operand_refs(arg, &mut rewrite))
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    let dest_ok = destination
                        .as_mut()
                        .is_none_or(|place| rewrite_place_refs(place, &mut rewrite));
                    let args_ok = call
                        .args
                        .iter_mut()
                        .all(|arg| rewrite_operand_refs(arg, &mut rewrite));
                    let conv_ok = if let MirIntrinsic::Convert(conv) = &mut call.intrinsic {
                        conv.recovery
                            .as_mut()
                            .is_none_or(|op| rewrite_operand_refs(op, &mut rewrite))
                            && conv.struct_defaults.iter_mut().all(|d| {
                                d.fields
                                    .iter_mut()
                                    .all(|f| rewrite_operand_refs(&mut f.value, &mut rewrite))
                            })
                    } else {
                        true
                    };
                    dest_ok && args_ok && conv_ok
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    let env_ok =
                        if let MirAggregateKind::ClosureEnvironment(env_id) = &mut aggregate.kind {
                            rewrite(SyntheticRef::ClosureEnv(env_id))
                        } else {
                            true
                        };
                    let fields_ok = match &mut aggregate.fields {
                        MirAggregateFields::Ordered(items) => {
                            items.iter_mut().all(|item| match item {
                                MirAggregateItem::Operand(op) | MirAggregateItem::Spread(op) => {
                                    rewrite_operand_refs(op, &mut rewrite)
                                }
                            })
                        }
                        MirAggregateFields::Named(items) => items
                            .iter_mut()
                            .all(|item| rewrite_operand_refs(&mut item.value, &mut rewrite)),
                        MirAggregateFields::Keyed(items) => items.iter_mut().all(|item| {
                            rewrite_operand_refs(&mut item.key, &mut rewrite)
                                && rewrite_operand_refs(&mut item.value, &mut rewrite)
                        }),
                    };
                    rewrite_place_refs(destination, &mut rewrite) && env_ok && fields_ok
                }
            };
            if !ok {
                return false;
            }
        }
        let term_ok = match &mut block.terminator.kind {
            MirTerminatorKind::Return(Some(op))
            | MirTerminatorKind::ReturnError(op)
            | MirTerminatorKind::Switch { value: op, .. } => rewrite_operand_refs(op, &mut rewrite),
            MirTerminatorKind::Branch { condition, .. } => {
                rewrite_operand_refs(condition, &mut rewrite)
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                destination
                    .as_mut()
                    .is_none_or(|place| rewrite_place_refs(place, &mut rewrite))
                    && rewrite_callee_refs(callee, &mut rewrite)
                    && args
                        .iter_mut()
                        .all(|arg| rewrite_operand_refs(arg, &mut rewrite))
                    && rewrite_place_refs(error_place, &mut rewrite)
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => true,
        };
        if !term_ok {
            return false;
        }
    }
    true
}
