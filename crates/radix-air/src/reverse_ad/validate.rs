use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirLiteral, AirTensorOp, AirValueId,
    IndexedGatherContract, IndexedScatterContract, IndexedScatterPolicy, resolve_binding_int_list,
    validate_gather_runtime_contract, validate_gather_tensor_contract,
    validate_scatter_add_contract, validate_scatter_add_runtime_contract,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_types::{TypeId, TypeTable};

use super::replay::{build_literal_map, resolve_cond, resolve_scrutinee};
use super::types::{CalleeCompanionInfo, ReverseAdError};

// ── Validation gate ─────────────────────────────────────────────────────

/// Recursively search a block's bindings (including nested control-flow
/// bodies) for `AirExpr::Call`. Returns the first Call diagnostic found.
fn find_call_in_block_body(body: &AirBlock) -> Option<ReverseAdError> {
    for binding in &body.bindings {
        match &binding.expr {
            AirExpr::Call { .. } => {
                return Some(ReverseAdError::expression_not_yet(
                    "Calls are not supported in differentiable regions".to_owned(),
                    "reverse_ad_call_not_supported",
                    binding.span,
                ));
            }
            AirExpr::Block(inner) => {
                if let Some(e) = find_call_in_block_body(inner) {
                    return Some(e);
                }
            }
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(e) = find_call_in_block_body(then_block) {
                    return Some(e);
                }
                if let Some(eb) = else_block
                    && let Some(e) = find_call_in_block_body(eb)
                {
                    return Some(e);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    if let Some(e) = find_call_in_block_body(&arm.body) {
                        return Some(e);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Recursively search a block's bindings (including nested control-flow
/// bodies) for branch proof obligations the transform cannot discharge:
/// `If` conditions that do not resolve to `Bool` literals, `Match`
/// scrutinees that do not resolve to `Int` literals, and arm `guard`s
/// that do not resolve to `Bool` literals. Resolution uses exactly the
/// literal-coverage rule the forward replay can discharge — the literal
/// map built from the top-level primal bindings, threaded unchanged into
/// nested blocks — so admit/reject stays in agreement with what
/// `replay_forward` can actually select (D-PRP-003, fail-closed reject).
fn collect_unresolved_branch_errors(
    body: &AirBlock,
    literal_map: &FxHashMap<AirValueId, AirLiteral>,
) -> Vec<ReverseAdError> {
    let mut errors = Vec::new();
    for binding in &body.bindings {
        match &binding.expr {
            AirExpr::Block(inner) => {
                errors.extend(collect_unresolved_branch_errors(inner, literal_map));
            }
            AirExpr::If {
                cond,
                then_block,
                else_block,
            } => {
                if resolve_cond(literal_map, *cond).is_none() {
                    errors.push(ReverseAdError::ExpressionUnsupported {
                        message: "If condition does not resolve to a Bool literal at transform time (fail-closed branch rejection)".to_owned(),
                        issue: "reverse_ad_unresolved_branch_condition",
                        span: binding.span,
                    });
                }
                errors.extend(collect_unresolved_branch_errors(then_block, literal_map));
                if let Some(eb) = else_block {
                    errors.extend(collect_unresolved_branch_errors(eb, literal_map));
                }
            }
            AirExpr::Match { scrutinees, arms } => {
                let bad_scrutinee = scrutinees
                    .iter()
                    .find(|s| resolve_scrutinee(literal_map, **s).is_none());
                if let Some(scrutinee) = bad_scrutinee {
                    errors.push(ReverseAdError::ExpressionUnsupported {
                        message: format!(
                            "Match scrutinee a{} does not resolve to an Int literal at transform time (fail-closed branch rejection)",
                            scrutinee.0
                        ),
                        issue: "reverse_ad_unresolved_branch_condition",
                        span: binding.span,
                    });
                }
                let resolved_scrutinees: Option<Vec<_>> = scrutinees
                    .iter()
                    .map(|scrutinee| resolve_scrutinee(literal_map, *scrutinee))
                    .collect();
                if let Some(values) = resolved_scrutinees
                    && !arms.iter().any(|arm| match_arm_matches(arm, &values))
                {
                    errors.push(ReverseAdError::ExpressionUnsupported {
                        message: "Match has no arm that matches its resolved scrutinee values"
                            .to_owned(),
                        issue: "reverse_ad_unresolved_branch_condition",
                        span: binding.span,
                    });
                }
                for arm in arms {
                    errors.extend(collect_unresolved_branch_errors(&arm.body, literal_map));
                }
            }
            _ => {}
        }
    }
    errors
}

fn match_arm_matches(arm: &crate::AirMatchArm, values: &[i64]) -> bool {
    arm.patterns.len() == values.len()
        && arm
            .patterns
            .iter()
            .zip(values)
            .all(|(pattern, value)| match pattern {
                crate::AirPattern::Literal(AirLiteral::Int(literal)) => literal == value,
                crate::AirPattern::Wildcard | crate::AirPattern::Binding(_, _) => true,
                _ => false,
            })
}

/// Validate the primal `AirFunction` before the AD transform.
///
/// Rejects unsupported ops, broadcasting, empty bodies, and invalid result
/// values. Control flow (If/Match/Block) is admitted, but fail-closed:
/// branch proof obligations the transform cannot discharge — `If`
/// conditions that do not resolve to `Bool` literals, `Match` scrutinees
/// that do not resolve to `Int` literals — are rejected rather than guessed.
///
/// When `callee_companions` is `Some`, `AirExpr::Call` bindings are admitted
/// if the callee's `DefId` is present in the map (interprocedural AD path).
/// When `None` (intra-procedural path), all `Call` bindings are rejected.
///
/// # Errors
///
/// Returns the collected rejections: unsupported ops, broadcasting, empty
/// bodies, invalid result values, and the fail-closed branch obligations
/// described above.
pub fn validate_primal(
    primal: &AirFunction,
    types: &TypeTable,
    callee_companions: Option<&FxHashMap<DefId, CalleeCompanionInfo>>,
    has_tensor_params: bool,
) -> Result<(), Vec<ReverseAdError>> {
    let mut errors = Vec::new();
    let body = &primal.body;

    if body.bindings.is_empty() {
        errors.push(ReverseAdError::BodyEmpty {
            message: "primal AIR block has no TensorOp bindings".to_owned(),
            issue: "reverse_ad_empty_body",
            span: body.span,
        });
        return Err(errors);
    }

    let Some(result_value) = body.result else {
        errors.push(ReverseAdError::ResultInvalid {
            message: "primal AIR block has no result value".to_owned(),
            issue: "reverse_ad_no_result",
            span: body.span,
        });
        return Err(errors);
    };

    let result_binding = body.bindings.iter().find(|b| b.value == result_value);
    if has_tensor_params {
        match result_binding {
            Some(b) if matches!(b.expr, AirExpr::TensorOp { .. }) => {}
            // A scalar float arithmetic `Binary` result scales or combines
            // an already-reduced loss (`crux_entropia * ((N ↦ f32) /
            // valid_count)`); the reverse walk differentiates exactly the
            // predicate's four ops and fails closed on the rest, so this
            // gate mirrors it rather than widening admission.
            Some(b)
                if matches!(&b.expr,
                AirExpr::Binary { op, .. }
                    if super::vjp::differentiable_scalar_binary(*op, b.ty, types)) => {}
            // ARC-6: a `reducta` fold result is the last-element read of a
            // `cumulata` scan output (`Index` into the scan binding). The
            // walk fail-closes on any non-fold `Index` read, so only the
            // reduce extraction is admitted here.
            Some(b)
                if matches!(
                    &b.expr,
                    AirExpr::Index { object, .. }
                        if body.bindings.iter().any(|sb| sb.value == *object
                            && matches!(
                                sb.expr,
                                AirExpr::TensorOp {
                                    op: AirTensorOp::Scan { .. },
                                    ..
                                }
                            ))
                ) => {}
            // A call to a differentiable callee produces a differentiable
            // result (for example `return nn.gelu(h)` in a composite layer or
            // `return loss_fn(y, target)` in a wrapper primal).
            Some(b)
                if matches!(
                    &b.expr,
                    AirExpr::Call { callee, .. }
                        if callee_companions.is_some_and(|m| m.contains_key(callee))
                ) => {}
            Some(b) if matches!(b.expr, AirExpr::RoutedContraction { .. }) => {
                errors.push(ReverseAdError::expression_not_yet(
                    "routed contraction result is not differentiable yet".to_owned(),
                    "reverse_ad_unsupported_binding",
                    b.span,
                ));
            }
            Some(_) => {
                errors.push(ReverseAdError::ResultInvalid {
                    message: "primal result binding is not a TensorOp".to_owned(),
                    issue: "reverse_ad_non_tensorop_result",
                    span: body.span,
                });
            }
            None => {
                errors.push(ReverseAdError::ResultInvalid {
                    message: format!(
                        "primal result value a{} has no defining binding",
                        result_value.0
                    ),
                    issue: "reverse_ad_result_undefined",
                    span: body.span,
                });
            }
        }
    }

    // D-PRP-003: fail-closed branch gate. The forward replay selects branch
    // bodies by literal evaluation at transform time; a branch predicate
    // the transform cannot resolve is a proof obligation it cannot
    // discharge, so it is rejected rather than guessed. Resolution coverage
    // is exactly `build_literal_map`'s — top-level literal bindings of the
    // primal body, threaded unchanged through nested blocks — matching what
    // `replay_forward` can actually select.
    let literal_map = build_literal_map(body);
    errors.extend(collect_unresolved_branch_errors(body, &literal_map));

    collect_binding_errors(primal, types, body, callee_companions, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn collect_binding_errors(
    primal: &AirFunction,
    types: &TypeTable,
    body: &AirBlock,
    callee_companions: Option<&FxHashMap<DefId, CalleeCompanionInfo>>,
    errors: &mut Vec<ReverseAdError>,
) {
    // Replay flattens nested bodies into one binding list under one value-id
    // space, so a nested op's operands resolve against every binding, not
    // only the top-level ones.
    let scope = flatten_bindings(body);
    let detached_only = detached_only_values(&scope, body.result);
    for binding in &body.bindings {
        match &binding.expr {
            AirExpr::Block(inner) => {
                // Recurse into inner block to reject nested Call (Stage H).
                if let Some(e) = find_call_in_block_body(inner) {
                    errors.push(e);
                }
                collect_nested_tensor_op_errors(
                    primal,
                    types,
                    inner,
                    &scope,
                    &detached_only,
                    callee_companions,
                    errors,
                );
            }
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                // Recurse into branch bodies to reject nested Call (Stage H).
                if let Some(e) = find_call_in_block_body(then_block) {
                    errors.push(e);
                }
                if let Some(eb) = else_block
                    && let Some(e) = find_call_in_block_body(eb)
                {
                    errors.push(e);
                }
                collect_nested_tensor_op_errors(
                    primal,
                    types,
                    then_block,
                    &scope,
                    &detached_only,
                    callee_companions,
                    errors,
                );
                if let Some(eb) = else_block {
                    collect_nested_tensor_op_errors(
                        primal,
                        types,
                        eb,
                        &scope,
                        &detached_only,
                        callee_companions,
                        errors,
                    );
                }
            }
            AirExpr::Match { arms, .. } => {
                collect_match_arm_errors(arms, binding, errors);
                for arm in arms {
                    collect_nested_tensor_op_errors(
                        primal,
                        types,
                        &arm.body,
                        &scope,
                        &detached_only,
                        callee_companions,
                        errors,
                    );
                }
            }
            AirExpr::Call { callee, .. } => {
                let admitted = callee_companions.is_some_and(|m| m.contains_key(callee));
                if !admitted {
                    errors.push(ReverseAdError::expression_not_yet(
                        "Calls are not supported in differentiable regions".to_owned(),
                        "reverse_ad_call_not_supported",
                        binding.span,
                    ));
                }
            }
            AirExpr::TensorOp { .. } => {
                collect_tensor_op_errors(
                    primal,
                    types,
                    binding,
                    &scope,
                    &detached_only,
                    callee_companions,
                    errors,
                );
            }
            _ => {} // Non-TensorOp bindings allowed, but cannot be on the derivative path
        }
    }
}

/// Every binding of `body` with nested control-flow bodies appended, the
/// block's own bindings first so a top-level id wins any collision.
fn flatten_bindings(body: &AirBlock) -> Vec<AirBinding> {
    let mut flat = body.bindings.clone();
    for binding in &body.bindings {
        match &binding.expr {
            AirExpr::Block(inner) => flat.extend(flatten_bindings(inner)),
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                flat.extend(flatten_bindings(then_block));
                if let Some(eb) = else_block {
                    flat.extend(flatten_bindings(eb));
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    flat.extend(flatten_bindings(&arm.body));
                }
            }
            _ => {}
        }
    }
    flat
}

/// Call `f` for every value a cotangent can follow out of `expr`. With `stop_at_detach`
/// set, the operand edge of a `Detach` node is not followed: that is the path a live
/// gradient takes. Without it, every edge is followed: that is the path a forward value takes.
fn cotangent_edges(expr: &AirExpr, stop_at_detach: bool, f: &mut impl FnMut(AirValueId)) {
    match expr {
        AirExpr::Copy(id) => f(*id),
        AirExpr::Field { object, .. } => f(*object),
        AirExpr::Index { object, index } => {
            f(*object);
            f(*index);
        }
        AirExpr::Range { start, end, step } => {
            f(*start);
            f(*end);
            if let Some(step) = step {
                f(*step);
            }
        }
        AirExpr::Unary { operand, .. } | AirExpr::Materialize { value: operand, .. } => {
            f(*operand);
        }
        AirExpr::Binary { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        AirExpr::Tuple(ids) | AirExpr::Array(ids) => ids.iter().for_each(|&id| f(id)),
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            fields.iter().for_each(|field| f(field.value));
        }
        AirExpr::Call { args, .. } => args.iter().for_each(|&id| f(id)),
        AirExpr::ScaledContraction { args, .. } | AirExpr::RoutedContraction { args, .. } => {
            args.iter().for_each(|&id| f(id))
        }
        AirExpr::TensorOp {
            op: AirTensorOp::Detach,
            ..
        } if stop_at_detach => {}
        AirExpr::TensorOp { args, .. } => args.iter().for_each(|&id| f(id)),
        AirExpr::Block(block) => {
            for binding in &block.bindings {
                cotangent_edges(&binding.expr, stop_at_detach, f);
            }
            if let Some(result) = block.result {
                f(result);
            }
        }
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            f(*cond);
            for block in std::iter::once(then_block).chain(else_block.iter()) {
                for binding in &block.bindings {
                    cotangent_edges(&binding.expr, stop_at_detach, f);
                }
                if let Some(result) = block.result {
                    f(result);
                }
            }
        }
        AirExpr::Match {
            scrutinees, arms, ..
        } => {
            scrutinees.iter().for_each(|&id| f(id));
            for arm in arms {
                for binding in &arm.body.bindings {
                    cotangent_edges(&binding.expr, stop_at_detach, f);
                }
                if let Some(result) = arm.body.result {
                    f(result);
                }
            }
        }
        AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => {}
    }
}

/// Values that reach the block result only through a `Detach` operand.
///
/// A value is alive when a forward path leads from it to `result`, and live when a
/// cotangent path does. The difference is a detached-only subgraph: the reverse walk never
/// visits it, so it owes no reverse rule (`.detach()` around an op reverse mode declines).
/// A value on a shared path, which also feeds the result outside a `Detach`, stays live and
/// fails closed when its op has no rule.
fn detached_only_values(scope: &[AirBinding], result: Option<AirValueId>) -> FxHashSet<AirValueId> {
    let Some(result) = result else {
        return FxHashSet::default();
    };
    let reach = |stop_at_detach: bool| {
        let mut seen = FxHashSet::default();
        let mut stack = vec![result];
        while let Some(value) = stack.pop() {
            if !seen.insert(value) {
                continue;
            }
            if let Some(binding) = scope.iter().find(|binding| binding.value == value) {
                cotangent_edges(&binding.expr, stop_at_detach, &mut |operand| {
                    stack.push(operand)
                });
            }
        }
        seen
    };
    let alive = reach(false);
    let live = reach(true);
    alive.difference(&live).copied().collect()
}

/// Hold every `TensorOp` nested in a control-flow body to the per-op gate the
/// top level applies. Replay inlines every branch body, selected or not, so an
/// op the gate would reject at the top level is just as unsound one level
/// down. Nested `Call` bindings are `find_call_in_block_body`'s.
fn collect_nested_tensor_op_errors(
    primal: &AirFunction,
    types: &TypeTable,
    body: &AirBlock,
    scope: &[AirBinding],
    detached_only: &FxHashSet<AirValueId>,
    callee_companions: Option<&FxHashMap<DefId, CalleeCompanionInfo>>,
    errors: &mut Vec<ReverseAdError>,
) {
    for binding in &body.bindings {
        match &binding.expr {
            AirExpr::TensorOp { .. } => {
                collect_tensor_op_errors(
                    primal,
                    types,
                    binding,
                    scope,
                    detached_only,
                    callee_companions,
                    errors,
                );
            }
            AirExpr::Block(inner) => {
                collect_nested_tensor_op_errors(
                    primal,
                    types,
                    inner,
                    scope,
                    detached_only,
                    callee_companions,
                    errors,
                );
            }
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                collect_nested_tensor_op_errors(
                    primal,
                    types,
                    then_block,
                    scope,
                    detached_only,
                    callee_companions,
                    errors,
                );
                if let Some(eb) = else_block {
                    collect_nested_tensor_op_errors(
                        primal,
                        types,
                        eb,
                        scope,
                        detached_only,
                        callee_companions,
                        errors,
                    );
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    collect_nested_tensor_op_errors(
                        primal,
                        types,
                        &arm.body,
                        scope,
                        detached_only,
                        callee_companions,
                        errors,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Reject what a `Match` cannot linearize. Nested `Call` bindings are rejected
/// unconditionally here (fail-closed): the interprocedural admission
/// `callee_companions` grants applies to top-level `Call` bindings, not to ones
/// nested inside an arm body.
fn collect_match_arm_errors(
    arms: &[crate::AirMatchArm],
    binding: &crate::AirBinding,
    errors: &mut Vec<ReverseAdError>,
) {
    if arms.len() > 5 {
        errors.push(ReverseAdError::expression_not_yet(
            format!(
                "Match with {} arms is not yet supported in reverse-mode AD (max 5)",
                arms.len()
            ),
            "reverse_ad_match_too_many_arms",
            binding.span,
        ));
    }
    if arms.is_empty() {
        errors.push(ReverseAdError::ExpressionUnsupported {
            message: "Match with no arms cannot be linearized in reverse-mode AD (zero-arm Match)"
                .to_owned(),
            issue: "reverse_ad_empty_match",
            span: binding.span,
        });
    }
    // Recurse into arm bodies to reject nested Call (Stage H).
    for arm in arms {
        if let Some(e) = find_call_in_block_body(&arm.body) {
            errors.push(e);
        }
    }
}

fn collect_tensor_op_errors(
    primal: &AirFunction,
    types: &TypeTable,
    binding: &crate::AirBinding,
    scope: &[AirBinding],
    detached_only: &FxHashSet<AirValueId>,
    callee_companions: Option<&FxHashMap<DefId, CalleeCompanionInfo>>,
    errors: &mut Vec<ReverseAdError>,
) {
    match &binding.expr {
        AirExpr::TensorOp {
            op: AirTensorOp::Expand,
            args,
        } => {
            let valid = match args.as_slice() {
                [input, shape] => value_type(primal, scope, *input)
                    .zip(resolve_binding_int_list(scope, *shape))
                    .is_some_and(|(source, dims)| {
                        crate::valid_expansion(source, binding.ty, &dims, types)
                    }),
                _ => false,
            };
            if !valid {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: "expand requires a static equal-rank singleton expansion and matching shape list".to_owned(),
                    issue: "reverse_ad_expand_shape",
                    span: binding.span,
                });
            }
        }
        AirExpr::TensorOp {
            op: AirTensorOp::Cast,
            args,
        } => {
            let source = match args.as_slice() {
                [arg] => scope
                    .iter()
                    .find(|b| b.value == *arg)
                    .map(|b| b.ty)
                    .or_else(|| primal.params.iter().find(|p| p.value == *arg).map(|p| p.ty)),
                _ => None,
            };
            if !source.is_some_and(|source| {
                radix_types::shaped_conversion::plain_float_tensor_cast(types, source, binding.ty)
            }) {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: "shaped cast requires one plain float tensor and preserves its axes"
                        .to_owned(),
                    issue: "reverse_ad_cast_contract",
                    span: binding.span,
                });
            }
        }
        // ARC-5: a serial-combine scan is admitted when its combine is
        // an in-program AIR-lane DefId with a companion (a named Tier-A
        // combine or an ARC-4 lifted capture-free closure). The
        // pre-finalizer seed DefId(0) and unknown combines fail closed.
        AirExpr::TensorOp {
            op: AirTensorOp::Scan { combine },
            args,
        } => {
            if combine.0 == 0 || !callee_companions.is_some_and(|m| m.contains_key(combine)) {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "cumulata scan combine DefId({}) has no companion in the current AirProgram; closure combines must be capture-free and lifted",
                        combine.0
                    ),
                    issue: "reverse_ad_scan_combine_no_companion",
                    span: binding.span,
                });
            }
            if args.len() != 2 {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "cumulata scan takes canonical args [x, init]; found {}",
                        args.len()
                    ),
                    issue: "reverse_ad_scan_arity",
                    span: binding.span,
                });
            }
        }
        AirExpr::TensorOp {
            op: AirTensorOp::Max | AirTensorOp::Min,
            args,
        } => {
            if args.len() != 1 {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "extremum reduction requires 1 operand; found {}",
                        args.len()
                    ),
                    issue: "reverse_ad_extremum_arity",
                    span: binding.span,
                });
            }
        }
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args,
        } => {
            if args.len() != 2 {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "Fill requires canonical operands [shape_ref, value]; found {}",
                        args.len()
                    ),
                    issue: "reverse_ad_fill_arity",
                    span: binding.span,
                });
            }
        }
        AirExpr::TensorOp {
            op:
                AirTensorOp::BatchedAttention {
                    kv_heads,
                    q_per_kv,
                    seq,
                    head_dim,
                    hidden,
                    ..
                },
            args,
        } => {
            if args.len() != 4 {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "BatchedAttention requires canonical operands [q, k, v, scale]; found {}",
                        args.len()
                    ),
                    issue: "reverse_ad_attention_arity",
                    span: binding.span,
                });
            } else {
                let valid_axes = *kv_heads > 0
                    && *q_per_kv > 0
                    && *seq > 0
                    && *head_dim > 0
                    && kv_heads
                        .checked_mul(*q_per_kv)
                        .and_then(|gm| gm.checked_mul(*head_dim))
                        == Some(*hidden);
                if !valid_axes {
                    errors.push(ReverseAdError::ExpressionUnsupported {
                        message: "BatchedAttention axes must be positive and hidden must equal kv_heads * q_per_kv * head_dim".to_owned(),
                        issue: "reverse_ad_attention_contract",
                        span: binding.span,
                    });
                } else if let (Some(q_ty), Some(k_ty), Some(v_ty)) = (
                    value_type(primal, scope, args[0]),
                    value_type(primal, scope, args[1]),
                    value_type(primal, scope, args[2]),
                ) {
                    match radix_types::attention::attention_axes(types, [q_ty, k_ty, v_ty]) {
                        Ok(axes) if axes == [*kv_heads, *q_per_kv, *seq, *head_dim, *hidden] => {}
                        _ => {
                            errors.push(ReverseAdError::ExpressionUnsupported {
                                message: "BatchedAttention operand shapes disagree with node axes"
                                    .to_owned(),
                                issue: "reverse_ad_attention_contract",
                                span: binding.span,
                            });
                        }
                    }
                }
            }
        }
        AirExpr::TensorOp { op, args }
            if matches!(
                *op,
                AirTensorOp::Gather
                    | AirTensorOp::ScatterAdd
                    | AirTensorOp::IndexedGather { .. }
                    | AirTensorOp::IndexedScatter { .. }
            ) =>
        {
            if let Err(message) =
                validate_indexed_tensor_op(primal, binding, scope, *op, args, types)
            {
                errors.push(ReverseAdError::ExpressionUnsupported {
                    message,
                    // The guard admits only the indexed family.
                    issue: match op {
                        AirTensorOp::Gather | AirTensorOp::IndexedGather { .. } => {
                            "reverse_ad_gather_contract"
                        }
                        _ => "reverse_ad_scatter_add_contract",
                    },
                    span: binding.span,
                });
            }
        }
        // Broadcast is now supported by the AD pass (Stage C); shape
        // reduction happens during VJP rule application in
        // transform_reverse_ad. Ops that resolve supported here pass the
        // gate; the rest fail closed. The support set is not a second
        // hand-typed list: it is derived from the dispatch authority
        // (`super::vjp::reverse_ad_op_supported`), whose exhaustive
        // match owns every rule-or-decline decision.
        AirExpr::TensorOp { op, args: _ }
            if !super::vjp::reverse_ad_op_supported(*op)
                && !detached_only.contains(&binding.value) =>
        {
            errors.push(ReverseAdError::operation_not_yet(
                *op,
                format!(
                    "tensor op `{}` is not supported by reverse-mode AD in this stage",
                    op.method_name()
                ),
                "reverse_ad_unsupported_op",
                binding.span,
            ));
        }
        _ => {}
    }
}

fn validate_indexed_tensor_op(
    primal: &AirFunction,
    binding: &crate::AirBinding,
    scope: &[AirBinding],
    op: AirTensorOp,
    args: &[AirValueId],
    types: &TypeTable,
) -> Result<(), String> {
    let (ids_value, tensor_value) = match op {
        AirTensorOp::IndexedGather { axis } => {
            let (&source, &ids) = args.first().zip(args.get(1)).ok_or_else(|| {
                "indexed_gather requires canonical operands [source, ids]".to_owned()
            })?;
            if args.len() != 2 {
                return Err(format!(
                    "indexed_gather requires canonical operands [source, ids], found {}",
                    args.len()
                ));
            }
            // The ids operand is rank-one i32/u32 and the result replaces
            // the axis extent with the id count, on any static axis.
            let source_ty = value_type(primal, scope, source)
                .ok_or_else(|| format!("indexed_gather tensor value a{} has no type", source.0))?;
            let ids_ty = value_type(primal, scope, ids)
                .ok_or_else(|| format!("indexed_gather IDs value a{} has no type", ids.0))?;
            IndexedGatherContract {
                source: source_ty,
                ids: ids_ty,
                result: binding.ty,
                axis: usize::try_from(axis)
                    .map_err(|_| "indexed_gather axis overflows usize".to_owned())?,
            }
            .validate(types)?;
            (ids, source)
        }
        AirTensorOp::IndexedScatter { axis, policy } => {
            if args.len() != 3 {
                return Err(
                    "indexed_scatter requires canonical operands [destination, ids, updates]"
                        .to_owned(),
                );
            }
            if policy == IndexedScatterPolicy::Overwrite {
                return Err(
                    "reverse AD does not support indexed_scatter overwrite: duplicate overwrite write ordering is not established across AIR backends"
                        .to_owned(),
                );
            }
            let destination_ty = value_type(primal, scope, args[0])
                .ok_or_else(|| "indexed_scatter destination has no type".to_owned())?;
            let ids_ty = value_type(primal, scope, args[1])
                .ok_or_else(|| "indexed_scatter IDs have no type".to_owned())?;
            let updates_ty = value_type(primal, scope, args[2])
                .ok_or_else(|| "indexed_scatter updates have no type".to_owned())?;
            IndexedScatterContract {
                destination: destination_ty,
                ids: ids_ty,
                updates: updates_ty,
                result: binding.ty,
                axis: usize::try_from(axis)
                    .map_err(|_| "indexed_scatter axis overflows usize".to_owned())?,
                policy,
            }
            .validate(types)?;
            (args[1], args[2])
        }
        AirTensorOp::Gather => {
            let (&table, &ids) = args
                .first()
                .zip(args.get(1))
                .ok_or_else(|| "gather requires canonical operands [table, ids]".to_owned())?;
            if args.len() != 2 {
                return Err(format!(
                    "gather requires canonical operands [table, ids], found {}",
                    args.len()
                ));
            }
            (ids, table)
        }
        AirTensorOp::ScatterAdd => {
            let (&ids, &updates) = args.first().zip(args.get(1)).ok_or_else(|| {
                "scatter_add requires canonical operands [ids, updates]".to_owned()
            })?;
            if args.len() != 2 {
                return Err(format!(
                    "scatter_add requires canonical operands [ids, updates], found {}",
                    args.len()
                ));
            }
            (ids, updates)
        }
        _ => return Ok(()),
    };
    let ids_ty = value_type(primal, scope, ids_value).ok_or_else(|| {
        format!(
            "{} IDs value a{} has no type",
            op.method_name(),
            ids_value.0
        )
    })?;
    let tensor_ty = value_type(primal, scope, tensor_value).ok_or_else(|| {
        format!(
            "{} tensor value a{} has no type",
            op.method_name(),
            tensor_value.0
        )
    })?;
    // Literal ids keep the value-proven contract; a run-time ids operand is
    // proven by type and rank instead (the runtime owns the range check).
    match (resolve_binding_int_list(scope, ids_value), op) {
        (Some(ids), AirTensorOp::Gather) => {
            validate_gather_tensor_contract(tensor_ty, ids_ty, binding.ty, &ids, types)
        }
        (Some(ids), AirTensorOp::ScatterAdd) => {
            validate_scatter_add_contract(binding.ty, ids_ty, tensor_ty, &ids, types)
        }
        (None, AirTensorOp::Gather) => {
            validate_gather_runtime_contract(tensor_ty, ids_ty, binding.ty, types)
        }
        (None, AirTensorOp::ScatterAdd) => {
            validate_scatter_add_runtime_contract(binding.ty, ids_ty, tensor_ty, types)
        }
        _ => Ok(()),
    }
}

fn value_type(primal: &AirFunction, scope: &[AirBinding], value: AirValueId) -> Option<TypeId> {
    primal
        .params
        .iter()
        .find(|param| param.value == value)
        .map(|param| param.ty)
        .or_else(|| {
            scope
                .iter()
                .find(|binding| binding.value == value)
                .map(|binding| binding.ty)
        })
}
