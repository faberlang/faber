use crate::{AirBinding, AirBlock, AirExpr, AirLiteral, AirPattern, AirTensorOp, AirValueId};
use handroll::FxHashMap;

use super::types::ReverseAdError;

/// Replayed bindings plus the primal→replayed value remap.
type Replayed = (Vec<AirBinding>, FxHashMap<AirValueId, AirValueId>);

/// Fail-closed error for a primal block that `validate_primal` should have
/// rejected before replay.
fn replay_invariant(message: &str, span: radix_lexer::Span) -> Vec<ReverseAdError> {
    vec![ReverseAdError::ExpressionUnsupported {
        message: message.to_owned(),
        issue: "reverse_ad_replay_invariant",
        span,
    }]
}

// ── Forward replay (Stage B: recompute policy) ─────────────────────────

/// Build a lookup from `AirValueId` to the literal it resolves to,
/// for the top-level primal bindings only. Returns a map from value
/// id to the resolved literal. Only covers Literal bindings in the
/// given block; nested blocks are not searched.
pub(super) fn build_literal_map(block: &AirBlock) -> FxHashMap<AirValueId, AirLiteral> {
    let mut map = FxHashMap::default();
    for binding in &block.bindings {
        if let AirExpr::Literal(ref lit) = binding.expr {
            map.insert(binding.value, lit.clone());
        }
    }
    map
}

/// Resolve a cond value (Bool literal) or scrutinee value (Int literal) by
/// looking it up in the literal map, which is built from the top-level
/// primal bindings.
pub(super) fn resolve_cond(
    literal_map: &FxHashMap<AirValueId, AirLiteral>,
    cond: AirValueId,
) -> Option<bool> {
    match literal_map.get(&cond) {
        Some(AirLiteral::Bool(b)) => Some(*b),
        _ => None,
    }
}

pub(super) fn resolve_scrutinee(
    literal_map: &FxHashMap<AirValueId, AirLiteral>,
    scrutinee: AirValueId,
) -> Option<i64> {
    match literal_map.get(&scrutinee) {
        Some(AirLiteral::Int(n)) => Some(*n),
        _ => None,
    }
}

/// Replay a primal block into a flat list of bindings suitable for
/// reverse-mode walking. Control flow (Block/If/Match) is linearized:
/// branch bodies are replayed flat and a non-differentiable Copy of the
/// selected branch's result is emitted as the merge point. The selected
/// branch is determined by evaluating literal conditions/scrutinees at
/// transform time. Fail-closed (D-PRP-003): `validate_primal` rejects any
/// primal whose branch conditions do not resolve to literals before replay,
/// so the former best-effort fallback (then-branch / first-arm result for
/// unresolvable conditions) is not reachable through `transform_reverse_ad`.
///
/// Returns the replayed bindings and a remap table from primal value IDs to
/// replayed value IDs. Parameter values are seeded with the provided
/// `param_remap` (primal→companion mappings).
///
/// # Errors
///
/// Returns a fail-closed error when a nested block that must yield a value
/// has no result, or a `Match` has no arms (both rejected earlier by
/// `validate_primal`).
pub fn replay_forward(
    primal: &AirBlock,
    names: &mut crate::AirNameAllocator,
    param_remap: &FxHashMap<AirValueId, AirValueId>,
    literal_map: &FxHashMap<AirValueId, AirLiteral>,
) -> Result<Replayed, Vec<ReverseAdError>> {
    let mut remap: FxHashMap<AirValueId, AirValueId> = FxHashMap::default();
    let mut replayed: Vec<AirBinding> = Vec::with_capacity(primal.bindings.len());

    for (&primal_val, &companion_val) in param_remap {
        remap.insert(primal_val, companion_val);
    }

    for binding in &primal.bindings {
        match &binding.expr {
            AirExpr::Block(inner) => {
                replay_block_binding(
                    inner,
                    binding,
                    names,
                    &mut remap,
                    literal_map,
                    &mut replayed,
                )?;
            }
            AirExpr::If {
                cond,
                then_block,
                else_block,
            } => {
                // Linearization with literal cond evaluation: if the
                // condition is a Bool literal at transform time, evaluate it
                // and copy only the executed branch's result. Fail-closed
                // (D-PRP-003): validate_primal rejects unresolved If
                // conditions before replay, so an unresolved cond here is an
                // invariant violation, not a best-effort fallback.
                let cond_is_true = resolve_cond(literal_map, *cond).ok_or_else(|| {
                    replay_invariant(
                        "If condition does not resolve to a Bool literal",
                        binding.span,
                    )
                })?;
                let (then_bindings, then_remap) =
                    replay_forward(then_block, names, &remap, literal_map)?;
                let then_result = then_block.result.ok_or_else(|| {
                    replay_invariant("If then-block has no result value", binding.span)
                })?;
                let replayed_then_result =
                    then_remap.get(&then_result).copied().unwrap_or(then_result);
                for (k, v) in then_remap {
                    remap.insert(k, v);
                }
                replayed.extend(then_bindings);

                let mut selected_result = replayed_then_result;
                if let Some(else_block) = else_block {
                    let (else_bindings, else_remap) =
                        replay_forward(else_block, names, &remap, literal_map)?;
                    let else_result = else_block.result.ok_or_else(|| {
                        replay_invariant("If else-block has no result value", binding.span)
                    })?;
                    let replayed_else_result =
                        else_remap.get(&else_result).copied().unwrap_or(else_result);
                    for (k, v) in else_remap {
                        remap.insert(k, v);
                    }
                    replayed.extend(else_bindings);
                    if !cond_is_true {
                        selected_result = replayed_else_result;
                    }
                }

                let merge_val = names.value();
                remap.insert(binding.value, merge_val);
                replayed.push(AirBinding {
                    value: merge_val,
                    expr: AirExpr::Copy(selected_result),
                    ty: binding.ty,
                    span: binding.span,
                    role: binding.role,
                });
            }
            AirExpr::Match { scrutinees, arms } => {
                replay_match_binding(
                    scrutinees,
                    arms,
                    binding,
                    names,
                    &mut remap,
                    literal_map,
                    &mut replayed,
                )?;
            }
            _ => {
                let new_value = names.value();
                remap.insert(binding.value, new_value);
                let new_expr = remap_expr(&binding.expr, &remap);
                replayed.push(AirBinding {
                    value: new_value,
                    expr: new_expr,
                    ty: binding.ty,
                    span: binding.span,
                    role: binding.role,
                });
            }
        }
    }

    Ok((replayed, remap))
}

/// Replay one `Block` binding into the flat list: replay the inner block's
/// bindings, thread the accumulated remap, then emit a `Copy` of the replayed
/// inner result as the merge point.
fn replay_block_binding(
    inner: &AirBlock,
    binding: &AirBinding,
    names: &mut crate::AirNameAllocator,
    remap: &mut FxHashMap<AirValueId, AirValueId>,
    literal_map: &FxHashMap<AirValueId, AirLiteral>,
    replayed: &mut Vec<AirBinding>,
) -> Result<(), Vec<ReverseAdError>> {
    // Path B linearization: replay inner block's bindings flat, then emit a
    // Copy of the replayed inner result. The nested replay threads the
    // accumulated remap (not just the param seed) so inner bindings referencing
    // outer non-param values resolve to the replayed companion values.
    let (inner_bindings, inner_remap) = replay_forward(inner, names, remap, literal_map)?;
    for (k, v) in inner_remap {
        remap.insert(k, v);
    }
    replayed.extend(inner_bindings);
    let inner_result = inner
        .result
        .ok_or_else(|| replay_invariant("Block inner block has no result value", binding.span))?;
    let replayed_inner_result = remap.get(&inner_result).copied().unwrap_or(inner_result);
    let new_value = names.value();
    remap.insert(binding.value, new_value);
    replayed.push(AirBinding {
        value: new_value,
        expr: AirExpr::Copy(replayed_inner_result),
        ty: binding.ty,
        span: binding.span,
        role: binding.role,
    });
    Ok(())
}

/// Linearize one `Match` binding during replay: resolve ALL scrutinees to Int
/// literals at transform time, find the matching arm, and copy only its
/// result. An arm matches only if EVERY pattern matches its corresponding
/// resolved scrutinee value and its guard (when present) resolves to `true`.
/// Fail-closed (D-PRP-003): `validate_primal` rejects unresolved Match
/// scrutinees and guards before replay, so an unresolved scrutinee here is an
/// invariant violation, not a best-effort fallback to the first arm.
fn replay_match_binding(
    scrutinees: &[AirValueId],
    arms: &[crate::AirMatchArm],
    binding: &AirBinding,
    names: &mut crate::AirNameAllocator,
    remap: &mut FxHashMap<AirValueId, AirValueId>,
    literal_map: &FxHashMap<AirValueId, AirLiteral>,
    replayed: &mut Vec<AirBinding>,
) -> Result<(), Vec<ReverseAdError>> {
    let mut resolved_scrutinees: Vec<i64> = Vec::with_capacity(scrutinees.len());
    for scrutinee in scrutinees {
        if let Some(n) = resolve_scrutinee(literal_map, *scrutinee) {
            resolved_scrutinees.push(n);
        } else {
            return Err(replay_invariant(
                "Match scrutinee does not resolve to an Int literal",
                binding.span,
            ));
        }
    }

    let mut first_arm_result = None;
    let mut selected_result = None;
    for arm in arms {
        let (arm_bindings, arm_remap) = replay_forward(&arm.body, names, remap, literal_map)?;
        let arm_result = arm
            .body
            .result
            .ok_or_else(|| replay_invariant("Match arm has no result value", binding.span))?;
        let replayed_arm_result = arm_remap.get(&arm_result).copied().unwrap_or(arm_result);
        for (k, v) in arm_remap {
            remap.insert(k, v);
        }
        replayed.extend(arm_bindings);
        if first_arm_result.is_none() {
            first_arm_result = Some(replayed_arm_result);
        }
        // Check if this arm matches every resolved scrutinee.
        if arm_matches_resolved_scrutinees(arm, &resolved_scrutinees) && selected_result.is_none() {
            selected_result = Some(replayed_arm_result);
        }
    }

    let match_result = selected_result.or(first_arm_result).ok_or_else(|| {
        replay_invariant(
            "Match has at least one arm; validate_primal rejects zero-arm Matches",
            binding.span,
        )
    })?;
    let merge_val = names.value();
    remap.insert(binding.value, merge_val);
    replayed.push(AirBinding {
        value: merge_val,
        expr: AirExpr::Copy(match_result),
        ty: binding.ty,
        span: binding.span,
        role: binding.role,
    });
    Ok(())
}

/// Check whether a `Match` arm is selected for the resolved scrutinee
/// values during replay.
///
/// A multi-scrutinee arm matches only if EVERY pattern matches its
/// corresponding resolved scrutinee value (index-for-index).
fn arm_matches_resolved_scrutinees(arm: &crate::AirMatchArm, resolved_scrutinees: &[i64]) -> bool {
    if arm.patterns.len() != resolved_scrutinees.len() {
        // Arity-mismatched arms cannot be discharged by this transform.
        return false;
    }
    arm.patterns
        .iter()
        .zip(resolved_scrutinees.iter())
        .all(|(pat, &n)| match pat {
            AirPattern::Literal(AirLiteral::Int(v)) => *v == n,
            AirPattern::Wildcard | AirPattern::Binding(_, _) => true,
            _ => false,
        })
}

/// Remap all `AirValueId` references in an expression.
fn remap_expr(expr: &AirExpr, remap: &FxHashMap<AirValueId, AirValueId>) -> AirExpr {
    fn r(v: AirValueId, remap: &FxHashMap<AirValueId, AirValueId>) -> AirValueId {
        remap.get(&v).copied().unwrap_or(v)
    }

    match expr {
        AirExpr::Copy(v) => AirExpr::Copy(r(*v, remap)),
        AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => expr.clone(),
        AirExpr::Unary { op, operand } => AirExpr::Unary {
            op: *op,
            operand: r(*operand, remap),
        },
        AirExpr::Binary { op, lhs, rhs } => AirExpr::Binary {
            op: *op,
            lhs: r(*lhs, remap),
            rhs: r(*rhs, remap),
        },
        AirExpr::Field { object, field } => AirExpr::Field {
            object: r(*object, remap),
            field: *field,
        },
        AirExpr::Index { object, index } => AirExpr::Index {
            object: r(*object, remap),
            index: r(*index, remap),
        },
        AirExpr::Range { start, end, step } => AirExpr::Range {
            start: r(*start, remap),
            end: r(*end, remap),
            step: step.map(|s| r(s, remap)),
        },
        AirExpr::Array(vals) => AirExpr::Array(vals.iter().map(|v| r(*v, remap)).collect()),
        AirExpr::Struct { def_id, fields } => AirExpr::Struct {
            def_id: *def_id,
            fields: fields
                .iter()
                .map(|f| crate::AirStructField {
                    name: f.name,
                    value: r(f.value, remap),
                })
                .collect(),
        },
        AirExpr::Record { fields } => AirExpr::Record {
            fields: fields
                .iter()
                .map(|f| crate::AirStructField {
                    name: f.name,
                    value: r(f.value, remap),
                })
                .collect(),
        },
        AirExpr::Tuple(vals) => AirExpr::Tuple(vals.iter().map(|v| r(*v, remap)).collect()),
        AirExpr::Block(inner) => AirExpr::Block(Box::new(remap_block(inner, remap))),
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => AirExpr::If {
            cond: r(*cond, remap),
            then_block: Box::new(remap_block(then_block, remap)),
            else_block: else_block.as_ref().map(|b| Box::new(remap_block(b, remap))),
        },
        AirExpr::Match { scrutinees, arms } => AirExpr::Match {
            scrutinees: scrutinees.iter().map(|s| r(*s, remap)).collect(),
            arms: arms
                .iter()
                .map(|arm| crate::AirMatchArm {
                    patterns: arm.patterns.clone(),
                    body: remap_block(&arm.body, remap),
                    span: arm.span,
                })
                .collect(),
        },
        AirExpr::Call { callee, args } => AirExpr::Call {
            callee: *callee,
            args: args.iter().map(|a| r(*a, remap)).collect(),
        },
        AirExpr::RoutedContraction { contract, args } => AirExpr::RoutedContraction {
            contract: contract.clone(),
            args: args.iter().map(|a| r(*a, remap)).collect(),
        },
        AirExpr::ScaledContraction { contract, args } => AirExpr::ScaledContraction {
            contract: contract.clone(),
            args: args.iter().map(|a| r(*a, remap)).collect(),
        },
        AirExpr::TensorOp { op, args } => AirExpr::TensorOp {
            op: *op,
            args: args.iter().map(|a| r(*a, remap)).collect(),
        },
        AirExpr::Materialize { width, value } => AirExpr::Materialize {
            width: *width,
            value: r(*value, remap),
        },
    }
}

/// Recursively remap all value IDs inside an `AirBlock`.
fn remap_block(block: &AirBlock, remap: &FxHashMap<AirValueId, AirValueId>) -> AirBlock {
    AirBlock {
        bindings: block
            .bindings
            .iter()
            .map(|b| AirBinding {
                value: remap.get(&b.value).copied().unwrap_or(b.value),
                expr: remap_expr(&b.expr, remap),
                ty: b.ty,
                span: b.span,
                role: b.role,
            })
            .collect(),
        result: block.result.map(|v| remap.get(&v).copied().unwrap_or(v)),
        span: block.span,
    }
}

// ── AT1-2: failed-lane carrier consumer scan ───────────────────────────

/// Collect every replayed binding that consumes the failed value of a
/// failable boundary as a normal success operand (AT1-2).
///
/// The scan runs over the linearized bindings `replay_forward` produced, so
/// it rides the existing branch discipline: dead (non-executed) branch
/// bindings are present in the flat list but never receive cotangent, and a
/// failed value hidden inside an unselected arm is not a success use. The
/// only legal consumer is the 0/1 lane-status gate
/// `Mul(guarded, lane_status)` — the standing caller-built-mask rule.
pub(super) fn failed_value_success_uses(
    replayed: &[AirBinding],
    guarded: AirValueId,
    lane_status: AirValueId,
) -> Vec<&AirBinding> {
    replayed
        .iter()
        .filter(|binding| expr_reads_failed_value_as_success(&binding.expr, guarded, lane_status))
        .collect()
}

/// A use is a success use unless it is the lane-status gate pairing the
/// failed value with the 0/1 lane-status mask (either operand order).
fn expr_reads_failed_value_as_success(
    expr: &AirExpr,
    guarded: AirValueId,
    lane_status: AirValueId,
) -> bool {
    let reads = |vals: &[AirValueId]| vals.contains(&guarded);
    match expr {
        AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2
            && ((args[0] == guarded && args[1] == lane_status)
                || (args[0] == lane_status && args[1] == guarded)) =>
        {
            false // the lane-status gate — the one legal consumer
        }
        AirExpr::TensorOp { args, .. }
        | AirExpr::ScaledContraction { args, .. }
        | AirExpr::RoutedContraction { args, .. }
        | AirExpr::Call { args, .. } => reads(args),
        AirExpr::Copy(v) => *v == guarded,
        AirExpr::Unary { operand, .. } | AirExpr::Materialize { value: operand, .. } => {
            *operand == guarded
        }
        AirExpr::Binary { lhs, rhs, .. } => *lhs == guarded || *rhs == guarded,
        AirExpr::Field { object, .. } | AirExpr::Index { object, .. } => *object == guarded,
        AirExpr::Range { start, end, step } => {
            *start == guarded || *end == guarded || step.is_some_and(|s| s == guarded)
        }
        AirExpr::Array(vals) | AirExpr::Tuple(vals) => reads(vals),
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            fields.iter().any(|f| f.value == guarded)
        }
        // Control flow is already linearized by replay; only the surviving
        // cond/scrutinee terms reference the failed value directly (arm and
        // block bodies were flattened into this same binding list).
        AirExpr::If { cond, .. } => *cond == guarded,
        AirExpr::Match { scrutinees, .. } => reads(scrutinees),
        AirExpr::Block(_) | AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => {
            false
        }
    }
}
