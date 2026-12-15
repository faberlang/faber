//! Reverse-mode VJP walk and dispatch authority over linearized AIR blocks.
//!
//! One exhaustive match in [`ReverseWalk::dispatch_tensor_op_operand`] owns
//! every rule-or-decline decision for `(AirTensorOp, operand index)`, mirrored by
//! [`reverse_ad_op_supported`]. Shared context lives in [`VjpEnv`],
//! [`VjpEmitter`], and [`ReverseWalk`]; per-op binding emission lives in
//! `super::vjp_ops`.

use crate::{
    AirBinOp, AirBinding, AirExpr, AirFieldKey, AirFunction, AirFunctionId, AirLiteral,
    AirOriginRole, AirPermutation, AirTensorOp, AirUnOp, AirValueId, IndexedScatterPolicy,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{
    Primitive, Type, TypeId, TypeTable, companion_abi::gradient_slot_for_projection,
};

use super::replay::replay_forward;
use super::type_helpers::{
    BroadcastReduction, classify_broadcast_reduction, is_tensor_type,
    reduced_tensor_type_after_axis, sum_axis_permuted_type, tensor_axis_size, tensor_element_type,
    tensor_shapes_equal,
};
use super::types::{CalleeCompanionInfo, CalleeSavesInfo, EmittedCalleeSaves, ReverseAdError};
use super::vjp_attention::{BatchedAttentionSpec, emit_batched_attention_vjp};
#[cfg(test)]
use super::vjp_norm::emit_rope_sign_mask;
use super::vjp_norm::{LayerNormSpec, emit_layer_norm_vjp, emit_rms_norm_vjp, emit_rope_vjp};
use super::vjp_ops::{
    OperandVjp, emit_crux_entropia_vjp, emit_div_rhs_vjp, emit_exp_vjp, emit_extremum_vjp,
    emit_fill_vjp, emit_gather_vjp, emit_gelu_vjp, emit_indexed_gather_vjp,
    emit_indexed_scatter_extremum_vjp, emit_indexed_scatter_product_vjp,
    emit_indexed_scatter_updates_vjp, emit_matmul_vjp, emit_mean_vjp, emit_relu_vjp,
    emit_scalar_binary_vjp, emit_scalar_unary_vjp, emit_scatter_add_vjp, emit_select_vjp,
    emit_softmax_vjp, emit_sqrt_vjp, emit_sum_vjp, emit_tanh_vjp, emit_unary_tensor_vjp,
};

// ── Shared VJP context & emitter ────────────────────────────────────────

/// Immutable program context shared across the reverse walk and any recursive
/// `cumulata` combine walks.
#[derive(Clone, Copy)]
pub(crate) struct VjpEnv<'a> {
    pub(crate) types: &'a TypeTable,
    pub(crate) matmul_transpose_types: &'a FxHashMap<TypeId, TypeId>,
    pub(crate) callee_companions: &'a FxHashMap<DefId, CalleeCompanionInfo>,
    pub(crate) combine_primals: &'a FxHashMap<DefId, &'a AirFunction>,
}

/// Mutable binding emitter and cotangent accumulator for VJP rules.
pub(crate) struct VjpEmitter<'a> {
    pub(crate) body: &'a mut Vec<AirBinding>,
    pub(crate) cotangents: &'a mut FxHashMap<AirValueId, AirValueId>,
    pub(crate) names: &'a mut crate::AirNameAllocator,
    pub(crate) types: &'a TypeTable,
    /// Companion values of unselected tensor parameters under a named selection.
    ///
    /// A cotangent is never accumulated into one, so no binding is emitted for it and
    /// the reverse walk stops there instead of differentiating its producers.
    pub(crate) dead_targets: Option<&'a FxHashSet<AirValueId>>,
    /// Primal function handle stamped onto every VJP-emitted binding.
    pub(crate) primal_fn: AirFunctionId,
    /// Primal binding currently being reverse-differentiated, when known.
    ///
    /// Looked up through the replay→primal remap so the origin points at the
    /// primal's value space, not the companion replay ids.
    pub(crate) active_primal_bind: Option<AirValueId>,
}

impl<'a> VjpEmitter<'a> {
    pub(crate) fn new(
        body: &'a mut Vec<AirBinding>,
        cotangents: &'a mut FxHashMap<AirValueId, AirValueId>,
        names: &'a mut crate::AirNameAllocator,
        types: &'a TypeTable,
        primal_fn: AirFunctionId,
    ) -> Self {
        Self {
            body,
            cotangents,
            names,
            types,
            dead_targets: None,
            primal_fn,
            active_primal_bind: None,
        }
    }

    /// Whether a named selection excludes `target` from every gradient slot.
    pub(super) fn is_dead_target(&self, target: AirValueId) -> bool {
        self.dead_targets
            .is_some_and(|targets| targets.contains(&target))
    }

    /// Origin role for a newly emitted VJP binding.
    fn emit_role(&self) -> AirOriginRole {
        match self.active_primal_bind {
            Some(primal_bind) => AirOriginRole::Vjp {
                primal_fn: self.primal_fn,
                primal_bind,
            },
            None => AirOriginRole::Primal,
        }
    }

    pub(super) fn emit(&mut self, expr: AirExpr, ty: TypeId, span: Span) -> AirValueId {
        let value = self.names.value();
        self.body.push(AirBinding {
            value,
            expr,
            ty,
            span,
            role: self.emit_role(),
        });
        value
    }

    pub(super) fn emit_tensor_op(
        &mut self,
        op: AirTensorOp,
        args: Vec<AirValueId>,
        ty: TypeId,
        span: Span,
    ) -> AirValueId {
        self.emit(AirExpr::TensorOp { op, args }, ty, span)
    }

    pub(super) fn emit_float(&mut self, value: f64, ty: TypeId, span: Span) -> AirValueId {
        self.emit(AirExpr::Literal(AirLiteral::Float(value)), ty, span)
    }

    pub(super) fn emit_int(&mut self, value: i64, ty: TypeId, span: Span) -> AirValueId {
        self.emit(AirExpr::Literal(AirLiteral::Int(value)), ty, span)
    }

    pub(super) fn emit_binary(
        &mut self,
        op: AirBinOp,
        lhs: AirValueId,
        rhs: AirValueId,
        ty: TypeId,
        span: Span,
    ) -> AirValueId {
        self.emit(AirExpr::Binary { op, lhs, rhs }, ty, span)
    }

    pub(super) fn emit_unary(
        &mut self,
        op: AirUnOp,
        operand: AirValueId,
        ty: TypeId,
        span: Span,
    ) -> AirValueId {
        self.emit(AirExpr::Unary { op, operand }, ty, span)
    }

    /// Accumulate a tensor cotangent contribution for a target value.
    ///
    /// If a cotangent already exists, emits an `Add` binding and updates the
    /// map. Otherwise, records the contribution directly.
    pub(super) fn accumulate(
        &mut self,
        target: AirValueId,
        contribution: AirValueId,
        grad_ty: TypeId,
        span: Span,
    ) {
        if self.is_dead_target(target) {
            return;
        }
        if let Some(&existing) = self.cotangents.get(&target) {
            let add_value = self.emit_tensor_op(
                AirTensorOp::Add,
                vec![existing, contribution],
                grad_ty,
                span,
            );
            self.cotangents.insert(target, add_value);
        } else {
            self.cotangents.insert(target, contribution);
        }
    }

    /// Accumulate a scalar cotangent contribution for a target value.
    ///
    /// The scalar twin of [`Self::accumulate`]: the cotangent sums of scalar
    /// (non-tensor) values are scalar `Binary` arithmetic. A `TensorOp` `Add`
    /// whose operands are scalars is outside the AIR subset, so sharing the
    /// tensor accumulator would emit a binding that cannot lower.
    pub(super) fn accumulate_scalar(
        &mut self,
        target: AirValueId,
        contribution: AirValueId,
        scalar_ty: TypeId,
        span: Span,
    ) {
        if self.is_dead_target(target) {
            return;
        }
        if let Some(&existing) = self.cotangents.get(&target) {
            let add_value =
                self.emit_binary(AirBinOp::Add, existing, contribution, scalar_ty, span);
            self.cotangents.insert(target, add_value);
        } else {
            self.cotangents.insert(target, contribution);
        }
    }

    pub(super) fn emit_direct_local_rule(
        &mut self,
        vjp_expr: AirExpr,
        arg: AirValueId,
        grad_ty: TypeId,
        span: Span,
    ) {
        let contrib_value = self.emit(vjp_expr, grad_ty, span);
        self.accumulate(arg, contrib_value, grad_ty, span);
    }

    /// Emit and accumulate the operand-local VJP for an expr-for-expr rule.
    ///
    /// The dispatch authority maps some `(op, operand index)` pairs directly
    /// to a gradient expression (`vjp_expr`); this shared tail then owns only
    /// the broadcast geometry — reducing a result-shaped cotangent back to
    /// the operand shape (`classify_broadcast_reduction`) — and accumulation
    /// into the cotangent map. Ops whose rules need real emission bodies
    /// carry them in their own dispatch arms instead.
    pub(super) fn emit_local_vjp_rule(
        &mut self,
        vjp_expr: AirExpr,
        target: OperandVjp,
    ) -> Result<(), Vec<ReverseAdError>> {
        let reduction = classify_broadcast_reduction(target.grad_ty, target.result_ty, self.types)
            .map_err(|e| vec![e])?;
        match reduction {
            BroadcastReduction::None => {
                self.emit_direct_local_rule(vjp_expr, target.arg, target.grad_ty, target.span);
            }
            BroadcastReduction::Scalar => {
                let sum_value = self.emit_scalar_broadcast_sum(
                    vjp_expr,
                    target.result_ty,
                    target.grad_ty,
                    target.span,
                );
                // A scalar operand's cotangent is the sum itself; only a
                // tensor operand re-broadcasts the sum back to its shape.
                if !is_tensor_type(target.grad_ty, self.types) {
                    self.accumulate(target.arg, sum_value, target.grad_ty, target.span);
                    return Ok(());
                }
                let contrib_value = self.emit_tensor_op(
                    AirTensorOp::Fill,
                    vec![target.arg, sum_value],
                    target.grad_ty,
                    target.span,
                );
                self.accumulate(target.arg, contrib_value, target.grad_ty, target.span);
            }
            BroadcastReduction::AxisWise(axes) => {
                // Target-neutral cotangent reduction: reduce the result-shaped
                // cotangent to the operand shape with `SumAxis` over the
                // broadcast axes (existing AIR ops — A1), then accumulate.
                let raw_value = self.emit(vjp_expr, target.result_ty, target.span);
                let (reduced_value, reduced_ty) = self.reduce_broadcast_axes(
                    &axes,
                    raw_value,
                    target.result_ty,
                    target.grad_ty,
                    target.span,
                )?;
                // A partial broadcast keeps singleton dims on the broadcast
                // axes, which the SumAxis chain collapses; re-broadcast the
                // reduced tensor into the operand shape with `Fill` (the
                // tensor-valued fill — the same prefix/suffix broadcast the
                // runner's `TensorFill` supports). Rank-extension operands
                // already have the reduced shape, so no Fill is emitted there.
                let contrib_value = if reduced_ty == target.grad_ty {
                    reduced_value
                } else {
                    self.emit_tensor_op(
                        AirTensorOp::Fill,
                        vec![target.arg, reduced_value],
                        target.grad_ty,
                        target.span,
                    )
                };
                self.accumulate(target.arg, contrib_value, target.grad_ty, target.span);
            }
        }
        Ok(())
    }

    /// Apply the broadcast cotangent's axes outermost-first so a removed axis
    /// never shifts a later reduction index (`SumAxis` consumes one axis per
    /// step), returning the reduced value and its (interned) type.
    pub(super) fn reduce_broadcast_axes(
        &mut self,
        axes: &[usize],
        mut reduced_value: AirValueId,
        mut reduced_ty: TypeId,
        operand_ty: TypeId,
        span: Span,
    ) -> Result<(AirValueId, TypeId), Vec<ReverseAdError>> {
        for (step, &axis) in axes.iter().rev().enumerate() {
            let mut next_ty = reduced_tensor_type_after_axis(reduced_ty, axis, self.types)
                .ok_or_else(|| {
                    vec![ReverseAdError::TypeAbsent {
                        detail: format!(
                            "cannot resolve the tensor type produced by SumAxis over axis {axis} of the broadcast cotangent; the reduced shape must be interned in the TypeTable before the walk"
                        ),
                        issue: "reverse_ad_broadcast_reduction_missing_type",
                        span,
                    }]
                })?;
            // The reduction resolves an interned type by shape, and the
            // table may hold more than one structurally equal spelling (for
            // example a `[3]` from a `Tuple` and a `[3]` from another
            // expression). The operand's own type is the canonical one, so
            // the final reduced binding carries it and the caller sees the
            // operand shape without re-broadcasting through `Fill`.
            if step + 1 == axes.len() && tensor_shapes_equal(next_ty, operand_ty, self.types) {
                next_ty = operand_ty;
            }
            // Tensor ranks are small; the axis is a bounded usize index.
            #[expect(clippy::cast_possible_wrap)]
            let op = AirTensorOp::SumAxis { axis: axis as i64 };
            let next_value = self.emit_tensor_op(op, vec![reduced_value], next_ty, span);
            reduced_value = next_value;
            reduced_ty = next_ty;
        }
        Ok((reduced_value, reduced_ty))
    }

    fn emit_scalar_broadcast_sum(
        &mut self,
        vjp_expr: AirExpr,
        result_ty: TypeId,
        grad_ty: TypeId,
        span: Span,
    ) -> AirValueId {
        let raw_value = self.emit(vjp_expr, result_ty, span);
        let elem_ty = tensor_element_type(grad_ty, self.types);
        self.emit_tensor_op(AirTensorOp::Sum, vec![raw_value], elem_ty, span)
    }
}

/// The AT1-1 failed-lane identity in its replayed form, consumed by the
/// reverse walk at the carrier seam. `lane_status` is the replayed 0/1
/// lane-status operand; `guarded_value` is the replayed value produced by
/// the failable boundary whose failed lanes must receive exactly zero
/// gradient.
pub(crate) struct FailedLaneThread {
    pub(crate) identity: crate::AirCompanionFailedLaneIdentity,
    pub(crate) lane_status: AirValueId,
    pub(crate) guarded_value: AirValueId,
}

/// Pre-planned `Saves` field symbol for one call site of a nested saved
/// callee, keyed by the replayed call binding's index in [`ReverseWalk`].
///
/// The transform pre-interns the symbol per call site (the binding index is
/// stable across the companion replay and the `forward_saved` replay, unlike
/// value ids), so the walk can project from the companion's own `Saves`
/// parameter and `build_forward_saved_function` materializes the same named
/// field into the outer `Saves` struct.
pub(crate) type CalleeSavesPlan = FxHashMap<usize, Symbol>;

/// State bundle for a single reverse-mode walk over linearized AIR bindings.
pub(crate) struct ReverseWalk<'a> {
    pub(crate) block_bindings: &'a [AirBinding],
    pub(crate) replay_type_map: &'a FxHashMap<AirValueId, TypeId>,
    /// Replayed companion value → primal value, for VJP origin stamping.
    pub(crate) replay_to_primal: &'a FxHashMap<AirValueId, AirValueId>,
    pub(crate) upstream_ty: TypeId,
    pub(crate) emitter: VjpEmitter<'a>,
    pub(crate) env: VjpEnv<'a>,
    pub(crate) failed_lane: Option<&'a FailedLaneThread>,
    pub(crate) record_leaf_values: Option<&'a FxHashSet<AirValueId>>,
    /// Companion values of unselected tensor parameters; `None` without a named selection.
    pub(crate) dead_leaves: Option<&'a FxHashSet<AirValueId>>,
    /// The generated companion's own `Saves` parameter value when the primal
    /// is transformed in staged saved form; `None` for a plain companion.
    pub(crate) saves_param: Option<AirValueId>,
    /// Pre-interned `Saves` field symbol per replayed call site of a saved callee.
    pub(crate) callee_saves_plan: &'a CalleeSavesPlan,
    /// Recorded projections for the saved callees the backward companion
    /// actually calls; consumed by the outer `Saves` schema and the
    /// `forward_saved` materialization.
    pub(crate) emitted_callee_saves: Vec<EmittedCalleeSaves>,
}

// ── Shared predicates & error helpers ───────────────────────────────────

/// The scalar float arithmetic a `Binary` binding may carry on the
/// derivative path: the four operations whose partials are expressible in
/// the binding's own scalar type (the scale of a reduced loss, `loss * (N ↦
/// f32) / valid_count`, is the admitting case). Comparisons, bitwise and
/// integer arithmetic never carry a float cotangent. `validate_primal`'s
/// result gate reads this same predicate, so both sides admit exactly this
/// set and each fails closed alone.
pub(crate) fn differentiable_scalar_binary(op: AirBinOp, ty: TypeId, types: &TypeTable) -> bool {
    let scalar_float = matches!(
        types.get(ty),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    );
    scalar_float
        && matches!(
            op,
            AirBinOp::Add | AirBinOp::Sub | AirBinOp::Mul | AirBinOp::Div
        )
}

pub(super) fn required_vjp_operand(
    args: &[AirValueId],
    index: usize,
    op: AirTensorOp,
    span: Span,
) -> Result<AirValueId, Vec<ReverseAdError>> {
    args.get(index).copied().ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_tensor_op_arity",
            format!(
                "tensor op `{}` is missing operand {index}",
                op.method_name()
            ),
            span,
        )
    })
}

pub(super) fn reverse_ad_contract_error(
    issue: &'static str,
    message: impl Into<String>,
    span: Span,
) -> Vec<ReverseAdError> {
    vec![ReverseAdError::ExpressionUnsupported {
        message: message.into(),
        issue,
        span,
    }]
}

// ── Cumulata scan VJP (ARC-5) ───────────────────────────────────────────

/// Literal rank-1 extent for the unrolled scan adjoint. The serial carry is
/// unrolled per element at transform time, so the extent must be a known
/// positive integer; the 1024 cap bounds the unrolling.
fn literal_scan_extent(ty: TypeId, types: &TypeTable) -> Option<usize> {
    let n = tensor_axis_size(ty, 0, types)?;
    let n = n.round();
    if n > 0.0 && n.fract() == 0.0 && n <= 1024.0 {
        // WHY: `n` is verified integral, positive, and at most 1024 above.
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Some(n as usize)
    } else {
        None
    }
}

struct CumulataStep<'a> {
    combine: DefId,
    combine_fn: &'a AirFunction,
    x_arg: AirValueId,
    init_arg: AirValueId,
    scan_output: AirValueId,
    upstream: AirValueId,
    elem_ty: TypeId,
    int_ty: TypeId,
    span: Span,
}

fn zero_or_cotangent(
    emitter: &mut VjpEmitter<'_>,
    local_cotangents: &FxHashMap<AirValueId, AirValueId>,
    target: AirValueId,
    elem_ty: TypeId,
    span: Span,
) -> AirValueId {
    if let Some(&existing) = local_cotangents.get(&target) {
        existing
    } else {
        emitter.emit_float(0.0, elem_ty, span)
    }
}

fn emit_cumulata_element_vjp(
    walk: &mut ReverseWalk<'_>,
    step: &CumulataStep<'_>,
    index: i64,
    carry: Option<AirValueId>,
) -> Result<(AirValueId, AirValueId), Vec<ReverseAdError>> {
    let span = step.span;
    let idx_cur = walk.emitter.emit_int(index, step.int_ty, span);
    let a_val = if index == 0 {
        walk.emitter
            .emit(AirExpr::Copy(step.init_arg), step.elem_ty, span)
    } else {
        let idx_prev = walk.emitter.emit_int(index - 1, step.int_ty, span);
        walk.emitter.emit(
            AirExpr::Index {
                object: step.scan_output,
                index: idx_prev,
            },
            step.elem_ty,
            span,
        )
    };
    let b_val = walk.emitter.emit(
        AirExpr::Index {
            object: step.x_arg,
            index: idx_cur,
        },
        step.elem_ty,
        span,
    );

    // Replay the combine body with its two params bound to this element's
    // (acc_{i-1}, x_i) — the same replay the primal walk uses.
    let param_remap = FxHashMap::from_iter([
        (step.combine_fn.params[0].value, a_val),
        (step.combine_fn.params[1].value, b_val),
    ]);
    let empty_literals = FxHashMap::default();
    let (element_bindings, element_remap) = replay_forward(
        &step.combine_fn.body,
        walk.emitter.names,
        &param_remap,
        &empty_literals,
    )?;
    let combine_result = step
        .combine_fn
        .body
        .result
        .and_then(|r| element_remap.get(&r).copied())
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_scan_combine_result",
                format!(
                    "cumulata scan combine DefId({}) has no replayable result",
                    step.combine.0
                ),
                span,
            )
        })?;
    walk.emitter.body.extend(element_bindings.iter().cloned());

    // Upstream for this element plus the running carry.
    let u_i = walk.emitter.emit(
        AirExpr::Index {
            object: step.upstream,
            index: idx_cur,
        },
        step.elem_ty,
        span,
    );
    let seed = match carry {
        None => u_i,
        Some(c) => walk
            .emitter
            .emit_binary(AirBinOp::Add, c, u_i, step.elem_ty, span),
    };

    // Walk the combine's replayed bindings in reverse with a fresh cotangent
    // map; the existing per-op rules produce ∂acc and ∂x.
    let mut local_types: FxHashMap<AirValueId, TypeId> = walk.replay_type_map.clone();
    local_types.insert(a_val, step.elem_ty);
    local_types.insert(b_val, step.elem_ty);
    for eb in &element_bindings {
        local_types.insert(eb.value, eb.ty);
    }
    let mut local_cotangents: FxHashMap<AirValueId, AirValueId> = FxHashMap::default();
    // A combine body carries no staged `Saves` parameter: a nested saved
    // callee inside a scan combine is refused by name in `walk_call`.
    let empty_callee_saves_plan = FxHashMap::default();
    // Combine-body VJP origins point at the combine function and its primal
    // bindings via the inverted element remap — never the outer primal with
    // dangling replayed ids.
    let combine_replay_to_primal: FxHashMap<AirValueId, AirValueId> = element_remap
        .iter()
        .map(|(&primal, &replayed)| (replayed, primal))
        .collect();
    let mut nested_walk = ReverseWalk {
        block_bindings: &element_bindings,
        replay_type_map: &local_types,
        replay_to_primal: &combine_replay_to_primal,
        upstream_ty: step.elem_ty,
        emitter: VjpEmitter::new(
            walk.emitter.body,
            &mut local_cotangents,
            walk.emitter.names,
            walk.env.types,
            step.combine_fn.id,
        ),
        env: walk.env,
        failed_lane: None,
        record_leaf_values: None,
        dead_leaves: None,
        saves_param: None,
        callee_saves_plan: &empty_callee_saves_plan,
        emitted_callee_saves: Vec::new(),
    };
    walk_block_reverse_with_failed_lane(&mut nested_walk, combine_result, seed)?;

    // A param the combine never uses gets an explicit zero cotangent.
    let next_carry = zero_or_cotangent(
        &mut walk.emitter,
        &local_cotangents,
        a_val,
        step.elem_ty,
        span,
    );
    let dx_i = zero_or_cotangent(
        &mut walk.emitter,
        &local_cotangents,
        b_val,
        step.elem_ty,
        span,
    );
    Ok((next_carry, dx_i))
}

/// Emit the reverse-mode adjoint of a serial-combine scan.
///
/// A scan's adjoint is a scan: for `accᵢ = combine(accᵢ₋₁, xᵢ)` the backward
/// pass carries one scalar cotangent `d` from the last element to the first,
/// applying the combine's own VJP at each position (the combine's replayed
/// AIR body is re-walked per element by the same `walk_block_reverse`
/// machinery — the combine companion is not re-entered through the Call ABI
/// because scalar-element combines own no gradient slots). The per-element
/// adjoint is unrolled over the literal extent; evaluation order across
/// elements is unspecified (serial prefix-combine sequence is the contract).
///
/// Fails closed on: non-literal extent, tensor-typed `init` (its gradient
/// lands with the reduce companion), a missing combine primal, and combines
/// without exactly two parameters.
fn emit_cumulata_vjp(
    walk: &mut ReverseWalk<'_>,
    combine: DefId,
    init_arg: AirValueId,
    scan_output: AirValueId,
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    let x_arg = target.arg;
    let x_ty = target.grad_ty;
    let span = target.span;

    // Rank-1 receiver with a literal extent; symbolic extents fail closed
    // (the unrolled serial adjoint needs the element count at transform time).
    let Some(n) = literal_scan_extent(x_ty, walk.env.types) else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_scan_requires_literal_extent",
            "cumulata VJP requires a rank-1 tensor with a literal extent ≼ 1024",
            span,
        ));
    };

    // Scalar init only: a tensor-typed init's gradient is the reduce
    // companion's contract (ARC-6 consumes the scan pair).
    if walk
        .replay_type_map
        .get(&init_arg)
        .is_some_and(|&ty| is_tensor_type(ty, walk.env.types))
    {
        return Err(reverse_ad_contract_error(
            "reverse_ad_scan_tensor_init",
            "cumulata VJP covers the scanned tensor's gradient; a tensor-typed init gradient lands with the reduce companion (ARC-6)",
            span,
        ));
    }

    let combine_fn = walk
        .env
        .combine_primals
        .get(&combine)
        .copied()
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_scan_combine_primal_absent",
                format!(
                    "cumulata scan combine DefId({}) primal is not available to the transform",
                    combine.0
                ),
                span,
            )
        })?;
    if combine_fn.params.len() != 2 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_scan_combine_arity",
            format!(
                "cumulata scan combine DefId({}) must take exactly two parameters; found {}",
                combine.0,
                combine_fn.params.len()
            ),
            span,
        ));
    }

    let step = CumulataStep {
        combine,
        combine_fn,
        x_arg,
        init_arg,
        scan_output,
        upstream: target.upstream,
        elem_ty: tensor_element_type(x_ty, walk.env.types),
        int_ty: walk.env.types.primitive(Primitive::Int),
        span,
    };

    // Descending element order: the cotangent carry `d` flows last → first.
    // Cotangent accumulation is additive, so the per-element contributions
    // assemble the same dx regardless of emission order.
    let mut dx_rev: Vec<AirValueId> = Vec::with_capacity(n);
    let mut carry: Option<AirValueId> = None;
    // WHY: `literal_scan_extent` caps `n` at 1024, which fits `u16` and `i64`.
    let n_i64 = i64::try_from(n).unwrap_or(0);
    for index in (0..n_i64).rev() {
        let (next_carry, dx_i) = emit_cumulata_element_vjp(walk, &step, index, carry)?;
        carry = Some(next_carry);
        dx_rev.push(dx_i);
    }

    // dx in forward element order.
    let dx_elems: Vec<AirValueId> = dx_rev.into_iter().rev().collect();
    let dx_value = walk.emitter.emit(AirExpr::Array(dx_elems), x_ty, span);
    walk.emitter.accumulate(x_arg, dx_value, x_ty, span);
    Ok(())
}

// ── Reduce fold extraction (ARC-6) ───────────────────────────────────────

/// Emit the scan upstream for a `reducta` reduce last-element read.
///
/// A `reducta(x, combine, init)` fold lowers to the `cumulata` scan with the
/// same combine, followed by a read of the scan's last element (the fold
/// result). The reduce adjoint consumes the scan adjoint — the pairing order
/// — by seeding the scan's upstream one-hot: zero at every prefix position
/// and the reduce cotangent at the final element. `emit_cumulata_vjp` then
/// emits the per-element gradients from the before/after partial combines of
/// the serial scan (before: `y[i-1] = accᵢ₋₁`; after: the cotangent carry
/// past each element).
///
/// Only a literal index equal to the last position is admitted; any other
/// `Index` on the derivative path fails closed (the fold result is the only
/// differentiable read of the scan output).
fn emit_reducta_scan_upstream(
    walk: &mut ReverseWalk<'_>,
    object: AirValueId,
    index: AirValueId,
    upstream: AirValueId,
    span: Span,
) -> Result<(), Vec<ReverseAdError>> {
    let scan_binding = walk
        .block_bindings
        .iter()
        .find(|b| b.value == object)
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_reduce_index_object_absent",
                format!(
                    "Index on the derivative path reads a{object_0}, which has no defining binding",
                    object_0 = object.0
                ),
                span,
            )
        })?;
    if !matches!(
        scan_binding.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Scan { .. },
            ..
        }
    ) {
        return Err(reverse_ad_contract_error(
            "reverse_ad_reduce_index_requires_scan",
            format!(
                "Index on the derivative path is only supported as the `reducta` last-element read of a `cumulata` scan output (a{object_0} is not a scan)",
                object_0 = object.0
            ),
            span,
        ));
    }

    let idx_lit = walk
        .block_bindings
        .iter()
        .find(|b| b.value == index)
        .and_then(|b| match &b.expr {
            AirExpr::Literal(AirLiteral::Int(n)) => Some(*n),
            _ => None,
        })
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_reduce_index_literal",
                format!(
                    "the `reducta` reduce read must use a literal index into the scan output (index a{index_0} is not a literal)",
                    index_0 = index.0
                ),
                span,
            )
        })?;

    let scan_ty = scan_binding.ty;
    let Some(extent) = literal_scan_extent(scan_ty, walk.env.types) else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_scan_requires_literal_extent",
            "reducta reduce VJP requires a rank-1 scan output with a literal extent ≼ 1024",
            span,
        ));
    };
    let last_index = i64::try_from(extent - 1).unwrap_or(-1);
    if idx_lit != last_index {
        return Err(reverse_ad_contract_error(
            "reverse_ad_reduce_index_last",
            format!(
                "the `reducta` reduce read must target the last scan element (index {idx_lit}); only the fold result is differentiable"
            ),
            span,
        ));
    }

    // One-hot scan upstream: zeros at every prefix position, the reduce
    // cotangent at the last. The scan VJP reads it element-wise, so this is
    // exactly the reduce adjoint over the serial scan.
    let one_hot = build_scan_one_hot_upstream(&mut walk.emitter, scan_ty, extent, upstream, span);
    walk.emitter.accumulate(object, one_hot, scan_ty, span);
    Ok(())
}

fn build_scan_one_hot_upstream(
    emitter: &mut VjpEmitter<'_>,
    scan_ty: TypeId,
    extent: usize,
    upstream: AirValueId,
    span: Span,
) -> AirValueId {
    let elem_ty = tensor_element_type(scan_ty, emitter.types);
    let mut elems: Vec<AirValueId> = Vec::with_capacity(extent);
    for i in 0..extent {
        if i == extent - 1 {
            elems.push(upstream);
        } else {
            elems.push(emitter.emit_float(0.0, elem_ty, span));
        }
    }
    emitter.emit(AirExpr::Array(elems), scan_ty, span)
}

// ── Block-level reverse walk ───────────────────────────────────────────

/// Cotangent propagation over a replayed binding list (see
/// [`walk_block_reverse_with_failed_lane`]). Failable-boundary primals use
/// the failed-lane entry; this success-only entry is the historical
/// behavior, unchanged.
///
/// # Errors
///
/// Returns one [`ReverseAdError`] per binding the reverse walk cannot lower.
pub fn walk_block_reverse(
    block_bindings: &[AirBinding],
    block_result: AirValueId,
    seed_cotangent: AirValueId,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
    body_bindings: &mut Vec<AirBinding>,
    cotangents: &mut FxHashMap<AirValueId, AirValueId>,
    upstream_ty: TypeId,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
) -> Result<(), Vec<ReverseAdError>> {
    // No staged `Saves` parameter: this entry point walks a plain companion,
    // so a nested saved callee is refused by name in `walk_call`.
    let callee_saves_plan = FxHashMap::default();
    // Standalone walk entry: no primal program is in scope. An empty remap
    // leaves active_primal_bind unset so emit() stamps Primal rather than a
    // guessed AirFunctionId(0) Vjp origin.
    let empty_replay_to_primal = FxHashMap::default();
    let mut walk = ReverseWalk {
        block_bindings,
        replay_type_map,
        replay_to_primal: &empty_replay_to_primal,
        upstream_ty,
        emitter: VjpEmitter::new(body_bindings, cotangents, names, types, AirFunctionId(0)),
        env: VjpEnv {
            types,
            matmul_transpose_types,
            callee_companions,
            combine_primals,
        },
        failed_lane: None,
        record_leaf_values: None,
        dead_leaves: None,
        saves_param: None,
        callee_saves_plan: &callee_saves_plan,
        emitted_callee_saves: Vec::new(),
    };
    walk_block_reverse_with_failed_lane(&mut walk, block_result, seed_cotangent)
}

/// [`walk_block_reverse`] with the AT1-2 failed-lane carrier thread.
///
/// Walk a block's flattened replayed bindings in reverse, applying VJP
/// rules and accumulating cotangents.
///
/// The caller (`transform_reverse_ad`) passes bindings produced by
/// `replay_forward`, which linearizes all control flow into Copy +
/// `TensorOp` bindings (plus the `reducta` fold's last-element `Index`
/// read). This function therefore only encounters Copy, `TensorOp`,
/// `Index`, and Literal bindings — never Block/If/Match. The Copy VJP
/// propagates cotangent from a merged value to its source; the dead
/// (non-executed) branch bindings are present in the flattened bindings
/// but never receive cotangent because nothing references them. The
/// `Index` VJP (ARC-6) seeds a `reducta` reduce's one-hot scan upstream
/// and fails closed on any other read.
///
/// With a carrier present, the seam is enforced before any VJP runs: a
/// failed value consumed as a normal success operand (any use other than
/// the 0/1 lane-status gate `Mul`) is a named decline — masking after the
/// value has already entered an op would be too late. When the walk
/// reaches the guarded value's own binding, its cotangent is explicitly
/// masked by the lane status (the standing product-rule zero-mask
/// discipline), so every failed lane contributes exactly zero gradient
/// upstream of the boundary. No new per-op VJP rule is introduced and
/// primal evaluation order is untouched (the mask is a reverse-walk
/// emission, appended like every other cotangent binding).
pub(crate) fn walk_block_reverse_with_failed_lane(
    walk: &mut ReverseWalk<'_>,
    block_result: AirValueId,
    seed_cotangent: AirValueId,
) -> Result<(), Vec<ReverseAdError>> {
    walk.run(block_result, seed_cotangent)
}

fn is_structural_index_operand(op: AirTensorOp, op_idx: usize) -> bool {
    // Indexed IDs are structural. They have no cotangent, while destinations
    // and updates receive VJPs.
    matches!(
        (op, op_idx),
        (
            AirTensorOp::Gather
                | AirTensorOp::IndexedGather { .. }
                | AirTensorOp::IndexedScatter { .. },
            1
        ) | (AirTensorOp::ScatterAdd, 0)
    )
}

impl ReverseWalk<'_> {
    fn run(
        &mut self,
        block_result: AirValueId,
        seed_cotangent: AirValueId,
    ) -> Result<(), Vec<ReverseAdError>> {
        self.emitter.cotangents.insert(block_result, seed_cotangent);
        self.check_failed_lane_seam()?;

        for binding in self.block_bindings.iter().rev() {
            let Some(&seeded_cotangent) = self.emitter.cotangents.get(&binding.value) else {
                continue; // Dead binding — skip.
            };
            // Stamp VJP origins only when the replayed binding maps to a real
            // primal binding. Linearization-only values with no remap entry
            // leave active_primal_bind unset so emit() keeps Primal rather than
            // inventing a dangling Vjp handle.
            self.emitter.active_primal_bind = self.replay_to_primal.get(&binding.value).copied();
            let cotangent_value = self.mask_failed_lane_cotangent(binding, seeded_cotangent);
            self.walk_binding(binding, cotangent_value)?;
        }
        self.emitter.active_primal_bind = None;
        Ok(())
    }

    fn check_failed_lane_seam(&self) -> Result<(), Vec<ReverseAdError>> {
        // AT1-2 carrier seam: reject a failed value consumed as a success
        // operand BEFORE any VJP runs, so no gradient rule ever admits a
        // failed lane's value as if it were a normal success.
        let Some(seam) = self.failed_lane else {
            return Ok(());
        };
        let Some(use_site) = super::replay::failed_value_success_uses(
            self.block_bindings,
            seam.guarded_value,
            seam.lane_status,
        )
        .into_iter()
        .next() else {
            return Ok(());
        };
        Err(vec![ReverseAdError::ExpressionUnsupported {
            message: format!(
                "failable boundary value a{} (failed-lane slot {}, lane type id {}) is consumed as a success operand; a failed lane may only pass through the 0/1 lane-status gate Mul(value, lane_status)",
                seam.guarded_value.0, seam.identity.lane_slot, seam.identity.lane_ty.0
            ),
            issue: "reverse_ad_failed_value_as_success_operand",
            span: use_site.span,
        }])
    }

    fn mask_failed_lane_cotangent(
        &mut self,
        binding: &AirBinding,
        cotangent_value: AirValueId,
    ) -> AirValueId {
        // AT1-2: explicit zero gradient at the carrier seam. Mask the guarded
        // value's cotangent by the 0/1 lane status before its producer's VJP
        // runs; failed lanes (status 0) contribute exactly zero, successful
        // lanes (status 1) pass through unchanged.
        let Some(seam) = self.failed_lane else {
            return cotangent_value;
        };
        if binding.value != seam.guarded_value {
            return cotangent_value;
        }
        let mask_ty = self
            .replay_type_map
            .get(&seam.guarded_value)
            .copied()
            .unwrap_or(binding.ty);
        let masked_value = self.emitter.emit_tensor_op(
            AirTensorOp::Mul,
            vec![cotangent_value, seam.lane_status],
            mask_ty,
            binding.span,
        );
        self.emitter.cotangents.insert(binding.value, masked_value);
        masked_value
    }

    fn is_dead_leaf(&self, value: AirValueId) -> bool {
        self.dead_leaves
            .is_some_and(|values| values.contains(&value))
    }

    fn is_record_leaf(&self, value: AirValueId) -> bool {
        self.record_leaf_values
            .is_some_and(|values| values.contains(&value))
    }

    fn walk_binding(
        &mut self,
        binding: &AirBinding,
        cotangent_value: AirValueId,
    ) -> Result<(), Vec<ReverseAdError>> {
        match &binding.expr {
            AirExpr::Copy(src) | AirExpr::Materialize { value: src, .. } => {
                // An unselected parameter's cotangent is dead: stop here rather than
                // emit a binding the slot tuple never reads. Materialize is the
                // exact→machine rounding boundary; reverse mode treats it as an
                // identity on the cotangent path (same as Copy).
                if self.is_dead_leaf(*src) {
                    return Ok(());
                }
                let grad_ty = self.replay_type_map.get(src).copied().unwrap_or(binding.ty);
                self.emitter
                    .accumulate(*src, cotangent_value, grad_ty, binding.span);
                Ok(())
            }
            AirExpr::Call { callee, args } => {
                self.walk_call(binding, *callee, args, cotangent_value)
            }
            AirExpr::Index { object, index } => {
                // The reduce adjoint consumes the scan adjoint (pairing order):
                // the reduce upstream seeds the scan upstream one-hot at the
                // last position, and `emit_cumulata_vjp` emits per-element
                // gradients from the serial scan.
                emit_reducta_scan_upstream(self, *object, *index, cotangent_value, binding.span)
            }
            AirExpr::TensorOp { op, args } => {
                self.walk_tensor_op(binding, *op, args, cotangent_value)
            }
            AirExpr::Literal(_) => {
                // A literal is a constant: its cotangent is dead (the
                // companion's gradient tuple reads only tensor-typed selected
                // inputs). A constant can receive a cotangent when a primal op
                // references it — e.g. the literal divisor of a `Div` — and is
                // skipped, not an error.
                Ok(())
            }
            AirExpr::Binary { op, lhs, rhs } => emit_scalar_binary_vjp(
                &mut self.emitter,
                binding,
                *op,
                (*lhs, *rhs),
                cotangent_value,
                self.replay_type_map,
            ),
            AirExpr::Unary { op, operand } => emit_scalar_unary_vjp(
                &mut self.emitter,
                binding,
                *op,
                *operand,
                cotangent_value,
                self.replay_type_map,
            ),
            AirExpr::Field { .. } if self.is_record_leaf(binding.value) => {
                // Field reads of record leaves terminate at their path-keyed
                // slot in the transform. Frozen leaves deliberately drop this
                // final cotangent only.
                Ok(())
            }
            AirExpr::RoutedContraction { .. } => Err(vec![ReverseAdError::expression_not_yet(
                "routed contraction is not differentiable yet".to_owned(),
                "reverse_ad_unsupported_binding",
                binding.span,
            )]),
            _ => Err(vec![ReverseAdError::expression_not_yet(
                format!(
                    "non-TensorOp binding a{} on derivative path",
                    binding.value.0
                ),
                "reverse_ad_unsupported_binding",
                binding.span,
            )]),
        }
    }

    fn collect_callee_slot_args(
        &self,
        args: &[AirValueId],
        callee_info: &CalleeCompanionInfo,
        span: Span,
    ) -> Result<Vec<AirValueId>, Vec<ReverseAdError>> {
        if let Some(indices) = &callee_info.selected_param_indices {
            return indices
                .iter()
                .map(|&idx| {
                    args.get(idx).copied().ok_or_else(|| {
                        vec![ReverseAdError::ExpressionUnsupported {
                            message: format!(
                                "selected parameter index {idx} out of bounds for call with {} args",
                                args.len()
                            ),
                            issue: "reverse_ad_callee_tensor_arity_mismatch",
                            span,
                        }]
                    })
                })
                .collect();
        }
        // Destructure the gradient tuple and match each gradient slot to the
        // callee's differentiable argument semantically, not by raw argument
        // position: the callee may interleave non-differentiable params (e.g.
        // an Int N) before tensor or record params, and only gradient-slot
        // params receive slots.
        let mut slots = Vec::new();
        for (arg_idx, &arg) in args.iter().enumerate() {
            let Some(&ty) = self.replay_type_map.get(&arg) else {
                continue;
            };
            let (_, payload) = self.env.types.peel_access_marker(ty);
            let selected = match self.env.types.get(payload) {
                Type::Tensor(_, _) => true,
                Type::Record(_) => {
                    let Some((_, projection)) = callee_info
                        .record_projection
                        .as_ref()
                        .filter(|(index, _)| *index == arg_idx)
                    else {
                        return Err(vec![ReverseAdError::ExpressionUnsupported {
                            message: format!(
                                "record argument at position {arg_idx} has no callee projection"
                            ),
                            issue: "reverse_ad_callee_record_projection_missing",
                            span,
                        }]);
                    };
                    gradient_slot_for_projection(ty, projection, self.env.types).map_err(|error| {
                        vec![ReverseAdError::ExpressionUnsupported {
                            message: format!("record argument at position {arg_idx} cannot be classified: {error:?}"),
                            issue: "reverse_ad_callee_record_projection_invalid",
                            span,
                        }]
                    })?.ok_or_else(|| vec![ReverseAdError::ExpressionUnsupported {
                        message: format!("record argument at position {arg_idx} has no interned gradient type"),
                        issue: "reverse_ad_callee_record_gradient_type_missing",
                        span,
                    }])?;
                    true
                }
                _ => false,
            };
            if selected {
                slots.push(arg);
            }
        }
        Ok(slots)
    }

    fn walk_call(
        &mut self,
        binding: &AirBinding,
        callee: DefId,
        args: &[AirValueId],
        cotangent_value: AirValueId,
    ) -> Result<(), Vec<ReverseAdError>> {
        let callee_info = self.env.callee_companions.get(&callee).ok_or_else(|| {
            vec![ReverseAdError::ExpressionUnsupported {
                message: format!(
                    "callee DefId({}) has no companion in the current AirProgram",
                    callee.0
                ),
                issue: "reverse_ad_callee_no_companion",
                span: binding.span,
            }]
        })?;

        // Enforce D15 at the call site: refuse syntactically tied selected
        // leaves in a record constructor passed to the callee's selected record
        // parameter.
        if let Some((param_index, projection)) = callee_info.record_projection.as_ref()
            && let Some(&record_arg) = args.get(*param_index)
        {
            super::transform::refuse_tied_record_argument(
                self.block_bindings,
                record_arg,
                projection,
            )?;
        }

        // Build backward sub-companion call arguments:
        //   primal_args... + residual (callee_saves or nil) + call_cotangent
        let mut backward_args: Vec<AirValueId> = Vec::with_capacity(args.len() + 2);
        backward_args.extend_from_slice(args);
        if let Some(saves) = callee_info.saves.as_ref() {
            let saves_arg = self.callee_saves_argument(callee, binding, saves)?;
            backward_args.push(saves_arg);
        } else {
            let none_ty = self.emitter.types.primitive(radix_types::Primitive::None);
            let empty = self
                .emitter
                .emit(AirExpr::Literal(AirLiteral::Nil), none_ty, binding.span);
            backward_args.push(empty);
        }
        backward_args.push(cotangent_value);

        // Emit backward call binding:
        //   callee_vjp(primal_args..., residual, upstream) → Tuple(grads)
        let backward_call_value = self.emitter.emit(
            AirExpr::Call {
                callee: callee_info.companion_def_id,
                args: backward_args,
            },
            callee_info.func_sig_ret,
            binding.span,
        );

        let slot_args = self.collect_callee_slot_args(args, callee_info, binding.span)?;
        if slot_args.len() != callee_info.param_count {
            return Err(vec![ReverseAdError::ExpressionUnsupported {
                message: format!(
                    "call DefId({}) has {} gradient-slot argument(s) but its companion expects {} gradient slot(s)",
                    callee.0,
                    slot_args.len(),
                    callee_info.param_count
                ),
                issue: "reverse_ad_callee_tensor_arity_mismatch",
                span: binding.span,
            }]);
        }

        for (i, &slot_arg) in slot_args.iter().enumerate() {
            let grad_ty = if let Type::Tuple(elems) = self.env.types.get(callee_info.func_sig_ret) {
                elems.get(i).copied().unwrap_or(binding.ty)
            } else {
                binding.ty
            };
            // Tuple element access carries the numeric slot position (`i`
            // ranges over the gradient tuple fields, arity `param_count`),
            // never a `Symbol`: a `Symbol` always means interner text (ARCH2-2).
            let position = u32::try_from(i).map_err(|_| {
                reverse_ad_contract_error(
                    "reverse_ad_callee_slot_overflow",
                    format!("gradient tuple slot index {i} exceeds u32::MAX"),
                    binding.span,
                )
            })?;
            let grad_value = self.emitter.emit(
                AirExpr::Field {
                    object: backward_call_value,
                    field: AirFieldKey::Position(position),
                },
                grad_ty,
                binding.span,
            );
            self.emitter
                .accumulate(slot_arg, grad_value, grad_ty, binding.span);
        }
        Ok(())
    }

    /// Produce the `Saves` argument for a backward sub-companion call to a
    /// staged saved callee (`primals..., Saves, upstream`).
    ///
    /// Inside a staged saved companion the callee's bundle projects from the
    /// companion's own `Saves` parameter under the pre-planned field symbol —
    /// the caller's `forward_saved` materialized the bundle there (see
    /// `build_forward_saved_function`), and the projection is recorded so the
    /// schema and the materialization stay one contract. A plain companion has
    /// no `Saves` parameter to project from and no staged forward to
    /// materialize into, so the shape is refused by name instead of emitting a
    /// sub-companion call MIR would reject for its argument count.
    fn callee_saves_argument(
        &mut self,
        callee: DefId,
        binding: &AirBinding,
        saves: &CalleeSavesInfo,
    ) -> Result<AirValueId, Vec<ReverseAdError>> {
        let Some(saves_param) = self.saves_param else {
            return Err(vec![ReverseAdError::ExpressionUnsupported {
                message: format!(
                    "callee DefId({}) was generated in staged saved form, so its backward companion takes a Saves argument; annotate the calling primal with forward_saved and saves_type so its companion can materialize the callee bundle",
                    callee.0
                ),
                issue: "reverse_ad_saved_callee_requires_saved_caller",
                span: binding.span,
            }]);
        };
        let call_binding_index = self
            .block_bindings
            .iter()
            .position(|candidate| candidate.value == binding.value)
            .ok_or_else(|| {
                reverse_ad_contract_error(
                    "reverse_ad_callee_call_binding_absent",
                    format!(
                        "call result a{} has no defining binding in the replayed body",
                        binding.value.0
                    ),
                    binding.span,
                )
            })?;
        let Some(&field_sym) = self.callee_saves_plan.get(&call_binding_index) else {
            return Err(reverse_ad_contract_error(
                "reverse_ad_callee_saves_plan_absent",
                format!(
                    "call to saved callee DefId({}) at replay binding {call_binding_index} has no pre-planned Saves field",
                    callee.0
                ),
                binding.span,
            ));
        };
        let saves_value = self.emitter.emit(
            AirExpr::Field {
                object: saves_param,
                field: AirFieldKey::Name(field_sym),
            },
            saves.saves_ty,
            binding.span,
        );
        self.emitted_callee_saves.push(EmittedCalleeSaves {
            call_binding_index,
            field_sym,
            saves_ty: saves.saves_ty,
            forward_saved_def_id: saves.forward_saved_def_id,
            pair_ty: saves.pair_ty,
        });
        Ok(saves_value)
    }

    fn walk_tensor_op(
        &mut self,
        binding: &AirBinding,
        op: AirTensorOp,
        args: &[AirValueId],
        cotangent_value: AirValueId,
    ) -> Result<(), Vec<ReverseAdError>> {
        for (op_idx, &arg) in args.iter().enumerate() {
            if is_structural_index_operand(op, op_idx)
                || (op == AirTensorOp::CrossEntropyInteger && op_idx != 0)
                // Dead-cotangent elimination: no VJP is computed for an unselected
                // parameter. Its value is still read by the other operands' rules.
                || self.is_dead_leaf(arg)
            {
                continue;
            }
            // The gradient type must be the operand's OWN type (the result
            // type can differ — e.g. Mean reduces the shape, so its N would be
            // wrong). Fail closed rather than guessing from the result binding.
            let grad_ty = self.replay_type_map.get(&arg).copied().ok_or_else(|| {
                vec![ReverseAdError::TypeAbsent {
                    detail: format!(
                        "no replay type recorded for TensorOp argument a{}; cannot compute its gradient shape",
                        arg.0
                    ),
                    issue: "reverse_ad_missing_replay_type",
                    span: binding.span,
                }]
            })?;
            let target = OperandVjp {
                arg,
                grad_ty,
                result_ty: binding.ty,
                upstream: cotangent_value,
                span: binding.span,
            };
            self.dispatch_tensor_op_operand(binding, op, op_idx, args, target)?;
        }
        Ok(())
    }

    /// Single dispatch authority for every `(AirTensorOp, operand index)` VJP
    /// rule-or-decline decision. No wildcard arm: a new `AirTensorOp` variant
    /// fails compilation here (and in [`reverse_ad_op_supported`]) until it
    /// chooses a rule or a named decline.
    fn dispatch_tensor_op_operand(
        &mut self,
        binding: &AirBinding,
        op: AirTensorOp,
        op_idx: usize,
        args: &[AirValueId],
        target: OperandVjp,
    ) -> Result<(), Vec<ReverseAdError>> {
        match op {
            AirTensorOp::Scan { combine } => {
                self.walk_cumulata(combine, binding.value, op_idx, args, target)?;
            }
            AirTensorOp::Cast => {
                emit_unary_tensor_vjp(&mut self.emitter, AirTensorOp::Cast, target)
            }
            // Stop-gradient: the operand receives no cotangent at all, so nothing
            // downstream of it is visited by the reverse walk.
            AirTensorOp::Detach => {}
            AirTensorOp::Mean => emit_mean_vjp(&mut self.emitter, target, self.upstream_ty)?,
            AirTensorOp::Relu => emit_relu_vjp(&mut self.emitter, target)?,
            AirTensorOp::Sum => emit_sum_vjp(&mut self.emitter, target),
            AirTensorOp::Exp => emit_exp_vjp(&mut self.emitter, binding.value, target),
            AirTensorOp::Sqrt => emit_sqrt_vjp(&mut self.emitter, binding.value, target),
            AirTensorOp::Gelu => emit_gelu_vjp(&mut self.emitter, target),
            AirTensorOp::Tanh => emit_tanh_vjp(&mut self.emitter, target),
            AirTensorOp::Div if op_idx == 1 => emit_div_rhs_vjp(&mut self.emitter, args, target)?,
            AirTensorOp::MatMul => emit_matmul_vjp(
                &mut self.emitter,
                op_idx,
                args,
                target,
                self.replay_type_map,
                self.env.matmul_transpose_types,
            )?,
            AirTensorOp::RmsNorm { axis, epsilon_bits } => {
                self.walk_rms_norm(axis, epsilon_bits, op_idx, args, target)?;
            }
            AirTensorOp::Rope { pos, dim } => {
                // op_idx == 1 is the caller-owned `rope_table`: non-differentiated,
                // no gradient slot, preserved verbatim by emit_rope_vjp.
                self.walk_rope(pos, dim, op_idx, args, target)?;
            }
            AirTensorOp::LayerNorm {
                axis,
                epsilon_bits,
                has_gamma,
                has_beta,
            } => {
                let spec = LayerNormSpec {
                    axis,
                    epsilon_bits,
                    has_gamma,
                    has_beta,
                };
                self.walk_layer_norm(&spec, op_idx, args, target)?;
            }
            AirTensorOp::Transpose => {
                emit_unary_tensor_vjp(&mut self.emitter, AirTensorOp::Transpose, target);
            }
            AirTensorOp::Permute(map) => {
                emit_unary_tensor_vjp(
                    &mut self.emitter,
                    AirTensorOp::Permute(map.inverse()),
                    target,
                );
            }
            AirTensorOp::Concat { axis } => {
                // Slice the upstream cotangent for this operand occurrence. The replayed
                // peer operands witness the axis widths; the MIR operation reads their
                // actual lengths, so no dynamic offset is rebuilt from types.
                let mut slice_args = vec![target.upstream];
                slice_args.extend_from_slice(args);
                let contrib = self.emitter.emit_tensor_op(
                    AirTensorOp::SliceAxis {
                        axis,
                        index: op_idx,
                    },
                    slice_args,
                    target.grad_ty,
                    target.span,
                );
                self.emitter
                    .accumulate(target.arg, contrib, target.grad_ty, target.span);
            }
            // The slice is the companion-only rule above: it has no reverse rule of its own.
            AirTensorOp::SliceAxis { .. } => {}
            AirTensorOp::Expand => {
                if op_idx == 0 {
                    let axes =
                        crate::expansion_axes(target.grad_ty, target.result_ty, self.emitter.types)
                            .ok_or_else(|| {
                                vec![ReverseAdError::TypeAbsent {
                                    detail: "expected static equal-rank singleton expansion"
                                        .to_owned(),
                                    issue: "reverse_ad_expand_shape",
                                    span: target.span,
                                }]
                            })?;
                    let gradient = if axes.is_empty() {
                        target.upstream
                    } else {
                        let (reduced, _) = self.emitter.reduce_broadcast_axes(
                            &axes,
                            target.upstream,
                            target.result_ty,
                            target.grad_ty,
                            target.span,
                        )?;
                        self.emitter.emit_tensor_op(
                            AirTensorOp::Reshape,
                            vec![reduced],
                            target.grad_ty,
                            target.span,
                        )
                    };
                    self.emitter
                        .accumulate(target.arg, gradient, target.grad_ty, target.span);
                }
            }
            AirTensorOp::Reshape => {
                // Forma operand 1 (shape reference) is not differentiable — skip.
                if op_idx == 0 {
                    emit_unary_tensor_vjp(&mut self.emitter, AirTensorOp::Reshape, target);
                }
            }
            AirTensorOp::Softmax => emit_softmax_vjp(&mut self.emitter, binding.value, target)?,
            AirTensorOp::LogSumExp { axis } => {
                self.emitter.emit_direct_local_rule(
                    AirExpr::TensorOp {
                        op: AirTensorOp::LogSumExpVjp { axis },
                        args: vec![target.arg, target.upstream],
                    },
                    target.arg,
                    target.grad_ty,
                    target.span,
                );
            }
            AirTensorOp::BatchedAttention {
                policy,
                kv_heads,
                q_per_kv,
                seq,
                head_dim,
                hidden,
            } => {
                if op_idx == 0 {
                    let spec = BatchedAttentionSpec {
                        policy,
                        kv_heads,
                        q_per_kv,
                        seq,
                        head_dim,
                        hidden,
                    };
                    emit_batched_attention_vjp(
                        &mut self.emitter,
                        spec,
                        args,
                        target,
                        self.replay_type_map,
                    )?;
                }
            }
            AirTensorOp::CrossEntropy => {
                // op_idx == 0: logits; op_idx == 1: targets (no gradient).
                if op_idx == 0 {
                    emit_crux_entropia_vjp(&mut self.emitter, args, target)?;
                }
            }
            AirTensorOp::CrossEntropyInteger => {
                if op_idx == 0 {
                    let mut operands = args.to_vec();
                    operands.push(target.upstream);
                    self.emitter.emit_direct_local_rule(
                        AirExpr::TensorOp {
                            op: AirTensorOp::CrossEntropyIntegerVjp,
                            args: operands,
                        },
                        target.arg,
                        target.grad_ty,
                        target.span,
                    );
                }
            }
            // ── Expr-for-expr rules (absorbed fallback table) ──
            AirTensorOp::SumAxis { axis } => {
                // Move the reduced axis to the end so Fill uses the runtime's
                // prefix-row broadcast, then restore the original axis order.
                let (permuted_ty, map) =
                    sum_axis_permuted_type(target.grad_ty, axis, self.emitter.types).ok_or_else(
                        || {
                            vec![ReverseAdError::TypeAbsent {
                                detail: "cannot resolve SumAxis cotangent projection type"
                                    .to_owned(),
                                issue: "reverse_ad_sum_axis_shape",
                                span: target.span,
                            }]
                        },
                    )?;
                let permutation = AirPermutation::new(&map).ok_or_else(|| {
                    vec![ReverseAdError::TypeAbsent {
                        detail: "invalid SumAxis cotangent permutation".to_owned(),
                        issue: "reverse_ad_sum_axis_shape",
                        span: target.span,
                    }]
                })?;
                let witness = self.emitter.emit_tensor_op(
                    AirTensorOp::Permute(permutation),
                    vec![target.arg],
                    permuted_ty,
                    target.span,
                );
                let expanded = self.emitter.emit_tensor_op(
                    AirTensorOp::Fill,
                    vec![witness, target.upstream],
                    permuted_ty,
                    target.span,
                );
                let gradient = self.emitter.emit_tensor_op(
                    AirTensorOp::Permute(permutation.inverse()),
                    vec![expanded],
                    target.grad_ty,
                    target.span,
                );
                self.emitter
                    .accumulate(target.arg, gradient, target.grad_ty, target.span);
            }
            AirTensorOp::Add => {
                self.emitter
                    .emit_local_vjp_rule(AirExpr::Copy(target.upstream), target)?;
            }
            AirTensorOp::Mul => {
                let other = required_vjp_operand(args, usize::from(op_idx == 0), op, target.span)?;
                self.emitter.emit_local_vjp_rule(
                    AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![target.upstream, other],
                    },
                    target,
                )?;
            }
            AirTensorOp::Sub => self.walk_sub(op_idx, target)?,
            AirTensorOp::Neg => {
                self.emitter.emit_local_vjp_rule(
                    AirExpr::TensorOp {
                        op: AirTensorOp::Neg,
                        args: vec![target.upstream],
                    },
                    target,
                )?;
            }
            AirTensorOp::Div if op_idx == 0 => {
                let rhs_replay = required_vjp_operand(args, 1, op, target.span)?;
                self.emitter.emit_local_vjp_rule(
                    AirExpr::TensorOp {
                        op: AirTensorOp::Div,
                        args: vec![target.upstream, rhs_replay],
                    },
                    target,
                )?;
            }
            AirTensorOp::Log => {
                let input = required_vjp_operand(args, 0, op, target.span)?;
                self.emitter.emit_local_vjp_rule(
                    AirExpr::TensorOp {
                        op: AirTensorOp::Div,
                        args: vec![target.upstream, input],
                    },
                    target,
                )?;
            }
            AirTensorOp::Gather if op_idx == 0 => {
                emit_gather_vjp(&mut self.emitter, args, target)?;
            }
            AirTensorOp::IndexedGather { axis } if op_idx == 0 => {
                emit_indexed_gather_vjp(&mut self.emitter, axis, args, target)?;
            }
            AirTensorOp::Max | AirTensorOp::Min => {
                emit_extremum_vjp(&mut self.emitter, op, binding.value, args, target)?;
            }
            AirTensorOp::Fill => {
                emit_fill_vjp(&mut self.emitter, op_idx, args, target)?;
            }
            AirTensorOp::IndexedScatter {
                policy: IndexedScatterPolicy::Sum,
                ..
            } if op_idx == 0 => {
                self.emitter.emit_direct_local_rule(
                    AirExpr::Copy(target.upstream),
                    target.arg,
                    target.grad_ty,
                    target.span,
                );
            }
            AirTensorOp::IndexedScatter {
                axis,
                policy: IndexedScatterPolicy::Sum,
            } if op_idx == 2 => {
                emit_indexed_scatter_updates_vjp(&mut self.emitter, axis, args, target)?;
            }
            AirTensorOp::IndexedScatter {
                axis,
                policy: IndexedScatterPolicy::Product,
            } if op_idx == 0 => {
                emit_indexed_scatter_product_vjp(
                    &mut self.emitter,
                    axis,
                    args,
                    target,
                    self.replay_type_map,
                )?;
            }
            AirTensorOp::IndexedScatter {
                axis,
                policy: IndexedScatterPolicy::Max | IndexedScatterPolicy::Min,
            } if op_idx == 0 => {
                emit_indexed_scatter_extremum_vjp(
                    &mut self.emitter,
                    axis,
                    binding.value,
                    args,
                    target,
                    self.replay_type_map,
                )?;
            }
            AirTensorOp::IndexedScatter {
                policy:
                    IndexedScatterPolicy::Product
                    | IndexedScatterPolicy::Max
                    | IndexedScatterPolicy::Min,
                ..
            } if op_idx == 2 => {
                // Both destination and updates cotangents were emitted on op_idx == 0.
            }
            AirTensorOp::ScatterAdd if op_idx == 1 => {
                emit_scatter_add_vjp(&mut self.emitter, args, target)?;
            }
            AirTensorOp::Select => {
                emit_select_vjp(&mut self.emitter, op_idx, args, target)?;
            }
            // ── Mask gradient barrier ─────────────────
            // The lifted comparisons and boolean logic produce a
            // `tensor<bivalens>` mask. No real cotangent exists through a bool
            // value, and no rule propagates one here (select's mask slot
            // receives none), so emitting nothing is the piecewise-constant
            // gradient of a mask, not a dropped contribution.
            AirTensorOp::Lt
            | AirTensorOp::Gt
            | AirTensorOp::LtEq
            | AirTensorOp::GtEq
            | AirTensorOp::Eq
            | AirTensorOp::NotEq
            | AirTensorOp::And
            | AirTensorOp::Or
            | AirTensorOp::Not => {}
            // ── Named declines (no wildcard: a new variant must decide
            //    rule-or-decline here) ─────────────
            AirTensorOp::LogSumExpVjp { .. }
            | AirTensorOp::CrossEntropyIntegerVjp
            | AirTensorOp::Abs
            | AirTensorOp::Round
            | AirTensorOp::Div
            | AirTensorOp::Gather
            | AirTensorOp::ScatterAdd
            | AirTensorOp::IndexedGather { .. }
            | AirTensorOp::IndexedScatter { .. } => {
                // Ops without an established VJP rule (internal backward-only
                // ops, `IndexedScatter::Overwrite` whose duplicate write order
                // is unestablished across backends, or malformed operand
                // indices on multi-arg ops) fail closed.
                return Err(vec![ReverseAdError::operation_not_yet(
                    op,
                    format!("no VJP rule for tensor op `{}`", op.method_name()),
                    "reverse_ad_no_vjp_rule",
                    binding.span,
                )]);
            }
        }
        Ok(())
    }

    fn walk_cumulata(
        &mut self,
        combine: DefId,
        scan_output: AirValueId,
        op_idx: usize,
        args: &[AirValueId],
        target: OperandVjp,
    ) -> Result<(), Vec<ReverseAdError>> {
        // ARC-5: the scan adjoint is emitted once (operand 0); the scalar init
        // operand owns no gradient slot.
        if op_idx != 0 {
            return Ok(());
        }
        let init_arg = args.get(1).copied().ok_or_else(|| {
            vec![ReverseAdError::ExpressionUnsupported {
                message: "cumulata scan takes canonical args [x, init]".to_owned(),
                issue: "reverse_ad_scan_arity",
                span: target.span,
            }]
        })?;
        emit_cumulata_vjp(self, combine, init_arg, scan_output, target)
    }

    fn walk_layer_norm(
        &mut self,
        spec: &LayerNormSpec,
        op_idx: usize,
        args: &[AirValueId],
        target: OperandVjp,
    ) -> Result<(), Vec<ReverseAdError>> {
        if op_idx != 0 {
            return Ok(());
        }
        emit_layer_norm_vjp(&mut self.emitter, spec, args, target, self.replay_type_map)
    }

    fn walk_sub(&mut self, op_idx: usize, target: OperandVjp) -> Result<(), Vec<ReverseAdError>> {
        let vjp_expr = if op_idx == 0 {
            AirExpr::Copy(target.upstream)
        } else {
            AirExpr::TensorOp {
                op: AirTensorOp::Neg,
                args: vec![target.upstream],
            }
        };
        self.emitter.emit_local_vjp_rule(vjp_expr, target)
    }

    fn walk_rms_norm(
        &mut self,
        axis: i64,
        epsilon_bits: Option<u64>,
        op_idx: usize,
        args: &[AirValueId],
        target: OperandVjp,
    ) -> Result<(), Vec<ReverseAdError>> {
        if op_idx != 0 {
            return Ok(());
        }
        let Some(epsilon_bits) = epsilon_bits else {
            return Err(reverse_ad_contract_error(
                "reverse_ad_rms_norm_dynamic_epsilon",
                "RmsNorm reverse AD requires a literal epsilon specialization",
                target.span,
            ));
        };
        let gamma = args.get(1).copied().ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: "RmsNorm node requires the canonical gamma operand".to_owned(),
                issue: "reverse_ad_rms_norm_contract_missing_gamma",
                span: target.span,
            }]
        })?;
        emit_rms_norm_vjp(
            &mut self.emitter,
            axis,
            epsilon_bits,
            gamma,
            target,
            self.replay_type_map,
        )
    }

    fn walk_rope(
        &mut self,
        pos: i64,
        dim: i64,
        op_idx: usize,
        args: &[AirValueId],
        target: OperandVjp,
    ) -> Result<(), Vec<ReverseAdError>> {
        if op_idx != 0 {
            return Ok(());
        }
        let rope_table = args.get(1).copied().ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: "Rope node requires the canonical [x, rope_table] AIR operands".to_owned(),
                issue: "reverse_ad_rope_contract_missing_table",
                span: target.span,
            }]
        })?;
        emit_rope_vjp(&mut self.emitter, pos, dim, rope_table, target)
    }
}

/// The dispatch authority's derived AD-support predicate.
///
/// Derived from the exhaustive dispatch in
/// [`ReverseWalk::dispatch_tensor_op_operand`] (called by
/// [`walk_block_reverse_with_failed_lane`]): every rule arm there is `true`
/// here, every named decline arm is `false`. This is not an independent
/// authority — when the dispatch gains or retires a rule, this mirror
/// moves with it. Both matches are exhaustive with no wildcard, so a new
/// `AirTensorOp` variant fails compilation in each until it decides
/// rule-or-decline (defect-audit design note: a missing reverse rule is a
/// compile error, never a silent runtime decline).
pub(crate) const fn reverse_ad_op_supported(op: AirTensorOp) -> bool {
    match op {
        AirTensorOp::Add
        | AirTensorOp::Sub
        | AirTensorOp::Mul
        | AirTensorOp::Div
        | AirTensorOp::Neg
        | AirTensorOp::Detach
        | AirTensorOp::Sum
        | AirTensorOp::Mean
        | AirTensorOp::Max
        | AirTensorOp::Min
        | AirTensorOp::MatMul
        | AirTensorOp::Transpose
        | AirTensorOp::Permute(_)
        | AirTensorOp::Concat { .. }
        | AirTensorOp::Fill
        | AirTensorOp::Expand
        | AirTensorOp::Reshape
        | AirTensorOp::Cast
        | AirTensorOp::Exp
        | AirTensorOp::Log
        | AirTensorOp::Relu
        | AirTensorOp::Sqrt
        | AirTensorOp::Gelu
        | AirTensorOp::Tanh
        | AirTensorOp::Softmax
        | AirTensorOp::LogSumExp { .. }
        | AirTensorOp::LayerNorm { .. }
        | AirTensorOp::SumAxis { .. }
        | AirTensorOp::CrossEntropy
        | AirTensorOp::CrossEntropyInteger
        | AirTensorOp::RmsNorm { .. }
        | AirTensorOp::Rope { .. }
        | AirTensorOp::BatchedAttention { .. }
        | AirTensorOp::Gather
        | AirTensorOp::ScatterAdd
        | AirTensorOp::IndexedGather { .. }
        | AirTensorOp::IndexedScatter {
            policy:
                IndexedScatterPolicy::Sum
                | IndexedScatterPolicy::Product
                | IndexedScatterPolicy::Max
                | IndexedScatterPolicy::Min,
            ..
        }
        | AirTensorOp::Scan { .. }
        | AirTensorOp::Lt
        | AirTensorOp::Gt
        | AirTensorOp::LtEq
        | AirTensorOp::GtEq
        | AirTensorOp::Eq
        | AirTensorOp::NotEq
        | AirTensorOp::And
        | AirTensorOp::Or
        | AirTensorOp::Not
        | AirTensorOp::Select => true,
        AirTensorOp::IndexedScatter {
            policy: IndexedScatterPolicy::Overwrite,
            ..
        }
        | AirTensorOp::LogSumExpVjp { .. }
        | AirTensorOp::SliceAxis { .. }
        | AirTensorOp::CrossEntropyIntegerVjp
        // Quantization math is forward-only: no VJP rule, admitted on detached-only paths.
        | AirTensorOp::Abs
        | AirTensorOp::Round => false,
    }
}

#[cfg(test)]
#[path = "vjp_test.rs"]
mod vjp_test;
