//! Lifted mask/select VJPs: comparisons, boolean logic and `mask ✓ a ✗ b`
//! select on the reverse-AD lane.
//!
//! The branch cotangents must *select* the upstream cotangent —
//! `Select(mask, dy, 0)` / `Select(mask, 0, dy)` — never multiply by the
//! mask: a NaN or ±∞ upstream cotangent on an unselected lane must stay the
//! exact branch-derivative zero there (`NaN·0` would be NaN). Scalar branches
//! broadcast, so their contribution sums to a scalar, and the mask operand
//! receives no cotangent at all.

#![expect(clippy::cast_precision_loss, clippy::float_cmp)]

use handroll::FxHashMap;
use radix_air::reverse_ad::transform_reverse_ad;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
    AirOriginRole, AirParam, AirTensorOp, AirValueId, validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

use crate::reverse_ad_test_support::evaluate_companion;
use crate::test_support::{dummy_def_id, dummy_symbol, make_span};
use crate::{AirToMirContext, to_mir_program};

const N: usize = 4;

struct SelectTypes {
    types: TypeTable,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
    mask_ty: TypeId,
    f32_ty: TypeId,
}

fn setup_select_types() -> SelectTypes {
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(N as u64));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let rank0 = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_ty, rank0);
    let mask_ty = types.tensor_with_shape(types.primitive(Primitive::Bool), shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    types.tuple(vec![tensor_ty, mask_ty]);
    types.tuple(vec![tensor_ty, tensor_ty, mask_ty]);
    types.tuple(vec![tensor_ty, scalar_ty, mask_ty]);
    SelectTypes {
        types,
        tensor_ty,
        scalar_ty,
        mask_ty,
        f32_ty,
    }
}

/// One primal param of `ty`.
fn param(value: AirValueId, ty: TypeId) -> AirParam {
    AirParam {
        value,
        source: dummy_def_id(),
        name: Some(Symbol(value.0)),
        ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    }
}

/// One binding.
fn bind(value: AirValueId, expr: AirExpr, ty: TypeId) -> AirBinding {
    AirBinding {
        value,
        expr,
        ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }
}

/// Scalar (literal) else branch: `loss(x, mask) = summa(mask ✓ x ✗ 0.0)`.
fn make_select_primal(t: &SelectTypes) -> AirFunction {
    let zero_id = AirValueId(2);
    let select_id = AirValueId(3);
    let sum_id = AirValueId(4);
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            param(AirValueId(0), t.tensor_ty),
            param(AirValueId(1), t.mask_ty),
        ],
        body: AirBlock::new(
            vec![
                bind(zero_id, AirExpr::Literal(AirLiteral::Float(0.0)), t.f32_ty),
                bind(
                    select_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Select,
                        args: vec![AirValueId(1), AirValueId(0), zero_id],
                    },
                    t.tensor_ty,
                ),
                bind(
                    sum_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![select_id],
                    },
                    t.scalar_ty,
                ),
            ],
            Some(sum_id),
            make_span(),
        ),
        return_ty: t.scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Peer-tensor else branch as a real primal parameter:
/// `loss(x, z, mask) = summa(mask ✓ x ✗ z)`. The VJP's zero peer (`Fill(arg, 0)`)
/// is companion-side only, so the primal itself carries no `Fill`.
fn make_select_peer_primal(t: &SelectTypes) -> AirFunction {
    let select_id = AirValueId(3);
    let sum_id = AirValueId(4);
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            param(AirValueId(0), t.tensor_ty),
            param(AirValueId(1), t.tensor_ty),
            param(AirValueId(2), t.mask_ty),
        ],
        body: AirBlock::new(
            vec![
                bind(
                    select_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Select,
                        args: vec![AirValueId(2), AirValueId(0), AirValueId(1)],
                    },
                    t.tensor_ty,
                ),
                bind(
                    sum_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![select_id],
                    },
                    t.scalar_ty,
                ),
            ],
            Some(sum_id),
            make_span(),
        ),
        return_ty: t.scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn transform(t: &SelectTypes, primal: &AirFunction, def: DefId, sym: Symbol) -> AirFunction {
    transform_reverse_ad(
        primal,
        &mut AirNameAllocator::new(),
        &t.types,
        &FxHashMap::default(),
        def,
        sym,
        &FxHashMap::default(),
    )
    .expect("select primal must generate a companion")
}

/// The companion must validate as AIR and re-lower to MIR (the bridge emits
/// `TensorLift(Select)` for the select and its zero peers).
fn check_companion_lowers(companion: &AirFunction) {
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("select companion must pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("select companion must re-lower to MIR");
}

/// Mixed mask, NaN upstream cotangent: selected lanes carry the NaN through,
/// unselected lanes are the exact zero the branch derivative dictates. The
/// product rule `dy·mask` would report NaN on every lane; selection does not.
#[test]
fn nan_upstream_stays_on_selected_lanes_only() {
    let t = setup_select_types();
    let primal = make_select_primal(&t);
    let companion = transform(&t, &primal, DefId(310), Symbol(90));
    check_companion_lowers(&companion);

    let x = vec![1.0, 2.0, 3.0, 4.0];
    let mask = vec![1.0, 0.0, 1.0, 0.0];
    for upstream in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let grads = evaluate_companion(
            &companion,
            &[x.clone(), mask.clone()],
            upstream,
            N,
            &std::collections::HashMap::new(),
            &std::collections::HashMap::new(),
        );
        assert_eq!(grads.len(), 2, "companion returns (grad_x, grad_mask)");
        let dx = &grads[0];
        for (lane, &selected) in mask.iter().enumerate() {
            if selected > 0.5 {
                assert!(
                    !dx[lane].is_finite(),
                    "selected lane {lane} carries the non-finite upstream; got {}",
                    dx[lane]
                );
            } else {
                assert_eq!(
                    dx[lane], 0.0,
                    "unselected lane {lane} must be the exact zero of the select rule (selection, not dy·mask); got {dx:?}"
                );
            }
        }
    }
    let grads = evaluate_companion(
        &companion,
        &[x, mask.clone()],
        f64::NAN,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let dmask = &grads[1];
    assert!(
        dmask.iter().all(|&g| g == 0.0),
        "the mask receives no cotangent; got {dmask:?}"
    );
}

/// Scalar (literal) else branch with a finite upstream: the selected cotangent
/// sums to the literal's scalar slot, and the tensor branch gradient is the
/// mask itself.
#[test]
fn scalar_else_branch_broadcast_sums_to_scalar() {
    let t = setup_select_types();
    let primal = make_select_primal(&t);
    let companion = transform(&t, &primal, DefId(311), Symbol(91));
    check_companion_lowers(&companion);

    let x = vec![1.0, -2.0, 3.0, -4.0];
    let mask = vec![1.0, 0.0, 0.0, 1.0];
    let grads = evaluate_companion(
        &companion,
        &[x, mask.clone()],
        2.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let dx = &grads[0];
    assert_eq!(
        dx,
        &vec![2.0, 0.0, 0.0, 2.0],
        "d sum(mask ✓ x ✗ 0)/dx == 2·mask; got {dx:?}"
    );
}

/// A differentiable rank-zero tensor branch receives the sum of its selected lanes.
#[test]
fn rank_zero_else_branch_broadcast_sums_to_scalar() {
    let t = setup_select_types();
    let mut primal = make_select_peer_primal(&t);
    primal.params[1].ty = t.scalar_ty;
    let companion = transform(&t, &primal, DefId(311), Symbol(91));
    check_companion_lowers(&companion);

    assert!(
        companion.body.bindings.iter().any(|binding| matches!(
            binding.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { axis: 0 },
                ..
            }
        )),
        "rank-zero broadcast gradient must reduce the selected lanes"
    );
    let x = vec![1.0, -2.0, 3.0, -4.0];
    let mask = vec![1.0, 0.0, 0.0, 1.0];
    for upstream in [2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let grads = evaluate_companion(
            &companion,
            &[x.clone(), vec![9.0], mask.clone()],
            upstream,
            N,
            &std::collections::HashMap::new(),
            &std::collections::HashMap::new(),
        );
        // The test evaluator represents a scalar reduction broadcast across N lanes.
        if upstream.is_nan() {
            assert!(grads[1][0].is_nan());
        } else {
            assert_eq!(grads[1][0], upstream * 2.0);
        }
        assert!(
            grads[1]
                .iter()
                .all(|g| g.is_nan() && upstream.is_nan() || *g == grads[1][0])
        );
        assert_eq!(grads[0][1], 0.0);
        assert_eq!(grads[0][2], 0.0);
        assert!(grads[2].iter().all(|&g| g == 0.0));
    }
    // An entirely unselected branch must not accumulate NaN or infinity.
    for upstream in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let grads = evaluate_companion(
            &companion,
            &[x.clone(), vec![9.0], vec![1.0; N]],
            upstream,
            N,
            &std::collections::HashMap::new(),
            &std::collections::HashMap::new(),
        );
        assert!(grads[1].iter().all(|&g| g == 0.0));
    }
}

/// Peer-tensor else branch (`Fill(x, 0)` zero peer) with a finite upstream.
#[test]
fn peer_tensor_else_branch_selects_exactly_the_mask() {
    let t = setup_select_types();
    let primal = make_select_peer_primal(&t);
    let companion = transform(&t, &primal, DefId(312), Symbol(92));
    check_companion_lowers(&companion);

    let x = vec![1.0, -2.0, 3.0, -4.0];
    let z = vec![9.0, 9.0, 9.0, 9.0];
    let mask = vec![1.0, 0.0, 0.0, 1.0];
    let grads = evaluate_companion(
        &companion,
        &[x, z.clone(), mask.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(
        grads.len(),
        3,
        "companion returns (grad_x, grad_z, grad_mask)"
    );
    let dx = &grads[0];
    let dz = &grads[1];
    assert_eq!(
        dx, &mask,
        "peer-tensor then branch: dx == mask (upstream 1); got {dx:?}"
    );
    assert_eq!(
        dz,
        &vec![0.0, 1.0, 1.0, 0.0],
        "peer-tensor else branch selects dy on the unselected lanes exactly; got {dz:?}"
    );
    assert!(
        grads[2].iter().all(|&g| g == 0.0),
        "the mask receives no cotangent; got {:?}",
        grads[2]
    );
}

/// Aliased branches (`mask ✓ x ✗ x`): both selected-zero contributions
/// accumulate, so the gradient is the upstream cotangent on every lane,
/// mask-independent.
#[test]
fn aliased_branches_sum_to_the_upstream_cotangent() {
    let t = setup_select_types();
    let select_id = AirValueId(2);
    let sum_id = AirValueId(3);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            param(AirValueId(0), t.tensor_ty),
            param(AirValueId(1), t.mask_ty),
        ],
        body: AirBlock::new(
            vec![
                bind(
                    select_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Select,
                        args: vec![AirValueId(1), AirValueId(0), AirValueId(0)],
                    },
                    t.tensor_ty,
                ),
                bind(
                    sum_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![select_id],
                    },
                    t.scalar_ty,
                ),
            ],
            Some(sum_id),
            make_span(),
        ),
        return_ty: t.scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let companion = transform(&t, &primal, DefId(313), Symbol(93));
    check_companion_lowers(&companion);

    let x = vec![1.0, 2.0, 3.0, 4.0];
    let mask = vec![1.0, 0.0, 1.0, 0.0];
    let grads = evaluate_companion(
        &companion,
        &[x, mask.clone()],
        3.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let dx = &grads[0];
    assert_eq!(
        dx,
        &vec![3.0; N],
        "aliasing (mask ✓ x ✗ x): the two selected-zero contributions sum to dy on every lane; got {dx:?}"
    );
}

/// A comparison mask (`x ≻ limit`) feeding the select: the comparison is
/// admitted, lifts to a mask with no cotangent of its own, and the gradient
/// follows the comparison's truth per lane.
#[test]
fn comparison_mask_feeds_select_and_receives_no_cotangent() {
    let t = setup_select_types();
    let gt_id = AirValueId(2);
    let zero_id = AirValueId(3);
    let select_id = AirValueId(4);
    let sum_id = AirValueId(5);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            param(AirValueId(0), t.tensor_ty),
            param(AirValueId(1), t.mask_ty),
        ],
        body: AirBlock::new(
            vec![
                bind(
                    gt_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Gt,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    t.mask_ty,
                ),
                bind(zero_id, AirExpr::Literal(AirLiteral::Float(0.0)), t.f32_ty),
                bind(
                    select_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Select,
                        args: vec![gt_id, AirValueId(0), zero_id],
                    },
                    t.tensor_ty,
                ),
                bind(
                    sum_id,
                    AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![select_id],
                    },
                    t.scalar_ty,
                ),
            ],
            Some(sum_id),
            make_span(),
        ),
        return_ty: t.scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let companion = transform(&t, &primal, DefId(314), Symbol(94));
    check_companion_lowers(&companion);

    // x > mask-as-limit per lane: [2.0 > 1.0, 1.0 > 2.0, 4.0 > 3.0, 0.5 > 4.0].
    let x = vec![2.0, 1.0, 4.0, 0.5];
    let limit = vec![1.0, 2.0, 3.0, 4.0];
    let expected = vec![1.0, 0.0, 1.0, 0.0];
    let grads = evaluate_companion(
        &companion,
        &[x, limit],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let dx = &grads[0];
    assert_eq!(
        dx, &expected,
        "comparison mask selects the true lanes; got {dx:?}"
    );
    assert!(
        grads[1].iter().all(|&g| g == 0.0),
        "the comparison mask receives no cotangent; got {:?}",
        grads[1]
    );
}

#[test]
fn select_vjp_zero_fill_literals_remain_scalar_in_mir() {
    use radix_mir::{
        MirCollectionOp, MirIntrinsic, MirOperand, MirPlace, MirStatementKind, MirType,
    };

    let t = setup_select_types();
    for rank_zero_else in [false, true] {
        let mut primal = make_select_peer_primal(&t);
        if rank_zero_else {
            primal.params[1].ty = t.scalar_ty;
        }
        let companion = transform(&t, &primal, DefId(320), Symbol(100));
        let (mir, locals) =
            crate::to_mir::to_mir_function_with_value_locals(&companion, &AirToMirContext::new())
                .expect("select companion lowers");
        let mut found = 0;
        for select in &companion.body.bindings {
            let AirExpr::TensorOp {
                op: AirTensorOp::Select,
                args,
            } = &select.expr
            else {
                continue;
            };
            for zero_id in &args[1..] {
                let Some(zero) = companion.body.bindings.iter().find(|b| b.value == *zero_id)
                else {
                    continue;
                };
                let AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    args: fill_args,
                } = &zero.expr
                else {
                    continue;
                };
                let Some(literal) = companion
                    .body
                    .bindings
                    .iter()
                    .find(|b| b.value == fill_args[1])
                else {
                    continue;
                };
                if !matches!(literal.expr, AirExpr::Literal(AirLiteral::Float(0.0))) {
                    continue;
                }
                assert_eq!(literal.ty, t.f32_ty);
                let literal_local = locals[&literal.value];
                assert_eq!(
                    mir.locals
                        .iter()
                        .find(|local| local.id == literal_local)
                        .unwrap()
                        .ty,
                    MirType::semantic(t.f32_ty)
                );
                let destination = MirPlace::local(locals[&zero.value]);
                assert!(mir.blocks.iter().flat_map(|b| &b.statements).any(|stmt| matches!(
                    &stmt.kind,
                    MirStatementKind::RuntimeCall { destination: Some(place), call }
                        if *place == destination
                        && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFill)
                        && call.args[1] == MirOperand::Place(MirPlace::local(literal_local))
                )));
                found += 1;
            }
        }
        assert_eq!(found, 2, "both branch VJPs use a scalar zero fill");
    }
}

#[test]
fn primitive_scalar_branch_vjp_values() {
    let mut t = setup_select_types();
    let tuple_ty = t.types.tuple(vec![t.tensor_ty, t.f32_ty, t.f32_ty]);
    for scalar_then in [true, false] {
        let mut names = AirNameAllocator::new();
        let mask = names.value();
        let tensor = names.value();
        let scalar = names.value();
        let upstream = names.value();
        let result = names.value();
        let args = if scalar_then {
            vec![mask, scalar, tensor]
        } else {
            vec![mask, tensor, scalar]
        };
        let primal = bind(
            result,
            AirExpr::TensorOp {
                op: AirTensorOp::Select,
                args,
            },
            t.tensor_ty,
        );
        let types =
            FxHashMap::from_iter([(mask, t.mask_ty), (tensor, t.tensor_ty), (scalar, t.f32_ty)]);
        let mut bindings = Vec::new();
        let mut gradients = FxHashMap::default();
        radix_air::reverse_ad::walk_block_reverse(
            &[primal],
            result,
            upstream,
            &types,
            &mut bindings,
            &mut gradients,
            t.tensor_ty,
            &mut names,
            &t.types,
            &FxHashMap::default(),
            &FxHashMap::default(),
            &FxHashMap::default(),
        )
        .expect("select VJP");
        assert!(!gradients.contains_key(&mask));
        let output = names.value();
        bindings.push(bind(
            output,
            AirExpr::Tuple(vec![
                gradients[&tensor],
                gradients[&scalar],
                gradients[&scalar],
            ]),
            tuple_ty,
        ));
        let function = AirFunction {
            id: AirFunctionId(0),
            source: dummy_def_id(),
            name: dummy_symbol(),
            params: vec![
                param(mask, t.mask_ty),
                param(tensor, t.tensor_ty),
                param(scalar, t.f32_ty),
                param(upstream, t.tensor_ty),
            ],
            body: AirBlock::new(bindings, Some(output), make_span()),
            return_ty: tuple_ty,
            span: make_span(),
            device: false,
            role: AirOriginRole::Primal,
        };
        for dy in [2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for mask_values in [vec![1.0, 0.0, 1.0, 0.0], vec![f64::from(!scalar_then); N]] {
                let grads = evaluate_companion(
                    &function,
                    &[mask_values.clone(), vec![1.0; N], vec![9.0]],
                    dy,
                    N,
                    &std::collections::HashMap::new(),
                    &std::collections::HashMap::new(),
                );
                let selected = mask_values
                    .iter()
                    .filter(|&&m| (m != 0.0) == scalar_then)
                    .count();
                if selected == 0 {
                    assert_eq!(grads[1][0], 0.0);
                } else if dy.is_nan() {
                    assert!(grads[1][0].is_nan());
                } else {
                    assert_eq!(grads[1][0], dy * selected as f64);
                }
                for (lane, &m) in mask_values.iter().enumerate() {
                    if (m != 0.0) == scalar_then {
                        assert_eq!(grads[0][lane], 0.0);
                    } else if dy.is_nan() {
                        assert!(grads[0][lane].is_nan());
                    } else {
                        assert_eq!(grads[0][lane], dy);
                    }
                }
            }
        }
    }
}
