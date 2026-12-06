use super::{runtime_transposed_plan, xxt_emission};
use crate::gemv_recipe::{gemv_operands, gemv_spec};
use crate::kernel_plan::MatMulDims;
use crate::product_recipe::{OperandRanks, product_operands, product_spec};
use crate::{CollectionKernelPlan, KernelEmission, LowerError};
use radix_kir::{Determinism, ScalarType, Size};
use radix_lexer::Interner;
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminatorKind, MirType,
};
use radix_semantic::scaled_contraction::{
    NoFacts, ScaledOperand, ScaledOrientation, validate_scaled_contraction,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

fn recipe_fixture(
    dims: MatMulDims,
    vector: bool,
    scaled: bool,
) -> (
    KernelEmission,
    CollectionKernelPlan,
    BTreeMap<u32, ScalarType>,
) {
    let mut emission = xxt_emission();
    let CollectionKernelPlan::TiledMatMul(mut plan) = runtime_transposed_plan() else {
        unreachable!()
    };
    plan.right_transposed = false;
    plan.dims = dims;
    let n = if vector { 1 } else { 3 };
    let runtime = matches!(dims, MatMulDims::Runtime { .. });
    if !runtime {
        (plan.m, plan.k, plan.n) = (4, 8, n);
    }
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = Default::default();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let weight_element = if scaled {
        types.sized_numeric(Primitive::Int, NumericWidth::I8)
    } else {
        f32
    };
    let rows = types.intern_index(if runtime {
        IndexExpr::Param(interner.intern("M"))
    } else {
        IndexExpr::Literal(4)
    });
    let k = types.intern_index(IndexExpr::Literal(8));
    let groups = types.intern_index(IndexExpr::Literal(2));
    let cols = types.intern_index(IndexExpr::Literal(n));
    let w_shape = types.intern_index(IndexExpr::Tuple(vec![rows, k]));
    let s_shape = types.intern_index(IndexExpr::Tuple(vec![rows, groups]));
    let (peer_shape, out_shape) = if vector {
        (k, rows)
    } else {
        (
            types.intern_index(IndexExpr::Tuple(vec![k, cols])),
            types.intern_index(IndexExpr::Tuple(vec![rows, cols])),
        )
    };
    let weights = types.tensor_with_shape(weight_element, w_shape);
    let scales = types.tensor_with_shape(f32, s_shape);
    let peer = types.tensor_with_shape(f32, peer_shape);
    let out = types.tensor_with_shape(f32, out_shape);
    let intrinsic = if scaled {
        let contract = validate_scaled_contraction(
            &types,
            ScaledOperand {
                weights,
                scales,
                biases: None,
            },
            peer,
            ScaledOrientation::Left,
            &NoFacts,
        )
        .unwrap();
        MirIntrinsic::ScaledContraction(Box::new(contract))
    } else {
        MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
    };
    let place = |id| MirPlace::local(MirLocalId(id));
    let operand = |id| MirOperand::Place(place(id));
    let args = if scaled {
        vec![operand(1), operand(0), operand(3)]
    } else {
        vec![operand(0), operand(1)]
    };
    let bindings = [(0, weights), (1, peer), (2, out)]
        .into_iter()
        .chain(scaled.then_some((3, scales)));
    emission.function.locals = bindings
        .clone()
        .map(|(id, ty)| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: MirType::semantic(ty),
            mutable: false,
            span,
        })
        .collect();
    emission.function.params = bindings
        .filter(|(id, _)| *id != 2)
        .map(|(id, ty)| MirParam {
            local: MirLocalId(id),
            name: None,
            ty: MirType::semantic(ty),
            mode: MirParamMode::Owned,
            span,
        })
        .collect();
    let block = &mut emission.function.blocks[0];
    block.statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(2)),
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty: MirType::semantic(out),
            },
        },
        span,
    }];
    block.terminator.kind = MirTerminatorKind::Return(Some(operand(2)));
    emission.function.return_ty = MirType::semantic(out);
    let input = &mut emission.signature.input;
    input.element_ty = MirType::semantic(weight_element);
    input.element_count = if runtime { 0 } else { 32 };
    let mut extra = input.clone();
    extra.binding = 1;
    extra.element_ty = MirType::semantic(f32);
    extra.element_count = 8 * n;
    extra.source_local = Some(MirLocalId(1));
    emission.signature.extra_inputs = vec![extra.clone()];
    if scaled {
        extra.binding = 3;
        extra.element_count = if runtime { 0 } else { 8 };
        extra.source_local = Some(MirLocalId(3));
        emission.signature.extra_inputs.push(extra);
    }
    let output = &mut emission.signature.output;
    output.binding = 2;
    output.element_ty = MirType::semantic(f32);
    output.element_count = if runtime { 0 } else { 4 * n };
    output.source_local = Some(MirLocalId(2));
    let mut elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    if scaled {
        elems.insert(0, ScalarType::I8);
        elems.insert(3, ScalarType::F32);
    }
    (emission, CollectionKernelPlan::TiledMatMul(plan), elems)
}

fn assert_scaled_refusal<T>(result: Result<T, LowerError>) {
    assert!(matches!(
        result,
        Err(LowerError::NotYet {
            recipe: "a block-scaled contraction"
        })
    ));
}

#[test]
fn scaled_contraction_product_refuses_before_gemm_spec() {
    let lower = |scaled| {
        let (body, plan, elems) =
            recipe_fixture(MatMulDims::Literal { m: 4, k: 8, n: 3 }, false, scaled);
        product_operands(&body, &plan).and_then(|operands| {
            product_spec(
                "gemm",
                &plan,
                operands,
                None,
                &elems,
                Determinism::Deterministic,
            )
        })
    };
    assert_eq!(lower(false).unwrap().n, Size::lit(3));
    assert_scaled_refusal(lower(true));
}

#[test]
fn scaled_contraction_gemv_refuses_before_literal_gemv_spec() {
    let lower = |scaled| {
        let (body, plan, elems) =
            recipe_fixture(MatMulDims::Literal { m: 4, k: 8, n: 1 }, true, scaled);
        gemv_operands(&body, &plan).and_then(|operands| {
            gemv_spec(
                "gemv",
                &plan,
                Some(operands),
                &elems,
                Determinism::Deterministic,
            )
        })
    };
    assert_eq!(lower(false).unwrap().width, Size::lit(8));
    assert_scaled_refusal(lower(true));
}

#[test]
fn scaled_contraction_product_refuses_runtime_gemv_before_product_spec() {
    let lower = |scaled| {
        let (body, plan, elems) = recipe_fixture(
            MatMulDims::Runtime {
                class: crate::kernel_plan::MatMulClass::Tiled,
            },
            true,
            scaled,
        );
        let ranks = OperandRanks { left: 2, right: 1 };
        product_operands(&body, &plan).and_then(|operands| {
            product_spec(
                "runtime_gemv",
                &plan,
                operands,
                Some(ranks),
                &elems,
                Determinism::Deterministic,
            )
        })
    };
    let ordinary = lower(false).unwrap();
    assert_eq!(ordinary.n, Size::lit(1));
    assert_eq!(ordinary.k, Size::extent(&ordinary.left.0, 1));
    assert_scaled_refusal(lower(true));
}
