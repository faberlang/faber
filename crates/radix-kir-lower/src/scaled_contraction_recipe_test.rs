use super::{runtime_transposed_plan, xxt_emission};
use crate::gemv_recipe::{gemv_operands, gemv_spec};
use crate::kernel_plan::MatMulDims;
use crate::product::{ProductSpec, RightLayout, build_classes};
use crate::product_recipe::{OperandRanks, product_operands, product_spec};
use crate::{CollectionKernelPlan, KernelEmission};
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Interner;
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminatorKind, MirType,
};
use radix_semantic::scaled_contraction::{
    GroupFacts, NoFacts, ScaledOperand, ScaledOrientation, validate_scaled_contraction,
};
use radix_types::scaled_contraction::{CountTerm, GroupWidth};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

type Orientation = Option<ScaledOrientation>;

struct QuotientFact(CountTerm);

impl GroupFacts for QuotientFact {
    fn proves_multiple_of(&self, _: &CountTerm, _: &CountTerm) -> Option<CountTerm> {
        Some(self.0.clone())
    }
}

/// `orientation: None` is the ordinary product; `Some` a scaled contraction
/// whose weights occupy that side, with `bias` adding the optional biases.
/// When `quotient_k` is true, `K` is symbolic so validation produces
/// `GroupWidth::Quotient`.
fn recipe_fixture_oriented(
    dims: MatMulDims,
    vector: bool,
    scaled: bool,
    orientation: Orientation,
    bias: bool,
    quotient_k: bool,
) -> (
    KernelEmission,
    CollectionKernelPlan,
    BTreeMap<u32, ScalarType>,
) {
    let scaled_orientation = orientation.unwrap_or(ScaledOrientation::Left);
    let mut emission = xxt_emission();
    let CollectionKernelPlan::TiledMatMul(mut plan) = runtime_transposed_plan() else {
        unreachable!()
    };
    plan.right_transposed = orientation == Some(ScaledOrientation::TransposedRight);
    plan.dims = dims;
    let runtime = matches!(dims, MatMulDims::Runtime { .. });
    // Physical weights are `[N_w = 4, K_w = 8]`, `G = 2`, `group_width = 4`.
    // Depending on orientation, `(M, K, N)` of the matmul are:
    // - `Left`: `[4, 8] * [8, 3]` -> `(4, 8, 3)` (or `(4, 8, 1)` for vector)
    // - `TransposedRight`: `[4, 8] * [4, 8]T` -> `(4, 8, 4)`
    // - `TransposedLeft`: `[4, 8]T * [4, 3]` -> `(8, 4, 3)`
    // - `UntransposedRight`: `[3, 4] * [4, 8]` -> `(3, 4, 8)`
    let (m_lit, k_lit, n_lit) = if vector {
        (4, 8, 1)
    } else {
        match scaled_orientation {
            ScaledOrientation::Left => (4, 8, 3),
            ScaledOrientation::TransposedRight => (4, 8, 4),
            ScaledOrientation::TransposedLeft => (8, 4, 3),
            ScaledOrientation::UntransposedRight => (3, 4, 8),
        }
    };
    if !runtime {
        (plan.m, plan.k, plan.n) = (m_lit, k_lit, n_lit);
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
    let rows_w = types.intern_index(if runtime {
        IndexExpr::Param(interner.intern("M"))
    } else {
        IndexExpr::Literal(4)
    });
    let k_w_sym = interner.intern("K");
    let gw_sym = interner.intern("GW");
    let k_w = types.intern_index(if quotient_k {
        IndexExpr::Param(k_w_sym)
    } else {
        IndexExpr::Literal(8)
    });
    let groups = types.intern_index(IndexExpr::Literal(2));
    let cols_p = types.intern_index(IndexExpr::Literal(3));
    let m_p = types.intern_index(IndexExpr::Literal(m_lit));
    let w_shape = types.intern_index(IndexExpr::Tuple(vec![rows_w, k_w]));
    let s_shape = types.intern_index(IndexExpr::Tuple(vec![rows_w, groups]));
    let (peer_shape, out_shape, peer_count, out_count) = if vector {
        (k_w, rows_w, 8u64, 4u64)
    } else {
        match scaled_orientation {
            ScaledOrientation::Left => (
                types.intern_index(IndexExpr::Tuple(vec![k_w, cols_p])),
                types.intern_index(IndexExpr::Tuple(vec![rows_w, cols_p])),
                8 * 3,
                4 * 3,
            ),
            ScaledOrientation::TransposedRight => (
                types.intern_index(IndexExpr::Tuple(vec![m_p, k_w])),
                types.intern_index(IndexExpr::Tuple(vec![m_p, rows_w])),
                4 * 8,
                4 * 4,
            ),
            ScaledOrientation::TransposedLeft => (
                types.intern_index(IndexExpr::Tuple(vec![rows_w, cols_p])),
                types.intern_index(IndexExpr::Tuple(vec![k_w, cols_p])),
                4 * 3,
                8 * 3,
            ),
            ScaledOrientation::UntransposedRight => (
                types.intern_index(IndexExpr::Tuple(vec![cols_p, rows_w])),
                types.intern_index(IndexExpr::Tuple(vec![cols_p, k_w])),
                3 * 4,
                3 * 8,
            ),
        }
    };
    let weights = types.tensor_with_shape(weight_element, w_shape);
    let scales = types.tensor_with_shape(f32, s_shape);
    let biases = bias.then(|| types.tensor_with_shape(f32, s_shape));
    let peer = types.tensor_with_shape(f32, peer_shape);
    let out = types.tensor_with_shape(f32, out_shape);
    let intrinsic = if scaled {
        let quotient = QuotientFact(CountTerm {
            coefficient: 1,
            factors: vec![gw_sym],
        });
        let facts: &dyn GroupFacts = if quotient_k { &quotient } else { &NoFacts };
        let contract = validate_scaled_contraction(
            &types,
            ScaledOperand {
                weights,
                scales,
                biases,
            },
            peer,
            scaled_orientation,
            facts,
        )
        .unwrap();
        MirIntrinsic::ScaledContraction(Box::new(contract))
    } else {
        MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
    };
    let place = |id| MirPlace::local(MirLocalId(id));
    let operand = |id| MirOperand::Place(place(id));
    let args = if scaled {
        // The canonical order: peer, physical weights, scales, then biases.
        vec![operand(1), operand(0), operand(3)]
            .into_iter()
            .chain(bias.then_some(operand(4)))
            .collect()
    } else {
        vec![operand(0), operand(1)]
    };
    let bindings = [(0, weights), (1, peer), (2, out)]
        .into_iter()
        .chain(scaled.then_some((3, scales)))
        .chain(bias.then(|| (4, biases.unwrap())));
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
    extra.element_count = if runtime { 0 } else { peer_count };
    extra.source_local = Some(MirLocalId(1));
    emission.signature.extra_inputs = vec![extra.clone()];
    for (binding, local) in (3..=4).zip([MirLocalId(3), MirLocalId(4)]) {
        if scaled && (binding == 3 || bias) {
            extra.binding = binding;
            extra.element_count = if runtime { 0 } else { 8 };
            extra.source_local = Some(local);
            emission.signature.extra_inputs.push(extra.clone());
        }
    }
    let output = &mut emission.signature.output;
    output.binding = 2;
    output.element_ty = MirType::semantic(f32);
    output.element_count = if runtime { 0 } else { out_count };
    output.source_local = Some(MirLocalId(2));
    let mut elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    if scaled {
        elems.insert(0, ScalarType::I8);
        elems.insert(3, ScalarType::F32);
        if bias {
            elems.insert(4, ScalarType::F32);
        }
    }
    (emission, CollectionKernelPlan::TiledMatMul(plan), elems)
}

fn assert_scaled_bindings(
    operands: &crate::product_recipe::ProductOperands,
    orientation: ScaledOrientation,
    bias: bool,
    expected_group_width: &GroupWidth,
) {
    let scaled = operands.scaled.as_ref().expect("the scaled bindings");
    let (weights_side, layout) = match orientation {
        ScaledOrientation::Left | ScaledOrientation::TransposedLeft => {
            (operands.left, RightLayout::RowMajor)
        }
        ScaledOrientation::TransposedRight => (operands.right, RightLayout::OutIn),
        ScaledOrientation::UntransposedRight => (operands.right, RightLayout::RowMajor),
    };
    let peer = if matches!(
        orientation,
        ScaledOrientation::Left | ScaledOrientation::TransposedLeft
    ) {
        operands.right
    } else {
        operands.left
    };
    assert_eq!(weights_side, 0, "the physical weight buffer");
    assert_eq!(peer, 1, "the ordinary peer");
    assert_eq!(operands.output, 2);
    assert_eq!(operands.layout, layout);
    assert!(!operands.left_widened && !operands.right_widened);
    assert_eq!(scaled.scales, 3);
    assert_eq!(scaled.biases, bias.then_some(4));
    assert_eq!(scaled.orientation, orientation);
    assert_eq!(scaled.groups, 2);
    assert_eq!(&scaled.group_width, expected_group_width);
}

fn read_f32s(buffer: &Buffer) -> Vec<f32> {
    buffer
        .bytes()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Structural check: a fused scaled contraction lowers to a single stage with
/// no separate dequantization kernel and no `[N, K]` float temporary buffer.
fn assert_fused_single_stage(program: &Program, scale_name: &str, bias_name: Option<&str>) {
    assert_eq!(
        program.stages.len(),
        1,
        "scaled contraction must fuse into one stage without a separate dequantization pass"
    );
    let kernel = program.stages[0]
        .kernel()
        .expect("fused scaled contraction stage must hold a KIR kernel");
    let has_buffer = |target_name: &str| {
        kernel
            .params
            .iter()
            .any(|p| matches!(p, radix_kir::Param::Buffer { name, .. } if name == target_name))
    };
    assert!(
        has_buffer(scale_name),
        "fused kernel must bind scale buffer {scale_name}"
    );
    if let Some(bias_name) = bias_name {
        assert!(
            has_buffer(bias_name),
            "fused kernel must bind bias buffer {bias_name}"
        );
    }
    assert!(
        !kernel.params.iter().any(|p| {
            matches!(p, radix_kir::Param::Buffer { name, .. } if name.contains("dequant"))
        }),
        "fused kernel must not bind a separate dequantized buffer"
    );
}

#[allow(clippy::too_many_arguments)]
fn reference_scaled_matmul(
    orientation: ScaledOrientation,
    m: usize,
    k: usize,
    n: usize,
    groups: usize,
    weights_f32: &[f32],
    scales: &[f32],
    biases: Option<&[f32]>,
    peer: &[f32],
) -> Vec<f32> {
    let (_n_w, k_w) = match orientation {
        ScaledOrientation::Left => (m, k),
        ScaledOrientation::TransposedRight => (n, k),
        ScaledOrientation::TransposedLeft => (k, m),
        ScaledOrientation::UntransposedRight => (k, n),
    };
    let gw = k_w / groups;
    let dequant = |nw: usize, kw: usize| -> f32 {
        let g = kw / gw;
        let v = weights_f32[nw * k_w + kw] * scales[nw * groups + g];
        match biases {
            Some(b) => v + b[nw * groups + g],
            None => v,
        }
    };
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let (a, b) = match orientation {
                    ScaledOrientation::Left => (dequant(r, kk), peer[kk * n + c]),
                    ScaledOrientation::TransposedLeft => (dequant(kk, r), peer[kk * n + c]),
                    ScaledOrientation::TransposedRight => (peer[r * k + kk], dequant(c, kk)),
                    ScaledOrientation::UntransposedRight => (peer[r * k + kk], dequant(kk, c)),
                };
                acc += a * b;
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= 1e-4,
            "{label}: element {i} mismatch: got {a}, expected {e}"
        );
    }
}

#[test]
fn scaled_contraction_product_lowers_all_orientations_and_matches_reference() {
    for (orientation, (m_dim, k_dim, n_dim)) in [
        (ScaledOrientation::Left, (4, 8, 3)),
        (ScaledOrientation::TransposedRight, (4, 8, 4)),
        (ScaledOrientation::TransposedLeft, (8, 4, 3)),
        (ScaledOrientation::UntransposedRight, (3, 4, 8)),
    ] {
        for bias in [false, true] {
            let (body, plan, elems) = recipe_fixture_oriented(
                MatMulDims::Literal {
                    m: m_dim,
                    k: k_dim,
                    n: n_dim,
                },
                false,
                true,
                Some(orientation),
                bias,
                false,
            );
            let operands = product_operands(&body, &plan).unwrap();
            assert_scaled_bindings(&operands, orientation, bias, &GroupWidth::Literal(4));
            let spec = product_spec(
                "scaled_gemm",
                &plan,
                operands,
                None,
                &elems,
                Determinism::Deterministic,
            )
            .expect("product_spec lowers scaled contraction");
            let programs = build_classes(&spec, &Target::cranelift(), KernelTier::Default)
                .expect("build_classes lowers scaled contraction");
            assert_eq!(programs.len(), 1);
            assert_fused_single_stage(&programs[0], "b3", bias.then_some("b4"));

            let m = usize::try_from(spec.m.literal().unwrap().unwrap()).unwrap();
            let k = usize::try_from(spec.k.literal().unwrap().unwrap()).unwrap();
            let n = usize::try_from(spec.n.literal().unwrap().unwrap()).unwrap();
            let weights_i8: Vec<i8> = (0..32).map(|i| ((i % 9) as i8) - 4).collect();
            let weights_f32: Vec<f32> = weights_i8.iter().map(|&v| f32::from(v)).collect();
            let scales: Vec<f32> = (0..8).map(|i| 0.25 * ((i % 4 + 1) as f32)).collect();
            let biases: Vec<f32> = (0..8).map(|i| -0.5 + 0.25 * (i as f32)).collect();
            let peer: Vec<f32> =
                (0..k * if matches!(orientation, ScaledOrientation::TransposedRight) {
                    m
                } else {
                    n
                })
                    .map(|i| 0.5 * ((i % 5) as f32 - 2.0))
                    .collect();

            let (left_buf, right_buf) = match orientation {
                ScaledOrientation::Left | ScaledOrientation::TransposedLeft => (
                    Buffer::from_bytes(
                        ScalarType::I8,
                        weights_i8.iter().map(|&v| v as u8).collect(),
                    ),
                    Buffer::from_f32(&peer),
                ),
                ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => (
                    Buffer::from_f32(&peer),
                    Buffer::from_bytes(
                        ScalarType::I8,
                        weights_i8.iter().map(|&v| v as u8).collect(),
                    ),
                ),
            };
            let mut memory = Memory::new()
                .with_buffer(&spec.left.0, left_buf)
                .with_buffer(&spec.right.0, right_buf)
                .with_buffer(&spec.output.0, Buffer::zeroed(ScalarType::F32, m * n))
                .with_buffer("b3", Buffer::from_f32(&scales));
            if bias {
                memory = memory.with_buffer("b4", Buffer::from_f32(&biases));
            }
            let exec = run(&programs[0], &mut memory).expect("oracle runs scaled product");
            assert!(
                exec.fault.is_none(),
                "{orientation:?} bias={bias}: {:?}",
                exec.fault
            );
            let expected = reference_scaled_matmul(
                orientation,
                m,
                k,
                n,
                2,
                &weights_f32,
                &scales,
                bias.then_some(biases.as_slice()),
                &peer,
            );
            assert_close(
                &read_f32s(memory.buffer(&spec.output.0).unwrap()),
                &expected,
                &format!("{orientation:?} bias={bias}"),
            );
        }
    }
}

#[test]
fn scaled_contraction_product_preserves_quotient_evidence_and_lowers_runtime_gemv() {
    let (body, plan, elems) = recipe_fixture_oriented(
        MatMulDims::Runtime {
            class: crate::kernel_plan::MatMulClass::Tiled,
        },
        true,
        true,
        Some(ScaledOrientation::Left),
        true,
        true,
    );
    let operands = product_operands(&body, &plan).unwrap();
    let scaled = operands.scaled.as_ref().unwrap();
    assert!(
        matches!(
            &scaled.group_width,
            GroupWidth::Quotient(term) if term.coefficient == 1 && term.factors.len() == 1
        ),
        "GroupWidth::Quotient must preserve its CountTerm proof, got {:?}",
        scaled.group_width
    );
    let spec = product_spec(
        "runtime_gemv",
        &plan,
        operands,
        Some(OperandRanks { left: 2, right: 1 }),
        &elems,
        Determinism::Deterministic,
    )
    .expect("product_spec lowers runtime scaled GEMV");
    let programs = build_classes(&spec, &Target::cranelift(), KernelTier::Default)
        .expect("build_classes lowers runtime scaled GEMV");
    assert_eq!(programs.len(), 1);
    assert_fused_single_stage(&programs[0], "b3", Some("b4"));

    let weights_i8: Vec<i8> = (0..32).map(|i| (i as i8) - 16).collect();
    let weights_f32: Vec<f32> = weights_i8.iter().map(|&v| f32::from(v)).collect();
    let scales: Vec<f32> = (0..8).map(|i| 0.5 + 0.1 * (i as f32)).collect();
    let biases: Vec<f32> = (0..8).map(|i| -0.25 * (i as f32)).collect();
    let peer: Vec<f32> = (0..8).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::I8,
                weights_i8.iter().map(|&v| v as u8).collect(),
            ),
        )
        .with_buffer("b1", Buffer::from_f32(&peer))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4))
        .with_buffer("b3", Buffer::from_f32(&scales))
        .with_buffer("b4", Buffer::from_f32(&biases))
        .with_extent("b0", 0, 4)
        .with_extent("b0", 1, 8);
    let exec = run(&programs[0], &mut memory).expect("oracle runs runtime scaled GEMV");
    assert!(exec.fault.is_none(), "{:?}", exec.fault);
    let expected = reference_scaled_matmul(
        ScaledOrientation::Left,
        4,
        8,
        1,
        2,
        &weights_f32,
        &scales,
        Some(&biases),
        &peer,
    );
    assert_close(
        &read_f32s(memory.buffer("b2").unwrap()),
        &expected,
        "runtime_gemv",
    );
}

#[test]
fn scaled_contraction_product_lowers_runtime_gemm_with_quotient_evidence() {
    // Runtime-shaped rank-two GEMM: `M` and `K` are size parameters, so
    // divisibility rests on the dominating `K == G * GW` fact alone.
    for bias in [false, true] {
        let (body, plan, elems) = recipe_fixture_oriented(
            MatMulDims::Runtime {
                class: crate::kernel_plan::MatMulClass::Tiled,
            },
            false,
            true,
            Some(ScaledOrientation::Left),
            bias,
            true,
        );
        let operands = product_operands(&body, &plan).unwrap();
        assert_eq!((operands.left, operands.right, operands.output), (0, 1, 2));
        assert_eq!(operands.layout, RightLayout::RowMajor);
        let scaled = operands.scaled.as_ref().unwrap();
        assert_eq!((scaled.scales, scaled.biases), (3, bias.then_some(4)));
        assert_eq!(
            (scaled.orientation, scaled.groups),
            (ScaledOrientation::Left, 2)
        );
        assert!(
            matches!(&scaled.group_width, GroupWidth::Quotient(term) if term.coefficient == 1 && term.factors.len() == 1),
            "runtime K must carry its quotient proof, got {:?}",
            scaled.group_width
        );
        let spec = product_spec(
            "runtime_scaled_gemm",
            &plan,
            operands,
            Some(OperandRanks { left: 2, right: 2 }),
            &elems,
            Determinism::Deterministic,
        )
        .expect("product_spec lowers runtime scaled GEMM");
        assert_eq!(spec.m, Size::extent("b0", 0));
        assert_eq!(spec.k, Size::extent("b0", 1));
        let programs = build_classes(&spec, &Target::cranelift(), KernelTier::Default)
            .expect("build_classes lowers runtime scaled GEMM");
        assert_eq!(programs.len(), 1);
        assert_fused_single_stage(&programs[0], "b3", bias.then_some("b4"));

        let (m, k, n) = (4usize, 8usize, 3usize);
        let weights_i8: Vec<i8> = (0..m * k).map(|i| ((i * 5 % 7) as i8) - 3).collect();
        let weights_f32: Vec<f32> = weights_i8.iter().map(|&v| f32::from(v)).collect();
        let scales: Vec<f32> = (0..m * 2).map(|i| 0.75 - 0.125 * (i as f32)).collect();
        let biases: Vec<f32> = (0..m * 2).map(|i| 0.2 * (i as f32) - 0.4).collect();
        let peer: Vec<f32> = (0..k * n).map(|i| 0.3 * ((i % 4) as f32) - 0.45).collect();
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(
                    ScalarType::I8,
                    weights_i8.iter().map(|&v| v as u8).collect(),
                ),
            )
            .with_buffer("b1", Buffer::from_f32(&peer))
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, m * n))
            .with_buffer("b3", Buffer::from_f32(&scales))
            .with_extent("b0", 0, m as u64)
            .with_extent("b0", 1, k as u64)
            .with_extent("b1", 0, k as u64)
            .with_extent("b1", 1, n as u64)
            .with_extent("b2", 0, m as u64)
            .with_extent("b2", 1, n as u64)
            .with_extent("b3", 0, m as u64)
            .with_extent("b3", 1, 2);
        if bias {
            memory = memory
                .with_buffer("b4", Buffer::from_f32(&biases))
                .with_extent("b4", 0, m as u64)
                .with_extent("b4", 1, 2);
        }
        let exec = run(&programs[0], &mut memory).expect("oracle runs runtime scaled GEMM");
        assert!(exec.fault.is_none(), "bias={bias}: {:?}", exec.fault);
        let expected = reference_scaled_matmul(
            ScaledOrientation::Left,
            m,
            k,
            n,
            2,
            &weights_f32,
            &scales,
            bias.then_some(biases.as_slice()),
            &peer,
        );
        assert_close(
            &read_f32s(memory.buffer("b2").unwrap()),
            &expected,
            &format!("runtime_gemm bias={bias}"),
        );
    }
}

#[test]
fn scaled_contraction_gemv_lowers_and_preserves_ordinary_gemv() {
    for (scaled, bias) in [(false, false), (true, false), (true, true)] {
        let (body, plan, elems) = recipe_fixture_oriented(
            MatMulDims::Literal { m: 4, k: 8, n: 1 },
            true,
            scaled,
            scaled.then_some(ScaledOrientation::Left),
            bias,
            false,
        );
        let operands = gemv_operands(&body, &plan).expect("gemv_operands admits");
        let spec = gemv_spec(
            "gemv",
            &plan,
            Some(operands),
            &elems,
            Determinism::Deterministic,
        )
        .expect("gemv_spec lowers");
        assert_eq!(spec.width, Size::lit(8));
        if scaled {
            let program = crate::gemv::build(&spec, &Target::cranelift(), KernelTier::Default)
                .expect("gemv::build lowers scaled GEMV");
            assert_fused_single_stage(&program, "b3", bias.then_some("b4"));
            let weights_i8: Vec<i8> = (0..32).map(|i| ((i * 3) % 11) as i8 - 5).collect();
            let weights_f32: Vec<f32> = weights_i8.iter().map(|&v| f32::from(v)).collect();
            let scales: Vec<f32> = (0..8).map(|i| 0.25 * ((i % 3 + 1) as f32)).collect();
            let biases: Vec<f32> = (0..8).map(|i| 0.1 * (i as f32) - 0.3).collect();
            let peer: Vec<f32> = (0..8).map(|i| 0.5 - 0.125 * (i as f32)).collect();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(
                        ScalarType::I8,
                        weights_i8.iter().map(|&v| v as u8).collect(),
                    ),
                )
                .with_buffer("b1", Buffer::from_f32(&peer))
                .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4))
                .with_buffer("b3", Buffer::from_f32(&scales));
            if bias {
                memory = memory.with_buffer("b4", Buffer::from_f32(&biases));
            }
            let exec = run(&program, &mut memory).expect("oracle runs literal scaled GEMV");
            assert!(exec.fault.is_none(), "{:?}", exec.fault);
            let expected = reference_scaled_matmul(
                ScaledOrientation::Left,
                4,
                8,
                1,
                2,
                &weights_f32,
                &scales,
                bias.then_some(biases.as_slice()),
                &peer,
            );
            assert_close(
                &read_f32s(memory.buffer("b2").unwrap()),
                &expected,
                &format!("literal_gemv bias={bias}"),
            );
        }
    }
}

#[test]
fn scaled_contraction_tiled_guarded_tails_and_weight_types_match_reference() {
    // Non-tile-multiple extents `(M=5, K=10, N=3)` on Metal's 32x32 tile
    // exercise guarded tails so bias is never applied to padding, across
    // signed (`i8`), unsigned (`u8`), and narrow-float (`bf16`) weights.
    let m = 5usize;
    let k = 10usize;
    let n = 3usize;
    let groups = 2usize;

    let peer: Vec<f32> = (0..k * n).map(|i| 0.25 * ((i % 7) as f32 - 3.0)).collect();
    let scales: Vec<f32> = (0..m * groups).map(|i| 0.5 + 0.125 * (i as f32)).collect();
    let biases: Vec<f32> = (0..m * groups).map(|i| 1.0 - 0.2 * (i as f32)).collect();

    for weight_elem in [ScalarType::I8, ScalarType::U8, ScalarType::Bf16] {
        let (weights_buf, weights_f32): (Buffer, Vec<f32>) = match weight_elem {
            ScalarType::I8 => {
                let raw: Vec<i8> = (0..m * k).map(|i| ((i % 13) as i8) - 6).collect();
                let f32s = raw.iter().map(|&v| f32::from(v)).collect();
                (
                    Buffer::from_bytes(ScalarType::I8, raw.iter().map(|&v| v as u8).collect()),
                    f32s,
                )
            }
            ScalarType::U8 => {
                let raw: Vec<u8> = (0..m * k).map(|i| (i % 15) as u8).collect();
                let f32s = raw.iter().map(|&v| f32::from(v)).collect();
                (Buffer::from_bytes(ScalarType::U8, raw), f32s)
            }
            ScalarType::Bf16 => {
                let f32s: Vec<f32> = (0..m * k).map(|i| ((i % 9) as f32 - 4.0) * 0.5).collect();
                let bytes: Vec<u8> = f32s
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                (Buffer::from_bytes(ScalarType::Bf16, bytes), f32s)
            }
            _ => unreachable!(),
        };
        let spec = ProductSpec {
            name: "scaled_tile_tail".into(),
            left: ("w".into(), weight_elem),
            right: ("p".into(), ScalarType::F32),
            output: ("o".into(), ScalarType::F32),
            m: Size::lit(m as u64),
            k: Size::lit(k as u64),
            n: Size::lit(n as u64),
            batch: Size::lit(1),
            left_batch: Size::lit(1),
            right_batch: Size::lit(1),
            layout: RightLayout::RowMajor,
            determinism: Determinism::Deterministic,
            gemm_extents: None,
            scaled: Some(crate::product::ScaledProduct {
                orientation: ScaledOrientation::Left,
                scales: ("s".into(), ScalarType::F32),
                biases: Some(("b".into(), ScalarType::F32)),
                groups: groups as u64,
                group_width: Some((k / groups) as u64),
            }),
            bias: None,
        };
        let programs = build_classes(&spec, &Target::metal(), KernelTier::Default)
            .expect("Metal tile lowers scaled contraction with guarded tails");
        assert_eq!(programs.len(), 1);
        assert_fused_single_stage(&programs[0], "s", Some("b"));

        let mut memory = Memory::new()
            .with_buffer("w", weights_buf)
            .with_buffer("p", Buffer::from_f32(&peer))
            .with_buffer("o", Buffer::zeroed(ScalarType::F32, m * n))
            .with_buffer("s", Buffer::from_f32(&scales))
            .with_buffer("b", Buffer::from_f32(&biases));
        let exec = run(&programs[0], &mut memory).expect("oracle runs Metal tile");
        assert!(exec.fault.is_none(), "{weight_elem:?}: {:?}", exec.fault);
        let expected = reference_scaled_matmul(
            ScaledOrientation::Left,
            m,
            k,
            n,
            groups,
            &weights_f32,
            &scales,
            Some(&biases),
            &peer,
        );
        assert_close(
            &read_f32s(memory.buffer("o").unwrap()),
            &expected,
            &format!("metal_tile_{weight_elem:?}"),
        );
    }
}
