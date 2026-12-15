//! Tests for the S3-A6 independent reference executor.
//!
//! Two things are proven here:
//!
//! 1. **Independence** — the reference module's source never re-enters the
//!    production bridge (`to_mir_program`, `to_mir_bridge`, the MIR plan
//!    surface). The gate is structural (defect-audit P0-1): the reference
//!    lives in `radix-air-nodes`, whose dependency set cannot name
//!    `radix-mir`, so re-entering the bridge is a compile error there. The
//!    former source-scan guard (`reference_never_reenters_to_mir_program`)
//!    was deleted with that extraction.
//! 2. **Correctness of the reference** — for the S3-B1 Mul+Mean companion it
//!    re-derives the expected kernel sequence and numeric gradients that
//!    match the pinned analytic values within the numeric-policy v1.0.0
//!    gradient row.

use crate::test_support::{
    dummy_def_id, make_simple_loss_primal, mul_mean_analytic_gradients, mul_mean_inputs,
    setup_mul_mean_types,
};
use crate::{
    AirNameAllocator, AirProgram,
    independent_reference::{
        ExpectedCollectionOp, KernelUnitShape, OriginFunctionKind, derive_expected_kernel_sequence,
        reference_gradients_f32,
    },
    reverse_ad::transform_reverse_ad,
};
use handroll::FxHashMap;
use radix_lexer::Symbol;
use radix_types::TypeTable;

/// The S3-B1 fixture element count.
const N: usize = 1000;

/// Build the S3-B1 Mul+Mean primal + generated companion AIR pair.
fn build_mul_mean_program() -> (AirProgram, TypeTable) {
    let (types, tensor_ty, scalar_ty) = setup_mul_mean_types(N as u64);
    let primal = make_simple_loss_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        dummy_def_id(),
        Symbol(7),
        &FxHashMap::default(),
    )
    .expect("companion generation for the Mul+Mean fixture");
    let program = AirProgram {
        functions: vec![primal, companion],
    };
    (program, types)
}

/// The reference re-derives the expected kernel sequence for the S3-B1
/// Mul+Mean workload from the AIR bodies alone: forward Mul + Mean kernels,
/// then the companion's replay Mul + Mean, its fill/broadcast kernel, and
/// the two elementwise gradient-accumulation kernels, with a 2-slot result
/// tuple contract.
#[test]
fn reference_reproduces_expected_kernel_sequence_for_mul_mean() {
    let (program, types) = build_mul_mean_program();
    let companion = &program.functions[1];
    let sequence = derive_expected_kernel_sequence(&program.functions[0], companion, &types);

    let forward_labels: Vec<&str> = sequence
        .forward_units
        .iter()
        .map(|unit| unit.op.label())
        .collect();
    assert_eq!(
        forward_labels,
        ["TensorMul", "TensorMean"],
        "forward kernel sequence must be elementwise mul then mean reduction"
    );
    assert_eq!(
        sequence.forward_units[0].op.shape(),
        KernelUnitShape::Elementwise,
        "forward mul unit is elementwise"
    );
    assert_eq!(
        sequence.forward_units[1].op.shape(),
        KernelUnitShape::Reduction,
        "forward mean unit is a reduction"
    );

    let companion_labels: Vec<&str> = sequence
        .companion_units
        .iter()
        .map(|unit| unit.op.label())
        .collect();
    assert_eq!(
        companion_labels,
        [
            "TensorMul",
            "TensorMean",
            "TensorFill",
            "TensorMul",
            "TensorMul"
        ],
        "companion kernel sequence: replay mul, replay mean, fill, grad_x accumulation, grad_w accumulation"
    );
    let shapes: Vec<KernelUnitShape> = sequence
        .companion_units
        .iter()
        .map(|unit| unit.op.shape())
        .collect();
    assert_eq!(
        shapes,
        [
            KernelUnitShape::Elementwise,
            KernelUnitShape::Reduction,
            KernelUnitShape::Fill,
            KernelUnitShape::Elementwise,
            KernelUnitShape::Elementwise,
        ]
    );
    assert_eq!(
        sequence.result_tuple_slots, 2,
        "the companion result tuple binds exactly the two gradient output slots"
    );

    // Every unit records its AIR origin binding so the device kernel
    // derivation can be traced end-to-end.
    for unit in sequence.all_units() {
        assert_eq!(unit.element_count, N);
    }
    assert_eq!(sequence.forward_units[0].origin, OriginFunctionKind::Primal);
    assert_eq!(
        sequence.companion_units[0].origin,
        OriginFunctionKind::Companion
    );
    assert_eq!(
        sequence.forward_units[0].op,
        ExpectedCollectionOp::TensorMul
    );

    // The fill's origin binding in the companion body is binding 4, and the
    // two gradient accumulations are bindings 5 and 6 (the tuple at 7).
    assert_eq!(sequence.companion_units[2].binding_index, 4);
    assert_eq!(sequence.companion_units[3].binding_index, 5);
    assert_eq!(sequence.companion_units[4].binding_index, 6);
}

/// The reference's f32 gradients match the pinned analytic gradients under
/// the numeric-policy v1.0.0 gradient row (`atol = rtol = 1e-4`), all
/// finite, with non-zero recorded deltas (the floor is exercised — the S3-B1
/// inputs are non-half-integer by construction).
#[test]
fn reference_gradients_match_analytic_within_policy() {
    let (program, _types) = build_mul_mean_program();
    let companion = &program.functions[1];
    let (x, w) = mul_mean_inputs(N);
    let reference = reference_gradients_f32(companion, &[x, w], 1.0, N, None)
        .expect("reference interpretation");

    assert_eq!(reference.len(), 2, "two gradient slots (grad_x, grad_w)");
    let (analytic_grad_x, analytic_grad_w) = mul_mean_analytic_gradients(N);

    let atol = 1e-4_f64;
    let rtol = 1e-4_f64;
    let mut worst_delta = 0.0_f64;
    let mut over_bound = 0_usize;
    let mut non_zero_deltas = 0_usize;

    let mut check = |observed: &[f32], expected: &[f64], slot: &str| {
        for (i, (&obs, &exp)) in observed.iter().zip(expected.iter()).enumerate() {
            assert!(obs.is_finite(), "{slot}[{i}] observed {obs} is not finite");
            assert!(exp.is_finite(), "{slot}[{i}] reference {exp} is not finite");
            let delta = f64::from(obs) - exp;
            let bound = atol + rtol * exp.abs();
            if delta.abs() > worst_delta {
                worst_delta = delta.abs();
            }
            if delta.abs() > bound {
                over_bound += 1;
            }
            if delta != 0.0 {
                non_zero_deltas += 1;
            }
            assert!(
                delta.abs() <= bound,
                "{slot}[{i}]: observed {obs} vs reference {exp} (delta {delta} > bound {bound})"
            );
        }
    };

    check(&reference[0], &analytic_grad_x, "grad_x");
    check(&reference[1], &analytic_grad_w, "grad_w");

    assert!(
        over_bound == 0 && non_zero_deltas > 0,
        "the numeric floor must be exercised: {non_zero_deltas} non-zero deltas, \
         {over_bound} over the gradient row bound; worst delta {worst_delta:e}"
    );
    assert!(
        worst_delta < 1e-5,
        "expected f32-vs-f64 deltas far inside the 1e-4 floor, got worst {worst_delta:e}"
    );
}
