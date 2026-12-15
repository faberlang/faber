//! Serial folds, JIT-compiled through the Cranelift printer and run against
//! `radix-kir-oracle` in its exact mode: the defined order's bits.

#![allow(
    clippy::cast_precision_loss,
    reason = "test data over small, known element counts"
)]

use super::compile_lane_stage;
use super::lane_tests::{assert_matches_oracle, f32_buffer, one_stage};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{add, lit_f32, lit_f64, mul, thread_x};
use radix_kir::param::Access;
use radix_kir::{FoldOp, FoldOrder, FoldScope, Launch, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory};

/// Two lanes, each folding all `count` elements of `x` and storing the result
/// (plus its lane, so the lanes' stores differ) into `out`.
fn fold_program(op: FoldOp, ty: ScalarType, count: Size, order: FoldOrder) -> radix_kir::Program {
    let mut k = KernelBuilder::new("fold");
    k.lane_domain();
    let x = k.buffer("x", ty, Access::Read);
    let out = k.buffer("out", ty, Access::Write);
    let lane = thread_x();
    if let Size::Extent { axis, .. } = &count {
        k.extent(&x, *axis);
    }
    let total = k.fold(op, ty, FoldScope::Serial, order, count, |i| x.load(i));
    let zero = if ty == ScalarType::F64 {
        lit_f64(0.0)
    } else {
        lit_f32(0.0)
    };
    // The result is a value: use it in arithmetic before the store.
    let shifted = add(
        total,
        mul(zero, radix_kir::build::expr::convert(lane.clone(), ty)),
    );
    k.store(out.at(lane), shifted);
    one_stage(k.finish(), Launch::linear(Size::lit(2), Size::lit(1)))
}

fn f64_buffer(values: &[f64]) -> Buffer {
    Buffer::from_bytes(
        ScalarType::F64,
        values.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

/// Values whose sum depends on the order they meet: mixed magnitudes and
/// signs.
fn rough(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let big = if i % 5 == 0 { 1.0e6 } else { 1.0 };
            ((i as f32) * 0.37 - 7.3) * big + 1.0e-3
        })
        .collect()
}

fn memory_f32(values: &[f32]) -> Memory {
    Memory::new()
        .with_buffer("x", f32_buffer(values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2))
}

#[test]
fn a_serial_sum_matches_the_defined_order_across_partial_boundaries() {
    for n in [1usize, 2, 5, 127, 128, 129, 300, 1000] {
        let program = fold_program(
            FoldOp::Sum,
            ScalarType::F32,
            Size::lit(n as u64),
            FoldOrder::defined(128),
        );
        assert_matches_oracle(&program, &memory_f32(&rough(n)), &[(0, 2)]);
    }
}

#[test]
fn a_serial_sum_over_a_run_time_extent_and_no_elements() {
    let program = fold_program(
        FoldOp::Sum,
        ScalarType::F32,
        Size::extent("x", 0),
        FoldOrder::defined(128),
    );
    for n in [0usize, 7, 260] {
        let memory = memory_f32(&rough(n)).with_extent("x", 0, n as u64);
        assert_matches_oracle(&program, &memory, &[(0, 1), (1, 2)]);
    }
}

#[test]
fn fewer_and_more_partials_change_the_order_exactly_as_defined() {
    for partials in [1u32, 2, 8, 64, 256] {
        let program = fold_program(
            FoldOp::Sum,
            ScalarType::F32,
            Size::lit(500),
            FoldOrder::defined(partials),
        );
        assert_matches_oracle(&program, &memory_f32(&rough(500)), &[(0, 2)]);
    }
}

#[test]
fn a_serial_f64_product_matches_the_defined_order() {
    let values: Vec<f64> = (0..200).map(|i| 1.0 + f64::from(i % 7) * 0.0123).collect();
    let program = fold_program(
        FoldOp::Product,
        ScalarType::F64,
        Size::lit(200),
        FoldOrder::defined(128),
    );
    let memory = Memory::new()
        .with_buffer("x", f64_buffer(&values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F64, 2));
    assert_matches_oracle(&program, &memory, &[(0, 2)]);
}

#[test]
fn a_serial_extremum_follows_the_ordered_combine_law() {
    let nan = f32::NAN;
    let cases: [&[f32]; 7] = [
        &[3.0, -1.0, 9.5, 9.5, 2.0],
        &[nan, 1.0, 2.0],
        &[1.0, nan, -4.0],
        &[nan, nan, nan],
        &[-0.0, 0.0, -0.0],
        &[0.0, -0.0, 0.0],
        &[f32::NEG_INFINITY, f32::INFINITY, 0.0],
    ];
    for op in [FoldOp::Max, FoldOp::Min] {
        for values in cases {
            let program = fold_program(
                op,
                ScalarType::F32,
                Size::lit(values.len() as u64),
                FoldOrder::defined(128),
            );
            assert_matches_oracle(&program, &memory_f32(values), &[(0, 2)]);
        }
    }
}

#[test]
fn a_serial_f64_extremum_over_many_elements() {
    let values: Vec<f64> = (0..400).map(|i| f64::from((i * 37) % 101) - 50.0).collect();
    for op in [FoldOp::Max, FoldOp::Min] {
        let program = fold_program(op, ScalarType::F64, Size::lit(400), FoldOrder::defined(128));
        let memory = Memory::new()
            .with_buffer("x", f64_buffer(&values))
            .with_buffer("out", Buffer::zeroed(ScalarType::F64, 2));
        assert_matches_oracle(&program, &memory, &[(0, 2)]);
    }
}

fn refusal(program: &radix_kir::Program) -> String {
    match compile_lane_stage(program, &Target::cranelift(), 0) {
        Ok(_) => panic!("the printer admitted a fold it must refuse"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn what_a_serial_fold_does_not_cover_is_refused_by_name() {
    let mut k = KernelBuilder::new("wg");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let total = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Workgroup,
        FoldOrder::defined(4),
        Size::lit(4),
        |i| x.load(i),
    );
    k.store(out.at(thread_x()), total);
    let program = one_stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    assert!(
        refusal(&program).contains("workgroup"),
        "{}",
        refusal(&program)
    );
}

#[test]
fn serial_mean_fold_computes_sum_over_count() {
    let program = fold_program(
        FoldOp::Mean,
        ScalarType::F32,
        Size::lit(4),
        FoldOrder::defined(4),
    );
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2));
    let result = crate::kir::lane_tests::native(&program, &memory, &[(0, 2)]);
    assert_eq!(result.status[0], crate::abi::STATUS_OK);
    let got: Vec<f32> = result.buffers["out"]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![2.5, 2.5]);
}

#[test]
fn integer_and_hardware_ordered_folds_match_the_oracle() {
    use radix_kir::build::expr::lit_u32;
    // Hardware-ordered (FoldOrder::Target) f32 sum matches the oracle.
    let hardware = fold_program(
        FoldOp::Sum,
        ScalarType::F32,
        Size::lit(8),
        FoldOrder::Target,
    );
    let fvals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&fvals))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2));
    assert_matches_oracle(&hardware, &memory, &[(0, 2)]);

    // Integer Sum, Product, Max, Min, ArgMax, ArgMin match the oracle bit for bit.
    let ivals: Vec<i32> = vec![-3, 5, 2, 5, -1, 4, -3, 0, 1, -2, 7, 7, 3, -4, 2, 1];
    for op in [FoldOp::Sum, FoldOp::Product, FoldOp::Max, FoldOp::Min] {
        let mut k = KernelBuilder::new("ifold");
        let x = k.buffer("x", ScalarType::I32, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let lane = k.bind(thread_x());
        let base = k.bind(mul(lane.clone(), lit_u32(8)));
        let total = k.fold(
            op,
            ScalarType::I64,
            FoldScope::Serial,
            FoldOrder::defined(4),
            Size::lit(8),
            |i| x.load(add(base.clone(), i)),
        );
        k.store(out.at(lane), total);
        let program = one_stage(k.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
        let memory = Memory::new()
            .with_buffer("x", Buffer::from_i32(&ivals))
            .with_buffer("out", Buffer::zeroed(ScalarType::I64, 2));
        assert_matches_oracle(&program, &memory, &[(0, 2)]);
    }
    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        let mut k = KernelBuilder::new("iarg");
        let x = k.buffer("x", ScalarType::I32, Access::Read);
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let lane = k.bind(thread_x());
        let base = k.bind(mul(lane.clone(), lit_u32(8)));
        let idx = k.fold(
            op,
            ScalarType::U32,
            FoldScope::Serial,
            FoldOrder::defined(4),
            Size::lit(8),
            |i| x.load(add(base.clone(), i)),
        );
        k.store(out.at(lane), idx);
        let program = one_stage(k.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
        let memory = Memory::new()
            .with_buffer("x", Buffer::from_i32(&ivals))
            .with_buffer("out", Buffer::zeroed(ScalarType::U32, 2));
        assert_matches_oracle(&program, &memory, &[(0, 2)]);
    }
}

#[test]
fn serial_boolean_folds_use_empty_identities_and_combine_values() {
    for (op, values, expected) in [
        (FoldOp::All, vec![], 1),
        (FoldOp::Any, vec![], 0),
        (FoldOp::All, vec![1, 1, 0, 1], 0),
        (FoldOp::All, vec![1, 1, 1], 1),
        (FoldOp::Any, vec![0, 0, 1, 0], 1),
        (FoldOp::Any, vec![0, 0, 0], 0),
    ] {
        let mut k = KernelBuilder::new("bool_fold");
        k.lane_domain();
        let x = k.buffer("x", ScalarType::Bool, Access::Read);
        let out = k.buffer("out", ScalarType::Bool, Access::Write);
        let total = k.fold(
            op,
            ScalarType::Bool,
            FoldScope::Serial,
            FoldOrder::defined(4),
            Size::lit(values.len() as u64),
            |i| x.load(i),
        );
        k.store(out.at(thread_x()), total);
        let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let memory = Memory::new()
            .with_buffer("x", Buffer::from_bytes(ScalarType::Bool, values))
            .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
        let result = crate::kir::lane_tests::native(&program, &memory, &[(0, 1)]);
        assert_eq!(result.status[0], crate::abi::STATUS_OK);
        assert_eq!(result.buffers["out"], vec![expected]);
    }
}

#[test]
fn serial_boolean_folds_short_circuit_before_reaching_out_of_bounds_tail() {
    // Domain has length 4, but buffer `x` only has 2 elements: element 1 is decisive
    // (`0` for All, `1` for Any). Without short-circuiting, index 2 would fault with
    // `STATUS_FATAL_BOUNDS`; short-circuiting exits cleanly at index 1 with `STATUS_OK`.
    for (op, values, expected) in [
        (FoldOp::All, vec![1u8, 0u8], 0u8),
        (FoldOp::Any, vec![0u8, 1u8], 1u8),
    ] {
        let mut k = KernelBuilder::new("bool_short_circuit");
        k.lane_domain();
        let x = k.buffer("x", ScalarType::Bool, Access::Read);
        let out = k.buffer("out", ScalarType::Bool, Access::Write);
        let verdict = k.fold(
            op,
            ScalarType::Bool,
            FoldScope::Serial,
            FoldOrder::Target,
            Size::lit(4),
            |i| x.load(i),
        );
        k.store(out.at(thread_x()), verdict);
        let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let memory = Memory::new()
            .with_buffer("x", Buffer::from_bytes(ScalarType::Bool, values))
            .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
        let result = crate::kir::lane_tests::native(&program, &memory, &[(0, 1)]);
        assert_eq!(
            result.status[0],
            crate::abi::STATUS_OK,
            "boolean {op:?} fold failed to short-circuit before out-of-bounds index"
        );
        assert_eq!(result.buffers["out"], vec![expected]);
    }
}

#[test]
fn shaped_compare_kir_executes_natively_on_cpu_for_all_ops_nan_empty_and_broadcasts() {
    use radix_kir::{Determinism, KernelTier};
    use radix_kir_lower::shaped_compare::{
        ShapedCompareBroadcast, ShapedCompareOp, ShapedCompareSpec, build,
    };
    use radix_kir_oracle::Value;

    let f64_buf = |values: &[f64]| {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Buffer::from_bytes(ScalarType::F64, bytes)
    };

    let all_ops = [
        ShapedCompareOp::Below,
        ShapedCompareOp::BelowEq,
        ShapedCompareOp::Above,
        ShapedCompareOp::AboveEq,
    ];

    // Same-shape f64: strict, equal, reversed, NaN, empty
    let pairs: &[(&[f64], &[f64], [u8; 4])] = &[
        (&[1.0, 2.0, 3.0], &[2.0, 3.0, 4.0], [1, 1, 0, 0]),
        (&[1.0, 2.0, 3.0], &[2.0, 2.0, 4.0], [0, 1, 0, 0]),
        (&[2.0, 2.0, 2.0], &[2.0, 2.0, 2.0], [0, 1, 0, 1]),
        (&[4.0, 3.0, 2.0], &[3.0, 2.0, 1.0], [0, 0, 1, 1]),
        (&[1.0, f64::NAN, 3.0], &[2.0, 3.0, 4.0], [0, 0, 0, 0]),
        (&[1.0, 2.0, 3.0], &[2.0, 3.0, f64::NAN], [0, 0, 0, 0]),
        (&[], &[], [1, 1, 1, 1]),
    ];

    for (op_idx, op) in all_ops.iter().enumerate() {
        for &(left, right, expected) in pairs {
            let spec = ShapedCompareSpec {
                name: format!("cpu_f64_{}", op.name()),
                op: *op,
                broadcast: ShapedCompareBroadcast::Shapes,
                elem: ScalarType::F64,
                count: Size::lit(left.len() as u64),
                left: "left".to_owned(),
                right: "right".to_owned(),
                output: "out".to_owned(),
                extents: Vec::new(),
                determinism: Determinism::Bounded,
            };
            let program = build(&spec, &Target::cranelift(), KernelTier::Default).expect("build");
            assert!(program.scratch.is_empty());
            let memory = Memory::new()
                .with_buffer("left", f64_buf(left))
                .with_buffer("right", f64_buf(right))
                .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
            let result = crate::kir::lane_tests::native(&program, &memory, &[(0, 1)]);
            assert_eq!(result.status[0], crate::abi::STATUS_OK);
            assert_eq!(
                result.buffers["out"],
                vec![expected[op_idx]],
                "Shapes op={op:?} left={left:?} right={right:?}"
            );
            assert_matches_oracle(&program, &memory, &[(0, 1)]);
        }

        // Both broadcast directions on f32: [1.0, 2.0] vs 0.0 and 0.0 vs [1.0, 2.0]
        let shape_scalar_spec = ShapedCompareSpec {
            name: format!("cpu_ss_{}", op.name()),
            op: *op,
            broadcast: ShapedCompareBroadcast::ShapeScalar,
            elem: ScalarType::F32,
            count: Size::lit(2),
            left: "left".to_owned(),
            right: "right".to_owned(),
            output: "out".to_owned(),
            extents: Vec::new(),
            determinism: Determinism::Bounded,
        };
        let prog_ss = build(
            &shape_scalar_spec,
            &Target::cranelift(),
            KernelTier::Default,
        )
        .expect("build ss");
        let mem_ss = Memory::new()
            .with_buffer("left", Buffer::from_f32(&[1.0, 2.0]))
            .with_scalar("right", Value::F32(0.0))
            .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
        assert_matches_oracle(&prog_ss, &mem_ss, &[(0, 1)]);

        let scalar_shape_spec = ShapedCompareSpec {
            name: format!("cpu_sc_{}", op.name()),
            op: *op,
            broadcast: ShapedCompareBroadcast::ScalarShape,
            elem: ScalarType::F32,
            count: Size::lit(2),
            left: "left".to_owned(),
            right: "right".to_owned(),
            output: "out".to_owned(),
            extents: Vec::new(),
            determinism: Determinism::Bounded,
        };
        let prog_sc = build(
            &scalar_shape_spec,
            &Target::cranelift(),
            KernelTier::Default,
        )
        .expect("build sc");
        let mem_sc = Memory::new()
            .with_scalar("left", Value::F32(0.0))
            .with_buffer("right", Buffer::from_f32(&[1.0, 2.0]))
            .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
        assert_matches_oracle(&prog_sc, &mem_sc, &[(0, 1)]);
        let res_ss = crate::kir::lane_tests::native(&prog_ss, &mem_ss, &[(0, 1)]);
        let res_sc = crate::kir::lane_tests::native(&prog_sc, &mem_sc, &[(0, 1)]);
        // [1, 2] > 0 is true while 0 > [1, 2] is false; [1, 2] < 0 is false while 0 < [1, 2] is true.
        let want_ss = u8::from(matches!(
            op,
            ShapedCompareOp::Above | ShapedCompareOp::AboveEq
        ));
        let want_sc = u8::from(matches!(
            op,
            ShapedCompareOp::Below | ShapedCompareOp::BelowEq
        ));
        assert_eq!(res_ss.buffers["out"], vec![want_ss]);
        assert_eq!(res_sc.buffers["out"], vec![want_sc]);
    }
}
