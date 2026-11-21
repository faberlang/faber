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
    assert_eq!(result.status[0], crate::kernel::abi::STATUS_OK);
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
