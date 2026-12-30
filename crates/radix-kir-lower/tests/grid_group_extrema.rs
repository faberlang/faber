//! Grouped extrema retain first NaN and signed-zero winners, including empty chunks.
#[path = "common/cpu_scan_extrema.rs"]
mod cpu_scan_extrema;

use radix_kir::build::expr::{lit_u64, rem};
use radix_kir::{Determinism, Expr, FoldOp, KernelTier, ScalarType, Target, VarId, validate};
use radix_kir_lower::grid_reduce::{ArgCoords, GridCombine, GridReduceSpec, OutIndex, build};
use radix_kir_lower::lane::ReduceValue;
use radix_kir_lower::scan::{KeyAxis, ScanGroup};
use radix_kir_oracle::{Buffer, Memory, run};

#[test]
fn grouped_extrema_preserve_nan_ties_and_empty_buckets_across_chunks() {
    let mut values = vec![f32::from_bits(0x7fc0_1234); 130];
    for i in 0..values.len() {
        match i % 6 {
            2 => values[i] = if i == 2 { -0.0 } else { 0.0 },
            3 => values[i] = if i == 3 { 0.0 } else { -0.0 },
            4 => values[i] = f32::NEG_INFINITY,
            5 => values[i] = f32::INFINITY,
            _ => {}
        }
    }
    values[6] = 2.0;
    values[12] = 5.0;
    for op in [FoldOp::Max, FoldOp::Min] {
        for target in [Target::cranelift(), Target::metal()] {
            let coord = VarId(1_000_000);
            let spec = GridReduceSpec {
                virtual_domain: None,
                ordered: false,
                name: "extrema".into(),
                op,
                elem: ScalarType::F32,
                value: ReduceValue::Number,
                term: None,
                group: Some(ScanGroup {
                    axes: vec![KeyAxis {
                        min: 0,
                        extent: 7,
                        coords: vec![coord],
                        block: vec![],
                        value: rem(Expr::Var(coord), lit_u64(6)),
                    }],
                }),
                group_captures: Vec::new(),
                group_empty: None,
                input: "b0".into(),
                output: "b1".into(),
                output_elem: ScalarType::F32,
                output_policy: radix_kir::ir::StorePolicy::Plain,
                out_index: OutIndex::Const(0),
                arg_coords: ArgCoords::Flat,
                count: radix_kir::Size::extent("b0", 0),
                determinism: Determinism::Deterministic,
                combine: GridCombine::TwoStage,
            };
            let program = build(&spec, &target, KernelTier::Default).unwrap();
            validate(&program, &target).unwrap();
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&values))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 7))
                .with_extent("b0", 0, 130);
            run(&program, &mut memory).unwrap();
            let actual: Vec<u32> = memory
                .buffer("b1")
                .unwrap()
                .f32s()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let empty = if op == FoldOp::Max {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
            let expected = [
                if op == FoldOp::Max { 5.0_f32 } else { 2.0_f32 },
                f32::from_bits(0x7fc0_1234),
                -0.0,
                0.0,
                f32::NEG_INFINITY,
                f32::INFINITY,
                empty,
            ]
            .map(f32::to_bits);
            assert_eq!(actual, expected, "{op:?} {}", target.id);
            if target == Target::cranelift() {
                assert_eq!(
                    cpu_scan_extrema::run_cpu(&program, &values, 7),
                    expected,
                    "CPU {op:?}"
                );
            }
        }
    }
}

#[test]
fn grouped_extrema_use_finite_fallback_only_for_empty_buckets() {
    let values: Vec<f32> = (0..130)
        .map(|i| if i % 2 == 0 { -8.0 } else { 8.0 })
        .collect();
    for (op, fallback, expected) in [
        (FoldOp::Max, 99.0, [-8.0_f32, 8.0, 99.0]),
        (FoldOp::Min, -99.0, [-8.0_f32, 8.0, -99.0]),
        (FoldOp::Max, -0.0, [-8.0_f32, 8.0, -0.0]),
    ] {
        let coord = VarId(1_000_000);
        let spec = GridReduceSpec {
            virtual_domain: None,
            ordered: false,
            name: "finite_fallback".into(),
            op,
            elem: ScalarType::F32,
            value: ReduceValue::Number,
            term: None,
            group: Some(ScanGroup {
                axes: vec![KeyAxis {
                    min: 0,
                    extent: 3,
                    coords: vec![coord],
                    block: vec![],
                    value: rem(Expr::Var(coord), lit_u64(2)),
                }],
            }),
            group_captures: Vec::new(),
            group_empty: Some(fallback),
            input: "b0".into(),
            output: "b1".into(),
            output_elem: ScalarType::F32,
            output_policy: radix_kir::ir::StorePolicy::Plain,
            out_index: OutIndex::Const(0),
            arg_coords: ArgCoords::Flat,
            count: radix_kir::Size::extent("b0", 0),
            determinism: Determinism::Deterministic,
            combine: GridCombine::TwoStage,
        };
        for target in [Target::cranelift(), Target::metal()] {
            let program = build(&spec, &target, KernelTier::Default).unwrap();
            validate(&program, &target).unwrap();
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&values))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 3))
                .with_extent("b0", 0, 130);
            run(&program, &mut memory).unwrap();
            let expected = expected.map(f32::to_bits);
            assert_eq!(
                memory
                    .buffer("b1")
                    .unwrap()
                    .f32s()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected,
                "{op:?} {}",
                target.id
            );
            if target == Target::cranelift() {
                assert_eq!(cpu_scan_extrema::run_cpu(&program, &values, 3), expected);
            }
        }
    }
}
