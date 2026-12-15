//! Two-level carries must not require a barrier on the CPU target.
#[path = "common/cpu_scan_extrema.rs"]
mod cpu_scan_extrema;

use radix_kir::fold::SlotOrder;
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target, validate};
use radix_kir_lower::lane::ReduceValue;
use radix_kir_lower::scan::{ScanSpec, build};
use radix_kir_oracle::{Buffer, Memory, run};

#[test]
fn two_level_scan_cpu_serializes_groups_without_barriers() {
    for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
        for reverse in [false, true] {
            let spec = ScanSpec {
                name: "two_level".into(),
                op: ScanOp::Product,
                total,
                order: ScanOrder::TwoLevel {
                    block: Size::lit(2),
                    group: Size::lit(2),
                    carry_order: SlotOrder::Ascending,
                },
                reverse,
                group: None,
                carrier: ScalarType::F32,
                term_conversion: None,
                term: None,
                value: ReduceValue::Number,
                source: ("b0".into(), ScalarType::F32, 1),
                output: ("b1".into(), ScalarType::F32),
                determinism: Determinism::Deterministic,
            };
            let target = Target::cranelift();
            let program = build(&spec, &target, KernelTier::Default).unwrap();
            validate(&program, &target).unwrap();
            for stage in 0..program.stages.len() {
                radix_kir_clif::kir::compile_lane_stage(&program, &target, stage).unwrap();
            }
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
                )
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 10))
                .with_extent("b0", 0, 10);
            run(&program, &mut memory).unwrap();
            let expected = match (reverse, total) {
                (false, ScanTotal::Inclusive) => [
                    1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0, 3628800.0,
                ],
                (false, ScanTotal::Exclusive) => [
                    1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0,
                ],
                (true, ScanTotal::Inclusive) => [
                    3628800.0, 3628800.0, 1814400.0, 604800.0, 151200.0, 30240.0, 5040.0, 720.0,
                    90.0, 10.0,
                ],
                (true, ScanTotal::Exclusive) => [
                    3628800.0, 1814400.0, 604800.0, 151200.0, 30240.0, 5040.0, 720.0, 90.0, 10.0,
                    1.0,
                ],
            };
            assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
            let actual = cpu_scan_extrema::run_cpu(
                &program,
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                10,
            );
            assert_eq!(
                actual,
                expected.map(f32::to_bits),
                "CPU {reverse:?} {total:?}"
            );
            assert_eq!(program.stages[1].launch.workgroup[0], Size::lit(1));
            for target in [
                Target::metal(),
                Target::nvptx_sm80(),
                Target::amdgcn_gfx942(),
            ] {
                let program = build(&spec, &target, KernelTier::Default).unwrap();
                validate(&program, &target).unwrap();
                assert_eq!(program.stages[1].launch.workgroup[0], Size::lit(256));
                let mut memory = Memory::new()
                    .with_buffer(
                        "b0",
                        Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
                    )
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 10))
                    .with_extent("b0", 0, 10);
                run(&program, &mut memory).unwrap();
                assert_eq!(
                    memory.buffer("b1").unwrap().f32s(),
                    expected,
                    "{}",
                    target.id
                );
            }
        }
    }
}
