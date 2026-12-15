//! Source-to-GPU regression coverage for guarded range checks.
#[path = "common/shift_span.rs"]
mod shift_span;

use radix_kir::{Determinism, KernelTier, Stmt, Target};
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};

fn find_loop(body: &[Stmt]) -> Option<&[Stmt]> {
    body.iter().find_map(|stmt| match stmt {
        Stmt::Loop { body } => Some(body.as_slice()),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => find_loop(then_block).or_else(|| find_loop(else_block)),
        _ => None,
    })
}

#[test]
fn range_guard_pipeline() {
    shift_span::with_device_program(
        "behavior/kernel-launch/range-guard-regression/main.fab",
        |lowered, device, emissions| {
            assert_eq!(device.kernels.len(), 5);
            for (index, (unit, emission)) in device.kernels.iter().zip(emissions).enumerate() {
                for target in [Target::metal(), Target::nvptx_sm80()] {
                    let kernel = LaneKernel {
                        name: &unit.entry,
                        function: &emission.function,
                        signature: &emission.signature,
                        context: lowered.validated.validation(),
                        domain: 0,
                        rank: 1,
                        nested_workgroup: None,
                        functions: &lowered.validated.program().functions,
                        recoverable: &[],
                        checked_slots: &[],
                    };
                    let program = lower_lane_kernel(
                        &kernel,
                        &target,
                        KernelTier::Default,
                        Determinism::Bounded,
                    )
                    .unwrap();
                    let body = &program.stages[0].kernel().unwrap().body;
                    radix_kir::validate(&program, &target).unwrap();
                    match index {
                        0 => {
                            let loop_body = format!("{:?}", find_loop(body).unwrap());
                            assert!(
                                !loop_body.contains("Fault(") && !loop_body.contains("Overflows"),
                                "{loop_body}"
                            );
                            assert!(!format!("{body:?}").contains("Fault("), "{body:#?}");
                        }
                        1 | 3 => {
                            // A second increment, or mutation of the upper bound, invalidates the guard.
                            let loop_body = format!("{:?}", find_loop(body).unwrap());
                            assert!(
                                loop_body.contains("Fault(") && loop_body.contains("2147483647"),
                                "{loop_body}"
                            );
                        }
                        2 => {
                            // An arbitrary i64 recovery must still be checked, before the select.
                            assert!(format!("{body:?}").contains("Fault("), "{body:#?}");
                        }
                        4 => {
                            // A possibly negative signed operand retains mixed-sign comparison in KIR.
                            assert!(format!("{body:?}").contains("Compare("), "{body:#?}");
                        }
                        _ => unreachable!(),
                    }
                }
            }
        },
    );
}

#[test]
fn widened_extent_comparison_uses_unsigned_order() {
    shift_span::with_device_program(
        "behavior/device-programs/unmasked-runtime-sized-u32-matrix-product/main.fab",
        |lowered, device, emissions| {
            let (unit, emission) = (&device.kernels[1], &emissions[1]);
            for target in [Target::metal(), Target::nvptx_sm80()] {
                let kernel = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context: lowered.validated.validation(),
                    domain: 0,
                    rank: 1,
                    nested_workgroup: None,
                    functions: &lowered.validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program =
                    lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                        .unwrap();
                radix_kir::validate(&program, &target).unwrap();
            }
        },
    );
}
