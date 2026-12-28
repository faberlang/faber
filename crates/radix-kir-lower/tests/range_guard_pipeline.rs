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
                        domain: Some(0),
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
                    domain: Some(0),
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

#[test]
fn chained_offset_slice_guard_elides_loop_bounds_and_vectorizes() {
    let src = r#"
@ public
kernel offset_l2_scale<size N, size H>(
    tensor<f32, [N]> src,
    mut tensor<f32, [H]> scale_out,
    i32 offset,
    i32 key_dim,
    f32 eps
) → void {
    for from scale_out at [h] thread lane {
        if offset ≽ 0 and offset ≼ 16777215 and key_dim ≽ 1 and key_dim ≼ 960 and h ∈ 0 … 1023 {
            let i32 base ← offset + h * key_dim
            if base + key_dim ≼ N {
                mut f32 acc ← 0.0
                for exclusive key_dim let kk {
                    let f32 val ← src[[base + kk]]
                    acc ← acc + val * val
                }
                let f32 norm ← √ acc
                scale_out[[h]] ← when norm ≺ eps then 1.0 / eps else 1.0 / norm
            }
        }
    }
}

main {
    let tensor<f32, [8192]> x ← tf32[8192] {}
    mut tensor<f32, [16]> sc ← tf32[16] {}
    offset_l2_scale(x, mut sc, 0, 128, 1.0e-6 ∷ f32)
    offset_l2_scale(x, mut sc, 2048, 128, 1.0e-6 ∷ f32)
}
"#;
    shift_span::with_source_device_program("offset_l2_scale", src, |lowered, device, emissions| {
        let (unit, emission) = (&device.kernels[0], &emissions[0]);
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let kernel = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context: lowered.validated.validation(),
                domain: Some(0),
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
            let body = &program.stages[0].kernel().unwrap().body;
            let body_dbg = format!("{body:?}");
            assert!(
                !body_dbg.contains("Fault("),
                "{target:?}: expected zero bounds/overflow faults after chained guard, got:\n{body_dbg}"
            );
            assert!(
                body_dbg.contains("width: W4"),
                "{target:?}: expected 4-wide vectorized loads in inner loop, got:\n{body_dbg}"
            );
        }
    });
}
