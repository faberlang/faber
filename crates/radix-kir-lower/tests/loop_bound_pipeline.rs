//! Immutable lane loop bounds through source, MIR, lane lowering and Metal emission.
#[path = "common/shift_span.rs"]
mod shift_span;

use radix_kir::{Determinism, KernelTier, Stmt, Target};
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use shift_span::with_device_program;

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
fn immutable_loop_bound_pipeline() {
    with_device_program(
        "behavior/kernel-launch/immutable-loop-bound/main.fab",
        |lowered, device, emissions| {
            assert_eq!(device.kernels.len(), 2);
            for (unit, emission) in device.kernels.iter().zip(emissions) {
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
                    &Target::metal(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap();
                let body = &program.stages[0].kernel().unwrap().body;
                let loop_body = find_loop(body).unwrap_or_else(|| panic!("loop {body:#?}"));
                assert!(format!("{body:?}").contains("Arith(Div"), "{body:#?}");
                assert!(!format!("{loop_body:?}").contains("Arith(Div"), "{body:#?}");
                radix_kir::validate(&program, &Target::metal()).unwrap();
            }
        },
    );
}
