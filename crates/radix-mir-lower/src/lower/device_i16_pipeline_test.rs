#![cfg(feature = "private-tests")]
use super::with_lowered_case_mode_and_interner;
use radix_mir::abi::{MirKernelReflection, MirKernelSignature};

#[test]
fn native_16_corpus_kernels_lower_to_two_byte_abi() {
    for case in [
        include_str!("../../../../corpus/behavior/device-i16/copy/main.fab"),
        include_str!("../../../../corpus/behavior/device-i16/half-bits/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .unwrap()
            .0;
        with_lowered_case_mode_and_interner(source, "en", true, false, |validated, interner| {
            let kernels: Vec<_> = validated
                .program()
                .functions
                .iter()
                .filter(|f| f.shader_stage.is_some())
                .collect();
            assert!(!kernels.is_empty(), "kernel bodies must lower");
            for function in kernels {
                let context = radix_mir::device::MirDeviceContext::from_hir_roles(
                    [(
                        function.source.expect("kernel definition"),
                        radix_mir::device::MirDeviceRole::Kernel,
                    )]
                    .into_iter()
                    .collect(),
                );
                let verdict = radix_mir::device::classify_device_safe_for_target_entry(validated, &context);
                assert!(verdict.is_capable(), "device safety: {verdict:?}");
                let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                    function,
                    validated.validation(),
                    interner,
                )
                .expect("kernel ABI");
                let reflection = MirKernelReflection::from_signature("copy", &signature, validated.validation())
                    .expect("reflection");
                let lane = radix_kir_lower::lane::LaneKernel {
                    name: "copy",
                    function,
                    signature: &signature,
                    context: validated.validation(),
                    domain: Some(0),
                    rank: 1,
                    nested_workgroup: None,
                    functions: &validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                for target in [
                    radix_kir::Target::cranelift(),
                    radix_kir::Target::metal(),
                    radix_kir::Target::nvptx_sm80(),
                ] {
                    let kir = radix_kir_lower::lane::lower_lane_kernel(
                        &lane,
                        &target,
                        radix_kir::KernelTier::Default,
                        radix_kir::Determinism::Bounded,
                    )
                    .expect("source kernel lowers to KIR");
                    radix_kir::validate(&kir, &target).expect("KIR validates");
                }
                assert!(
                    reflection
                        .resources
                        .iter()
                        .filter(|r| r.element_byte_width == 2)
                        .count()
                        >= 2
                );
            }
        });
    }
}
