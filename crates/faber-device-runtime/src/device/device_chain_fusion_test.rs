//! A host chain of pure tensor-returning kernel calls lowers as one synthetic closure.
//!
//! The device-region chain `mid ← pure_scale(x, s); out ← pure_add(mid, b)` becomes a
//! private kernel closure whose body composition expands into the linked elementwise
//! statements: the chain launches one kernel with no intermediate buffer, and the
//! closure lowers as one whole-function elementwise unit beside the hand-composed
//! kernel it must agree with.

use crate::test_support::with_lowered_package_mir;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::{MirFunctionOrigin, MirStatementKind};
use std::path::PathBuf;

fn chain_source() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/device-programs/a-pure-kernel-chain-matches-its-composed-kernel/main.fab",
    )
}

/// The CPU execution image's build options, as `device::image` plans them.
fn execution_options() -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        split_recipes: true,
        shared_input_gemv: true,
        ..DeviceProgramBuildOptions::default()
    }
}

#[test]
fn a_pure_chain_lowers_as_one_expanded_closure_unit() {
    let config = Config::default().with_target(CodegenTarget::MirStepper);
    with_lowered_package_mir(&config, &chain_source(), |lowered| {
        let program = lowered.validated.program();
        let metadata: &MirDeviceFunctionMetadataMap = &lowered.device_function_metadata;

        // Exactly one synthetic kernel closure exists: the fused chain.
        let closures: Vec<_> = program
            .functions
            .iter()
            .filter(|function| {
                metadata
                    .get(&function.id)
                    .is_some_and(|row| row.origin == MirFunctionOrigin::SyntheticKernelClosure)
            })
            .collect();
        assert_eq!(
            closures.len(),
            1,
            "one fused chain closure lowers: {:?}",
            closures
                .iter()
                .map(|closure| closure.id)
                .collect::<Vec<_>>()
        );
        let closure = closures[0];
        assert_eq!(
            closure.params.len(),
            3,
            "the closure takes the chain's surviving storage: x and the two scalars"
        );
        assert_eq!(closure.blocks.len(), 1, "the closure body is one block");
        // Composition already expanded the closure: its body has no device calls,
        // only the two linked elementwise statements.
        let kinds: Vec<&str> = closure.blocks[0]
            .statements
            .iter()
            .map(|statement| match &statement.kind {
                MirStatementKind::Call { .. } => "call",
                MirStatementKind::RuntimeCall { .. } => "op",
                MirStatementKind::Assign { .. } => "assign",
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            ["op", "op"],
            "the expanded closure body is the two elementwise links: {kinds:?}"
        );

        // The host calls three kernels: fill, composed, and the fused chain once.
        let main = program
            .functions
            .iter()
            .find(|function| function.shader_stage.is_none() && function.id != closure.id)
            .expect("the host main lowers");
        let calls = main.blocks[0]
            .statements
            .iter()
            .filter(|statement| matches!(statement.kind, MirStatementKind::Call { .. }))
            .count();
        assert_eq!(
            calls, 3,
            "fill + composed + one fused chain call, not two chain launches"
        );

        // The closure lowers as one whole-function elementwise unit: no decomposition
        // stages split the chain back apart.
        let built = super::program::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            metadata,
            &execution_options(),
            None,
        )
        .expect("the package builds a device program")
        .expect("the package has device kernels");
        let (device, _, _, _) = built;
        let units: Vec<_> = device
            .kernels
            .iter()
            .filter(|unit| unit.function == closure.id)
            .collect();
        assert_eq!(
            units.len(),
            1,
            "the closure is one kernel unit, not decomposed stages"
        );
        assert!(
            matches!(&units[0].plan, CollectionKernelPlan::Elementwise),
            "the chain launches as one elementwise stage: {:?}",
            units[0].plan
        );
    });
}
