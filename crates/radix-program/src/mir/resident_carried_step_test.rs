//! Exercise shared resident translation from the package lowering entry point.

use radix_kir_lower::device_program::training_facts::training_lifetime;
use radix_kir_lower::device_program::{
    BufferLifetime, DeviceProgramLifetime, build_device_program_with_emissions,
    with_resident_carried_facts,
};

#[test]
fn carried_record_package_markers_select_repeating_step() {
    let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-kir-lower/tests/fixtures/carried_record_step/src/main.fab");
    let config = super::Config::default().with_target(radix_module::codegen::Target::MirClif);
    super::with_lowered_package_mir(
        &config,
        &input,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validated = &lowered.validated;
            let facts = with_resident_carried_facts(validated, None).unwrap();
            let (program, semantics, _) = build_device_program_with_emissions(
                validated,
                &lowered.interner,
                &lowered.companions,
                facts.as_ref(),
                training_lifetime(facts.as_ref()),
                &lowered.device_function_metadata,
                &Default::default(),
                None,
            )
            .unwrap();
            assert_eq!(program.lifetime, DeviceProgramLifetime::RepeatingStep);
            assert_eq!(semantics.resident_steps.len(), 2);
            let range = validated
                .validation()
                .carried_ranges
                .iter()
                .find(|range| {
                    range
                        .step
                        .as_ref()
                        .is_some_and(|marker| marker.inputs.len() == 2)
                })
                .expect("lowered lockstep range");
            let marker = range.step.as_ref().unwrap();
            let declared = semantics
                .resident_steps
                .iter()
                .find(|step| step.marker().function == marker.function)
                .unwrap();
            assert_eq!(declared.marker(), marker);
            assert_eq!(declared.marker().bound, range.bound);
            assert_ne!(declared.marker().bound, range.state);
            assert_eq!(
                declared
                    .sources()
                    .iter()
                    .map(|row| row.source_local)
                    .collect::<Vec<_>>(),
                marker.inputs
            );
            assert_eq!(declared.buffers().len(), 4);
            for buffer in declared.buffers() {
                assert_eq!(buffer.lifetime, BufferLifetime::PerProgram);
                assert!(!marker.inputs.contains(&buffer.parameter));
            }
            assert_eq!(program.kernels.len(), 1);
            assert_eq!(program.launches.len(), 1);
        },
    )
    .unwrap_or_else(|errors| panic!("lower package: {errors:?}"));
}
