use radix::module::{codegen::Target, driver::Config};
use radix_kir_lower::device_program::{BufferLifetime, DeviceProgramLifetime};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn carried_record_resident_package() {
    let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-kir-lower/tests/fixtures/carried_record_step/src/main.fab");
    let config = Config::default().with_target(Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &input, |lowered| {
        let validated = &lowered.validated;
        assert!(
            radix_kir_lower::kir_build::training::training_plan_facts(
                validated,
                &lowered.interner,
                &lowered.companions
            )
            .unwrap()
            .is_none()
        );
        let (program, semantics, optimizer_steps, emissions) =
            super::device_program_with_emissions(
                validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &Default::default(),
                None,
            )
            .unwrap()
            .expect("package device program");
        assert_eq!(program.lifetime, DeviceProgramLifetime::RepeatingStep);
        assert!(optimizer_steps.is_empty());
        let step = semantics
            .resident_steps
            .iter()
            .find(|step| step.sources().len() == 2)
            .unwrap();
        let range = validated
            .validation()
            .carried_ranges
            .iter()
            .find(|range| range.step.as_ref() == Some(step.marker()))
            .expect("extracted marker");
        assert_eq!(step.marker().bound, range.bound);
        let entry = validated.function_by_id(range.entry).unwrap();
        let limit = entry
            .params
            .iter()
            .find(|param| {
                param
                    .name
                    .is_some_and(|label| lowered.interner.resolve(label) == "limit")
            })
            .unwrap();
        assert_ne!(
            step.marker().bound,
            limit.local,
            "the marker names the evaluated count, not its endpoint"
        );
        assert_ne!(step.marker().bound, range.state);
        assert_eq!(
            step.sources()
                .iter()
                .map(|row| row.source_local)
                .collect::<Vec<_>>(),
            step.marker().inputs
        );
        let state_fields: BTreeMap<_, _> = step
            .buffers()
            .iter()
            .filter(|buffer| buffer.parameter == step.marker().state)
            .map(|buffer| {
                (
                    buffer
                        .path
                        .0
                        .iter()
                        .map(|label| lowered.interner.resolve(*label))
                        .collect::<Vec<_>>(),
                    buffer.resource.shape.as_deref().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            state_fields,
            [
                (vec!["small"], &[4][..]),
                (vec!["nested", "large"], &[8][..])
            ]
            .into()
        );
        assert_eq!(
            step.buffers().len(),
            4,
            "two state leaves, two captures, no aggregate buffer"
        );
        assert_eq!(
            step.buffers()
                .iter()
                .map(|buffer| buffer.resource.binding)
                .collect::<BTreeSet<_>>()
                .len(),
            4
        );
        assert!(
            step.buffers()
                .iter()
                .all(|buffer| buffer.lifetime == BufferLifetime::PerProgram)
        );
        assert_eq!(program.launches.len(), 1);
        assert_eq!(emissions.len(), 1);
        assert!(
            program
                .kernels
                .iter()
                .all(|kernel| kernel.function != step.marker().function
                    && kernel
                        .resources
                        .iter()
                        .all(|slot| slot.buffer.lifetime != BufferLifetime::PerStep)),
            "the private step's fields never become per-dispatch input bindings"
        );
    })
    .unwrap_or_else(|errors| panic!("lower product package: {errors:?}"));
}
