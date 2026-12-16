//! The FMIR device section carries no backend artifact: every launch route goes
//! through KIR, and an FMIR image runs only on the interpreter. No selection
//! embeds old-emitter output, and the artifact-free section records `auto` so
//! it admits.

use super::*;
use std::path::PathBuf;

/// Assemble the device section for the `c4-lane-copy` acceptance kernel under `selection`.
fn lane_copy_section(selection: DeviceSelection) -> FmirDeviceSection {
    let package =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &package, |lowered| {
        let (program, semantics, _step_ids) =
            super::super::program::device_program_for_lowered_with_metadata(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
            )
            .expect("constructor succeeds")
            .expect("kernel fixture yields a device program");
        let inputs = program
            .kernels
            .iter()
            .flat_map(|kernel| kernel.resources.iter())
            .filter(|resource| {
                resource.buffer.role == radix_kir_lower::device_program::BufferRole::Input
            })
            .map(|resource| {
                (
                    resource.buffer.name.clone(),
                    vec![1.0_f32; resource.version.element_count.min(8) as usize],
                )
            })
            .collect::<BTreeMap<_, _>>();
        device_section_for_program(
            &program,
            &semantics,
            &DeviceSectionBuild {
                selection,
                inputs: &inputs,
            },
        )
        .expect("device section assembles")
    })
    .expect("fixture lowers")
}

#[test]
fn no_selection_embeds_a_backend_artifact_and_the_section_admits() {
    for selection in [
        DeviceSelection::Auto,
        DeviceSelection::Metal,
        DeviceSelection::Cuda,
        DeviceSelection::Amd,
    ] {
        let section = lane_copy_section(selection);
        assert_eq!(
            section.artifacts,
            FmirDeviceArtifactsSection::default(),
            "{selection:?} must declare no backend artifact"
        );
        assert_eq!(
            section.selection,
            FmirDeviceSelection::Auto,
            "{selection:?} must record auto, since no artifact can satisfy it"
        );
        radix_mir_fmir::admit_device_section_with_compat(
            &section,
            &radix_mir_fmir::default_compatibility_table(),
        )
        .unwrap_or_else(|error| {
            panic!("{selection:?} section must admit without backend artifacts: {error}")
        });
    }
}
