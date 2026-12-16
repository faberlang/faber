//! A statically bounded range in a recipe-decomposed device body, without a lane loop.

use super::lane_copy_hw_test::run_on_metal;
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use radix::module::codegen::Target;
use radix::module::driver::Config;
use std::path::PathBuf;

fn package() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/device-function-range")
}

const EXPECTED: [&str; 8] = [
    "16.0", "48.0", "17.0", "49.0", "16.0", "48.0", "17.0", "49.0",
];

#[test]
fn device_function_range_control_flow_metal_image() {
    let config = Config::default().with_target(Target::MirClif);
    crate::package::mir::with_check_lowered_package_mir(&config, &package(), |lowered| {
        let (image, omitted, _) =
            device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("static recipe range builds a Metal image");
        assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
        assert_eq!(
            image.kernels.len(),
            10,
            "two chains of four matmuls followed by a transpose"
        );
        // Metal images are KIR-owned; their artifact has no kernel text.
        assert_eq!(image.kir_owned.len(), image.kernels.len());
        // Every loop-carried output feeds the following launch, never a reused writer buffer.
        let mut outputs = std::collections::BTreeSet::new();
        let mut previous = None;
        let mut previous_function = None;
        let mut chains = 0;
        for (function, kernel) in &image.kernels {
            assert!(image.kir_owned.contains(&kernel.entry));
            assert!(image.emissions.contains_key(&kernel.entry));
            if previous_function != Some(*function) {
                previous = None;
                previous_function = Some(*function);
                chains += 1;
                outputs.clear();
            }
            if let Some(buffer) = previous {
                assert!(kernel.resources.iter().any(|resource| {
                    resource.access == radix_mir::MirKernelResourceAccess::Read
                        && resource.buffer.id == buffer
                }));
            }
            let output = kernel
                .resources
                .iter()
                .find(|resource| resource.access == radix_mir::MirKernelResourceAccess::Write)
                .expect("recipe output")
                .buffer
                .id;
            assert!(
                outputs.insert(output),
                "each iteration writes a distinct buffer"
            );
            previous = Some(output);
        }
        assert_eq!(chains, 2);
    })
    .expect("fixture lowers");
}

#[test]
fn device_function_range_control_flow_metal_matches_pinned_output() {
    let Some((metal, _)) = run_on_metal(&package(), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(metal, EXPECTED);
}
