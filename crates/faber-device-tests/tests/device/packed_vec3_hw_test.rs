//! Metal coverage for the c5-packed-vec3 corpus package.

use super::lane_copy_hw_test::run_on_metal;
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use radix::module::codegen::Target;
use radix::module::driver::Config;
use std::path::PathBuf;

fn package() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c5-packed-vec3")
}

#[test]
fn packed_vec3_metal_image() {
    let config = Config::default().with_target(Target::MirClif);
    crate::package::mir::with_check_lowered_package_mir(&config, &package(), |lowered| {
        let (image, omitted, _) =
            device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("Metal image builds");
        assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
        assert!(image.kernels.len() >= 2, "poke and mix must be emitted");
        let kernels: Vec<_> = image
            .kernels
            .iter()
            .map(|(_, kernel)| kernel.clone())
            .collect();
        let reflections = crate::package::device::image::kir_owned_reflections(
            lowered,
            &kernels,
            &image.emissions,
            &image.kir_owned,
        )
        .expect("emitted kernels reflect");
        assert_eq!(reflections.len(), image.kernels.len());
        for reflection in &reflections {
            assert!(
                reflection.resources.iter().any(|resource| {
                    resource.element_count == 4
                        && resource.element_byte_width == 12
                        && resource.buffer_byte_len == 48
                }),
                "each kernel must bind the four packed vec3 cells: {reflection:?}"
            );
        }
        for (_, kernel) in &image.kernels {
            assert!(image.kir_owned.contains(&kernel.entry));
            assert!(image.emissions.contains_key(&kernel.entry));
        }
    })
    .expect("fixture lowers");
}

#[test]
fn packed_vec3_metal_matches_pinned_output() {
    let Some((stdout, _)) = run_on_metal(&package(), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(
        stdout,
        [
            "1.0", "2.0", "23.0", "4.0", "5.0", "6.0", "7.0", "9.0", "23.0", "4.0", "5.0", "6.0"
        ]
    );
}
