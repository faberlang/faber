//! Metal coverage for the device-function-floor corpus package.

use super::lane_copy_hw_test::run_on_metal;
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use radix::module::codegen::Target;
use radix::module::driver::Config;
use std::path::PathBuf;

fn package() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/device-function-floor")
}

#[test]
fn device_function_floor_metal_image() {
    let config = Config::default().with_target(Target::MirClif);
    crate::package::mir::with_check_lowered_package_mir(&config, &package(), |lowered| {
        let (image, omitted, _) =
            device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("Metal image builds");
        assert!(omitted.is_empty(), "nothing omitted: {omitted:?}");
        assert!(!image.kernels.is_empty());
        for (_, kernel) in &image.kernels {
            assert!(image.kir_owned.contains(&kernel.entry));
            assert!(image.emissions.contains_key(&kernel.entry));
        }
    })
    .expect("fixture lowers");

    let msl = crate::package::device::kir_print_test_support::printed_device_text(
        &package(),
        &radix_kir::Target::metal(),
    )
    .expect("Metal printer accepts the floor fixture");
    let msl = crate::package::device::kir_print_test_support::strip_comments(&msl);
    assert!(msl.contains("floor("), "missing native floor: {msl}");
    assert!(msl.contains("float "), "missing float carrier: {msl}");
    for spelling in ["long v", "ulong v", "long(", "ulong(", "(long)", "(ulong)"] {
        assert!(!msl.contains(spelling), "64-bit integer carrier: {msl}");
    }
}

#[test]
fn device_function_floor_metal_matches_pinned_output() {
    let Some((stdout, _)) = run_on_metal(&package(), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, ["2.0", "-3.0", "7.0", "0.0", "2.0", "-3.0"]);
}
