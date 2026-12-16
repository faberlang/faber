//! Source package with imported ordinary helpers on the real Metal launch route.

#[test]
fn kernel_import_helper_on_metal() {
    let package = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/kernel-import-helper");
    let Some((stdout, stats)) = super::lane_copy_hw_test::run_on_metal(&package, &[]) else {
        return; // The shared runner reports the no-device skip.
    };
    assert_eq!(stdout, ["[14.0, 15.0, 16.0, 17.0]"]);
    assert_eq!(stats.gpu_launch_count, 1);
    assert_eq!(stats.cpu_launch_count, 0);
}
