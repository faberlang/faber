//! Shared GEMVs use one Metal launch and agree with separate glyph products.

use super::lane_copy_hw_test::run_on_metal;

#[test]
fn shared_input_gemv_tails_match_separate_launches_on_metal() {
    let root = tempfile::tempdir().expect("fixture directory");
    let entry = root.path().join("main.fab");
    // The fill override preserves the K split, so these finite outputs must
    // agree exactly, not merely within the original fixture's tolerance.
    let source = include_str!("shared_gemv_fixture.fab")
        .replace("0.00001 + 0.0001 * reference.abs()", "0.0");
    std::fs::write(&entry, source).expect("fixture source");
    let Some((stdout, stats)) = run_on_metal(&entry, &[]) else {
        return;
    };
    assert_eq!(stdout, ["0"]);
    // Two fills, one shared product, two independent reference products.
    assert_eq!(stats.gpu_launch_count, 5);
}
