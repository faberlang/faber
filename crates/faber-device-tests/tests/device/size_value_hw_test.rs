//! Size-name reads and vector-element shift views inside kernels: the
//! `corpus/device/c4-size-value` package runs on a physical Metal device and
//! prints exactly what the reference route (`faber run --device interpreter`)
//! prints. A size name reads in the `i32` carrier the lane coordinates use, so
//! it composes with them (as a float, in an edge guard, inside a clamp stored
//! into an `i32`), and a `limes<clamp>` view over a `vector<f32, size 4>`-element
//! tensor reads at the lane's own coordinate. Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-size-value")
}

/// `faber run --device interpreter corpus/device/c4-size-value -- 5 6`, captured
/// 2026-10-28.
const REFERENCE: [&str; 7] = [
    "[605.0, 606.0, 607.0, 608.0, 609.0, 610.0, 611.0, 612.0, 613.0, 614.0, 615.0, 616.0, 617.0, 618.0, 619.0, 620.0, 621.0, 622.0, 623.0, 624.0, 625.0, 626.0, 627.0, 628.0, 629.0, 630.0, 631.0, 632.0, 633.0, 634.0]",
    "[101.0, 103.0, 105.0, 107.0, 1109.0, 1110.0, 113.0, 115.0, 117.0, 119.0, 1121.0, 1122.0, 25.0, 27.0, 29.0, 31.0, 1033.0, 1034.0, 37.0, 39.0, 41.0, 43.0, 1045.0, 1046.0, 59.0, 61.0, 63.0, 65.0, 1067.0, 1068.0]",
    "[0.0, 3.0, 4.0, 4.0, 4.0, 4.0, 0.0, 3.0, 4.0, 4.0, 4.0, 4.0, 0.0, 3.0, 4.0, 4.0, 4.0, 4.0, 0.0, 3.0, 4.0, 4.0, 4.0, 4.0, 0.0, 3.0, 4.0, 4.0, 4.0, 4.0]",
    "[54.0, 62.0, 70.0, 79.0, 85.0, 91.0, 96.0, 104.0, 112.0, 121.0, 127.0, 133.0, 150.0, 158.0, 166.0, 175.0, 181.0, 187.0, 180.0, 188.0, 196.0, 205.0, 211.0, 217.0, 210.0, 218.0, 226.0, 235.0, 241.0, 247.0]",
    "[58.5, 66.5, 74.5, 83.5, 89.5, 95.5, 100.5, 108.5, 116.5, 125.5, 131.5, 137.5, 154.5, 162.5, 170.5, 179.5, 185.5, 191.5, 184.5, 192.5, 200.5, 209.5, 215.5, 221.5, 214.5, 222.5, 230.5, 239.5, 245.5, 251.5]",
    "[108.0, 124.0, 140.0, 158.0, 170.0, 182.0, 192.0, 208.0, 224.0, 242.0, 254.0, 266.0, 300.0, 316.0, 332.0, 350.0, 362.0, 374.0, 360.0, 376.0, 392.0, 410.0, 422.0, 434.0, 420.0, 436.0, 452.0, 470.0, 482.0, 494.0]",
    "[-54.0, -62.0, -70.0, -79.0, -85.0, -91.0, -96.0, -104.0, -112.0, -121.0, -127.0, -133.0, -150.0, -158.0, -166.0, -175.0, -181.0, -187.0, -180.0, -188.0, -196.0, -205.0, -211.0, -217.0, -210.0, -218.0, -226.0, -235.0, -241.0, -247.0]",
];

#[test]
fn size_value_package_matches_the_reference_route() {
    let Some((stdout, _)) = run_on_metal(&acceptance_package(), &["5", "6"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, REFERENCE);
}
