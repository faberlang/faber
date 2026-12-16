//! Constant indexes inside kernels: the `corpus/device/c4-constant-index`
//! package reads a parameter at a literal, a module constant and a constant
//! expression, and calls a module-private helper declared ahead of the public
//! kernels. It runs on a physical Metal device and prints exactly what the
//! reference route prints. Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-constant-index")
}

/// `faber run --device interpreter corpus/device/c4-constant-index -- 2 3`,
/// captured 2026-10-23.
const REFERENCE: [&str; 3] = [
    "[21.0, 22.0, 23.0, 24.0, 25.0, 26.0]",
    "[651.0, 652.0, 653.0, 654.0, 655.0, 656.0]",
    "[0.0, 71.0, 142.0, 213.0, 284.0, 355.0]",
];

#[test]
fn constant_index_package_matches_the_reference_route() {
    let Some((stdout, _)) = run_on_metal(&acceptance_package(), &["2", "3"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, REFERENCE);
}
