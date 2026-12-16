//! `get ⊥ d` in a kernel (operator ruling 2026-10-08): the
//! `corpus/device/c4-get-default` package runs on a physical Metal device and
//! prints exactly what the sequential oracle (`faber run --device cpu`)
//! prints. The east-neighbour read is out of range in the last column, so the
//! compare-plus-select takes the default there. Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-get-default")
}

/// `faber run --device cpu corpus/device/c4-get-default -- <rows> <cols>`, the
/// sequential oracle, captured 2026-10-08.
#[test]
fn get_default_package_matches_the_sequential_oracle_at_the_edge() {
    for (args, want) in [
        (
            ["7", "5"],
            ["7", "5", "2.0", "0.0", "6002.0", "0.0", "84098.0"],
        ),
        (["1", "1"], ["1", "1", "0.0", "0.0", "0.0", "0.0", "0.0"]),
    ] {
        let Some((stdout, _)) = run_on_metal(&acceptance_package(), &args) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_eq!(stdout, want, "shape {args:?}");
    }
}
