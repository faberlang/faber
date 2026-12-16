//! A rank-1 lane loop written with the double-bracket coordinate form
//! (`dst[[i]] ← v`, `dst[[i]]` reads): the `corpus/device/c4-rank1-lane` package
//! runs on a physical Metal device and prints exactly what the sequential
//! oracle (`faber run --device cpu`) prints. Before the rank-1 list lowered to
//! its integer index, the device route refused it ("device view index is not
//! integer"). Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use super::rank1_lane_singleton_test::{LANE_COORDINATE_CLAMP_SOURCE, SINGLETON_LANE_SOURCE};
use std::path::{Path, PathBuf};

#[test]
fn lane_coordinate_clamp_runs_on_metal_at_rank_one_and_rank_two_boundaries() {
    let root = std::env::temp_dir().join(format!(
        "faber-lane-coordinate-clamp-metal-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("temp directory");
    let entry = root.join("main.fab");
    std::fs::write(&entry, LANE_COORDINATE_CLAMP_SOURCE)
        .expect("write lane-coordinate clamp source");
    let Some((stdout, _stats)) = run_on_metal(&entry, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(
        stdout,
        [
            "[0, 1, 2, 2]",
            "[2, 2, 2, 3]",
            "[1, 1, 2, 2]",
            "[0, 1, 2, 3]",
            "[2147483647, 2147483647, 2147483647, 2147483647]",
            "[0, 1, 1, 1]",
            "[0, 0, 0, 1]",
            "[0, 1, 1, 1]",
        ]
    );
}

#[test]
fn singleton_rank1_lane_runs_one_lane_on_metal() {
    let root =
        std::env::temp_dir().join(format!("faber-singleton-lane-metal-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("temp directory");
    let entry = root.join("main.fab");
    std::fs::write(&entry, SINGLETON_LANE_SOURCE).expect("write source");
    let Some((stdout, stats)) = run_on_metal(&entry, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, ["42.0"]);
    assert_eq!(stats.gpu_launch_count, 1, "one kernel launch");
}

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-rank1-lane")
}

/// `faber run --device cpu corpus/device/c4-rank1-lane -- <n>`, the sequential
/// oracle, captured 2026-10-08.
#[test]
fn rank1_lane_package_matches_the_sequential_oracle() {
    for (args, want) in [
        (["10"], ["10", "1.0", "28.0", "145.0", "0"]),
        (["1"], ["1", "1.0", "1.0", "1.0", "0"]),
        (["1000"], ["1000", "1.0", "2998.0", "1499500.0", "0"]),
    ] {
        let Some((stdout, _)) = run_on_metal(&acceptance_package(), &args) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_eq!(stdout, want, "shape {args:?}");
    }
}
