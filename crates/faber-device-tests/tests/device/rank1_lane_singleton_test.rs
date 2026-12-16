//! A lane kernel over a rank-1 `[1]` tensor domain launches one
//! lane. The data-dependent `values[[index]]` read gives the kernel a
//! `RuntimeExtent` guard (a count-one kernel), whose element-count extent must
//! name the written data tensor rather than the fault record.

use crate::package::clif_device::test_support::run_cpu_oracle;
use std::path::PathBuf;

pub(in crate::package::device) const SINGLETON_LANE_SOURCE: &str = r#"@ kernel
@ public
fn singleton_lane(
    tensor<f32, [1]> domain,
    tensor<f32, [1]> values,
    tensor<i32, [1]> ids,
    mut tensor<f32, [1]> dst
) → void {
    for from domain at [i] thread lane let value {
        let i32 index ← ids[[i]]
        dst[[i]] ← values[[index]] + value
    }
}

main {
    mut tensor<f32, [1]> domain ← tf32[1] {}
    mut tensor<f32, [1]> values ← tf32[1] {}
    mut tensor<i32, [1]> ids ← ti32[1] {}
    mut tensor<f32, [1]> dst ← tf32[1] {}
    domain[[0]] ← 0.0
    values[[0]] ← 42.0
    ids[[0]] ← 0
    singleton_lane(domain, values, ids, mut dst)
    print dst[[0]]
}
"#;

pub(in crate::package::device) const LANE_COORDINATE_CLAMP_SOURCE: &str = r#"@ kernel
@ public
fn clamp_rank1(
    tensor<i32, [4]> domain,
    mut tensor<i32, [4]> minimum,
    mut tensor<i32, [4]> maximum,
    mut tensor<i32, [4]> chained,
    mut tensor<i32, [4]> coordinate_argument,
    mut tensor<i32, [4]> carrier_edge
) → void {
    for from domain at [i] thread lane let value {
        minimum[[i]] ← i.minimum(2)
        maximum[[i]] ← i.maximum(2)
        chained[[i]] ← i.maximum(1).minimum(2)
        coordinate_argument[[i]] ← i.maximum(i)
        carrier_edge[[i]] ← i.maximum(2147483647)
    }
}

@ kernel
@ public
fn clamp_rank2(
    tensor<i32, [2, 2]> domain,
    mut tensor<i32, [2, 2]> maximum,
    mut tensor<i32, [2, 2]> minimum,
    mut tensor<i32, [2, 2]> chained
) → void {
    for from domain at [i, j] thread lane let value {
        maximum[[i, j]] ← i.maximum(j)
        minimum[[i, j]] ← j.minimum(i)
        chained[[i, j]] ← i.maximum(j).minimum(1)
    }
}

main {
    let tensor<i32, [4]> domain1 ← ti32[4] {}
    mut tensor<i32, [4]> minimum1 ← ti32[4] {}
    mut tensor<i32, [4]> maximum1 ← ti32[4] {}
    mut tensor<i32, [4]> chained1 ← ti32[4] {}
    mut tensor<i32, [4]> argument1 ← ti32[4] {}
    mut tensor<i32, [4]> edge1 ← ti32[4] {}
    clamp_rank1(domain1, mut minimum1, mut maximum1, mut chained1, mut argument1, mut edge1)
    print minimum1
    print maximum1
    print chained1
    print argument1
    print edge1

    let tensor<i32, [2, 2]> domain2 ← ti32[2, 2] {}
    mut tensor<i32, [2, 2]> maximum2 ← ti32[2, 2] {}
    mut tensor<i32, [2, 2]> minimum2 ← ti32[2, 2] {}
    mut tensor<i32, [2, 2]> chained2 ← ti32[2, 2] {}
    clamp_rank2(domain2, mut maximum2, mut minimum2, mut chained2)
    print maximum2
    print minimum2
    print chained2
}
"#;

fn source_path() -> PathBuf {
    let path = std::env::temp_dir()
        .join(format!("faber-singleton-lane-cpu-{}", std::process::id()))
        .join("main.fab");
    std::fs::create_dir_all(path.parent().expect("source has a parent"))
        .expect("create source directory");
    std::fs::write(&path, SINGLETON_LANE_SOURCE).expect("write singleton-lane source");
    path
}

fn clamp_source_path() -> PathBuf {
    let path = std::env::temp_dir()
        .join(format!(
            "faber-lane-coordinate-clamp-cpu-{}",
            std::process::id()
        ))
        .join("main.fab");
    std::fs::create_dir_all(path.parent().expect("source has a parent"))
        .expect("create source directory");
    std::fs::write(&path, LANE_COORDINATE_CLAMP_SOURCE)
        .expect("write lane-coordinate clamp source");
    path
}

#[test]
fn singleton_rank1_lane_runs_on_the_cpu_device() {
    assert_eq!(run_cpu_oracle(&source_path(), &[]), ["42.0"]);
}

#[test]
fn lane_coordinate_clamp_matches_cpu_device_at_boundaries() {
    let path = clamp_source_path();
    let expected = [
        "[0, 1, 2, 2]",
        "[2, 2, 2, 3]",
        "[1, 1, 2, 2]",
        "[0, 1, 2, 3]",
        "[2147483647, 2147483647, 2147483647, 2147483647]",
        "[0, 1, 1, 1]",
        "[0, 0, 0, 1]",
        "[0, 1, 1, 1]",
    ];
    assert_eq!(run_cpu_oracle(&path, &[]), expected);
}
