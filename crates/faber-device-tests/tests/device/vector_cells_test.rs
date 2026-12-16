//! Vectors in user lane kernels through KIR: register vectors held lane by lane and tensors of
//! vectors read and written as consecutive lane cells (`radix_kir_lower::lane`).
//!
//! The CPU device runs these kernels only through KIR (its native lane compiler declines a
//! vector slot), so a run here is the Cranelift printer's output, and the expected values are
//! computed by hand from the rows. A run-time lane outside the vector's width is a fatal device
//! fault, not a neighbouring row's lane. The printers are exercised on the same programs through
//! the device-kernel inspection: a lane kernel that a printer refuses is a named refusal in its
//! dump.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use radix::module::driver::Config;
use std::path::{Path, PathBuf};

fn corpus(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(case)
}

/// Run `package` on the CPU device with `args`: its output lines, or the rendered failure text.
fn run_cpu(package: &Path, args: &[&str]) -> Result<Vec<String>, String> {
    let mut req = request(package, ClifTestTarget::Cpu, args);
    req.cpu_workers = Some(9);
    run_package(req).into_stdout_or_err()
}

/// The kernels of one program: dynamic and literal lanes of a vector slot and of a vector cell,
/// a whole-row copy with a lane written through a run-time index, and a lane-wise expression.
/// Rows: `[1, 2, 3, 4]`, `[5, 6, 7, 8]`, `[13, 14, 15, 16]`.
const KERNELS: &str = r#"
@ public
kernel slot_lane(tensor<vector<f32, size 4>, [3]> src, i32 pick, mut tensor<f32, [3]> dst) → void {
    for from src at [i] thread lane let value {
        dst[i] ← value[pick]
    }
}

@ public
kernel cell_lane(tensor<vector<f32, size 4>, [3]> src, i32 pick, mut tensor<f32, [3]> dst) → void {
    for from src at [i] thread lane let value {
        dst[i] ← src[i][pick]
    }
}

@ public
kernel narrow_lane(tensor<vector<f32, size 2>, [3]> src, i32 pick, mut tensor<f32, [3]> dst) → void {
    for from src at [i] thread lane let value {
        dst[i] ← src[i][pick]
    }
}

@ public
kernel write_lane(tensor<vector<f32, size 4>, [3]> src, i32 pick, mut tensor<vector<f32, size 4>, [3]> out) → void {
    for from src at [i] thread lane let v {
        mut vector<f32, size 4> w ← v
        w[pick] ← 9.0
        out[[i]] ← w
    }
}

@ public
kernel pack(tensor<vector<f32, size 4>, [3]> src, mut tensor<f32, [3]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v[0] + 10.0 * v[1] + 100.0 * v[2] + 1000.0 * v[3]
    }
}

@ public
kernel lifted(tensor<vector<f32, size 4>, [3]> src, mut tensor<f32, [3]> dst) → void {
    for from src at [i] thread lane let v {
        let vf32[4] doubled ← v * 2.0
        dst[[i]] ← doubled[3] + doubled[0] - v[1]
    }
}
"#;

/// The program of [`KERNELS`] whose `main` calls kernel `call` with lane `pick`.
fn program(call: &str, pick: i64) -> String {
    format!(
        r#"{KERNELS}
main {{
    let vector<f32, size 4> r0 ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
    let vector<f32, size 4> r1 ← [5.0, 6.0, 7.0, 8.0] ↦ vector<f32, size 4>
    let vector<f32, size 4> r2 ← [13.0, 14.0, 15.0, 16.0] ↦ vector<f32, size 4>
    let vector<f32, size 2> s ← [1.0, 2.0] ↦ vector<f32, size 2>
    mut tensor<vector<f32, size 4>, [3]> src ← tensor<vector<f32, size 4>, [3]> {{}}
    src[0] ← r0
    src[1] ← r1
    src[2] ← r2
    mut tensor<vector<f32, size 2>, [3]> narrow ← tensor<vector<f32, size 2>, [3]> {{}}
    narrow[0] ← s
    narrow[1] ← s
    narrow[2] ← s
    mut tensor<f32, [3]> dst ← tf32[3] {{}}
    mut tensor<vector<f32, size 4>, [3]> out ← tensor<vector<f32, size 4>, [3]> {{}}
    let i32 pick ← ({pick}) ↦ i32
    {call}
    for from dst let value {{
        print value
    }}
}}
"#
    )
}

fn package_of(source: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create the fixture package");
    std::fs::create_dir(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"vector-cells\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write the manifest");
    std::fs::write(root.path().join("src/main.fab"), source).expect("write the source");
    root
}

fn run_program(call: &str, pick: i64) -> Result<Vec<String>, String> {
    let root = package_of(&program(call, pick));
    run_cpu(root.path(), &[])
}

fn assert_fault(result: Result<Vec<String>, String>) {
    let error = result.expect_err("a lane outside the vector is a device fault");
    assert!(error.contains("E_DEVICE_KERNEL_FAULT"), "{error}");
}

/// The four lane-form kernels of `c4-vector-expr` reduce each row's vector through `⋅`, `⊙`,
/// literal lane reads and the register lift, on the CPU device's KIR route.
#[test]
fn vector_expressions_run_on_the_cpu_device() {
    let lines = run_cpu(&corpus("c4-vector-expr"), &[]).expect("the CPU device runs the case");
    assert_eq!(
        lines,
        [
            "30.0", "14.0", "1.0", "100.0", "34.0", "0.5", "3.0", "1.0", "0.0", "90.0", "42.0",
            "3.0", "340.0"
        ]
    );
}

/// A gather of one lane of a table row chosen from data: in range it reads row lane zero, and a
/// row outside the table (shift 3 reaches row 5 of 5) is the bounds fault, not the next row.
#[test]
fn vector_gather_reads_a_row_and_faults_outside_the_table() {
    let package = corpus("c4-vector-gather-fault");
    assert_eq!(
        run_cpu(&package, &["0"]).expect("the CPU device runs the gather"),
        ["0.0", "0.0"]
    );
    assert_fault(run_cpu(&package, &["3"]));
    assert_fault(run_cpu(&package, &["-1"]));
}

/// A run-time lane of a vector slot and of a vector cell reads the lane of its row.
#[test]
fn run_time_lanes_read_their_row() {
    for (call, pick, expected) in [
        ("slot_lane(src, pick, mut dst)", 1, ["2.0", "6.0", "14.0"]),
        ("slot_lane(src, pick, mut dst)", 3, ["4.0", "8.0", "16.0"]),
        ("cell_lane(src, pick, mut dst)", 0, ["1.0", "5.0", "13.0"]),
        ("cell_lane(src, pick, mut dst)", 3, ["4.0", "8.0", "16.0"]),
        (
            "narrow_lane(narrow, pick, mut dst)",
            1,
            ["2.0", "2.0", "2.0"],
        ),
    ] {
        assert_eq!(
            run_program(call, pick).expect("the CPU device runs the kernel"),
            expected,
            "{call} at lane {pick}"
        );
    }
}

/// A lane past the vector's width, or below zero, is a fault of the vector's own width: lane 4
/// of a four-lane row is not lane 0 of the next row, and lane 2 of a two-lane row is not lane 0
/// of the next.
#[test]
fn a_lane_outside_the_vector_is_a_device_fault() {
    for (call, pick) in [
        ("slot_lane(src, pick, mut dst)", 4),
        ("slot_lane(src, pick, mut dst)", -1),
        ("cell_lane(src, pick, mut dst)", 4),
        ("cell_lane(src, pick, mut dst)", -1),
        ("narrow_lane(narrow, pick, mut dst)", 2),
        ("write_lane(src, pick, mut out)", 4),
    ] {
        assert_fault(run_program(call, pick));
    }
}

/// A vector slot copied from a row, one lane written through a run-time index, and stored back
/// as a row touches only that lane of each row.
#[test]
fn a_written_lane_changes_only_its_lane() {
    let lines = run_program("write_lane(src, pick, mut out)\n    pack(out, mut dst)", 1)
        .expect("the CPU device runs the kernels");
    // 1 + 10 * 9 + 100 * 3 + 1000 * 4, and the same with the other rows' lanes.
    assert_eq!(lines, ["4391.0", "8795.0", "17603.0"]);
    let lines = run_program("write_lane(src, pick, mut out)\n    pack(out, mut dst)", 3)
        .expect("the CPU device runs the kernels");
    assert_eq!(lines, ["9321.0", "9765.0", "10653.0"]);
}

/// The scalar register lift and lane reads over a vector built lane-wise.
#[test]
fn lane_wise_vector_arithmetic_runs_on_the_cpu_device() {
    // 2 * row[3] + 2 * row[0] - row[1] for each row.
    let lines = run_program("lifted(src, mut dst)", 0).expect("the CPU device runs the kernel");
    assert_eq!(lines, ["8.0", "20.0", "44.0"]);
}

/// Every printer prints every lane kernel of the program: the dump names a refusal as
/// `KIR refused <kernel>` or `printer refused <target>`, and only the WGSL printer (which has no
/// `i64`) refuses a lane kernel.
#[test]
fn every_printer_prints_the_vector_lane_kernels() {
    let root = package_of(&program("lifted(src, mut dst)", 0));
    let config = Config::default().with_target(radix::module::codegen::Target::MirClif);
    for (input, kernels) in [
        (root.path().to_path_buf(), 6),
        (corpus("c4-vector-expr"), 4),
    ] {
        let dump = format!(
            "\n{}",
            crate::package::device_kernels::inspect(&config, &input)
                .expect("the inspection builds the device program")
        );
        assert!(
            dump.lines()
                .filter(|line| line.starts_with("target "))
                .count()
                >= 4,
            "{dump}"
        );
        let mut refused: Vec<&str> = dump
            .lines()
            .filter(|line| line.starts_with("printer refused"))
            .collect();
        refused.retain(|line| !line.starts_with("printer refused wgsl"));
        assert!(refused.is_empty(), "{refused:?}");
        let lane_refusals: Vec<&str> = dump
            .lines()
            .filter(|line| line.starts_with("KIR refused") && line.contains("lane kernel form"))
            .collect();
        assert!(lane_refusals.is_empty(), "{lane_refusals:?}");
        for target in ["cranelift", "metal", "nvptx-sm80", "amdgcn-gfx942"] {
            let section = dump
                .split("\ntarget ")
                .find(|section| section.starts_with(target))
                .unwrap_or_else(|| panic!("the dump has no `{target}` section"));
            assert!(
                section.matches("\nprogram k").count() >= kernels,
                "{target}: {kernels} lane kernels expected"
            );
        }
    }
}
