//! Single-lane kernels (no `thread lane` loop: one sequential call) through KIR.
//!
//! The CPU device runs them from the Cranelift KIR printer's one-lane program, so a run here
//! is that printer's output, and the expected values are computed by hand. Within one call a
//! read after a write of the same cell sees the write, float extrema follow IEEE minimum and
//! maximum, and an index outside its buffer is the device fault. `c4-vector-alias` `poke`
//! writes a component of a tensor row (`src[0][pick] ← v`), a form the MIR-to-Cranelift
//! path refuses, so its run proves the KIR route took the kernel. Every printer prints every
//! single-lane kernel of the program: the dump names a refusal as `KIR refused <kernel>`.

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

fn package_of(source: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create the fixture package");
    std::fs::create_dir(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"single-lane\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write the manifest");
    std::fs::write(root.path().join("src/main.fab"), source).expect("write the source");
    root
}

fn assert_fault(result: Result<Vec<String>, String>) {
    let error = result.expect_err("an index outside its buffer is a device fault");
    assert!(error.contains("E_DEVICE_KERNEL_FAULT"), "{error}");
}

/// Each statement reads what the one before it wrote, in the same call: the cell, the cell
/// through an index, a cell written twice, and a loop whose iteration reads the previous one's
/// store.
const CHAIN: &str = r#"
@ public
kernel chain(f32 scale, mut tensor<f32, [6]> t) → void {
    t[0] ← 5.0 * scale
    t[1] ← t[0] + 1.0
    t[2] ← t[1] * 2.0
    t[2] ← t[2] + t[0]
    let i32 lo ← 3
    let i32 hi ← 6
    for range lo ‥ hi let k {
        t[k] ← t[k - 1] + 1.0
    }
}

main {
    mut tensor<f32, [6]> t ← tf32[6] {}
    for range 0 ‥ 6 let i {
        t[i] ← 100.0
    }
    chain(2.0, mut t)
    for range 0 ‥ 6 let i {
        print t[i]
    }
}
"#;

/// A read after a write in one call sees the write: with scale 2, `t[0]` is 10, `t[1]` is 11,
/// `t[2]` is 22 then 32, and the loop counts up from there. A snapshot read would give 101 for
/// `t[1]`.
#[test]
fn a_read_after_a_write_sees_the_write() {
    let root = package_of(CHAIN);
    assert_eq!(
        run_cpu(root.path(), &[]).expect("the CPU device runs the kernel"),
        ["10.0", "11.0", "32.0", "33.0", "34.0", "35.0"]
    );
}

/// The two-call program of `c4-single-lane`: later iterations see earlier writes, and the second
/// call sees the first's.
#[test]
fn the_single_lane_case_prints_its_oracle() {
    assert_eq!(
        run_cpu(&corpus("c4-single-lane"), &[]).expect("the CPU device runs the case"),
        ["14.5", "18.0", "21.5", "4.0", "7.5", "9.5", "17.5", "28.0"]
    );
}

/// A packed vec3 lane load addresses scalar cell `3*k + lane`, and a whole-cell
/// copy preserves all three values. The `23.0` copied from cell 2 lane 2 would
/// instead read cell 3 lane 1 (`11.0`) with a 16-byte cell stride.
#[test]
fn packed_vec3_kernel_reads_and_copies_cells() {
    assert_eq!(
        run_cpu(&corpus("c5-packed-vec3"), &[]).expect("the CPU device runs packed vec3"),
        [
            "1.0", "2.0", "23.0", "4.0", "5.0", "6.0", "7.0", "9.0", "23.0", "4.0", "5.0", "6.0"
        ]
    );
}

/// The scalar minimum and maximum are the IEEE-754 minimum and maximum: a NaN operand gives NaN
/// from either side, and `-0.0` orders below `0.0`.
#[test]
fn scalar_extrema_are_ieee_minimum_and_maximum() {
    assert_eq!(
        run_cpu(&corpus("c4-scalar-extrema"), &[]).expect("the CPU device runs the case"),
        [
            "NaN", "NaN", "NaN", "NaN", "NaN", "NaN", "-0.0", "0.0", "-0.0", "0.0", "-3.0", "2.0"
        ]
    );
}

/// The in-range call prints; a read one past `src`, or a write one past `dst`, is the device
/// fault of the single lane, never a neighbouring cell.
#[test]
fn an_index_outside_its_buffer_is_a_device_fault() {
    let package = corpus("c4-single-lane-index-fault");
    assert!(run_cpu(&package, &["0", "0", "0"]).is_ok());
    assert_fault(run_cpu(&package, &["1", "0", "0"]));
    assert_fault(run_cpu(&package, &["0", "5", "0"]));
}

/// `poke` writes one component of a tensor-of-vectors row, which the MIR-to-Cranelift path
/// declines; with separate vectors per row (mode 1) only row 0 changes.
#[test]
fn a_component_write_runs_through_kir() {
    assert_eq!(
        run_cpu(&corpus("c4-vector-alias"), &["3", "1"]).expect("the CPU device runs poke"),
        [
            "1.0", "2.0", "3.0", "9.0", "1.0", "2.0", "3.0", "4.0", "4.0"
        ]
    );
}

/// Every printer prints every single-lane kernel as a one-lane program: no `single lane`
/// refusal, and each target section holds the kernel with launch `[1, 1, 1]`.
#[test]
fn every_printer_prints_the_single_lane_kernels() {
    let config = Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        crate::package::device_kernels::inspect(&config, &corpus("c4-single-lane"))
            .expect("the inspection builds the device program")
    );
    assert!(!dump.contains("`single lane` is not lowered"), "{dump}");
    for target in ["cranelift", "metal", "nvptx-sm80", "amdgcn-gfx942"] {
        let section = dump
            .split("\ntarget ")
            .find(|section| section.starts_with(target))
            .unwrap_or_else(|| panic!("the dump has no `{target}` section"));
        assert!(!section.contains("KIR refused"), "{target}: {section}");
        assert!(
            section.contains("workgroup=[1, 1, 1] grid=[1, 1, 1]"),
            "{target}: a one-lane launch"
        );
    }
}
