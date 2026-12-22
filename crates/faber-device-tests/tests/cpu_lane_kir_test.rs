#![cfg(feature = "private-tests")]
//! Lane kernels on the CPU device run through KIR when KIR takes them, and the run stats name
//! the path each kernel took (design unit 9b).
//!
//! The package has two lane kernels. `fill` is plain. `floor_all` declares an error channel, so it
//! has a fault record, which its KIR stage writes. Both launch through KIR, so their calls appear
//! in `device.kir.launches`, and the CPU device names no kernel as left to another path. Both give
//! the program's own output.

use std::fs;
use std::process::{Command, Stdio};

const SOURCE: &str = r#"@ kernel
@ public
fn fill(mut tensor<f32, [8]> f, f32 value) → void {
    for from f at [i] thread lane let old {
        f[[i]] ← value
    }
}

@ kernel
@ public
fn floor_all(tensor<f32, [8]> x, mut tensor<i32, [8]> oi) → void ⇥ string {
    for from x at [i] thread lane let v {
        oi[[i]] ← v ↦ i32 via floor
    }
}

@ cli "cpu-lane-kir"
@ operand signed rounds
main args args {
    mut tensor<f32, [8]> x ← tf32[8] {}
    mut tensor<i32, [8]> oi ← ti32[8] {}
    for range 0 ‥ args.rounds let r {
        fill(mut x, 2.75)
    }
    floor_all(x, mut oi)
    print oi[[3]]
    fill(mut x, 3.0e10)
    do {
        floor_all(x, mut oi)
        print "converted"
    }
    catch err {
        print err
    }
}
"#;

#[test]
fn cpu_device_runtime_size_transpose_matches_the_oracle() {
    let package = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/runtime-transpose");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu"])
        .arg(&package)
        .args(["--", "2", "3"])
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert_eq!(stdout, "0.0\n10.0\n1.0\n11.0\n2.0\n12.0\n");
    assert!(
        stderr
            .lines()
            .any(|line| line.starts_with("device: selected backend `cpu`")),
        "CPU-device receipt missing: {stderr}"
    );
}

#[test]
fn a_plain_lane_kernel_and_a_faulting_one_both_launch_through_kir() {
    let directory = tempfile::tempdir().expect("create package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(source.join("main.fab"), SOURCE).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "cpu-lane-kir"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .args(["--", "3"])
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    // The stats receipt lines come first; the program's own lines are the rest.
    assert!(
        stdout.ends_with("2\nfloat to integer conversion out of range\n"),
        "stdout={stdout:?}"
    );

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 2, "{kir}");
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    // `fill` ran three rounds and once more for the out-of-range value; `floor_all` ran twice,
    // the second time through the fault record the program catches.
    let mut calls: Vec<u64> = launches
        .iter()
        .map(|launch| launch["calls"].as_u64().expect("calls"))
        .collect();
    calls.sort_unstable();
    assert_eq!(calls, [2, 4], "{kir}");
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
}

// The CPU partitions share one store, so these runs prove lane-grid execution and completed
// partition coverage, not slab allocation or cross-partition gathers.
#[test]
fn cpu_two_lane_kernels_match_one_partition_with_uneven_workgroups() {
    two_lane_kernels_match_one_partition(129);
}

#[test]
fn cpu_two_lane_kernels_match_one_partition_with_an_idle_partition() {
    two_lane_kernels_match_one_partition(1);
}

fn two_lane_kernels_match_one_partition(cells: u64) {
    let directory = tempfile::tempdir().expect("create two-kernel package");
    let source_dir = directory.path().join("src");
    fs::create_dir_all(&source_dir).expect("create source directory");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "cpu-slab-read"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write package manifest");
    fs::write(
        source_dir.join("main.fab"),
        format!(
            r#"@ public
kernel produce(tf32[{cells}] domain, mut tf32[{cells}] stage) → void {{
    for from domain at [i] thread lane let ? {{
        stage[[i]] ← (i ↦ f32) + 1.0
    }}
}}

@ public
kernel consume(tf32[{cells}] stage, mut tf32[{cells}] output) → void {{
    for from stage at [i] thread lane let value {{
        output[[i]] ← value * 2.0
    }}
}}

main {{
    let tf32[{cells}] domain ← tf32[{cells}] {{}}
    mut tf32[{cells}] stage ← tf32[{cells}] {{}}
    mut tf32[{cells}] output ← tf32[{cells}] {{}}
    produce(domain, mut stage)
    consume(stage, mut output)
    print output
}}
"#
        ),
    )
    .expect("write two-kernel source");
    let run = |partitions: &str| {
        let stats = directory.path().join(format!("stats-{partitions}.json"));
        let output = Command::new(crate::support::faber_bin::faber_bin())
            .args([
                "run",
                "--device",
                "cpu",
                "--partitions",
                partitions,
                "--stats-file",
            ])
            .arg(&stats)
            .arg(directory.path())
            .stdin(Stdio::null())
            .output()
            .expect("run CPU package");
        (output, stats)
    };
    let (unspanned, _) = run("1");
    assert!(
        unspanned.status.success(),
        "stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&unspanned.stdout),
        String::from_utf8_lossy(&unspanned.stderr)
    );
    let (spanned, stats) = run("2");
    assert!(
        spanned.status.success(),
        "stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&spanned.stdout),
        String::from_utf8_lossy(&spanned.stderr)
    );
    // Stats receipts contain timings, so compare the program-owned tensor output line.
    let program_output = |stdout: &[u8]| {
        String::from_utf8_lossy(stdout)
            .lines()
            .last()
            .expect("tensor output")
            .to_owned()
    };
    assert_eq!(
        program_output(&spanned.stdout),
        program_output(&unspanned.stdout)
    );
    let expected = (1..=cells)
        .map(|i| format!("{}.0", i * 2))
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(program_output(&spanned.stdout), format!("[{expected}]"));
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 2, "{kir}");
    assert!(
        launches
            .iter()
            .all(|launch| launch["calls"] == 1 && launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
    let cpu = &artifact["device"]["runtime"]["cpu_partitions"];
    assert_eq!(cpu["partitions"], 2, "{cpu}");
    assert_eq!(cpu["memory_model"], "shared-store", "{cpu}");
    let coverage = cpu["launches"].as_array().expect("CPU launch coverage");
    assert_eq!(coverage.len(), 2, "{cpu}");
    assert_ne!(coverage[0]["entry"], coverage[1]["entry"], "{cpu}");
    let groups = cells.div_ceil(64);
    for launch in coverage {
        assert_eq!(launch["workgroups"], groups, "{launch}");
        assert_eq!(launch["complete"], true, "{launch}");
        assert_eq!(launch["faulted"], false, "{launch}");
        let partitions = launch["partitions"].as_array().expect("partition coverage");
        assert_eq!(partitions.len(), if groups > 1 { 2 } else { 1 }, "{launch}");
        let mut next = 0;
        for (index, partition) in partitions.iter().enumerate() {
            assert_eq!(partition["partition"], index, "{launch}");
            assert_eq!(partition["completed"], partition["scheduled"], "{launch}");
            let range = partition["completed"].as_array().expect("completed range");
            assert_eq!(range[0], next, "{launch}");
            next = range[1].as_u64().expect("completed end");
            assert!(
                next > range[0].as_u64().expect("completed start"),
                "{launch}"
            );
        }
        assert_eq!(next, groups, "{launch}");
    }
}

/// A kernel in a wrapping integer word launches through KIR and gives the reference hash: the
/// ring product of two 32-bit words is reduced at the store, so the result is the wrapped word.
#[test]
fn a_wrapping_word_kernel_launches_through_kir_and_gives_the_reference_hash() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    let case = root.join("reference/kernel/wrapping-u32-lane-hash.fab");
    let directory = tempfile::tempdir().expect("create stats directory");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(&case)
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.ends_with("3235911000.0\n984285300.0\n2514390500.0\n2499183900.0\n"),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 1, "{kir}");
    assert_eq!(launches[0]["target"], "cranelift", "{kir}");
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
}

/// An unsigned 32-bit product can pass `2^63 - 1`: the kernel launches through KIR and still
/// computes the exact wide product, not a wrapped one.
#[test]
fn an_unsigned_product_kernel_launches_through_kir_and_computes_the_wide_product() {
    let source = r#"@ kernel
@ public
fn umul(tensor<u32, [4]> a, mut tensor<f32, [4]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← (x * x) ↦ f32
    }
}

@ cli "cpu-lane-kir-umul"
@ operand signed unused
main args args {
    let list<u32> al ← [3, 4, 4294967295, 2]
    let tensor<u32, [4]> a ← al ↦ tensor<u32, [4]>
    mut tensor<f32, [4]> o ← tf32[4] {}
    umul(a, mut o)
    print o[[0]]
    print o[[2]]
}
"#;
    let directory = tempfile::tempdir().expect("create package");
    let src = directory.path().join("src");
    fs::create_dir_all(&src).expect("create source directory");
    fs::write(src.join("main.fab"), source).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        "[package]\nname = \"cpu-lane-kir-umul\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .args(["--", "0"])
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    // 4294967295 squared is 2^64 - 2^33 + 1: about 1.8446744e19 as an f32, not a wrapped word.
    assert!(
        stdout.ends_with("9.0\n18446744000000000000.0\n"),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 1, "{kir}");
    assert_eq!(launches[0]["target"], "cranelift", "{kir}");
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
}

/// A record built in the lane (field writes, a nested record, an integer field) runs through KIR
/// on the CPU device, scalarized to one variable per field. The old native path has no record
/// locals, so the kernel runs only through KIR.
#[test]
fn a_record_local_in_a_lane_kernel_launches_through_kir() {
    let case = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/kir-lane-records");
    let directory = tempfile::tempdir().expect("create stats directory");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(&case)
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.ends_with("7.0\n15.0\n43.0\n147.0\n"),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 1, "{kir}");
    assert_eq!(launches[0]["target"], "cranelift", "{kir}");
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
}

/// A kernel the native-body ABI cannot bind (a generated backward companion over tensor
/// parameters) is admitted by the CPU image and launches through KIR: every launch is KIR's, none
/// is left to another path, and the package's own assertions hold. No GPU is involved.
#[test]
fn a_kernel_the_native_abi_cannot_bind_launches_through_kir() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    let case = root.join("device/air-lane-vjp");
    let directory = tempfile::tempdir().expect("create stats directory");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(&case)
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.ends_with("PASS: all 32 gradient elements match the hand-derived VJP\n"),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert!(!launches.is_empty(), "{kir}");
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
}

#[test]
fn comma_head_matches_plain_nested_loops_in_cpu_device_package() {
    let directory = tempfile::tempdir().expect("create comma-head package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(
        source.join("main.fab"),
        r#"@ public
kernel fill_comma(ti32[2] rows, ti32[3] cols, mut ti32[2, 3] out) → void {
    for from rows, from cols at [i, j] thread lane let row, col {
        out[[i, j]] ← row * 10 + col
    }
}

@ public
kernel fill_nested(ti32[2] rows, ti32[3] cols, mut ti32[2, 3] out) → void {
    for from rows at [i] let row {
        for from cols at [j] let col {
            out[[i, j]] ← row * 10 + col
        }
    }
}

main {
    let ti32[2] rows ← [10, 20] ↦ tensor<i32, [2]>
    let ti32[3] cols ← [1, 2, 3] ↦ tensor<i32, [3]>
    mut ti32[2, 3] comma ← ti32[2, 3] {}
    mut ti32[2, 3] nested ← ti32[2, 3] {}
    fill_comma(rows, cols, mut comma)
    fill_nested(rows, cols, mut nested)
    print comma
    print nested
}
"#,
    )
    .expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "range-comma-head"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.ends_with("[101, 102, 103, 201, 202, 203]\n[101, 102, 103, 201, 202, 203]\n"),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(
        launches.len(),
        2,
        "both compared kernels must launch through KIR: {kir}"
    );
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "unexpected KIR fallback: {kir}"
    );
}

#[test]
fn lockstep_head_matches_plain_nested_loops_in_cpu_device_package() {
    let directory = tempfile::tempdir().expect("create lockstep-head package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    let exemplar = include_str!("../../../corpus/reference/keyword/itera/filum-lockstep-head.fab");
    let (program, expected) = exemplar
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap();
    fs::write(source.join("main.fab"), program).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "lockstep-lane-head"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(stdout.ends_with(expected), "stdout={stdout:?}");
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(
        launches.len(),
        4,
        "all compared kernels must launch through KIR: {kir}"
    );
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "unexpected KIR fallback: {kir}"
    );
}

#[test]
fn dynamic_shape_comma_head_and_rank2_shaped_loop_run_through_cpu_kir() {
    let directory = tempfile::tempdir().expect("create dynamic comma-head package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(
        source.join("main.fab"),
        r#"@ public
kernel fill_comma<size N, size M>(tensor<i32, [N]> rows, tensor<i32, [M]> cols, mut tensor<i32, [N, M]> out) → void {
    for from rows, from cols at [i, j] thread lane let row, col {
        out[[i, j]] ← row * 10 + col
    }
}

@ public
kernel copy_rank2<size N, size M>(tensor<i32, [N, M]> src, mut tensor<i32, [N, M]> out) → void {
    for from src at [i, j] let cell {
        out[[i, j]] ← cell
    }
}

main {
    let ti32[2] rows ← [10, 20] ↦ tensor<i32, [2]>
    let ti32[3] cols ← [1, 2, 3] ↦ tensor<i32, [3]>
    mut ti32[2, 3] comma ← ti32[2, 3] {}
    mut ti32[2, 3] copied ← ti32[2, 3] {}
    fill_comma(rows, cols, mut comma)
    copy_rank2(comma, mut copied)
    print comma
    print copied
}
"#,
    )
    .expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "dynamic-range-comma-head"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.ends_with("[101, 102, 103, 201, 202, 203]\n[101, 102, 103, 201, 202, 203]\n"),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(
        launches.len(),
        2,
        "both dynamic-shape kernels must launch through KIR: {kir}"
    );
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "unexpected KIR fallback: {kir}"
    );
}

#[test]
fn range_coord_and_multi_ex_comma_heads_match_plain_nested_loops_on_cpu_kir() {
    let directory = tempfile::tempdir().expect("create range-apud comma-head package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(
        source.join("main.fab"),
        r#"@ public
kernel fill_mixed(ti32[2] rows, mut ti32[2, 3] out) → void {
    for from rows, range 0 ‥ 3 at [i, j] thread lane let row, col {
        out[[i, j]] ← row * 10 + col + j
    }
}

@ public
kernel fill_nested(ti32[2] rows, mut ti32[2, 3] out) → void {
    for from rows at [i] let row {
        for range 0 ‥ 3 at [j] let col {
            out[[i, j]] ← row * 10 + col + j
        }
    }
}

@ public
kernel fill_two_ex(ti32[2, 2] a, ti32[2, 2] b, mut ti32[2, 2, 2, 2] out) → void {
    for from a, from b at [r1, c1, r2, c2] thread lane let va, vb {
        out[[r1, c1, r2, c2]] ← va * 10 + vb + r1 + c2
    }
}

fn host_ranges() → list<signed> {
    mut list<signed> out ← []
    for range 0 ‥ 2, range 0 ‥ 3 at [i, j] let r, c {
        out.append((r + 1) * 100 + c + j + (i - r))
    }
    return out
}

main {
    let ti32[2] rows ← [10, 20] ↦ tensor<i32, [2]>
    mut ti32[2, 3] mixed ← ti32[2, 3] {}
    mut ti32[2, 3] nested ← ti32[2, 3] {}
    fill_mixed(rows, mut mixed)
    fill_nested(rows, mut nested)
    let ti32[2, 2] a ← [[1, 2], [3, 4]] ↦ tensor<i32, [2, 2]>
    let ti32[2, 2] b ← [[5, 6], [7, 8]] ↦ tensor<i32, [2, 2]>
    mut ti32[2, 2, 2, 2] product ← ti32[2, 2, 2, 2] {}
    fill_two_ex(a, b, mut product)
    print mixed
    print nested
    print host_ranges()
    print product[[1, 0, 1, 1]]
}
"#,
    )
    .expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "range-apud-comma-head"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(crate::support::faber_bin::faber_bin())
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.ends_with(
            "[100, 102, 104, 200, 202, 204]\n[100, 102, 104, 200, 202, 204]\n[100, 102, 104, 200, 202, 204]\n40\n"
        ),
        "stdout={stdout:?}"
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(
        launches.len(),
        3,
        "all three kernels must launch through KIR: {kir}"
    );
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "unexpected KIR fallback: {kir}"
    );
}
