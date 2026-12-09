//! End-to-end CLI tests for `faber test --jobs` / `-j` parallel forked execution.

#![cfg(all(feature = "run", feature = "mir-clif"))]

use std::fs;
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

#[test]
fn faber_test_parallel_and_serial_jobs_preserve_order_and_verdicts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("parallel_cases.proba");
    fs::write(
        &src,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn double(int x) → int {\n    return x * 2\n}\n\ntest \"alpha\" {\n    assert double(3) ≡ 6\n}\ntest \"beta\" {\n    assert double(7) ≡ 14\n}\ntest \"gamma\" expect_failure {\n    assert double(2) ≡ 99\n}\ntest \"delta\" {\n    assert double(0) ≡ 0\n}\n",
    )
    .expect("write source");

    let serial = faber()
        .args(["test", "--no-package", "-j", "1"])
        .arg(&src)
        .output()
        .expect("run -j 1");
    assert!(
        serial.status.success(),
        "serial run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&serial.stdout),
        String::from_utf8_lossy(&serial.stderr),
    );

    let parallel = faber()
        .args(["test", "--no-package", "--jobs", "4"])
        .arg(&src)
        .output()
        .expect("run --jobs 4");
    assert!(
        parallel.status.success(),
        "parallel run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&parallel.stdout),
        String::from_utf8_lossy(&parallel.stderr),
    );

    let serial_names: Vec<&str> = std::str::from_utf8(&serial.stdout)
        .expect("utf8")
        .lines()
        .filter_map(|line| line.split(" (").next())
        .collect();
    let parallel_names: Vec<&str> = std::str::from_utf8(&parallel.stdout)
        .expect("utf8")
        .lines()
        .filter_map(|line| line.split(" (").next())
        .collect();
    assert_eq!(
        serial_names, parallel_names,
        "parallel execution must preserve deterministic inventory order and verdicts"
    );
    assert!(
        String::from_utf8_lossy(&parallel.stdout)
            .contains("test result: ok. 4 passed; 0 failed; 0 blocked; 0 skipped")
    );
}

#[test]
fn faber_test_parallel_fail_fast_stops_and_reports_failure() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("fail_fast.proba");
    fs::write(
        &src,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\ntest \"a_pass\" {\n    assert 1 + 1 ≡ 2\n}\ntest \"b_fail\" {\n    assert 1 + 1 ≡ 3\n}\ntest \"c_pass\" {\n    assert 2 + 2 ≡ 4\n}\n",
    )
    .expect("write source");

    let output = faber()
        .args(["test", "--no-package", "-j", "2", "--fail-fast"])
        .arg(&src)
        .output()
        .expect("run --fail-fast");
    assert!(!output.status.success(), "failing case must exit nonzero");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("FAIL") && stdout.contains("b_fail"),
        "expected failing case in stdout:\n{stdout}"
    );
}

#[test]
fn faber_test_parallel_fail_fast_preserves_prefix_with_repeat_and_flaky() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("fail_fast_prefix.proba");
    fs::write(
        &src,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\ntest \"first_single\" {\n    assert 1 + 1 ≡ 2\n}\ntest \"second_repeat\" repeat 2 {\n    assert 2 + 2 ≡ 4\n}\ntest \"third_single\" {\n    assert 3 + 3 ≡ 6\n}\ntest \"fourth_flaky\" flaky 1 {\n    assert true\n}\ntest \"fifth_after\" {\n    assert 4 + 4 ≡ 8\n}\n",
    )
    .expect("write source");

    let serial = faber()
        .args(["test", "--no-package", "-j", "1", "--fail-fast"])
        .arg(&src)
        .output()
        .expect("run -j 1 --fail-fast");
    let parallel = faber()
        .args(["test", "--no-package", "-j", "4", "--fail-fast"])
        .arg(&src)
        .output()
        .expect("run -j 4 --fail-fast");
    assert!(!serial.status.success());
    assert!(!parallel.status.success());

    let serial_names: Vec<&str> = std::str::from_utf8(&serial.stdout)
        .expect("utf8")
        .lines()
        .filter_map(|line| line.split(" (").next())
        .collect();
    let parallel_names: Vec<&str> = std::str::from_utf8(&parallel.stdout)
        .expect("utf8")
        .lines()
        .filter_map(|line| line.split(" (").next())
        .collect();
    assert_eq!(
        serial_names, parallel_names,
        "parallel --fail-fast must run earlier single and repeat cases before stopping on planned failure"
    );
    let parallel_out = String::from_utf8_lossy(&parallel.stdout);
    assert!(parallel_out.contains("first_single"));
    assert!(parallel_out.contains("second_repeat"));
    assert!(parallel_out.contains("third_single"));
    assert!(parallel_out.contains("fourth_flaky"));
    assert!(!parallel_out.contains("fifth_after"));
}

#[test]
fn faber_test_parallel_fail_fast_runs_repeat_before_later_single_failure() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("fail_fast_repeat.proba");
    fs::write(
        &src,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\ntest \"first_single\" {\n    assert 1 + 1 ≡ 2\n}\ntest \"second_repeat\" repeat 2 {\n    assert 2 + 2 ≡ 4\n}\ntest \"third_fail\" {\n    assert 1 + 1 ≡ 3\n}\ntest \"fourth_after\" {\n    assert 4 + 4 ≡ 8\n}\n",
    )
    .expect("write source");

    let output = faber()
        .args(["test", "--no-package", "-j", "4", "--fail-fast"])
        .arg(&src)
        .output()
        .expect("run -j 4 --fail-fast");
    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("first_single"),
        "missing first_single:\n{stdout}"
    );
    assert!(
        stdout.contains("second_repeat"),
        "missing second_repeat:\n{stdout}"
    );
    assert!(
        stdout.contains("FAIL") && stdout.contains("third_fail"),
        "missing third_fail:\n{stdout}"
    );
}

#[test]
fn faber_test_jobs_zero_exits_usage_error() {
    let output = faber()
        .args(["test", "--jobs", "0"])
        .output()
        .expect("run --jobs 0");
    assert!(!output.status.success(), "--jobs 0 must fail closed");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("positive"),
        "expected positive worker message, got: {stderr}"
    );
}

#[test]
fn faber_test_shared_jit_handles_host_tensor_cases_in_serial_and_parallel() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("host_tensors.proba");
    fs::write(
        &src,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "fn sum4(tensor<f32, [4]> xs) → f32 {\n",
            "    return xs[[0]] + xs[[1]] + xs[[2]] + xs[[3]]\n",
            "}\n",
            "test \"tensor_one\" {\n",
            "    let list<f32, [4]> vals ← [1.0, 2.0, 3.0, 4.0]\n",
            "    let tensor<f32, [4]> t ← vals ↦ tensor<f32, [4]>\n",
            "    assert sum4(t) ≡ 10.0\n",
            "}\n",
            "test \"tensor_two\" {\n",
            "    let list<f32, [4]> vals ← [2.0, 4.0, 6.0, 8.0]\n",
            "    let tensor<f32, [4]> t ← vals ↦ tensor<f32, [4]>\n",
            "    assert sum4(t) ≡ 20.0\n",
            "}\n",
            "test \"tensor_three\" expect_failure {\n",
            "    let list<f32, [4]> vals ← [1.0, 1.0, 1.0, 1.0]\n",
            "    let tensor<f32, [4]> t ← vals ↦ tensor<f32, [4]>\n",
            "    assert sum4(t) ≡ 99.0\n",
            "}\n",
        ),
    )
    .expect("write source");

    for args in [
        vec!["test", "--no-package", "--device", "auto", "-j", "1"],
        vec!["test", "--no-package", "--device", "auto", "-j", "4"],
    ] {
        let output = faber()
            .args(&args)
            .arg(&src)
            .output()
            .expect("run tensor tests");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "args={args:?} failed:\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            stdout.contains("test result: ok. 3 passed; 0 failed; 0 blocked; 0 skipped"),
            "unexpected summary for args={args:?}:\n{stdout}"
        );
    }
}

#[cfg(feature = "test-device")]
#[test]
fn faber_test_shared_jit_runs_cpu_kernel_cases_in_serial_and_parallel() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("cpu_kernels.proba");
    fs::write(
        &src,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\n",
            "kernel floornum<size N>(tensor<f32, [N]> qs, mut tensor<i32, [N]> cells) → void {\n",
            "    for from qs at [i] thread lane let q {\n",
            "        cells[[i]] ← q ↦ i32 via floor ⊥ 0\n",
            "    }\n",
            "}\n",
            "@ public\n",
            "kernel scale_add<size N>(tensor<f32, [N]> xs, mut tensor<f32, [N]> out, f32 s, f32 bias) → void {\n",
            "    for from xs at [i] thread lane let x {\n",
            "        out[[i]] ← x * s + bias\n",
            "    }\n",
            "}\n",
            "test \"kernel_a\" {\n",
            "    let list<f32, [4]> vals ← [1.9, -0.5, 7.0, 0.25]\n",
            "    let tensor<f32, [4]> qs ← vals ↦ tensor<f32, [4]>\n",
            "    mut tensor<f32, [4]> scaled ← tf32[4] {}\n",
            "    scale_add(qs, mut scaled, 2.0, 1.0)\n",
            "    mut tensor<i32, [4]> cells ← ti32[4] {}\n",
            "    floornum(scaled, mut cells)\n",
            "    assert cells[[0]] ≡ 4\n",
            "    assert cells[[1]] ≡ 0\n",
            "    assert cells[[2]] ≡ 15\n",
            "    assert cells[[3]] ≡ 1\n",
            "}\n",
            "test \"kernel_b\" {\n",
            "    let list<f32, [4]> vals ← [3.9, 0.5, 2.0, 4.25]\n",
            "    let tensor<f32, [4]> qs ← vals ↦ tensor<f32, [4]>\n",
            "    mut tensor<f32, [4]> scaled ← tf32[4] {}\n",
            "    scale_add(qs, mut scaled, 2.0, 1.0)\n",
            "    mut tensor<i32, [4]> cells ← ti32[4] {}\n",
            "    floornum(scaled, mut cells)\n",
            "    assert cells[[0]] ≡ 8\n",
            "    assert cells[[1]] ≡ 2\n",
            "    assert cells[[2]] ≡ 5\n",
            "    assert cells[[3]] ≡ 9\n",
            "}\n",
            "test \"kernel_c\" expect_failure {\n",
            "    let list<f32, [4]> vals ← [1.0, 1.0, 1.0, 1.0]\n",
            "    let tensor<f32, [4]> qs ← vals ↦ tensor<f32, [4]>\n",
            "    mut tensor<i32, [4]> cells ← ti32[4] {}\n",
            "    floornum(qs, mut cells)\n",
            "    assert cells[[0]] ≡ 999\n",
            "}\n",
        ),
    )
    .expect("write source");

    let serial = faber()
        .args(["test", "--no-package", "--device", "cpu", "-j", "1"])
        .arg(&src)
        .output()
        .expect("run cpu -j 1");
    let parallel = faber()
        .args(["test", "--no-package", "--device", "cpu", "-j", "4"])
        .arg(&src)
        .output()
        .expect("run cpu -j 4");

    assert!(
        serial.status.success(),
        "cpu serial failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&serial.stdout),
        String::from_utf8_lossy(&serial.stderr),
    );
    assert!(
        parallel.status.success(),
        "cpu parallel failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&parallel.stdout),
        String::from_utf8_lossy(&parallel.stderr),
    );
    assert!(
        String::from_utf8_lossy(&parallel.stdout)
            .contains("test result: ok. 3 passed; 0 failed; 0 blocked; 0 skipped")
    );
}

#[test]
fn faber_test_shared_jit_isolates_refused_case_from_valid_siblings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("refusal_isolation.proba");
    fs::write(
        &src,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\n",
            "kernel bump<size N>(tensor<f32, [N]> qs, mut tensor<i32, [N]> cells) → void {\n",
            "    for from qs at [i] thread lane let q {\n",
            "        cells[[i]] ← q ↦ i32 via floor ⊥ 0\n",
            "    }\n",
            "}\n",
            "test \"valid_one\" {\n",
            "    assert 1 + 1 ≡ 2\n",
            "}\n",
            "test \"refused_kernel_under_auto\" {\n",
            "    let list<f32, [2]> vals ← [1.0, 2.0]\n",
            "    let tensor<f32, [2]> qs ← vals ↦ tensor<f32, [2]>\n",
            "    mut tensor<i32, [2]> cells ← ti32[2] {}\n",
            "    bump(qs, mut cells)\n",
            "    assert cells[[0]] ≡ 1\n",
            "}\n",
            "test \"valid_two\" {\n",
            "    assert 2 + 2 ≡ 4\n",
            "}\n",
            "test \"valid_three\" {\n",
            "    assert 3 + 3 ≡ 6\n",
            "}\n",
        ),
    )
    .expect("write source");

    let output = faber()
        .args(["test", "--no-package", "--device", "auto", "-j", "4"])
        .arg(&src)
        .output()
        .expect("run refusal isolation");
    assert!(
        !output.status.success(),
        "refused case must make suite nonzero"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("3 passed; 0 failed; 1 blocked; 0 skipped"),
        "valid siblings must still pass while the kernel case is blocked:\n{stdout}"
    );
}
