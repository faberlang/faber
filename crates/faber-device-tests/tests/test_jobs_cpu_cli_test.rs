//! CPU device-session parallel `faber test` integration test.

use std::fs;
use std::process::Command;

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

    let serial = Command::new(crate::support::faber_bin::faber_bin())
        .args(["test", "--no-package", "--device", "cpu", "-j", "1"])
        .arg(&src)
        .output()
        .expect("run cpu -j 1");
    let parallel = Command::new(crate::support::faber_bin::faber_bin())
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
