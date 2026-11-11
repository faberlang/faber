//! Kernel-free dense tensor host execution on the Cranelift JIT.

use std::fs;
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

#[test]
fn host_tensor_create_get_set_and_sum_matches_reference() {
    let dir = tempfile::tempdir().expect("scratch");
    let variants = [
        (
            "f64",
            "tf64",
            "(i % 7) ↦ f64",
            "x[i] * 2.0 + 1.0",
            "28666.0\n",
        ),
        (
            "f32",
            "tf32",
            "(i % 7) ↦ f32",
            "x[i] * 2.0 + 1.0",
            "28666.0\n",
        ),
        ("i64", "ti64", "i % 7", "x[i] * 2 + 1", "28666\n"),
    ];

    for (name, tensor_type, first_value, second_value, expected_stdout) in variants {
        let path = dir.path().join(format!("{name}.fab"));
        let source = format!(
            "main {{\n    mut {tensor_type}[4096] x ← {tensor_type}[4096] {{}}\n    for range 0 ‥ 4096 let i {{\n        x[i] ← {first_value}\n    }}\n    for range 0 ‥ 4096 let i {{\n        x[i] ← {second_value}\n    }}\n    print x.sum()\n}}\n"
        );
        fs::write(&path, source).expect("write tensor program");

        let jit = faber()
            .args(["run", "--strict-engine"])
            .arg(&path)
            .output()
            .expect("run strict JIT");
        let reference = faber()
            .args(["run", "--device", "reference"])
            .arg(&path)
            .output()
            .expect("run reference");
        let jit_stdout = String::from_utf8(jit.stdout).expect("JIT stdout is UTF-8");
        let reference_stdout =
            String::from_utf8(reference.stdout).expect("reference stdout is UTF-8");
        let jit_stderr = String::from_utf8_lossy(&jit.stderr);
        let reference_stderr = String::from_utf8_lossy(&reference.stderr);

        assert!(
            jit.status.success(),
            "{name} strict JIT failed: {jit_stderr}"
        );
        assert!(
            reference.status.success(),
            "{name} reference failed: {reference_stderr}"
        );
        assert!(
            !jit_stderr.contains("ENGINE001"),
            "{name} fell back from strict JIT: {jit_stderr}"
        );
        assert_eq!(
            jit_stdout.as_bytes(),
            expected_stdout.as_bytes(),
            "{name} stdout value"
        );
        assert_eq!(
            jit_stdout.as_bytes(),
            reference_stdout.as_bytes(),
            "{name} stdout"
        );
    }
}

/// BF16 cells must be rounded before the shared transport sees them. These values include
/// both tie directions, values needing rounding, a signed value and an arithmetic store;
/// exact dyadics alone (as in the GEMV proof) would hide an F32-only carrier bug.
#[test]
fn bf16_host_tensor_stores_and_flat_lists_match_reference() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("bf16.fab");
    fs::write(
        &path,
        r#"main {
    mut tbf16[12] x ← tensor<bf16, [12]> {}
    x[0] ← 0.1 ↦ bf16
    x[1] ← 257.0 ↦ bf16
    x[2] ← 1.00390625 ↦ bf16
    x[3] ← 1.01171875 ↦ bf16
    x[4] ← -0.1 ↦ bf16
    x[5] ← (x[0] * 3.0) ↦ bf16
    let f64 positive ← ∞
    let f64 negative ← -∞
    let f64 quiet ← nan
    x[8] ← positive ↦ bf16
    x[9] ← negative ↦ bf16
    x[10] ← quiet ↦ bf16
    x[11] ← -0.0 ↦ bf16
    print x.flatten()
    let list<bf16> values ← [0.1 ↦ bf16, 1.00390625 ↦ bf16, 1.01171875 ↦ bf16]
    let tbf16[3] y ← values ↦ tensor<bf16, [3]>
    print y.flatten()
    print y.sum()
    let tbf16[3] filled ← y.fill(0.1 ↦ bf16)
    print filled.flatten()
    print y.flatten()
    mut tbf16[3] inplace ← tensor<bf16, [3]> {}
    let tbf16[3] alias ← inplace
    inplace.fill(257.0 ↦ bf16)
    print alias.flatten()
}
"#,
    )
    .expect("write BF16 host program");
    let jit = faber()
        .args(["run", "--strict-engine"])
        .arg(&path)
        .output()
        .expect("run BF16 JIT");
    let reference = faber()
        .args(["run", "--device", "reference"])
        .arg(&path)
        .output()
        .expect("run BF16 reference");
    assert!(
        jit.status.success(),
        "JIT: {}",
        String::from_utf8_lossy(&jit.stderr)
    );
    assert!(
        reference.status.success(),
        "reference: {}",
        String::from_utf8_lossy(&reference.stderr)
    );
    assert_eq!(jit.stdout, reference.stdout, "BF16 store rounding");
    assert_eq!(
        jit.stdout,
        b"[0.100097656, 256.0, 1.0, 1.015625, -0.100097656, 0.30078125, 0.0, 0.0, inf, -inf, NaN, -0.0]\n[0.100097656, 1.0, 1.015625]\n2.1157227\n[0.100097656, 0.100097656, 0.100097656]\n[0.100097656, 1.0, 1.015625]\n[256.0, 256.0, 256.0]\n"
    );
}
