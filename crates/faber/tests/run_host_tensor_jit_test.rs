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
