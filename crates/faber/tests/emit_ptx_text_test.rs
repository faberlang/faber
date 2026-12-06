//! PTX and device-kernel inspection must not require CLI operands or execute main.
#![cfg(all(feature = "run", feature = "device-runtime", feature = "kir-ptx"))]

use std::io::Write;
use std::process::{Command, Stdio};

const SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel fill(mut tf32[4] out) {
    for from out at [i] thread lane let ? {
        out[[i]] ← 2.0
    }
}
@ cli "probe"
@ operand int n
main args args {
    mut tf32[4] out ← tf32[4] {}
    fill(mut out)
    print args.n
}
"#;

fn faber() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber"))
}

#[test]
fn ptx_text_and_debug_accept_cli_operands_in_file_and_package_modes() {
    let temp = tempfile::tempdir().unwrap();
    let src = temp.path().join("src");
    std::fs::create_dir(&src).unwrap();
    let entry = src.join("main.fab");
    std::fs::write(&entry, SOURCE).unwrap();
    std::fs::write(temp.path().join("faber.toml"), "[package]\nname = \"ptx-probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n").unwrap();
    for (flags, input) in [
        (&["--no-package"][..], &entry),
        (&["--package"][..], &temp.path().to_path_buf()),
    ] {
        let result = faber()
            .args(["emit", "-t", "ptx-text"])
            .args(flags)
            .arg(input)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = String::from_utf8(result.stdout).unwrap();
        assert_eq!(text.matches(".version ").count(), 1, "{text}");
        assert!(
            text.contains(".target sm_80") && text.contains(".entry "),
            "{text}"
        );
    }
    let file = temp.path().join("output.ptx");
    let result = faber()
        .args(["emit", "-t", "ptx-text", "--package", "-o"])
        .arg(&file)
        .arg(temp.path())
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.stdout.is_empty());
    assert!(std::fs::read_to_string(file).unwrap().contains(".entry "));
    let result = faber()
        .args(["debug", "device-kernels"])
        .arg(&entry)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(
        text.contains("target nvptx-sm80") && text.contains(".entry "),
        "{text}"
    );
    assert!(
        text.contains("target metal") && text.contains("kernel void"),
        "{text}"
    );
}

#[test]
fn ptx_text_stdin_and_empty_kernel_error() {
    let mut child = faber()
        .args(["emit", "-t", "ptx-text", "--no-package", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(SOURCE.as_bytes())
        .unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains(".entry "));
    let temp = tempfile::tempdir().unwrap();
    let entry = temp.path().join("main.fab");
    std::fs::write(&entry, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n").unwrap();
    let result = faber()
        .args(["emit", "-t", "ptx-text", "--no-package"])
        .arg(entry)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("requires at least one device kernel")
    );
}

#[test]
fn ptx_no_package_ignores_an_invalid_ancestor_manifest() {
    let temp = tempfile::tempdir().unwrap();
    let entry = temp.path().join("main.fab");
    std::fs::write(&entry, SOURCE).unwrap();
    std::fs::write(temp.path().join("faber.toml"), "this is not TOML = [").unwrap();
    let result = faber()
        .args(["emit", "-t", "ptx-text", "--no-package"])
        .arg(&entry)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains(".entry "));
    let result = faber()
        .args(["emit", "-t", "ptx-text", "--package"])
        .arg(temp.path())
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
}
