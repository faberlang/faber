//! PTX and device-kernel inspection must not require CLI operands or execute main.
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
@ operand signed n
main args args {
    mut tf32[4] out ← tf32[4] {}
    fill(mut out)
    print args.n
}
"#;

fn faber(home: &std::path::Path) -> Command {
    let mut cmd = Command::new(crate::support::faber_bin::faber_bin());
    let fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cuda-emitter");
    let path = std::env::var_os("PATH").unwrap_or_default();
    cmd.env("HOME", home).env(
        "PATH",
        std::env::join_paths(std::iter::once(fixture.clone()).chain(std::env::split_paths(&path)))
            .unwrap(),
    );
    cmd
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
        let result = faber(temp.path())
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
    let result = faber(temp.path())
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
    let result = faber(temp.path())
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
    let temp = tempfile::tempdir().unwrap();
    let mut child = faber(temp.path())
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
    let entry = temp.path().join("main.fab");
    std::fs::write(&entry, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n").unwrap();
    let result = faber(temp.path())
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
    let result = faber(temp.path())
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
    let result = faber(temp.path())
        .args(["emit", "-t", "ptx-text", "--package"])
        .arg(temp.path())
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
}

#[test]
fn plugin_refusal_suppresses_artifacts_and_preserves_other_inspection_targets() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("probe.fab");
    let output = temp.path().join("out.ptx");
    std::fs::write(&input, SOURCE).unwrap();
    let refused = faber(temp.path())
        .env("MOCK_CUDA_REFUSAL", "1")
        .args(["emit", "-t", "ptx-text", "--no-package", "-o"])
        .arg(&output)
        .arg(&input)
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty() && !output.exists());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("mock CUDA refusal"));
    let inspection = faber(temp.path())
        .env("MOCK_CUDA_REFUSAL", "1")
        .args(["debug", "device-kernels"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(inspection.status.success());
    let dump = String::from_utf8(inspection.stdout).unwrap();
    assert!(dump.contains("printer refused nvptx-sm80") && dump.contains("kernel void"));
    assert!(!dump.contains("unpublished PTX"));
    let missing = faber(temp.path())
        .env("HOME", temp.path())
        .env("PATH", temp.path())
        .args(["debug", "device-kernels"])
        .arg(input)
        .output()
        .unwrap();
    assert!(missing.status.success());
    let dump = String::from_utf8(missing.stdout).unwrap();
    assert!(
        dump.contains("no executable `faber-emit-cuda`") && dump.contains("kernel void"),
        "{dump}"
    );
}

#[test]
fn inspection_refuses_mismatched_cuda_entries_and_binding_slots() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("probe.fab");
    std::fs::write(&input, SOURCE).unwrap();
    for (mode, expected) in [
        ("entry", "entries disagree"),
        ("slot", "incompatible parameter at slot"),
    ] {
        let output = faber(temp.path())
            .env("MOCK_CUDA_INVALID", mode)
            .args(["debug", "device-kernels"])
            .arg(&input)
            .output()
            .unwrap();
        assert!(output.status.success());
        let dump = String::from_utf8(output.stdout).unwrap();
        assert!(
            dump.contains("printer refused nvptx-sm80") && dump.contains(expected),
            "{dump}"
        );
    }
}

#[test]
fn module_with_wrong_entry_preserves_existing_output() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("probe.fab");
    let file = temp.path().join("probe.ptx");
    std::fs::write(&input, SOURCE).unwrap();
    std::fs::write(&file, "prior artifact").unwrap();
    let output = faber(temp.path())
        .env("MOCK_CUDA_INVALID", "entry")
        .args(["emit", "-t", "ptx-text", "-o"])
        .arg(&file)
        .arg(&input)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("CUDA module entries disagree"));
    assert!(output.stdout.is_empty());
    assert_eq!(std::fs::read_to_string(file).unwrap(), "prior artifact");
}
