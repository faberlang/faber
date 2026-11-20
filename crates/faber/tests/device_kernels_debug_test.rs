//! The inspection command compiles only; it must not run the program's main.
#![cfg(all(feature = "runner", feature = "device", feature = "device-runtime"))]
use std::process::Command;

fn inspect(path: &std::path::Path, diff: bool) -> std::process::Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.args(["debug", "device-kernels"]).arg(path);
    if diff {
        command.arg("--diff");
    }
    command.output().expect("inspect process")
}

#[test]
fn source_without_kernels_is_reported_without_running_main() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("main.fab");
    std::fs::write(&file, "main { print 12345 }\n").unwrap();
    let result = inspect(&file, false);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        String::from_utf8(result.stdout).unwrap(),
        "no device kernels\n"
    );
}

#[test]
fn every_target_and_legacy_launch_is_visible_and_migration_gaps_are_named() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("main.fab");
    std::fs::write(
        &file,
        r#"
@ public
kernel fill(mut tf32[4] out) {
    for from out at [i] thread lane let ? {
        out[[i]] ← 2.0
    }
}
main {
    mut tf32[4] out ← tf32[4] {}
    fill(mut out)
    print out
}
"#,
    )
    .unwrap();
    let result = inspect(&file, false);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    for target in radix_kir::Target::builtins() {
        assert!(text.contains(&format!("target {}\n", target.id)), "{text}");
    }
    assert!(text.contains("KIR refused"), "{text}");
    assert!(
        text.contains("lane kernel` is not lowered to KIR yet"),
        "{text}"
    );
    assert!(text.contains("launch "), "{text}");
    assert!(text.contains("workgroup=["), "{text}");
    #[cfg(feature = "mir-metal")]
    assert!(text.contains("kernel void"), "{text}");
    let repeated = inspect(&file, false);
    assert_eq!(
        text,
        String::from_utf8(repeated.stdout).unwrap(),
        "stable output"
    );
    let diff = inspect(&file, true);
    assert!(diff.status.success());
    let diff = String::from_utf8(diff.stdout).unwrap();
    assert!(
        diff.contains("--- metal/legacy\n+++ metal/kir\n@@"),
        "{diff}"
    );
    assert!(diff.contains("+KIR refused"), "{diff}");
}

/// Row kernels lower through the constructor's own emitted body and
/// signature to KIR class programs that print for every GPU target: no row
/// kernel is refused on Metal, NVPTX or AMDGCN, and each names its buffers by
/// MIR binding.
#[test]
fn row_kernels_lower_to_kir_classes_that_print_on_every_gpu_target() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/row-norm-literal-shape/rms-layer-softmax-at-literal-shapes/main.fab",
    );
    let result = inspect(&path, false);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    for target in ["metal", "nvptx-sm80", "amdgcn-gfx942"] {
        let section = text
            .split("target ")
            .find(|s| s.starts_with(&format!("{target}\n")))
            .unwrap_or_else(|| panic!("no {target} section"));
        let narrow = section.matches(".narrow target=").count();
        let standard = section.matches(".standard target=").count();
        assert!(
            narrow >= 10 && narrow == standard,
            "{target}: {narrow} narrow, {standard} standard"
        );
        assert!(
            !section.contains(&format!("printer refused {target}")),
            "{section}"
        );
        assert!(section.contains("param buffer b0: f32 read"), "{target}");
        assert!(section.contains("param range rows"), "{target}");
    }
}
