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
