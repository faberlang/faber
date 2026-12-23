//! Reused conversation handles transfer by cloning their shared Rust handle.

use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn reused_channel_arguments_keep_the_caller_handle() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().expect("temporary source");
    let input = dir.path().join("channel.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
fn verify(channel lease) → signed ⇥ value {
    let signed reported ↤ lease
    return reported
}
fn reuse(channel lease) → channel ⇥ value {
    let signed first ← verify(lease)
    let signed second ← verify(lease)
    return lease
}
fn inspect(channel lease) {}
fn borrow(channel lease) { inspect(lease) }
main {}
"#,
    )
    .expect("write fixture");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(input)
        .output()
        .expect("emit HIR");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hir = String::from_utf8(output.stdout).expect("UTF-8 HIR");
    let code = emit_rust_document(&hir).expect("emit Rust").code;
    assert_eq!(code.matches("verify(p_lease.clone())").count(), 2, "{code}");
    assert!(code.contains("inspect(&(*p_lease))"), "{code}");
    build_rust_document(&hir).expect("build emitted Rust");
}
