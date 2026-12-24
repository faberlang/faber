//! Loop coordinates remain plain integers when stored in optional locals.
use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn optional_coordinate_stores() {
    let faber = std::env::var_os("FABER")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
        })
        .expect("set FABER to a Faber executable");
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("coordinate.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
fn best(list<signed> values, signed ∪ none initial) → signed ∪ none {
    mut signed ∪ none best_idx ← initial
    mut signed best_size ← 100
    for from values at [i] let value {
        if value ≺ best_size {
            best_idx ← i
            best_size ← value
        }
    }
    return best_idx
}
fn copy_optional(signed ∪ none source) → signed ∪ none {
    mut signed ∪ none result ← null
    result ← source
    return result
}
main {
    assert copy_optional(null) ≡ null
    assert best([], null) ≡ null
    let signed ∪ none nine ← 9
    let signed ∪ none one ← 1
    let signed ∪ none zero ← 0
    assert copy_optional(nine) ≡ nine
    assert best([], 9) ≡ nine
    assert best([8, 3, 3, 5], null) ≡ one
    assert best([4], null) ≡ zero
}
"#,
    )
    .unwrap();
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(input)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hir = String::from_utf8(output.stdout).unwrap();
    let code = emit_rust_document(&hir).unwrap().code;
    assert!(code.contains("Some(l_i)"), "{code}");
    let binary = build_rust_document(&hir).expect("type-check and build emitted Rust");
    let path = dir.path().join("coordinate");
    std::fs::write(&path, binary.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let output = Command::new(path).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
