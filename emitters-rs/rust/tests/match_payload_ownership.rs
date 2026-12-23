//! Matching a payload must leave the subject available for reads in the arm.

use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn reused_enum_subject_preserves_owned_payload() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().expect("temporary source");
    let input = dir.path().join("match_payload.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
union Node {
    List {
        list<string> items
    },
    Atom {
        string text
    }
}
fn compact(Node node) → string {
    match node {
        case List let items then return items.length() ↦ string
        case Atom let text then return text
    }
}
fn pretty(Node node) → string {
    match node {
        case List let items {
            let string label ← compact(node)
            mut string result ← label
            for from items let item { result ← result + item }
            return result
        }
        case _ then return compact(node)
    }
}
main {
    assert pretty(variant List { items ← ["a", "b"] }) ≡ "2ab"
    assert pretty(variant Atom { text ← "x" }) ≡ "x"
}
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
    let binary = build_rust_document(&hir).expect("build emitted Rust");
    assert!(code.contains("match &p_node"), "{code}");
    let path = dir.path().join("match_payload");
    std::fs::write(&path, binary.bytes).expect("write binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }
    let output = Command::new(path).output().expect("run binary");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
