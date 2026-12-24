//! Text values must agree on their owned Rust carrier at collection boundaries.
use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::{path::PathBuf, process::Command};

#[test]
fn literal_text_lists_and_optional_const_return_compile_and_run() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().expect("temporary source");
    let input = dir.path().join("text.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
const string REASON = "skipped"
fn reason() → string ∪ none { return REASON }
fn sink(string x) → signed { return x.length() }
fn bounded(string[1] x) → signed { return x.length() }
main {
    mut signed n ← 0
    for from ["a", "b", "acc"] let name { n ← n + sink(name) }
    for from ["a", "b", "c"] let name { n ← n + sink(name) }
    for from ["é", "🔥", "long"] let name { n ← n + sink(name) }
    let list<string> words ← ["x", "word"]
    for from words let name { n ← n + sink(name) }
    let list<string[1]> short ← ["a", "b"]
    assert short.length() ≡ 2
    for from short let name { n ← n + bounded(name) }
    assert n ≡ 21
    assert (reason() coalesce "none") ≡ "skipped"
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
    let binary = build_rust_document(&hir)
        .unwrap_or_else(|err| panic!("build emitted Rust: {err:?}\n{code}"));
    let path = dir.path().join("text");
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

#[test]
fn bounded_text_widens_without_consuming_source() {
    let faber = std::env::var_os("FABER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".faber/bin/faber")
        });
    let dir = tempfile::tempdir().expect("temporary source");
    let input = dir.path().join("bounded.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
fn widen(string[1] ch) → string {
    let string wide ← ch
    let string again ← ch
    assert wide ≡ again
    return wide
}
main {
    let string[1] ascii ← "a"
    let string[1] unicode ← "é"
    assert widen(ascii) ≡ "a"
    assert widen(unicode) ≡ "é"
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
    let binary = build_rust_document(&hir)
        .unwrap_or_else(|err| panic!("build emitted Rust: {err:?}\n{code}"));
    let path = dir.path().join("bounded");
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
