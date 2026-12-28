use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::process::Command;

#[test]
fn handled_failable_calls_to_optional_destinations() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("case.fab");
    std::fs::write(
        dir.path().join("provider.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn bare(bool fail) → signed ⇥ string { if fail { throw "bad" } return 7 }
@ public
fn optional(bool fail) → signed ∪ none ⇥ string { if fail { throw "bad" } return null }
"#,
    )
    .unwrap();
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"
+++ faber
import from "./provider"
fn returned(bool fail) → signed ∪ none {
    do { return provider.bare(fail) }
    catch err { return null }
}
fn assigned(bool fail) → signed ∪ none {
    mut signed ∪ none result ← null
    do { result ← provider.bare(fail) }
    catch err { return null }
    return result
}
fn existing_assigned(bool fail) → signed ∪ none {
    mut signed ∪ none result ← 7
    do { result ← provider.optional(fail) }
    catch err { return 9 }
    return result
}
fn existing(bool fail) → signed ∪ none {
    do { return provider.optional(fail) }
    catch err { return 9 }
}
main {
    let signed ∪ none seven ← 7
    let signed ∪ none nine ← 9
    assert returned(false) ≡ seven
    assert returned(true) ≡ null
    assert assigned(false) ≡ seven
    assert assigned(true) ≡ null
    assert existing_assigned(false) ≡ null
    assert existing_assigned(true) ≡ nine
    assert existing(false) ≡ null
    assert existing(true) ≡ nine
}
"#,
    )
    .unwrap();
    let faber = std::env::var_os("FABER").unwrap_or_else(|| {
        std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
            .join(".faber/bin/faber")
            .into_os_string()
    });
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
    assert!(code.contains("Some(match"), "{code}");
    let binary = build_rust_document(&hir).unwrap_or_else(|e| panic!("{e:?}\n{code}"));
    let path = dir.path().join("case");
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

#[test]
fn imported_generic_optional_return() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("provider.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn id<T>(T value) → T { return value }
"#,
    )
    .unwrap();
    let input = dir.path().join("case.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"
+++ faber
import from "./provider"
fn returned(signed ∪ none value) → signed ∪ none {
    return provider.id(value)
}
fn assigned(signed ∪ none value) → signed ∪ none {
    mut signed ∪ none result ← null
    do { result ← provider.id(value) }
    return result
}
main {
    let signed ∪ none seven ← 7
    assert returned(seven) ≡ seven
    assert returned(null) ≡ null
    assert assigned(seven) ≡ seven
    assert assigned(null) ≡ null
}
"#,
    )
    .unwrap();
    let faber = std::env::var_os("FABER").unwrap_or_else(|| {
        std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
            .join(".faber/bin/faber")
            .into_os_string()
    });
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
    let binary = build_rust_document(&hir).unwrap_or_else(|e| panic!("{e:?}\n{code}"));
    let path = dir.path().join("case");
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
