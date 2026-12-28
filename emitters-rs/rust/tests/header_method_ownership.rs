use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn imported_header_methods_preserve_owned_arguments() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("headers_probe.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"
+++ faber
import from "norma:http/headers"
class LocalHeaders {
    fn get(string name) → string { return name }
    fn append(string name, string value) → string { return name + value }
}
fn direct(LocalHeaders h, string name, string value) → string {
    let string first ← h.get(name)
    let string second ← h.append(name, value)
    return first + second + name + value
}
fn probe(mut headers.Headers h, string name, string value) → string {
    h.append(name, value)
    let string ∪ none found ← h.get(name)
    return name + value
}
"#,
    )
    .unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir", "--library-home"])
        .arg(root)
        .arg(input)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hir = String::from_utf8(output.stdout).unwrap();
    let code = emit_rust_document(&hir).expect("emit Rust").code;
    assert!(
        code.contains(".append(p_name.clone(), p_value.clone())"),
        "{code}"
    );
    assert!(code.matches(".get(p_name.clone())").count() >= 2, "{code}");
    assert!(
        code.matches(".append(p_name.clone(), p_value.clone())")
            .count()
            >= 2,
        "{code}"
    );
    assert!(code.contains("fn get(&self, p_name: String)"), "{code}");
    build_rust_document(&hir).expect("type-check emitted Rust");
}

#[test]
fn selective_imported_methods_preserve_nominal_arguments() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("provider.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
class Header {
    mut string name = ""
}
@ public
class Headers {
    fn accept(Header header) → string { return header.name }
    fn get(string name) → string { return name }
}
"#,
    )
    .unwrap();
    let input = dir.path().join("selective.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"
+++ faber
import from "./provider" let { Header, Headers }
fn probe(Headers headers, Header header, string name) → string {
    let string first ← headers.accept(header)
    let string second ← headers.get(name)
    return first + second + header.name + name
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
    let code = emit_rust_document(&hir).expect("emit Rust").code;
    assert!(code.contains(".accept(p_header.clone())"), "{code}");
    assert!(code.contains(".get(p_name.clone())"), "{code}");
    build_rust_document(&hir).expect("type-check emitted Rust");
}
