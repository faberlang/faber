use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::process::Command;

#[test]
fn field_iteration_snapshots_mutation_and_borrows_reads() {
    let faber = std::env::var_os("FABER")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".faber/bin/faber")
        });
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("fields.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"
+++ faber
class Item { let string value }
class Bag {
    mut list<Item> entries
    fn scan() → string {
        for from self.entries let entry {
            let string value ← entry.value
            return value
        }
        return ""
    }
    fn extend() → void {
        for from self.entries let entry {
            self.entries.append(entry)
        }
    }
}
main {
    mut Bag bag ← Bag { entries ← [Item { value ← "one" }] }
    bag.extend()
    assert bag.scan() ≡ "one"
}
"#,
    )
    .unwrap();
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
    let hir = String::from_utf8(output.stdout).unwrap();
    let code = emit_rust_document(&hir).expect("emit Rust").code;
    assert!(code.contains("&(self.entries.clone())"), "{code}");
    assert!(code.contains("&(self.entries)"), "{code}");
    assert!(code.contains(".value.clone()"), "{code}");
    build_rust_document(&hir).expect("build emitted Rust");
}

#[test]
fn indexed_iteration_borrows_read_only_source() {
    let faber = std::env::var_os("FABER")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".faber/bin/faber")
        });
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("indexed.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"
+++ faber
class Item { let string value }
fn scan(list<list<Item>> groups) → string {
    for from groups[0] let entry {
        return entry.value
    }
    return ""
}
main {
    assert scan([[Item { value ← "one" }]]) ≡ "one"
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
    let header = code
        .lines()
        .find(|line| line.contains("for __") && line.contains(".get("))
        .expect(&code);
    assert!(!header.contains(".cloned()"), "{header}");
    assert!(code.contains(".value.clone()"), "{code}");
    build_rust_document(&hir).unwrap();
}
