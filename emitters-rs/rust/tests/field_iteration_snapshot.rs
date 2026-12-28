use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::process::Command;

#[test]
fn field_iteration_snapshots_mutation_and_borrows_reads() {
    let faber = std::env::var_os("FABER")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| std::path::PathBuf::from(home).join(".faber/bin/faber"))
        });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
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
fn add_item(mut list<Item> entries, Item entry) {
    entries.append(entry)
}
fn duplicate(mut list<Item> entries) {
    for from entries let entry {
        add_item(mut entries, entry)
    }
}
fn scan_entries(mut list<Item> entries) → string {
    for from entries let entry {
        return entry.value
    }
    return ""
}
main {
    mut list<Item> entries ← [Item { value ← "one" }]
    duplicate(mut entries)
    assert scan_entries(mut entries) ≡ "one"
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
    assert!(code.contains("&((*p_entries).clone())"), "{code}");
    assert!(code.contains("&((*p_entries))"), "{code}");
    assert!(code.contains("&(self.entries.clone())"), "{code}");
    assert!(code.contains("&(self.entries)"), "{code}");
    assert!(code.contains(".value.clone()"), "{code}");
    build_rust_document(&hir).expect("build emitted Rust");
}
