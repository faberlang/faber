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
fn collection_places_snapshot_mutation_but_not_intrinsic_reads() {
    let faber = std::env::var_os("FABER")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| std::path::PathBuf::from(home).join(".faber/bin/faber"))
        });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    for ty in [
        "list<signed, [8]>",
        "queue<signed>",
        "queue<signed, [8]>",
        "stack<signed>",
        "stack<signed, [8]>",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("collections.fab");
        std::fs::write(
            &input,
            format!(
                r#"+++ toml
locale = "en"
+++ faber
class Bag {{
    mut {ty} entries
    fn scan() → signed {{
        for from self.entries let entry {{
            let signed n ← self.entries.length()
            return n + entry
        }}
        return 0
    }}
    fn extend() → void {{
        for from self.entries let entry {{
            do {{
                self.entries.append(entry)
            }} catch err {{
                return
            }}
        }}
    }}
}}
main {{
    mut Bag bag ← Bag {{ entries ← empty }}
    bag.extend()
    assert bag.scan() ≡ 0
}}
"#
            ),
        )
        .unwrap();
        let output = Command::new(&faber)
            .args(["emit", "--target", "hir"])
            .arg(input)
            .output()
            .expect("emit HIR");
        assert!(
            output.status.success(),
            "{ty}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let hir = String::from_utf8(output.stdout).unwrap();
        let code = emit_rust_document(&hir).expect("emit Rust").code;
        assert!(code.contains("self.entries.clone()"), "{ty}: {code}");
        assert!(code.contains("(self.entries).iter()"), "{ty}: {code}");
        build_rust_document(&hir).expect("build emitted Rust");
    }
}
