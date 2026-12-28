//! Guarded optional payloads must use their refined HIR types in Rust.

use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn guarded_option_payloads_in_fields_patterns_and_formats() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().expect("temporary source");
    let input = dir.path().join("options.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
class Cell { let signed ∪ none value }
class MutCell { mut signed ∪ none value }
class TextCell { let string ∪ none value }
class Items { let list<signed> ∪ none values }
class Node { let signed value }
class Required { let signed value }
union Boxed { Item { signed ∪ none value } }
fn sink(signed n) → signed { return n }
fn field(Cell c) → signed {
    if c.value ≡ null { return 0 }
    return sink(c.value)
}
fn text_field(TextCell c) → string {
    if c.value ≡ null { return "none" }
    return c.value
}
fn field_receiver(Items c) → signed {
    if c.values ≡ null { return 0 }
    let ref list<signed> alias ← c.values
    return c.values.length() + c.values[0] + alias.length()
}
fn indexed(list<Node> nodes, signed ∪ none index) → signed {
    if index ≡ null { return 0 }
    let Node copy ← nodes[index]
    let ref Node selected ← nodes[index]
    return selected.value + copy.value
}
fn lookup(map<string, signed> m, string ∪ none key) → bool {
    return key ≢ null and m.has(key)
}
fn item(Boxed x) → signed {
    match x {
        case Item let value {
            if value ≢ null and sink(value) ≻ 0 {
                let Required saved ← Required { value ← value }
                assert saved.value ≡ 7
                let string s ← "v=§"(value)
                assert s ≡ "v=7"
                return value
            }
            return 0
        }
    }
}
fn local(signed ∪ none n) → signed {
    if n ≡ null { return 0 }
    let string s ← "v=§"(n)
    assert s ≡ "v=7"
    return n
}
fn local_binding(signed ∪ none n) → signed {
    let signed ∪ none value ← n
    if value ≡ null { return 0 }
    let string s ← "v=§"(value)
    assert s ≡ "v=7"
    return value
}
main {
    assert field(Cell { value ← 7 }) ≡ 7
    assert field(Cell { value ← null }) ≡ 0
    assert text_field(TextCell { value ← "hello" }) ≡ "hello"
    assert text_field(TextCell { value ← null }) ≡ "none"
    assert field_receiver(Items { values ← [7, 8] }) ≡ 11
    assert field_receiver(Items { values ← null }) ≡ 0
    assert indexed([Node { value ← 7 }, Node { value ← 8 }], 1) ≡ 16
    assert indexed([Node { value ← 7 }], null) ≡ 0
    let map<string, signed> entries ← { "yes": 1 }
    assert lookup(entries, "yes")
    assert ¬ lookup(entries, "no")
    assert ¬ lookup(entries, null)
    mut MutCell changed ← MutCell { value ← 7 }
    if changed.value ≢ null { changed.value ← 9 }
    if changed.value ≢ null { assert changed.value ≡ 9 }
    if changed.value ≢ null { changed.value ← null }
    assert changed.value ≡ null
    assert item(variant Boxed.Item { value ← 7 }) ≡ 7
    assert item(variant Boxed.Item { value ← null }) ≡ 0
    assert local(7) ≡ 7
    assert local(null) ≡ 0
    assert local_binding(7) ≡ 7
    assert local_binding(null) ≡ 0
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
    assert!(code.contains(".value.as_mut().unwrap()) = 9"), "{code}");
    assert!(code.contains(".value.unwrap()"), "{code}");
    assert!(code.contains(".value.clone().unwrap()"), "{code}");
    let binary = build_rust_document(&hir).expect("build emitted Rust");
    let path = dir.path().join("options");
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
