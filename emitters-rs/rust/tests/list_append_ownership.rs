use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn list_append_preserves_reused_records() {
    let faber = std::env::var_os("FABER").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
    });
    let Some(faber) = faber.filter(|path| path.is_file()) else {
        return;
    };
    let dir = tempfile::tempdir().expect("temporary source");
    let input = dir.path().join("append.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
class Item { let string name }
type Label = string
type AliasLabel = Label
type ItemAlias = Item
type AliasItem = ItemAlias
type Number = signed
type AliasNumber = Number
main {
    let Item current ← Item { name ← "hello" }
    mut list<Item> items ← []
    items.append(current)
    items ⇇ current
    assert current.name ≡ "hello"
    mut map<signed, Item> by_id ← empty
    by_id[1] ← current
    assert current.name ≡ "hello"
    let Item consumed ← Item { name ← "owned" }
    items.append(own consumed)
    assert items.length() ≡ 3
    mut list<signed> numbers ← []
    let signed n ← 3
    numbers.append(n)
    assert n ≡ 3
    let AliasLabel text ← "alias"
    mut list<AliasLabel> texts ← []
    texts.append(text)
    texts.append(text)
    assert text ≡ "alias"
    let AliasItem aliased ← Item { name ← "record" }
    mut list<AliasItem> aliases ← []
    aliases.append(aliased)
    aliases.append(aliased)
    mut map<AliasLabel, AliasItem> aliases_by_name ← empty
    aliases_by_name[text] ← aliased
    assert aliased.name ≡ "record"
    assert text ≡ "alias"
    let AliasItem moved ← Item { name ← "moved" }
    aliases.append(own moved)
    let AliasNumber number ← 7
    mut list<AliasNumber> alias_numbers ← []
    alias_numbers.append(number)
    assert number ≡ 7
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
    assert!(code.contains(".push(l_current.clone())"), "{code}");
    assert!(code.contains(".push(l_consumed)"), "{code}");
    assert!(code.contains(", l_current.clone())"), "{code}");
    assert!(code.contains(".push(l_n)"), "{code}");
    assert_eq!(code.matches(".push(l_text.clone())").count(), 2, "{code}");
    assert_eq!(
        code.matches(".push(l_aliased.clone())").count(),
        2,
        "{code}"
    );
    assert!(code.contains(".push(l_number)"), "{code}");
    assert!(
        code.contains(".insert(l_text.clone(), l_aliased.clone())"),
        "{code}"
    );
    assert!(code.contains(".push(l_moved)"), "{code}");
    let binary = build_rust_document(&hir).expect("build emitted Rust");
    let path = dir.path().join("append");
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
