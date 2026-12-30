use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::LocalePack;
use std::fs;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../../../locale/en/pack.toml")).unwrap()
}

fn write_package(root: &std::path::Path) {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/leaf.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nenum Leaf {\n    Fs,\n    Stdio\n}\n\n@ public\nunion Event {\n    Hit { signed code },\n    Quit\n}\n",
    )
    .unwrap();
}

#[test]
fn relative_imported_enum_and_union_roundtrip_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-relative-imported-union");
    let root = tmp.path().join("probe");
    write_package(&root);
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf_mod\n\n@ public\nfn leaves() → list<leaf_mod.Leaf> {\n    return [leaf_mod.Leaf.Fs, leaf_mod.Leaf.Stdio]\n}\n\n@ public\nfn make_hit(signed code) → leaf_mod.Event {\n    return variant leaf_mod.Event.Hit { code = code } ∷ leaf_mod.Event\n}\n\n@ public\nfn score(leaf_mod.Event ev) → signed {\n    match ev {\n        case leaf_mod.Event.Hit let code { return code }\n        case leaf_mod.Event.Quit { return 0 }\n    }\n}\n";
    let path = root.join("src/target.fab");
    fs::write(&path, source).unwrap();

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());
    let name = path.to_str().unwrap();

    let first = reemit_faber(&Session::new(config.clone()), &pack, name, source);
    assert!(first.success(), "first: {:?}", first.diagnostics);
    let first_code = first.output.unwrap().code;
    let first_doc = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{first_code}");

    let second = reemit_faber(&Session::new(config), &pack, name, &first_doc);
    assert!(second.success(), "second: {:?}", second.diagnostics);
    assert_eq!(first_code, second.output.unwrap().code);
}

#[test]
fn relative_imported_unknown_variant_still_rejected() {
    let tmp = crate::test_support::test_temp_dir("format-relative-imported-union-reject");
    let root = tmp.path().join("probe");
    write_package(&root);
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf_mod\n\n@ public\nfn bad() → list<leaf_mod.Leaf> {\n    return [leaf_mod.Leaf.Missing]\n}\n";
    let path = root.join("src/bad.fab");
    fs::write(&path, source).unwrap();

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());
    let result = reemit_faber(&Session::new(config), &pack, path.to_str().unwrap(), source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == Some("E1704")),
        "expected E1704 for unknown imported variant, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn transitive_sibling_relative_import_roundtrip_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-relative-imported-union-transitive");
    let root = tmp.path().join("probe");
    write_package(&root);
    fs::write(
        root.join("src/mid.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf_mod\n\n@ public\nfn is_fs(leaf_mod.Leaf leaf) → bool {\n    return leaf ≡ leaf_mod.Leaf.Fs\n}\n",
    )
    .unwrap();
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf_mod\nimport from \"./mid\" let mid_mod\n\n@ public\nfn check() → bool {\n    return mid_mod.is_fs(leaf_mod.Leaf.Fs) and ¬mid_mod.is_fs(leaf_mod.Leaf.Stdio)\n}\n";
    let path = root.join("src/top.fab");
    fs::write(&path, source).unwrap();

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());
    let name = path.to_str().unwrap();

    let first = reemit_faber(&Session::new(config.clone()), &pack, name, source);
    assert!(first.success(), "first: {:?}", first.diagnostics);
    let first_code = first.output.unwrap().code;
    let first_doc = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{first_code}");

    let second = reemit_faber(&Session::new(config), &pack, name, &first_doc);
    assert!(second.success(), "second: {:?}", second.diagnostics);
    assert_eq!(first_code, second.output.unwrap().code);
}
