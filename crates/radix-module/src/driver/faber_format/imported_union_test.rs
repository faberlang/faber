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

fn write_same_basename_package(root: &std::path::Path) {
    fs::create_dir_all(root.join("src/sub")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/item.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nenum Kind {\n    Local,\n    Extra\n}\n",
    )
    .unwrap();
    fs::write(
        root.join("src/sub/item.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nenum Kind {\n    Nested,\n    OnlyNested\n}\n",
    )
    .unwrap();
}

#[test]
fn relative_imported_same_basename_preserves_module_identity_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-relative-same-basename");
    let root = tmp.path().join("probe");
    write_same_basename_package(&root);
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./item\" let top_item\nimport from \"./sub/item\" let sub_item\n\n@ public\nfn top_score(top_item.Kind kind) → signed {\n    match kind {\n        case top_item.Kind.Local { return 1 }\n        case top_item.Kind.Extra { return 2 }\n    }\n}\n\n@ public\nfn sub_score(sub_item.Kind kind) → signed {\n    match kind {\n        case sub_item.Kind.Nested { return 3 }\n        case sub_item.Kind.OnlyNested { return 4 }\n    }\n}\n";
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
fn relative_imported_same_basename_rejects_cross_module_variant() {
    let tmp = crate::test_support::test_temp_dir("format-relative-same-basename-reject");
    let root = tmp.path().join("probe");
    write_same_basename_package(&root);
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./item\" let top_item\nimport from \"./sub/item\" let sub_item\n\n@ public\nfn sub_ok(sub_item.Kind kind) → signed {\n    match kind {\n        case sub_item.Kind.Nested { return 3 }\n        case sub_item.Kind.OnlyNested { return 4 }\n    }\n}\n\n@ public\nfn bad(top_item.Kind kind) → signed {\n    match kind {\n        case top_item.Kind.Local { return 1 }\n        case top_item.Kind.OnlyNested { return 2 }\n    }\n}\n";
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
            .any(|diagnostic| diagnostic.code == Some("E0512")),
        "expected E0512 for cross-module unknown variant in match arm, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn relative_imported_mixed_qualified_variant_match_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-relative-mixed-variant-match");
    let root = tmp.path().join("probe");
    write_package(&root);
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf_mod\n\n@ public\nfn rank(leaf_mod.Leaf leaf) → signed {\n    match leaf {\n        case leaf_mod.Leaf.Fs { return 1 }\n        case Stdio { return 2 }\n    }\n}\n";
    let path = root.join("src/mixed.fab");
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
