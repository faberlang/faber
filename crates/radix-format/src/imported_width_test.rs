use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::LocalePack;
use std::fs;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).unwrap()
}

fn write_package(root: &std::path::Path) {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/helpers.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\nconst i128 LIMIT = 100\n\n",
            "@ public\nfn parse_wide(string raw) → i128 ∪ none {\n",
            "    if raw ≡ \"0\" then return 0 ↦ i128\n",
            "    return null\n",
            "}\n\n",
            "@ public\nfn widen_u128(u128 val) → u128 {\n",
            "    return val\n",
            "}\n\n",
            "@ public\nfn echo_bits(b128 val) → b128 {\n",
            "    return val\n",
            "}\n\n",
            "@ public\nfn echo_dec(d64 val) → d64 {\n",
            "    return val\n",
            "}\n\n",
            "@ public\nclass Bounds {\n",
            "    let i128 lo\n",
            "    fn low() → i128 {\n",
            "        return self.lo\n",
            "    }\n",
            "}\n",
        ),
    )
    .unwrap();
}

#[test]
fn relative_imported_extended_width_helpers_roundtrip_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-relative-imported-width");
    let root = tmp.path().join("probe");
    write_package(&root);
    let source = concat!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
        "import from \"./helpers\" let h\n\n",
        "@ public\nfn check(string raw, u128 u, b128 b, d64 d) → bool {\n",
        "    let i128 ∪ none parsed ← h.parse_wide(raw)\n",
        "    let h.Bounds bounds ← h.Bounds { lo ← h.LIMIT }\n",
        "    let u128 u_out ← h.widen_u128(u)\n",
        "    let b128 b_out ← h.echo_bits(b)\n",
        "    let d64 d_out ← h.echo_dec(d)\n",
        "    return parsed ⊭ none and bounds.low() ≡ h.LIMIT and u_out ≡ u and b_out ≡ b and d_out ≡ d\n",
        "}\n",
    );
    let path = root.join("src/caller.fab");
    fs::write(&path, source).unwrap();

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());
    let name = path.to_str().unwrap();

    let first = reemit_faber(&Session::new(config.clone()), &pack, name, source);
    assert!(first.success(), "first: {:?}", first.diagnostics);
    assert!(
        !first
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == Some("W0027")),
        "unexpected W0027: {:?}",
        first.diagnostics
    );
    let first_code = first.output.unwrap().code;
    let first_doc = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{first_code}");

    let second = reemit_faber(&Session::new(config), &pack, name, &first_doc);
    assert!(second.success(), "second: {:?}", second.diagnostics);
    assert_eq!(first_code, second.output.unwrap().code);
}

#[test]
fn relative_imported_optional_width_result_is_not_coerced() {
    let tmp = crate::test_support::test_temp_dir("format-relative-imported-width-reject");
    let root = tmp.path().join("probe");
    write_package(&root);
    let source = concat!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
        "import from \"./helpers\" let h\n\n",
        "@ public\nfn bad(string raw) → bool {\n",
        "    let i128 narrowed ← h.parse_wide(raw)\n",
        "    return h.parse_wide(raw) and narrowed ≡ h.LIMIT\n",
        "}\n",
    );
    let path = root.join("src/bad.fab");
    fs::write(&path, source).unwrap();

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone());
    let result = reemit_faber(&Session::new(config), &pack, path.to_str().unwrap(), source);
    assert!(
        !result.success(),
        "expected failure without coercing optional/bool"
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == Some("E0974")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "found" && arg.value == "i128 ∪ none")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == "i128")
        }),
        "expected E0974 (i128 ∪ none -> i128) for un-narrowed assignment, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == Some("E1113")),
        "expected E1113 for non-bool operand in `and`, got: {:?}",
        result.diagnostics
    );
}
