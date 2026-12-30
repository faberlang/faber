use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::LocalePack;
use std::fs;
use std::path::Path;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../../../locale/en/pack.toml")).unwrap()
}

fn write_provider(library_home: &Path) {
    let norma = library_home.join("norma");
    fs::create_dir_all(norma.join("src/isa")).unwrap();
    fs::create_dir_all(norma.join("src/other")).unwrap();
    fs::create_dir_all(norma.join("src/kit")).unwrap();
    fs::write(
        norma.join("faber.toml"),
        "[package]\nname = \"norma\"\nversion = \"0.1.0\"\n[library]\nprovider = \"norma\"\n[paths]\nsource = \"src\"\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        norma.join("src/isa/sermo.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\nclass Plan {\n    let signed code\n}\n",
        ),
    )
    .unwrap();
    fs::write(
        norma.join("src/isa/sermo_lower.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "import from \"./sermo\" let plan_ir\n\n",
            "@ public\nfn lower(signed code) → plan_ir.Plan ⇥ string {\n",
            "    require code ≽ 0 throw \"negative\"\n",
            "    return plan_ir.Plan { code ← code }\n",
            "}\n\n",
            "@ public\nfn score(plan_ir.Plan plan) → signed {\n",
            "    return plan.code\n",
            "}\n",
        ),
    )
    .unwrap();
    fs::write(
        norma.join("src/other/sermo.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\nclass Plan {\n    let signed code\n}\n",
        ),
    )
    .unwrap();
    fs::write(
        norma.join("src/kit/item.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\nclass Token {\n    let signed id\n}\n",
        ),
    )
    .unwrap();
    fs::write(
        norma.join("src/kit/mod.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "import from \"./item\" let item\n\n",
            "@ public\nfn make_token(signed id) → item.Token {\n",
            "    return item.Token { id ← id }\n",
            "}\n",
        ),
    )
    .unwrap();
}

fn write_consumer_package(root: &Path, filename: &str, source: &str) -> std::path::PathBuf {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    let path = root.join("src").join(filename);
    fs::write(&path, source).unwrap();
    path
}

#[test]
fn provider_relative_sibling_import_roundtrip_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-provider-relative-sibling");
    let library_home = tmp.path().join("libs");
    write_provider(&library_home);
    let source = concat!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
        "import from \"norma:isa/sermo\" let plan_ir\n",
        "import from \"norma:isa/sermo_lower\"\n\n",
        "@ public\nfn build(signed code) → plan_ir.Plan ⇥ string {\n",
        "    do {\n",
        "        return sermo_lower.lower(code)\n",
        "    }\n",
        "    catch detail {\n",
        "        throw detail\n",
        "    }\n",
        "}\n",
    );
    let path = write_consumer_package(&tmp.path().join("consumer"), "pipeline.fab", source);

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone())
        .with_library_home(library_home);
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
fn provider_relative_sibling_import_rejects_cross_module_nominal() {
    let tmp = crate::test_support::test_temp_dir("format-provider-relative-sibling-reject");
    let library_home = tmp.path().join("libs");
    write_provider(&library_home);
    let source = concat!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
        "import from \"norma:other/sermo\" let other_plan\n",
        "import from \"norma:isa/sermo_lower\"\n\n",
        "@ public\nfn bad(other_plan.Plan plan) → signed {\n",
        "    return sermo_lower.score(plan)\n",
        "}\n",
    );
    let path = write_consumer_package(&tmp.path().join("consumer"), "bad.fab", source);

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone())
        .with_library_home(library_home);
    let result = reemit_faber(&Session::new(config), &pack, path.to_str().unwrap(), source);
    assert!(!result.success(), "expected cross-module nominal rejection");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.code, Some("E0825" | "E0877"))),
        "expected E0825/E0877 for cross-module Plan mismatch, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn provider_dir_entry_relative_sibling_import_roundtrip_idempotent() {
    let tmp = crate::test_support::test_temp_dir("format-provider-dir-entry-relative");
    let library_home = tmp.path().join("libs");
    write_provider(&library_home);
    let source = concat!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
        "import from \"norma:kit/item\"\n",
        "import from \"norma:kit\"\n\n",
        "@ public\nfn issue(signed id) → item.Token {\n",
        "    return kit.make_token(id)\n",
        "}\n",
    );
    let path = write_consumer_package(&tmp.path().join("consumer"), "use_kit.fab", source);

    let pack = en_pack();
    let config = Config::default()
        .with_format_style(FormatStyle::Common)
        .with_resolved_locale_pack(pack.clone())
        .with_library_home(library_home);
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
