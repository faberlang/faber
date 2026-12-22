use super::{DiagnosticId, fs, temp_dir};

#[test]
fn imported_english_policy_named_witnesses_remain_literal() {
    let (_temp, root) = temp_dir("imported-english-named-policy");
    fs::write(
        root.join("lib.fab"),
        r#"+++
locale = "en"
+++
enum Strategy { summa, custom }
@ public
fn tag<via V ∈ Strategy>(signed x) → signed { return x }
"#,
    )
    .unwrap();
    let consumer = root.join("main.fab");
    let source = r#"+++
locale = "en"
+++
import from "./lib" lib
main { print lib.tag<via summa>(1) }
"#;
    fs::write(&consumer, source).unwrap();
    let session = crate::driver::Session::new(super::english_config().with_cross_module_numeric_specialize_policy(
        crate::driver::CrossModuleNumericSpecializePolicy::DeferToPackage,
    ));
    let unit = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .expect("named enum member must remain literal through import");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert!(unit.types.resolved_generic_calls.iter().flat_map(|row| &row.bindings).any(|binding| {
        matches!(binding.witness, radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(sym)) if unit.interner.resolve(sym) == "summa")
    }));
    let bad = source.replace("via summa", "via sum");
    let errors = super::super::analyze_prepared_program_path(&session, &consumer, &bad)
        .err()
        .expect("English reduction is not the named member");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PolicyArgOutsideDomain)),
        "{errors:?}"
    );
}

/// Witness recorded for the named policy parameter `V` in the analyzed unit.
fn policy_witnesses(unit: &crate::driver::AnalyzedModule) -> Vec<String> {
    unit.types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| &row.bindings)
        .filter_map(|binding| match binding.witness {
            radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(sym)) => {
                Some(unit.interner.resolve(sym).to_owned())
            }
            _ => None,
        })
        .collect()
}

/// Session whose English pack is only the default: each source's own
/// `+++ locale` header still selects its reader pack.
fn frontmatter_locale_config() -> crate::driver::Config {
    let path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(path).expect("load English locale pack");
    crate::driver::Config::default()
        .with_locale_pack(pack)
        .with_cross_module_numeric_specialize_policy(crate::driver::CrossModuleNumericSpecializePolicy::DeferToPackage)
}

fn write_arabic_provider(root: &std::path::Path, declarations: &str) {
    fs::write(root.join("lib.fab"), format!("+++\nlocale = \"ar\"\n+++\n{declarations}")).unwrap();
}

#[test]
fn english_reduction_selects_arabic_provider_literal_member() {
    let (_temp, root) = temp_dir("arabic-ordinary-reduction-member");
    // Listed `[...]` domains preserve their authored literal identifiers across
    // locales, so both English and Arabic callers select `sum` literally and
    // reject localized or canonical aliases outside the declared list.
    write_arabic_provider(&root, "@ عام\nدالة tag<عبر V ∈ [sum]>(i32 x) → i32 {\n    أعد x\n}\n");
    let session = crate::driver::Session::new(frontmatter_locale_config());

    let consumer = root.join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nmain { print lib.tag<via sum>(1) }\n";
    fs::write(&consumer, source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .expect("an English caller selects the literal `sum` member");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["sum"]);

    let bad_source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nmain { print lib.tag<via summa>(1) }\n";
    let errors = super::super::analyze_prepared_program_path(&session, &consumer, bad_source)
        .err()
        .expect("canonical alias `summa` is outside `[sum]`");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PolicyArgOutsideDomain)),
        "{errors:?}"
    );

    let arabic_consumer = root.join("arabic.fab");
    let arabic_source = "+++\nlocale = \"ar\"\n+++\nاستورد من \"./lib\" lib\nبداية { اعرض lib.tag<عبر sum>(1) }\n";
    fs::write(&arabic_consumer, arabic_source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &arabic_consumer, arabic_source)
        .expect("an Arabic caller selects the ordinary member literally");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["sum"]);
}

#[test]
fn listed_domain_keeps_english_and_arabic_spellings_distinct() {
    let (_temp, root) = temp_dir("arabic-shadowing-ordinary-member");
    // The provider lists both `sum` and `المجموع`; both survive as distinct
    // literal members without collapsing into a canonical builtin identity.
    write_arabic_provider(&root, "@ عام\nدالة tag<عبر V ∈ [sum, المجموع]>(i32 x) → i32 {\n    أعد x\n}\n");
    let session = crate::driver::Session::new(frontmatter_locale_config());

    let consumer = root.join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nmain { print lib.tag<via sum>(1) }\n";
    fs::write(&consumer, source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .expect("the English caller selects the literal `sum` member");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["sum"]);

    let arabic_consumer = root.join("arabic.fab");
    let arabic_source = "+++\nlocale = \"ar\"\n+++\nاستورد من \"./lib\" lib\nبداية { اعرض lib.tag<عبر المجموع>(1) }\n";
    fs::write(&arabic_consumer, arabic_source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &arabic_consumer, arabic_source)
        .expect("the Arabic caller selects the literal `المجموع` member");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["المجموع"]);

    let arabic_ordinary = root.join("arabic-ordinary.fab");
    let arabic_ordinary_source =
        "+++\nlocale = \"ar\"\n+++\nاستورد من \"./lib\" lib\nبداية { اعرض lib.tag<عبر sum>(1) }\n";
    fs::write(&arabic_ordinary, arabic_ordinary_source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &arabic_ordinary, arabic_ordinary_source)
        .expect("an Arabic caller selects the literal `sum` member");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["sum"]);
}

#[test]
fn listed_nominal_member_selects_literally_across_locales() {
    let (_temp, root) = temp_dir("ordinary-nominal-member");
    // Listed nominal domains preserve their authored literal members across
    // locales, so an English caller selects `sum` literally and rejects `summa`.
    fs::write(
        root.join("lib.fab"),
        "+++\nlocale = \"la\"\n+++\n@ publica\ngenus Box<via V ∈ [sum]> {\n    varia signatus x\n}\n",
    )
    .unwrap();
    let session = crate::driver::Session::new(frontmatter_locale_config());

    let consumer = root.join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nfn hold(lib.Box<via sum> box) → i32 {\n    return 1\n}\nmain { }\n";
    fs::write(&consumer, source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .expect("the English caller selects the literal `sum` nominal member");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);

    let bad = source.replace("via sum", "via summa");
    let errors = super::super::analyze_prepared_program_path(&session, &consumer, &bad)
        .err()
        .expect("canonical alias `summa` is outside `[sum]`");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PolicyArgOutsideDomain)),
        "{errors:?}"
    );
}
