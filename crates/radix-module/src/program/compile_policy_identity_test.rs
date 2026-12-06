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
fn tag<via V ∈ Strategy>(int x) → int { return x }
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
fn english_reduction_does_not_select_an_arabic_ordinary_member() {
    let (_temp, root) = temp_dir("arabic-ordinary-reduction-member");
    // `sum` is an ordinary policy word in Arabic; only the reader's own locale
    // decides that the English spelling `sum` names the builtin reduction.
    write_arabic_provider(&root, "@ عام\nدالة tag<عبر V ∈ [sum]>(i32 x) → i32 {\n    أعد x\n}\n");
    let session = crate::driver::Session::new(frontmatter_locale_config());

    let consumer = root.join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nmain { print lib.tag<via sum>(1) }\n";
    fs::write(&consumer, source).unwrap();
    let errors = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .err()
        .expect("the English reduction is not the Arabic provider's ordinary member");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PolicyArgOutsideDomain)),
        "{errors:?}"
    );

    // The ordinary member stays available to a reader whose locale leaves the
    // spelling alone.
    let arabic_consumer = root.join("arabic.fab");
    let arabic_source = "+++\nlocale = \"ar\"\n+++\nاستورد من \"./lib\" lib\nبداية { اعرض lib.tag<عبر sum>(1) }\n";
    fs::write(&arabic_consumer, arabic_source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &arabic_consumer, arabic_source)
        .expect("an Arabic caller selects the ordinary member literally");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["sum"]);
}

#[test]
fn english_reduction_binds_the_builtin_identity_behind_a_shadowing_member() {
    let (_temp, root) = temp_dir("arabic-shadowing-ordinary-member");
    // The provider lists an ordinary `sum` beside its localized reduction
    // `المجموع`; both survive as distinct members, `sum` and `summa`.
    write_arabic_provider(&root, "@ عام\nدالة tag<عبر V ∈ [sum, المجموع]>(i32 x) → i32 {\n    أعد x\n}\n");
    let session = crate::driver::Session::new(frontmatter_locale_config());

    let consumer = root.join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nmain { print lib.tag<via sum>(1) }\n";
    fs::write(&consumer, source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .expect("the English reduction selects the provider's reduction member");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(
        policy_witnesses(&unit),
        ["summa"],
        "the English spelling `sum` names the builtin identity, not the ordinary `sum` member"
    );

    let arabic_consumer = root.join("arabic.fab");
    let arabic_source = "+++\nlocale = \"ar\"\n+++\nاستورد من \"./lib\" lib\nبداية { اعرض lib.tag<عبر المجموع>(1) }\n";
    fs::write(&arabic_consumer, arabic_source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &arabic_consumer, arabic_source)
        .expect("the Arabic reduction member resolves to its builtin identity");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["summa"]);

    let arabic_ordinary = root.join("arabic-ordinary.fab");
    let arabic_ordinary_source =
        "+++\nlocale = \"ar\"\n+++\nاستورد من \"./lib\" lib\nبداية { اعرض lib.tag<عبر sum>(1) }\n";
    fs::write(&arabic_ordinary, arabic_ordinary_source).unwrap();
    let unit = super::super::analyze_prepared_program_path(&session, &arabic_ordinary, arabic_ordinary_source)
        .expect("an Arabic caller selects the ordinary member beside the reduction");
    assert!(!unit.diagnostics.iter().any(|d| d.is_error()), "{:?}", unit.diagnostics);
    assert_eq!(policy_witnesses(&unit), ["sum"]);
}

#[test]
fn english_reduction_does_not_select_an_ordinary_nominal_member() {
    let (_temp, root) = temp_dir("ordinary-nominal-member");
    // `sum` is an ordinary word in the Latin provider locale, so its listed
    // domain stores that member literally rather than as the reduction.
    fs::write(
        root.join("lib.fab"),
        "+++\nlocale = \"la\"\n+++\n@ publica\ngenus Box<via V ∈ [sum]> {\n    varia numerus x\n}\n",
    )
    .unwrap();
    let session = crate::driver::Session::new(frontmatter_locale_config());

    let consumer = root.join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\nimport from \"./lib\" lib\nfn hold(lib.Box<via sum> box) → i32 {\n    return 1\n}\nmain { }\n";
    fs::write(&consumer, source).unwrap();
    let errors = super::super::analyze_prepared_program_path(&session, &consumer, source)
        .err()
        .expect("the English reduction is not the provider's ordinary member");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PolicyArgOutsideDomain)),
        "{errors:?}"
    );
}
