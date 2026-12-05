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
