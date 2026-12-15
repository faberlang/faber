//! Lowering tests for the retired import binding clause warning (WARN037
//! `import_binding_retired`). The retired migration-window tails — an unmarked
//! module name, a `name ut alias` pair, a `* ut alias` wildcard, and a `fixum`
//! member selector — stay accepted and lower exactly as before; each is named
//! by a warning whose `form` argument identifies the authored tail. Canonical
//! clauses (omitted default binding, `sit` marker, braced record) and
//! target-native imports never warn. Assertions compare issue and named facts,
//! never rendered message text.

use crate::test_support::analyze_and_get_diagnostics_la;

fn retired_form(diags: &[crate::SemanticError]) -> Option<Vec<String>> {
    let mut forms = Vec::new();
    for diag in diags.iter().filter(|diag| {
        !diag.is_error()
            && (diag).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ImportBindingRetired)
    }) {
        let form = diag
            .args
            .iter()
            .find(|arg| arg.name == "form")?
            .value
            .clone();
        forms.push(form);
    }
    (!forms.is_empty()).then_some(forms)
}

fn assert_no_retirement_warning(source: &str, why: &str) {
    let diags = analyze_and_get_diagnostics_la(source);
    assert!(
        retired_form(&diags).is_none(),
        "{why} must not warn import_binding_retired, got: {diags:?}"
    );
}

#[test]
fn bare_name_import_warns_with_the_name_form() {
    let diags = analyze_and_get_diagnostics_la("importa ex \"norma:text\" chorda\n");
    assert_eq!(
        retired_form(&diags),
        Some(vec!["name".to_owned()]),
        "the unmarked module name is the retired `name` form: {diags:?}"
    );
}

#[test]
fn bare_alias_import_warns_with_the_name_as_alias_form() {
    let diags = analyze_and_get_diagnostics_la("importa ex \"norma:text\" chorda ut t\n");
    assert_eq!(
        retired_form(&diags),
        Some(vec!["name as alias".to_owned()]),
        "an unmarked name plus `ut` is the retired `name as alias` form: {diags:?}"
    );
}

#[test]
fn wildcard_import_warns_with_the_wildcard_form() {
    let diags = analyze_and_get_diagnostics_la("importa ex \"norma:text\" * ut omne\n");
    assert_eq!(
        retired_form(&diags),
        Some(vec!["* as alias".to_owned()]),
        "the namespace wildcard is a retired import form: {diags:?}"
    );
}

#[test]
fn const_selector_import_warns_with_the_const_form() {
    let diags = analyze_and_get_diagnostics_la("importa ex \"norma:consolum\" fixum dic, funde\n");
    assert_eq!(
        retired_form(&diags),
        Some(vec!["const".to_owned()]),
        "the `fixum` member selector is a retired import form: {diags:?}"
    );
}

#[test]
fn canonical_clauses_do_not_warn() {
    assert_no_retirement_warning("importa ex \"norma:text\"\n", "the omitted default binding");
    assert_no_retirement_warning(
        "importa ex \"norma:text\" sit chorda\n",
        "the `sit` module binding",
    );
    assert_no_retirement_warning(
        "importa ex \"norma:consolum\" sit { dic ut output }\n",
        "the braced member pattern",
    );
    assert_no_retirement_warning(
        "importa { ex = \"norma:text\" }\n",
        "the braced import record",
    );
}

#[test]
fn target_native_imports_do_not_warn() {
    // The canonical target-import shape is a separate, still-pending decision;
    // its current tails are not part of this retirement window.
    assert_no_retirement_warning(
        "importa python \"math\" m\n",
        "a target-native bare-name import",
    );
    assert_no_retirement_warning(
        "importa python \"math\" fixum sqrt\n",
        "a target-native const-selector import",
    );
}

#[test]
fn retired_imports_still_lower_without_new_errors() {
    for source in [
        "importa ex \"norma:text\" chorda\n",
        "importa ex \"norma:text\" chorda ut t\n",
        "importa ex \"norma:text\" * ut omne\n",
        "importa ex \"norma:consolum\" fixum dic, funde\n",
    ] {
        let diags = analyze_and_get_diagnostics_la(source);
        assert!(
            !diags.iter().any(|diag| diag.is_error()),
            "the retired form must stay accepted during migration: {source} -> {diags:?}"
        );
    }
}

#[test]
fn hyginus_retires_legacy_import_tails_to_hard_errors_while_keeping_target_native_exempt() {
    use crate::PassConfig;
    use radix_diagnostics::{DiagnosticId, Edition};
    use radix_target::Target;

    let analyze_hyginus = |source: &str| {
        let lexed = radix_lexer::lex_with_options(
            source,
            None,
            radix_lexer::LexOptions {
                edition: Edition::Hyginus,
            },
        );
        let mut parsed = radix_parser::parse_with_options(
            lexed,
            radix_parser::ParseOptions {
                edition: Edition::Hyginus,
                ..radix_parser::ParseOptions::default()
            },
        );
        let program = parsed.program.expect("parses");
        let mut config = PassConfig::base();
        config.target = Target::HirRust;
        config.edition = Edition::Hyginus;
        crate::analyze(&program, &config, &mut parsed.interner)
    };

    for source in [
        "importa ex \"norma:text\" chorda\n",
        "importa ex \"norma:text\" * ut omne\n",
        "importa ex \"norma:consolum\" fixum dic, funde\n",
    ] {
        let result = analyze_hyginus(source);
        let retired = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::ImportBindingRetired))
            .unwrap_or_else(|| {
                panic!(
                    "expected ImportBindingRetired on {source}: {:?}",
                    result.diagnostics
                )
            });
        assert!(
            retired.is_error(),
            "legacy import tail must be a hard error in hyginus: {source}"
        );
    }

    // Target-native import exemptions remain valid in Hyginus per ruling prior work.
    let native = analyze_hyginus("importa python \"math\" m\n");
    assert!(
        !native
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportBindingRetired)),
        "target-native imports stay exempt in hyginus: {:?}",
        native.diagnostics
    );
}
