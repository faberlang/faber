//! Unit tests for checked `+++ faber test` re-emission (`reemit_faber_test_section`).

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, Session, reemit_faber_test_section};
use crate::locale::{LocalePack, latin_locale_pack};

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).expect("parse en pack")
}

fn session_for(pack: &LocalePack) -> Session {
    Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone()),
    )
}

#[test]
fn reemit_test_section_converts_public_sibling_calls_from_en_to_la_and_back() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn add(signed a, signed b) → signed {
    return a + b
}

@ public
fn unused_export(signed x) → signed {
    return x
}

+++ faber test
describe "add" {
    test "ok" {
        assert add(1, 2) ≡ 3
    }
}
"#;

    let result = reemit_faber_test_section(&session_for(&en), &la, "add.fab", source)
        .expect("test section present");
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    // Unused sibling export `unused_export` must not leak a spurious WARN002 warning.
    assert!(
        result.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    let latin_test = result.output.expect("emitted latin test").code;
    assert!(latin_test.contains("probandum \"add\""), "{latin_test}");
    assert!(latin_test.contains("proba \"ok\""), "{latin_test}");
    assert!(
        latin_test.contains("affirma add(1, 2) ≡ 3")
            || latin_test.contains("adfirma add(1, 2) ≡ 3"),
        "{latin_test}"
    );
    assert!(
        !latin_test.contains("__faber_convert_self"),
        "self-import leaked:\n{latin_test}"
    );
    assert!(!latin_test.contains("describe "), "{latin_test}");
    assert!(!latin_test.contains("assert "), "{latin_test}");

    // Round-trip back to English against the Latin sibling program.
    let latin_doc = format!(
        "+++ toml\nlocale = \"la\"\n\n+++ faber\n@ publica\nfunctio add(signatus a, signatus b) → signatus {{\n    redde a + b\n}}\n\n+++ faber test\n{latin_test}"
    );
    let back = reemit_faber_test_section(&session_for(&la), &en, "add_la.fab", &latin_doc)
        .expect("test section present");
    assert!(back.success(), "diagnostics: {:?}", back.diagnostics);
    let en_test = back.output.expect("emitted english test").code;
    assert!(en_test.contains("describe \"add\""), "{en_test}");
    assert!(en_test.contains("test \"ok\""), "{en_test}");
    assert!(en_test.contains("assert add(1, 2) ≡ 3"), "{en_test}");
    assert!(
        !en_test.contains("__faber_convert_self"),
        "self-import leaked:\n{en_test}"
    );
}

#[test]
fn reemit_test_section_allows_colocated_private_class_members() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
class Vault {
    @ private
    mut signed secret

    @ private
    fn bump() → void {
        self.secret ← self.secret + 1
    }

    fn value() → signed {
        return self.secret
    }
}

+++ faber test
test "private member access" {
    mut Vault v ← Vault { secret = 10 }
    assert v.secret ≡ 10
    v.bump()
    assert v.value() ≡ 11
}
"#;

    let result = reemit_faber_test_section(&session_for(&en), &la, "vault.fab", source)
        .expect("test section present");
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let latin_test = result.output.expect("emitted latin test").code;
    assert!(
        latin_test.contains("proba \"private member access\""),
        "{latin_test}"
    );
    assert!(latin_test.contains("varia Vault v"), "{latin_test}");
    assert!(!latin_test.contains("__faber_convert_self"), "{latin_test}");
}

#[test]
fn reemit_test_section_preserves_local_helper_shadowing_sibling_export() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn helper() → signed {
    return 1
}

@ public
fn add(signed a, signed b) → signed {
    return a + b
}

+++ faber test
fn helper() → signed {
    return 2
}

test "local helper wins" {
    assert add(helper(), 1) ≡ 3
}
"#;

    let result = reemit_faber_test_section(&session_for(&en), &la, "shadow.fab", source)
        .expect("test section present");
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let latin_test = result.output.expect("emitted latin test").code;
    assert!(latin_test.contains("functio helper()"), "{latin_test}");
    assert!(
        latin_test.contains("proba \"local helper wins\""),
        "{latin_test}"
    );
}

#[test]
fn reemit_test_section_converts_test_only_document() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = r#"+++ toml
locale = "en"

+++ faber test
test "standalone" {
    assert 1 + 2 ≡ 3
}
"#;

    let result = reemit_faber_test_section(&session_for(&en), &la, "standalone_test.fab", source)
        .expect("test section present");
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let latin_test = result.output.expect("emitted latin test").code;
    assert!(latin_test.contains("proba \"standalone\""), "{latin_test}");
    assert!(!latin_test.contains("test "), "{latin_test}");
}

#[test]
fn reemit_test_section_returns_none_when_no_test_section_present() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { print 1 }\n";
    assert!(reemit_faber_test_section(&session_for(&en), &la, "plain.fab", source).is_none());
}

#[test]
fn reemit_test_section_fails_closed_on_module_private_reach_with_physical_line() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = "\
+++ toml
locale = \"en\"

+++ faber
fn secret() → signed {
    return 7
}

+++ faber test
test \"private reach\" {
    assert secret() ≡ 7
}
";

    let result = reemit_faber_test_section(&session_for(&en), &la, "priv.fab", source)
        .expect("test section present");
    assert!(!result.success(), "module-private reach must fail closed");
    assert!(result.output.is_none());
    let err = result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(DiagnosticId::TestSectionModulePrivate))
        .unwrap_or_else(|| {
            panic!(
                "expected E0509 TestSectionModulePrivate, got {:?}",
                result.diagnostics
            )
        });
    // `assert secret() ≡ 7` is on physical line 11 of `source`.
    assert_eq!(
        err.line,
        Some(11),
        "diagnostic line must point into physical document: {err:?}"
    );
}

#[test]
fn reemit_test_section_fails_closed_on_duplicate_test_sections() {
    let en = en_pack();
    let la = latin_locale_pack();
    let source = "\
+++ toml
locale = \"en\"

+++ faber
main { pass }

+++ faber test
test \"first\" { assert true }

+++ faber test
test \"second\" { assert true }
";

    let result =
        reemit_faber_test_section(&session_for(&en), &la, "dup.fab", source).expect("error result");
    assert!(!result.success());
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::DuplicateSection)),
        "expected DuplicateSection diagnostic, got {:?}",
        result.diagnostics
    );
}

#[test]
fn reemit_test_section_converts_public_space_corpus_fixture() {
    let en = en_pack();
    let la = latin_locale_pack();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/spatium/space-in-test-section.fab");
    let source = std::fs::read_to_string(&path).expect("read space-in-test-section.fab");
    let name = path.to_str().expect("utf-8 fixture path");

    let result = reemit_faber_test_section(&session_for(&en), &la, name, &source)
        .expect("test section present");
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        result.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    let latin_test = result.output.expect("emitted latin test").code;
    assert!(latin_test.contains("ChipSweep"), "{latin_test}");
    assert!(latin_test.contains("proba \""), "{latin_test}");
    assert!(
        !latin_test.contains("__faber_convert_self"),
        "self-import leaked:\n{latin_test}"
    );
}
