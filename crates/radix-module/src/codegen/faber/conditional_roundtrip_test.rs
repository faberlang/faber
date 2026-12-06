//! Faber re-emit of the value conditional `ubi c ergo a secus b` (en
//! `when c then a else b`; DECISIONS D4.5 as superseded by the prefix ruling).
//!
//! Glyph input `c ✓ a ✗ b` re-emits in the prefix form, in the reader locale's
//! spelling, and never as a chained (nested) conditional, since the parser rejects
//! nesting (D4.6) and emitted Faber must re-parse.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::reemit_faber;
use crate::driver::{Config, Session};
use crate::locale::LocalePack;

fn reemit(source: &str, to: &str) -> String {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(to))
        .unwrap_or_else(|err| panic!("installed {to} pack should load: {err:?}"));
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber)
            .with_dev_locale_root(),
    );
    let result = reemit_faber(&session, &pack, "test.fab", source);
    assert!(
        result.success(),
        "source must re-emit to {to} and re-validate:\n{source}\n{:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
    result
        .output
        .expect("successful re-emit must carry output")
        .code
}

const LA: &str =
    "+++\nlocale = \"la\"\n+++\nfunctio f(numerus n) → textus {\n    redde n ≽ 18 ✓ \"adult\" ✗ \"minor\"\n}\n";
const LA_PREFIX: &str = "+++\nlocale = \"la\"\n+++\nfunctio f(numerus n) → textus {\n    redde ubi n ≽ 18 ergo \"adult\" secus \"minor\"\n}\n";
const LA_GROUPED: &str =
    "+++\nlocale = \"la\"\n+++\nfunctio g(bivalens c, fractus k) → fractus {\n    redde (c ✓ 1.0 ✗ 2.0) * k\n}\n";

#[test]
fn conditional_reemits_check_ballot_in_every_locale() {
    let la = reemit(LA, "la");
    assert!(la.contains("ubi n ≽ 18 ergo \"adult\" secus \"minor\""), "{la}");
    assert!(!la.contains("✓"), "{la}");
    assert!(!la.contains("sic"), "{la}");
    let back = reemit(&la, "en");
    assert!(back.contains("when n ≽ 18 then \"adult\" else \"minor\""), "{back}");
    assert!(!back.contains("yields"), "{back}");
    assert!(!back.contains("✓"), "{back}");
    assert_eq!(back, reemit(LA, "en"));
    // A second format of the emitted Latin text is byte-stable.
    assert_eq!(la, reemit(&la, "la"));
}

#[test]
fn prefix_conditional_reemits_in_prefix_form() {
    let la = reemit(LA_PREFIX, "la");
    assert!(la.contains("ubi n ≽ 18 ergo \"adult\" secus \"minor\""), "{la}");
    let back = reemit(&la, "en");
    assert!(back.contains("when n ≽ 18 then \"adult\" else \"minor\""), "{back}");
    assert_eq!(back, reemit(LA_PREFIX, "en"));
    assert_eq!(la, reemit(&la, "la"));
}

#[test]
fn grouped_conditional_keeps_its_parentheses_as_a_binary_operand() {
    let la = reemit(LA_GROUPED, "la");
    assert!(la.contains("(ubi c ergo 1.0 secus 2.0) * k"), "{la}");
    let back = reemit(&la, "en");
    assert!(back.contains("(when c then 1.0 else 2.0) * k"), "{back}");
    assert_eq!(la, reemit(&la, "la"));
}

fn reemit_ids(source: &str) -> Vec<DiagnosticId> {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber)
            .with_dev_locale_root()
            .with_locale_pack(crate::locale::latin_locale_pack()),
    );
    let result = reemit_faber(&session, &pack, "test.fab", source);
    result
        .diagnostics
        .iter()
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn en_yields_else_reports_migration_to_check_ballot() {
    let ids = reemit_ids(
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn f(int n) → string {\n    return n ≽ 18 yields \"adult\" else \"minor\"\n}\n",
    );
    assert!(ids.contains(&DiagnosticId::ConditionalSicRemoved), "{ids:?}");
}
