//! Faber re-emit of the value conditional `ubi c ergo a secus b` (en
//! `when c then a else b`; DECISIONS design note as superseded by the prefix ruling).
//!
//! Glyph input `c ✓ a ✗ b` re-emits in the prefix form, in the reader locale's
//! spelling, and never as a chained (nested) conditional, since the parser rejects
//! nesting (design note) and emitted Faber must re-parse.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, Session};
use crate::locale::LocalePack;
use crate::reemit_faber;
use crate::test_gate::canonical_format_once;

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

const LA: &str = "+++\nlocale = \"la\"\n+++\nfunctio f(signatus n) → textus {\n    redde n ≽ 18 ✓ \"adult\" ✗ \"minor\"\n}\n";
const LA_PREFIX: &str = "+++\nlocale = \"la\"\n+++\nfunctio f(signatus n) → textus {\n    redde ubi n ≽ 18 ergo \"adult\" secus \"minor\"\n}\n";
const LA_GROUPED: &str = "+++\nlocale = \"la\"\n+++\nfunctio g(bivalens c, fractus k) → fractus {\n    redde (c ✓ 1.0 ✗ 2.0) * k\n}\n";

#[test]
fn glyph_conditional_translates_to_latin_and_english_prefix_syntax() {
    let la = reemit(LA, "la");
    assert!(
        la.contains("ubi n ≽ 18 ergo \"adult\" secus \"minor\""),
        "{la}"
    );
    assert!(!la.contains("✓"), "{la}");
    assert!(!la.contains("sic"), "{la}");
    let back = reemit(&la, "en");
    assert!(
        back.contains("when n ≽ 18 then \"adult\" else \"minor\""),
        "{back}"
    );
    assert!(!back.contains("yields"), "{back}");
    assert!(!back.contains("✓"), "{back}");
    assert_eq!(back, reemit(LA, "en"));
    // A second format of the emitted Latin text is byte-stable.
    assert_eq!(la, reemit(&la, "la"));
    assert_eq!(back, canonical_format_once("test.fab", &back).unwrap());
}

#[test]
fn prefix_conditional_reemits_in_prefix_form() {
    let la = reemit(LA_PREFIX, "la");
    assert!(
        la.contains("ubi n ≽ 18 ergo \"adult\" secus \"minor\""),
        "{la}"
    );
    let back = reemit(&la, "en");
    assert!(
        back.contains("when n ≽ 18 then \"adult\" else \"minor\""),
        "{back}"
    );
    assert_eq!(back, reemit(LA_PREFIX, "en"));
    assert_eq!(la, reemit(&la, "la"));
    assert_eq!(back, canonical_format_once("test.fab", &back).unwrap());
}

#[test]
fn grouped_conditional_keeps_its_parentheses_as_a_binary_operand() {
    let la = reemit(LA_GROUPED, "la");
    assert!(la.contains("(ubi c ergo 1.0 secus 2.0) * k"), "{la}");
    let back = reemit(&la, "en");
    assert!(back.contains("(when c then 1.0 else 2.0) * k"), "{back}");
    assert_eq!(la, reemit(&la, "la"));
    assert_eq!(back, canonical_format_once("test.fab", &back).unwrap());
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
fn en_yields_else_reports_the_retired_conditional_diagnostic() {
    let ids = reemit_ids(
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn f(signed n) → string {\n    return n ≽ 18 yields \"adult\" else \"minor\"\n}\n",
    );
    assert!(
        ids.contains(&DiagnosticId::ConditionalSicRemoved),
        "{ids:?}"
    );
}

#[test]
fn installed_packs_reemit_the_prefix_and_localize_migration_help() {
    use crate::diagnostics::from_parse_error;
    use crate::lexer::lex_with_locale_pack;
    use crate::locale::{installed_locale_registry, workspace_locale_pack_path};
    use crate::parser::parse;

    for locale in installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let start = pack.contextual_keyword_surface("ubi");
        let then = pack.contextual_keyword_surface("ergo");
        let otherwise = pack.contextual_keyword_surface("secus");
        assert_eq!(pack.keyword_latin_key(start), Some("ubi"), "{locale}");
        let prefix = format!("{start} n ≽ 18 {then} \"adult\" {otherwise} \"minor\"");
        let emitted = reemit(LA, locale);
        assert!(emitted.contains(&prefix), "{locale}: {emitted}");

        for (source, id) in [
            ("c ? a : b", DiagnosticId::ConditionalQuestionColonRemoved),
            ("c yields a else b", DiagnosticId::ConditionalSicRemoved),
        ] {
            let parsed = parse(lex_with_locale_pack(source, &pack));
            let error = parsed
                .errors
                .iter()
                .find(|error| error.diagnostic_id == Some(id))
                .unwrap_or_else(|| panic!("{locale} {id:?}: {:?}", parsed.errors));
            let diagnostic = from_parse_error("test.fab", source, error);
            let help = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap()
                .unwrap()
                .help
                .unwrap();
            assert!(
                help.contains(&format!("{start} c {then} a {otherwise} b")),
                "{locale}: {help}"
            );
        }
    }
}
