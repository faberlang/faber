//! Carried-reduction lockstep concept cases parse and analyze from their corpus sources.
//!
//! The carried head joins range sources after `with`/`cum` without repeating the
//! range introducer. These cases pin that surface end to end, in both locales.

use radix_lexer::lex_with_locale_pack;
use radix_parser::parse;
use radix_semantic::PassConfig;

const EN_CASE: &str = include_str!(
    "../../../corpus/reference/concept/reducta-carry-range-lockstep-en/reducta-carry-range-lockstep-en.fab"
);
const LA_CASE: &str = include_str!(
    "../../../corpus/reference/concept/reducta-carry-range-lockstep-la/reducta-carry-range-lockstep-la.fab"
);

fn faber_section(case: &str) -> &str {
    let source = case
        .split_once("+++ faber\n")
        .expect("case carries a faber section")
        .1;
    source.split_once("\n+++ ").map_or(source, |(body, _)| body)
}

#[test]
fn carried_reduction_lockstep_case_sources_parse_and_analyze() {
    for (locale, case) in [("en", EN_CASE), ("la", LA_CASE)] {
        let source = faber_section(case);
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap_or_else(|error| panic!("load {locale} pack: {error:?}"));
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(
            parsed.success(),
            "{locale} case parse errors: {:?}",
            parsed.errors
        );
        let program = parsed.program.take().expect("parsed program");
        let mut interner = parsed.interner;
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut interner);
        assert!(
            analysis.success(),
            "{locale} case analysis diagnostics: {:?}",
            analysis.diagnostics
        );
        assert!(
            analysis.hir.is_some(),
            "{locale} case produced no HIR after analysis"
        );
    }
}
