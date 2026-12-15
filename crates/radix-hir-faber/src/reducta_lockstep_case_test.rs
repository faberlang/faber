//! Parse and analyze the executable and declaration-only lockstep corpus cases.

use radix_lexer::lex_with_locale_pack;
use radix_parser::parse;
use radix_semantic::PassConfig;

#[test]
fn reducta_lockstep_case_sources_parse_and_analyze() {
    let cases = [
        (
            "en",
            "execution",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-en/reducta-lockstep-en.fab"
            ),
        ),
        (
            "la",
            "execution",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-la/reducta-lockstep-la.fab"
            ),
        ),
        (
            "en",
            "kernel",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-kernel-en/reducta-lockstep-kernel-en.fab"
            ),
        ),
        (
            "en",
            "check",
            include_str!(
                "../../../corpus/reference/concept/reducta-range-en/reducta-lockstep-check.fab"
            ),
        ),
        (
            "en",
            "roundtrip",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-roundtrip-en/reducta-lockstep-roundtrip-en.fab"
            ),
        ),
        (
            "la",
            "roundtrip",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-roundtrip-la/reducta-lockstep-roundtrip-la.fab"
            ),
        ),
    ];
    for (locale, name, case) in cases {
        let source = case.split_once("+++ faber\n").expect("faber section").1;
        let source = source.split_once("\n+++ ").map_or(source, |(body, _)| body);
        let pack = radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path(locale),
        )
        .unwrap_or_else(|error| panic!("load {locale} pack: {error:?}"));
        let mut parsed = parse(lex_with_locale_pack(source, &pack));
        assert!(
            parsed.success(),
            "{locale} {name} parse errors: {:?}",
            parsed.errors
        );
        let program = parsed.program.take().expect("parsed program");
        let mut interner = parsed.interner;
        let mut config = PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(&program, &config, &mut interner);
        assert!(
            analysis.success(),
            "{locale} {name} diagnostics: {:?}",
            analysis.diagnostics
        );
        assert!(analysis.hir.is_some(), "{locale} {name} produced no HIR");
    }
}
