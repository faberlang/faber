#![cfg(feature = "private-tests")]
//! Bracketed count types survive the source-to-HIR-to-Faber path.

use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
use radix_lexer::{KeywordId, TokenKind, lex_with_locale_pack};
use radix_semantic::locale::{
    KeywordSurface as PackSurface, LocalePack, workspace_locale_pack_path,
};

struct Surface<'a>(PackSurface<'a>);
impl KeywordSurface for Surface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }
    fn contextual_keyword(&self, id: KeywordId) -> &str {
        self.0.contextual_keyword(id)
    }
    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        self.0.type_surface(kind)
    }
}

#[test]
fn count_types_reemit_in_both_locales() {
    for (locale, fixture, expected) in [
        (
            "en",
            include_str!("../../../corpus/behavior/resolve/words-pages-reemit-en/main.fab"),
            ["words[4]", "pages[2]", "words[64]", "pages[64]"],
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/resolve/words-pages-reemit-la/main.fab"),
            ["verba[4]", "paginae[2]", "verba[64]", "paginae[64]"],
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let mut interner = parsed.interner;
        let analysis =
            radix_semantic::analyze(&parsed.program.take().unwrap(), &config, &mut interner);
        assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
        let surface = Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap()));
        let output = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code;
        for spelling in expected {
            assert!(output.contains(spelling), "{locale}: {output}");
        }
        let reparsed = radix_parser::parse(lex_with_locale_pack(
            &output,
            config.locale_pack.as_ref().unwrap(),
        ));
        assert!(
            reparsed.success(),
            "{locale}: {:?}\n{output}",
            reparsed.errors
        );
    }
}

#[test]
fn empty_error_channel_reemits_canonically_in_both_locales() {
    for (locale, source, expected) in [
        (
            "en",
            "fn f(async<signed ⇥ never> p) → signed ⇥ never { return 1 }\n",
            "async<signed>",
        ),
        (
            "la",
            "functio f(fiet<signatus ⇥ numquam> p) → signatus ⇥ numquam { redde 1 }\n",
            "fiet<signatus>",
        ),
    ] {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let mut text = source.to_owned();
        for round in 0..2 {
            let mut parsed = radix_parser::parse(lex_with_locale_pack(
                &text,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
            let mut interner = parsed.interner;
            let analysis =
                radix_semantic::analyze(&parsed.program.take().unwrap(), &config, &mut interner);
            assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
            let surface = Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap()));
            let output = FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code;
            assert!(output.contains(expected), "{locale}: {output}");
            assert!(!output.contains('⇥'), "{locale}: {output}");
            if round == 1 {
                assert_eq!(text, output);
            }
            text = output;
        }
    }
}

#[test]
fn empty_channel_strips_in_every_installed_locale() {
    for locale in radix_semantic::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let surface = Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap()));
        let (functio, redde) = (
            surface.keyword(TokenKind::Functio),
            surface.keyword(TokenKind::Redde),
        );
        let (int, never, text) = (
            surface.type_surface(TypeBindingKind::Primitive(radix_types::Primitive::Int)),
            surface.type_surface(TypeBindingKind::Primitive(radix_types::Primitive::Never)),
            surface.type_surface(TypeBindingKind::Primitive(radix_types::Primitive::String)),
        );
        let reemit = |source: &str| {
            let mut parsed = radix_parser::parse(lex_with_locale_pack(
                source,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{locale}: {:?}\n{source}", parsed.errors);
            let analysis = radix_semantic::analyze(
                &parsed.program.take().unwrap(),
                &config,
                &mut parsed.interner,
            );
            assert!(analysis.success(), "{locale}: {:?}", analysis.diagnostics);
            FaberCodegen::new(&analysis.types, &parsed.interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code
        };
        for (channel, kept) in [
            (format!(" ⇥ {never}"), None),
            (format!(" ⇥ {text}"), Some(text)),
        ] {
            let source = format!("{functio} f() → {signed}{channel} {{ {redde} 1 }}\n");
            let output = reemit(&source);
            assert!(
                output.contains(&format!("→ {signed} ")),
                "{locale}: expected the return type in\n{output}"
            );
            match kept {
                None => assert!(
                    !output.contains('⇥'),
                    "{locale}: ⇥ {never} must be stripped in\n{output}"
                ),
                Some(kept) => assert!(
                    output.contains(&format!("⇥ {kept}")),
                    "{locale}: ⇥ {kept} must be kept in\n{output}"
                ),
            }
            assert_eq!(reemit(&output), output, "{locale}: not idempotent");
        }
    }
}

#[test]
fn empty_channel_format_keeps_nonempty_channels_and_comments() {
    let source = "# keep this comment\n\
        fn f((signed) → signed ⇥ never cb, async<never> p) → signed ⇥ string { return 1 }\n";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&parsed.program.take().unwrap(), &config, &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let surface = Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap()));
    let output = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(output.contains("# keep this comment"), "{output}");
    assert!(output.contains("async<never>"), "{output}");
    assert!(output.contains("⇥ string"), "{output}");
    assert!(!output.contains("⇥ never"), "{output}");
}

#[test]
fn interface_empty_channel_strips_only_the_clause_on_roundtrip() {
    let source = "interface Source {\n    # keep next to erased clause\n    fn read() → signed ⇥ never\n    # keep inhabited clause\n    fn retry() → signed ⇥ string\n}\n";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let surface = Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap()));
    let reemit = |source: &str| {
        let mut parsed = radix_parser::parse(lex_with_locale_pack(
            source,
            config.locale_pack.as_ref().unwrap(),
        ));
        assert!(parsed.success(), "{:?}\n{source}", parsed.errors);
        let analysis = radix_semantic::analyze(
            &parsed.program.take().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        FaberCodegen::new(&analysis.types, &parsed.interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &surface,
            )
            .unwrap()
            .code
    };
    let output = reemit(source);
    assert!(!output.contains("⇥ never"), "{output}");
    assert!(output.contains("⇥ string"), "{output}");
    assert!(output.contains("# keep next to erased clause"), "{output}");
    assert!(output.contains("# keep inhabited clause"), "{output}");
    assert_eq!(reemit(&output), output);
}
