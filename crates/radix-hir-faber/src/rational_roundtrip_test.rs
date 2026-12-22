//! Rational signatures through the real parser, analyzer and localized emitter.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_hir::HirItemKind;
use radix_lexer::{TokenKind, lex_with_locale_pack};
use radix_semantic::{PassConfig, locale::LocalePack};
use radix_types::Type;

struct Locale(bool);
impl KeywordSurface for Locale {
    fn keyword(&self, kind: TokenKind) -> &str {
        match (self.0, kind) {
            (true, TokenKind::Functio) => "fn",
            (true, TokenKind::Redde) => "return",
            (false, TokenKind::Functio) => "functio",
            (false, TokenKind::Redde) => "redde",
            _ => "keyword",
        }
    }
    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        match (self.0, id.canonical_key()) {
            (true, "functio") => "fn",
            (true, "redde") => "return",
            (true, "typus") => "type",
            (_, key) => key,
        }
    }
    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Rational => {
                if self.0 {
                    "rational"
                } else {
                    "rationalis"
                }
            }
            _ => "type",
        }
    }
}

fn emit(source: &str, from: &Locale, to: &Locale) -> String {
    let pack = LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path(
        if from.0 { "en" } else { "la" },
    ))
    .unwrap();
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(
        parsed.success(),
        "parse: {:?}, source: {source}",
        parsed.errors
    );
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(analysis.success(), "analysis: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().unwrap();
    let HirItemKind::Function(f) = &hir.items[0].kind else {
        panic!("function")
    };
    assert_eq!(analysis.types.get(f.params[0].ty), &Type::Rational);
    assert_eq!(analysis.types.get(f.ret_ty.unwrap()), &Type::Rational);
    FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, to)
        .unwrap()
        .code
}

#[test]
fn rational_signature_roundtrip_and_conversion() {
    for (source, from) in [
        (
            "fn identity(rational value) → rational { return value }",
            Locale(true),
        ),
        (
            "functio identity(rationalis value) → rationalis { redde value }",
            Locale(false),
        ),
    ] {
        for to in [Locale(true), Locale(false)] {
            let output = emit(source, &from, &to);
            assert!(
                output.contains(if to.0 { "rational" } else { "rationalis" }),
                "{output}"
            );
            let again = emit(&output, &to, &to);
            assert_eq!(output, again);
        }
    }
    for (source, from) in [
        ("type Fraction = rational", Locale(true)),
        ("typus Fraction = rationalis", Locale(false)),
    ] {
        for to in [Locale(true), Locale(false)] {
            let pack =
                LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path(
                    if from.0 { "en" } else { "la" },
                ))
                .unwrap();
            let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
            assert!(parsed.success(), "{:?}", parsed.errors);
            let mut config = PassConfig::base();
            config.locale_pack = Some(pack);
            let analysis = radix_semantic::analyze(
                parsed.program.as_ref().unwrap(),
                &config,
                &mut parsed.interner,
            );
            assert!(analysis.success(), "{:?}", analysis.diagnostics);
            let hir = analysis.hir.as_ref().unwrap();
            let HirItemKind::TypeAlias(alias) = &hir.items[0].kind else {
                panic!("alias")
            };
            assert_eq!(analysis.types.get(alias.ty), &Type::Rational);
            let output = FaberCodegen::new(&analysis.types, &parsed.interner)
                .generate(hir, &analysis.presentation, &to)
                .unwrap()
                .code;
            let expected = if to.0 {
                "type Fraction = rational"
            } else {
                "typus Fraction = rationalis"
            };
            assert!(output.contains(expected), "{output}");
            let pack = LocalePack::from_toml_path(
                radix_semantic::locale::workspace_locale_pack_path(if to.0 { "en" } else { "la" }),
            )
            .unwrap();
            let mut reparsed = radix_parser::parse(lex_with_locale_pack(&output, &pack));
            assert!(reparsed.success(), "{:?}", reparsed.errors);
            config.locale_pack = Some(pack);
            let checked = radix_semantic::analyze(
                reparsed.program.as_ref().unwrap(),
                &config,
                &mut reparsed.interner,
            );
            assert!(checked.success(), "{:?}", checked.diagnostics);
        }
    }
}

#[test]
fn rational_refusals_and_latin_record() {
    use radix_diagnostics::DiagnosticId;
    let en = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    for (case, expected) in [
        (
            include_str!("../../../corpus/behavior/rational/reject-parameter/main.fab"),
            DiagnosticId::PrimitiveParams,
        ),
        (
            include_str!("../../../corpus/behavior/rational/reject-width/main.fab"),
            DiagnosticId::PrimitiveParams,
        ),
        (
            include_str!("../../../corpus/behavior/rational/reject-range/main.fab"),
            DiagnosticId::PrimitiveParams,
        ),
        (
            include_str!("../../../corpus/behavior/rational/reject-wrapping/main.fab"),
            DiagnosticId::UnsupportedModularWordWidth,
        ),
        (
            include_str!("../../../corpus/behavior/rational/reject-saturating/main.fab"),
            DiagnosticId::UnsupportedSaturatingWordWidth,
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &en));
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        let mut config = PassConfig::base();
        config.locale_pack = Some(en.clone());
        let result = radix_semantic::analyze(
            parsed.program.as_ref().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
    let la = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("la"),
    )
    .unwrap();
    let mut parsed = radix_parser::parse(lex_with_locale_pack(
        "functio identity(ratio<n: signatus> x) → ratio<n: signatus> { redde x }",
        &la,
    ));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = PassConfig::base();
    config.locale_pack = Some(la);
    let result = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    let HirItemKind::Function(f) = &result.hir.as_ref().unwrap().items[0].kind else {
        panic!("function")
    };
    assert!(matches!(result.types.get(f.params[0].ty), Type::Record(_)));
}
