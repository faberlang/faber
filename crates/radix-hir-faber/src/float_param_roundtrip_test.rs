//! Source-to-HIR-to-Faber emission preserves float generic parameters in both reader locales.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_hir::HirItemKind;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::{ParseResult, parse};
use radix_semantic::PassConfig;
use radix_syntax::{GenericParamKind, StmtKind};
use radix_types::Primitive;

struct FloatParamLocale {
    english: bool,
}

impl FloatParamLocale {
    fn float_spelling(&self) -> &'static str {
        if self.english { "float" } else { "fractus" }
    }

    fn reader_id(&self) -> &'static str {
        if self.english { "en" } else { "la" }
    }
}

impl KeywordPack for FloatParamLocale {
    fn pack_id(&self) -> &'static str {
        self.reader_id()
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        if !self.english {
            return None;
        }
        match text {
            "fn" => Some("functio"),
            "return" => Some("redde"),
            "from" => Some("ex"),
            "let" => Some("sit"),
            "if" => Some("si"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if text == self.float_spelling() {
            Some("fractus")
        } else if text == if self.english { "signed" } else { "signatus" } {
            Some("signatus")
        } else if text
            == if self.english {
                "unsigned"
            } else {
                "insignatus"
            }
        {
            Some("insignatus")
        } else {
            None
        }
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        vec![("fractus".to_owned(), self.float_spelling().to_owned())]
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

impl KeywordSurface for FloatParamLocale {
    fn keyword(&self, kind: TokenKind) -> &str {
        match (self.english, kind) {
            (true, TokenKind::Functio) => "fn",
            (true, TokenKind::Redde) => "return",
            (true, TokenKind::Ex) => "from",
            (true, TokenKind::Sit) => "let",
            (true, TokenKind::Si) => "if",
            (false, TokenKind::Proba) => "proba",
            (false, TokenKind::Fiet) => "fiet",
            (false, TokenKind::Solum) => "solum",
            (false, TokenKind::Ex) => "ex",
            (false, TokenKind::Sit) => "sit",
            (false, TokenKind::Si) => "si",
            (false, TokenKind::Functio) => "functio",
            (false, TokenKind::Redde) => "redde",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let latin_key = id.canonical_key();
        if self.english {
            match latin_key {
                "functio" => "fn",
                "redde" => "return",
                "sit" => "let",
                _ => latin_key,
            }
        } else {
            latin_key
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Float) => self.float_spelling(),
            TypeBindingKind::ParamSigned => {
                if self.english {
                    "signed"
                } else {
                    "signatus"
                }
            }
            TypeBindingKind::ParamUnsigned => {
                if self.english {
                    "unsigned"
                } else {
                    "insignatus"
                }
            }
            _ => "type",
        }
    }
}

fn parse_source(source: &str, locale: &FloatParamLocale) -> ParseResult {
    parse(lex_with_locale_pack(source, locale))
}

fn reemit_roundtrip(source: &str, locale: FloatParamLocale) {
    let mut parsed = parse_source(source, &locale);
    assert!(parsed.success(), "source parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut interner);
    assert!(
        analysis.success(),
        "analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function HIR item");
    };
    assert_eq!(function.type_params[0].kind, GenericParamKind::Type);
    assert_eq!(
        function.type_params[0].constraint,
        radix_hir::HirTypeParamConstraint::Float
    );

    let output = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &locale)
        .expect("float-constrained source re-emits")
        .code;
    assert!(
        output.contains(if locale.english {
            "<float F>"
        } else {
            "<fractus F>"
        }),
        "re-emitted source lost the float marker:\n{output}"
    );

    let reparsed = parse_source(&output, &locale);
    assert!(
        reparsed.success(),
        "re-emitted parse errors: {:?}\nsource:\n{output}",
        reparsed.errors
    );
    let Some(StmtKind::Func(function)) = reparsed
        .program
        .as_ref()
        .and_then(|program| program.statements.first())
        .map(|statement| &statement.kind)
    else {
        panic!("expected re-emitted function AST");
    };
    assert_eq!(function.type_params[0].kind, GenericParamKind::Type);
    assert!(function.type_params[0].numeric_marker.is_some());
}

#[test]
fn source_float_param_round_trips_through_faber_emitter_in_both_locales() {
    reemit_roundtrip(
        "fn passthrough<float F>(F value) → F { return value }",
        FloatParamLocale { english: true },
    );
    reemit_roundtrip(
        "functio passthrough<fractus F>(F value) → F { redde value }",
        FloatParamLocale { english: false },
    );
}

fn extrema_emit(source: &str, from: &FloatParamLocale, to: &FloatParamLocale) -> String {
    let mut parsed = parse_source(source, from);
    assert!(parsed.success(), "parse: {:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    if from.english {
        config.locale_pack = Some(
            radix_semantic::locale::LocalePack::from_toml_path(
                radix_semantic::locale::workspace_locale_pack_path("en"),
            )
            .unwrap(),
        );
    }
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(analysis.success(), "analysis: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().unwrap();
    let mut presentation = analysis.presentation.clone();
    radix_hir::record_reduction_prelude_witnesses(hir, &mut presentation);
    FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &presentation, to)
        .unwrap()
        .code
}

#[test]
fn extrema_glyph_grouping_and_method_twins_roundtrip() {
    let la = FloatParamLocale { english: false };
    for (expression, expected) in [
        ("(a ⊔ b) * c", "(a ⊔ b) * c"),
        ("a - (b ⊓ c)", "a - (b ⊓ c)"),
        ("a ⊔ (b ⊓ c)", "a ⊔ (b ⊓ c)"),
        ("a.maximus(b) ⊓ c.minimus(a)", "a.maximus(b) ⊓ c.minimus(a)"),
    ] {
        let input = format!("functio f(f32 a, f32 b, f32 c) → f32 {{ redde {expression} }}");
        let output = extrema_emit(&input, &la, &la);
        assert!(output.contains(expected), "{output}");
        assert_eq!(output, extrema_emit(&output, &la, &la));
    }
}

#[test]
fn extrema_glyph_roundtrip_and_conversion() {
    let la = FloatParamLocale { english: false };
    let en = FloatParamLocale { english: true };
    let input = "functio clamp(f32 x, f32 lo, f32 hi) → f32 { redde x ⊔ lo ⊓ hi }";
    let latin = extrema_emit(input, &la, &la);
    assert!(latin.contains("x ⊔ lo ⊓ hi"), "{latin}");
    assert_eq!(latin, extrema_emit(&latin, &la, &la));
    let english = extrema_emit(input, &la, &en);
    assert!(english.contains("x ⊔ lo ⊓ hi"), "{english}");
    assert_eq!(english, extrema_emit(&english, &en, &en));
    let back = extrema_emit(&english, &en, &la);
    assert_eq!(latin, back);

    let grouped = "functio f(f32 a, f32 b, f32 c) → f32 { redde a ⊓ (b ⊔ c) * 2.0 }";
    let formatted = extrema_emit(grouped, &la, &la);
    assert!(formatted.contains("a ⊓ (b ⊔ c) * 2.0"), "{formatted}");
    assert_eq!(formatted, extrema_emit(&formatted, &la, &la));
}

#[test]
fn reducta_f32_binder_roundtrip_both_locales() {
    for english in [false, true] {
        let locale = FloatParamLocale { english };
        let (fun, ret, from, bind, filter) = if english {
            ("fn", "return", "from", "let", "if")
        } else {
            ("functio", "redde", "ex", "sit", "si")
        };
        for tail in ["∴ j".to_owned(), format!("{filter} j ≻ 2.0 ∴ j")] {
            let source =
                format!("{fun} f() → f32 {{ {ret} ∑ {from} 1 … 4 {bind} j ↦ f32 {tail} }}");
            let first = extrema_emit(&source, &locale, &locale);
            let expected =
                format!("{fun} f() → f32 {{\n    {ret} ∑ {from} 1 … 4 {bind} j ↦ f32 {tail}\n}}\n");
            assert_eq!(first, expected);
            assert_eq!(first, extrema_emit(&first, &locale, &locale));
        }
    }
}

#[test]
fn non_byte_integer_types_roundtrip_through_production_emitter() {
    let en = FloatParamLocale { english: true };
    let mut parsed = parse_source(
        "fn narrow(signed[7] x, unsigned[4] y, i8 z) → signed[7] { return x }",
        &en,
    );
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    for (locale, signed, unsigned) in [
        (
            FloatParamLocale { english: true },
            "signed[7]",
            "unsigned[4]",
        ),
        (
            FloatParamLocale { english: false },
            "signatus[7]",
            "insignatus[4]",
        ),
    ] {
        let output = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &locale,
            )
            .unwrap()
            .code;
        assert!(
            output.contains(signed) && output.contains(unsigned) && output.contains("i8"),
            "{output}"
        );
        let mut reparsed = parse_source(&output, &locale);
        assert!(reparsed.success(), "{:?}: {output}", reparsed.errors);
        let program = reparsed.program.take().unwrap();
        let result = radix_semantic::analyze(&program, &PassConfig::base(), &mut reparsed.interner);
        assert!(result.success(), "{:?}: {output}", result.diagnostics);
    }
}

#[test]
fn test_posture_round_trips_after_modifiers() {
    let la = FloatParamLocale { english: false };
    let source = r#"proba "async" solum fiet {}
proba "plain" {}
proba "modified" solum {}"#;
    let emitted = extrema_emit(source, &la, &la);
    assert!(emitted.contains("proba \"async\" solum fiet"), "{emitted}");
    assert!(emitted.contains("proba \"plain\" {"), "{emitted}");
    assert!(emitted.contains("proba \"modified\" solum {"), "{emitted}");
    let parsed = parse_source(&emitted, &la);
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.unwrap();
    let StmtKind::Test(first) = &program.statements[0].kind else {
        panic!("expected test")
    };
    let StmtKind::Test(second) = &program.statements[1].kind else {
        panic!("expected test")
    };
    assert!(first.is_async);
    assert!(!second.is_async);
    let StmtKind::Test(third) = &program.statements[2].kind else {
        panic!("expected test")
    };
    assert!(!third.is_async);
    assert_eq!(third.modifiers.len(), 1);
}
