//! Source-to-HIR-to-Faber roundtrip preserves superscript integer powers (`x⁰`, `x²`,
//! `x⁻¹`, `x⁻¹²`, `(a + b)²`, `f(x)²`, `(x²)³`) alongside explicit `.power(n)` calls in
//! both English and Latin locales, and leaves negative-integer typing errors in typecheck.

use crate::surface::{KeywordSurface, TypeBindingKind};
use crate::{FaberCodegen, FormatStyle};
use handroll::FxHashMap;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp};
use radix_lexer::{Interner, KeywordPack, Span, Symbol, TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;
use radix_types::{DefId, Primitive, TypeTable, USER_DEF_ID_BASE};

struct PowerLocale {
    english: bool,
}

impl KeywordPack for PowerLocale {
    fn pack_id(&self) -> &'static str {
        if self.english { "en" } else { "la" }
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
            "let" => Some("sit"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if !self.english {
            return None;
        }
        match text {
            "signed" => Some("signatus"),
            "float" => Some("fractus"),
            "text" => Some("textus"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

impl KeywordSurface for PowerLocale {
    fn keyword(&self, token: TokenKind) -> &str {
        if !self.english {
            return match token {
                TokenKind::Functio => "functio",
                TokenKind::Redde => "redde",
                TokenKind::Sit => "sit",
                _ => "?",
            };
        }
        match token {
            TokenKind::Functio => "fn",
            TokenKind::Redde => "return",
            TokenKind::Sit => "let",
            _ => "?",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let key = id.canonical_key();
        if !self.english {
            return key;
        }
        match key {
            "functio" => "fn",
            "redde" => "return",
            "sit" => "let",
            _ => key,
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Int | Primitive::Signed)
            | TypeBindingKind::ParamSigned => {
                if self.english {
                    "signed"
                } else {
                    "signatus"
                }
            }
            TypeBindingKind::Primitive(Primitive::Float) => {
                if self.english {
                    "float"
                } else {
                    "fractus"
                }
            }
            TypeBindingKind::Primitive(Primitive::String) => {
                if self.english {
                    "text"
                } else {
                    "textus"
                }
            }
            _ => "?",
        }
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        Some(canonical.to_owned())
    }
}

fn analyze_and_format(source: &str, english: bool, style: FormatStyle) -> String {
    let locale = PowerLocale { english };
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(
        parsed.success(),
        "parse errors for {source}: {:?}",
        parsed.errors
    );
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    if english {
        config.locale_pack = Some(
            radix_semantic::locale::LocalePack::from_toml_path(
                radix_semantic::locale::workspace_locale_pack_path("en"),
            )
            .expect("load en pack"),
        );
    }
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(
        analysis.success(),
        "analysis diagnostics for {source}: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let output = FaberCodegen::new(&analysis.types, &interner)
        .with_format_style(style)
        .generate(hir, &analysis.presentation, &locale)
        .expect("format HIR back to Faber");
    // Re-parse formatted output to guarantee syntactic validity.
    let reparsed = parse(lex_with_locale_pack(&output.code, &locale));
    assert!(
        reparsed.success(),
        "formatted output failed to reparse:\n{}\nerrors: {:?}",
        output.code,
        reparsed.errors
    );
    output.code
}

#[test]
fn roundtrips_superscript_powers_in_english_and_latin() {
    let en = r#"fn id(float v) → float {
    return v
}

fn demo(float x, float y, signed n) → float ⇥ text {
    let float a ← x⁰ + x¹ + x² + x¹⁰
    let float b ← x⁻¹ + x⁻¹²
    let float c ← (x + y)² - (-x)² - x²
    let float d ← (x²)³ + x² ³
    let float e ← x.power(2)
    let float f ← id(x)²
    let signed s ← n²
    let text label ← "x²"
    return a + b + c + d + e + f + (s ↦ float)
}
"#;
    let la = r#"functio id(fractus v) → fractus {
    redde v
}

functio demo(fractus x, fractus y, signatus n) → fractus ⇥ textus {
    sit fractus a ← x⁰ + x¹ + x² + x¹⁰
    sit fractus b ← x⁻¹ + x⁻¹²
    sit fractus c ← (x + y)² - (-x)² - x²
    sit fractus d ← (x²)³ + x² ³
    sit fractus e ← x.power(2)
    sit fractus f ← id(x)²
    sit signatus s ← n²
    sit textus label ← "x²"
    redde a + b + c + d + e + f + (s ↦ fractus)
}
"#;
    for (source, english) in [(en, true), (la, false)] {
        for style in [
            FormatStyle::Preserve,
            FormatStyle::Common,
            FormatStyle::Canonical,
            FormatStyle::Compact,
        ] {
            let formatted = analyze_and_format(source, english, style);
            for expected in [
                "x⁰",
                "x¹",
                "x²",
                "x¹⁰",
                "x⁻¹",
                "x⁻¹²",
                "(x + y)²",
                "(-x)²",
                "- x²",
                "(x²)³",
                "x.power(2)",
                "id(x)²",
                "n²",
                "\"x²\"",
            ] {
                assert!(
                    formatted.contains(expected),
                    "expected `{expected}` (en={english}, style={style:?}) in:\n{formatted}"
                );
            }
            assert!(
                !formatted.contains("__faber_glyph_power"),
                "leaked marker in:\n{formatted}"
            );
            assert!(
                !formatted.contains("x²³"),
                "collapsed chained superscript in:\n{formatted}"
            );
        }
    }
}

#[test]
fn negative_integer_superscript_reuses_power_exponent_negative_diagnostic() {
    let locale = PowerLocale { english: true };
    let source = "fn bad(signed n) → signed { return n⁻¹ }";
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(
        radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .expect("load en pack"),
    );
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    let diag = analysis
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::PowerExponentNegative))
        .unwrap_or_else(|| panic!("expected E0978, got {:?}", analysis.diagnostics));
    let slice = &source[diag.span.start as usize..diag.span.end as usize];
    assert_eq!(slice, "⁻¹", "expected span on `⁻¹`, got `{slice}`");
}

#[test]
fn formats_superscript_on_callable_result_and_chained_call() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let mut names: FxHashMap<DefId, Symbol> = FxHashMap::default();
    let evolve_def = DefId(USER_DEF_ID_BASE);
    let seed_def = DefId(USER_DEF_ID_BASE + 1);
    names.insert(evolve_def, interner.intern("evolve"));
    names.insert(seed_def, interner.intern("seed"));
    let glyph_power_sym = interner.intern("__faber_glyph_power:direct");
    let power_sym = interner.intern("power");

    let mk = |id: u32, kind: HirExpressionKind| HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: Span::new(0, 0),
    };
    let evolve_sq = mk(
        1,
        HirExpressionKind::MethodCall(
            Box::new(mk(2, HirExpressionKind::Path(evolve_def))),
            glyph_power_sym,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: mk(3, HirExpressionKind::Literal(HirLiteral::Int(2))),
                span: Span::new(0, 0),
            }],
            None,
        ),
    );
    let call_expr = mk(
        4,
        HirExpressionKind::Call(
            Box::new(evolve_sq),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: mk(5, HirExpressionKind::Path(seed_def)),
                span: Span::new(0, 0),
            }],
            None,
        ),
    );

    // Stripped presentation (no GLYPH flag) still emits superscript for `__faber_glyph_power:direct`.
    let plain = FaberCodegen::new(&types, &interner);
    let mut writer = radix_codegen_shared::CodeWriter::new();
    plain.write_expr(
        &call_expr,
        &names,
        &PowerLocale { english: true },
        &mut writer,
    );
    assert_eq!(writer.finish(), "evolve²(seed)");

    // Explicit `power` keeps method syntax even when GLYPH presentation flag is set.
    let method_sq = mk(
        6,
        HirExpressionKind::MethodCall(
            Box::new(mk(7, HirExpressionKind::Path(evolve_def))),
            power_sym,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: mk(8, HirExpressionKind::Literal(HirLiteral::Int(2))),
                span: Span::new(0, 0),
            }],
            None,
        ),
    );
    let method_call_expr = mk(
        9,
        HirExpressionKind::Call(
            Box::new(method_sq),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: mk(5, HirExpressionKind::Path(seed_def)),
                span: Span::new(0, 0),
            }],
            None,
        ),
    );
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(6), crate::state::ExprWitnessFlags::GLYPH);
    let mut writer2 = radix_codegen_shared::CodeWriter::new();
    codegen.write_expr(
        &method_call_expr,
        &names,
        &PowerLocale { english: true },
        &mut writer2,
    );
    assert_eq!(writer2.finish(), "evolve.power(2)(seed)");

    // Negative zero preserves sign when authored via Unary(Neg, Int(0)).
    let neg_zero = mk(
        10,
        HirExpressionKind::MethodCall(
            Box::new(mk(11, HirExpressionKind::Path(seed_def))),
            glyph_power_sym,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: mk(
                    12,
                    HirExpressionKind::Unary(
                        HirUnOp::Neg,
                        Box::new(mk(13, HirExpressionKind::Literal(HirLiteral::Int(0)))),
                    ),
                ),
                span: Span::new(0, 0),
            }],
            None,
        ),
    );
    let mut writer3 = radix_codegen_shared::CodeWriter::new();
    plain.write_expr(
        &neg_zero,
        &names,
        &PowerLocale { english: true },
        &mut writer3,
    );
    assert_eq!(writer3.finish(), "seed⁻⁰");

    // Ordinary user method named `__faber_glyph_power` stays a method call even
    // when stripped presentation or the GLYPH flag is present.
    let mut user_interner = Interner::new();
    let mut user_names: FxHashMap<DefId, Symbol> = FxHashMap::default();
    user_names.insert(seed_def, user_interner.intern("seed"));
    let user_spoof_sym = user_interner.intern("__faber_glyph_power");
    let spoof_call = mk(
        14,
        HirExpressionKind::MethodCall(
            Box::new(mk(15, HirExpressionKind::Path(seed_def))),
            user_spoof_sym,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: mk(16, HirExpressionKind::Literal(HirLiteral::Int(2))),
                span: Span::new(0, 0),
            }],
            None,
        ),
    );
    let user_plain = FaberCodegen::new(&types, &user_interner);
    let mut writer4 = radix_codegen_shared::CodeWriter::new();
    user_plain.write_expr(
        &spoof_call,
        &user_names,
        &PowerLocale { english: true },
        &mut writer4,
    );
    assert_eq!(writer4.finish(), "seed.__faber_glyph_power(2)");
    let mut user_flagged = FaberCodegen::new(&types, &user_interner);
    user_flagged
        .presentation
        .expr_surface
        .insert_flag(HirId(14), crate::state::ExprWitnessFlags::GLYPH);
    let mut writer5 = radix_codegen_shared::CodeWriter::new();
    user_flagged.write_expr(
        &spoof_call,
        &user_names,
        &PowerLocale { english: true },
        &mut writer5,
    );
    assert_eq!(writer5.finish(), "seed.__faber_glyph_power(2)");
}

#[test]
fn stripped_presentation_preserves_superscript_vs_method_across_styles() {
    let source = r"fn demo(float x, signed n) → float ⇥ text {
    let float a ← x² + (x²)³ + x⁻¹
    let float b ← x.power(2)
    let signed s ← n²
    return a + b + (s ↦ float)
}
";
    let locale = PowerLocale { english: true };
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(
        radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .expect("load en pack"),
    );
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let stripped = radix_hir::HirPresentation::empty();
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Common,
        FormatStyle::Canonical,
        FormatStyle::Compact,
    ] {
        let output = FaberCodegen::new(&analysis.types, &interner)
            .with_format_style(style)
            .generate(hir, &stripped, &locale)
            .expect("format with stripped presentation");
        for expected in ["x²", "(x²)³", "x⁻¹", "x.power(2)", "n²"] {
            assert!(
                output.code.contains(expected),
                "expected `{expected}` for style {style:?} with stripped presentation:\n{}",
                output.code
            );
        }
        assert!(!output.code.contains("__faber_glyph_power"));
    }
}
