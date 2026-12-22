//! Source-to-HIR-to-Faber roundtrip preserves set inclusion glyphs (`⊂`, `⊆`, `⊃`, `⊇`)
//! alongside explicit `.subset` / `.subseteq` / `.supset` / `.supseteq` calls.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;
use radix_types::{CollectionKind, Primitive};

struct InclusionLocale {
    english: bool,
}

impl KeywordPack for InclusionLocale {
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
            "and" => Some("et"),
            "not" => Some("non"),
            "true" => Some("verum"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if !self.english {
            return None;
        }
        match text {
            "signed" => Some("signatus"),
            "bool" => Some("bivalens"),
            "set" => Some("copia"),
            "range" => Some("intervallum"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

impl KeywordSurface for InclusionLocale {
    fn keyword(&self, token: TokenKind) -> &str {
        if !self.english {
            return match token {
                TokenKind::Functio => "functio",
                TokenKind::Redde => "redde",
                TokenKind::Sit => "sit",
                TokenKind::Et => "et",
                TokenKind::Non => "non",
                TokenKind::Verum => "verum",
                TokenKind::Incipit => "incipit",
                TokenKind::Finge => "finge",
                _ => "?",
            };
        }
        match token {
            TokenKind::Functio => "fn",
            TokenKind::Redde => "return",
            TokenKind::Sit => "let",
            TokenKind::Et => "and",
            TokenKind::Non => "not",
            TokenKind::Verum => "true",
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
            "et" => "and",
            "non" => "not",
            "verum" => "true",
            "vacua" => "empty",
            _ => key,
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Int) => {
                if self.english {
                    "signed"
                } else {
                    "signatus"
                }
            }
            TypeBindingKind::Primitive(Primitive::Bool) => {
                if self.english {
                    "bool"
                } else {
                    "bivalens"
                }
            }
            TypeBindingKind::Collection(CollectionKind::Set) => {
                if self.english {
                    "set"
                } else {
                    "copia"
                }
            }
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Range) => {
                if self.english {
                    "range"
                } else {
                    "intervallum"
                }
            }
            _ => "?",
        }
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        Some(canonical.to_owned())
    }
}

fn roundtrip(source: &str, english: bool) -> String {
    let locale = InclusionLocale { english };
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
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
        "analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &locale)
        .expect("set inclusion source re-emits")
        .code
}

#[test]
fn roundtrips_set_inclusion_glyphs_and_methods_in_english() {
    let source = r"fn check(set<signed> a, set<signed> b) → bool {
    let bool g1 ← a ⊂ b
    let bool g2 ← a ⊆ b
    let bool g3 ← a ⊃ b
    let bool g4 ← a ⊇ b
    let bool m1 ← a.subset(b)
    let bool m2 ← a.subseteq(b)
    let bool m3 ← a.supset(b)
    let bool m4 ← a.supseteq(b)
    let bool prec ← a ⊆ b and b ⊇ a and (a ⊂ b ≡ true) and ¬ (a ⊃ b)
    return g1 and g2 and g3 and g4 and m1 and m2 and m3 and m4 and prec
}";
    let emitted = roundtrip(source, true);
    for expected in [
        "let bool g1 ← a ⊂ b",
        "let bool g2 ← a ⊆ b",
        "let bool g3 ← a ⊃ b",
        "let bool g4 ← a ⊇ b",
        "let bool m1 ← a.subset(b)",
        "let bool m2 ← a.subseteq(b)",
        "let bool m3 ← a.supset(b)",
        "let bool m4 ← a.supseteq(b)",
        "a ⊆ b and b ⊇ a",
        "a ⊂ b ≡ true",
        "¬ (a ⊃ b)",
    ] {
        assert!(
            emitted.contains(expected),
            "expected {expected:?} in:\n{emitted}"
        );
    }
    let second = roundtrip(&emitted, true);
    assert_eq!(second, emitted, "roundtrip must be idempotent");
}

#[test]
fn roundtrips_set_inclusion_glyphs_in_latin() {
    let source = r"functio proba(copia<signatus> a, copia<signatus> b) → bivalens {
    sit bivalens g1 ← a ⊂ b
    sit bivalens g2 ← a ⊆ b
    sit bivalens g3 ← a ⊃ b
    sit bivalens g4 ← a ⊇ b
    redde g1 et g2 et g3 et g4
}";
    let emitted = roundtrip(source, false);
    for expected in [
        "sit bivalens g1 ← a ⊂ b",
        "sit bivalens g2 ← a ⊆ b",
        "sit bivalens g3 ← a ⊃ b",
        "sit bivalens g4 ← a ⊇ b",
    ] {
        assert!(
            emitted.contains(expected),
            "expected {expected:?} in:\n{emitted}"
        );
    }
    let second = roundtrip(&emitted, false);
    assert_eq!(second, emitted, "Latin roundtrip must be idempotent");
}

#[test]
fn roundtrips_range_inclusion_glyphs_and_methods_in_english() {
    let source = r"fn check(range<signed> a, range<signed> b) → bool {
    let bool g1 ← a ⊂ b
    let bool g2 ← a ⊆ b
    let bool g3 ← a ⊃ b
    let bool g4 ← a ⊇ b
    let bool lit_glyph ← 1 ‥ 5 ⊆ 0 ‥ 10
    let bool lit_method ← (1 ‥ 5).subseteq(0 ‥ 10)
    let bool m1 ← a.subset(b)
    let bool m2 ← a.subseteq(b)
    let bool m3 ← a.supset(b)
    let bool m4 ← a.supseteq(b)
    return g1 and g2 and g3 and g4 and lit_glyph and lit_method and m1 and m2 and m3 and m4
}";
    let emitted = roundtrip(source, true);
    for expected in [
        "let bool g1 ← a ⊂ b",
        "let bool g2 ← a ⊆ b",
        "let bool g3 ← a ⊃ b",
        "let bool g4 ← a ⊇ b",
        "let bool lit_glyph ← 1 ‥ 5 ⊆ 0 ‥ 10",
        "let bool lit_method ← (1 ‥ 5).subseteq(0 ‥ 10)",
        "let bool m1 ← a.subset(b)",
        "let bool m2 ← a.subseteq(b)",
        "let bool m3 ← a.supset(b)",
        "let bool m4 ← a.supseteq(b)",
    ] {
        assert!(
            emitted.contains(expected),
            "expected {expected:?} in:\n{emitted}"
        );
    }
    let second = roundtrip(&emitted, true);
    assert_eq!(
        second, emitted,
        "range inclusion roundtrip must be idempotent"
    );
}

#[test]
fn construction_field_equals_survives_implicit_store_and_arrow_stays_arrow() {
    let source = r"genus Arca {
    sit u8 a
    sit u8 b
}
incipit {
    sit signatus n ← 200
    sit Arca v ← Arca { a = n, b ← n }
}
";
    let emitted = roundtrip(source, false);
    assert!(emitted.contains("a = n"), "{emitted}");
    assert!(emitted.contains("b ← n"), "{emitted}");
    assert_eq!(roundtrip(&emitted, false), emitted);
}

#[test]
fn variant_field_equals_survives_implicit_store() {
    let source = r"discretio Forma {
    Plena {
        u8 res
        u8 alia
    }
}
incipit {
    sit signatus n ← 200
    sit Forma v ← finge Plena { res = n, alia ← n }
}
";
    let emitted = roundtrip(source, false);
    assert!(emitted.contains("res = n"), "{emitted}");
    assert!(emitted.contains("alia ← n"), "{emitted}");
    assert_eq!(roundtrip(&emitted, false), emitted);
}

#[test]
fn construction_field_equals_without_implicit_store_stays_equals() {
    let source = r"genus Arca {
    sit signatus a
    sit signatus b
}
incipit {
    sit signatus n ← 2
    sit Arca v ← Arca { a = n, b ← n }
}
";
    let emitted = roundtrip(source, false);
    assert!(emitted.contains("a = n"), "{emitted}");
    assert!(emitted.contains("b ← n"), "{emitted}");
    assert_eq!(roundtrip(&emitted, false), emitted);
}
