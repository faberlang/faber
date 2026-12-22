//! Source-to-HIR-to-Faber roundtrip preserves the authored `⁇` (`U+2047`) coalescing
//! glyph against the localized word form (`coalesce` / `vel`), with and without the
//! `each` (`singula`) elementwise modifier.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;
use radix_types::Primitive;

struct CoalesceLocale {
    english: bool,
}

impl KeywordPack for CoalesceLocale {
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
            "each" => Some("singula"),
            "coalesce" => Some("vel"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if self.english {
            match text {
                "signed" => Some("signatus"),
                "list" => Some("lista"),
                "tensor" => Some("tensor"),
                // The null type is a pack type row, never the null value word.
                "none" => Some("nihil"),
                _ => None,
            }
        } else {
            match text {
                "signatus" => Some("signatus"),
                "lista" => Some("lista"),
                "tensor" => Some("tensor"),
                "nihil" => Some("nihil"),
                _ => None,
            }
        }
    }

    // The reverse spelling map feeds authored-keyword preservation in emission;
    // without it the emitter falls back to the canonical Latin spellings.
    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        if !self.english {
            return None;
        }
        match latin_key {
            "functio" => Some("fn"),
            "redde" => Some("return"),
            "sit" => Some("let"),
            "vel" => Some("coalesce"),
            "singula" => Some("each"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

impl KeywordSurface for CoalesceLocale {
    fn keyword(&self, token: TokenKind) -> &str {
        if !self.english {
            return match token {
                TokenKind::Functio => "functio",
                TokenKind::Redde => "redde",
                TokenKind::Sit => "sit",
                TokenKind::Vel => "vel",
                TokenKind::Incipit => "incipit",
                _ => "?",
            };
        }
        match token {
            TokenKind::Functio => "fn",
            TokenKind::Redde => "return",
            TokenKind::Sit => "let",
            TokenKind::Vel => "coalesce",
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
            "singula" => "each",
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
            // The null type word: `none` (en) / `nihil` (la).
            TypeBindingKind::Primitive(Primitive::None) => {
                if self.english {
                    "none"
                } else {
                    "nihil"
                }
            }
            TypeBindingKind::Collection(radix_types::CollectionKind::List) => {
                if self.english {
                    "list"
                } else {
                    "lista"
                }
            }
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Tensor) => "tensor",
            _ => "?",
        }
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        Some(canonical.to_owned())
    }
}

fn roundtrip(source: &str, english: bool) -> String {
    let locale = CoalesceLocale { english };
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
        .expect("coalesce source re-emits")
        .code
}

#[test]
fn roundtrip_canonicalizes_coalesce_word_to_glyph_in_english() {
    let source = r"fn keep(signed ∪ none opt) → signed {
    let signed glyph ← opt ⁇ 0
    let signed word ← opt coalesce 0
    return glyph + word
}";
    let emitted = roundtrip(source, true);
    assert!(emitted.contains("let signed glyph ← opt ⁇ 0"), "{emitted}");
    assert!(emitted.contains("let signed word ← opt ⁇ 0"), "{emitted}");
    assert!(!emitted.contains("coalesce"), "word form leaked: {emitted}");
    let reemitted = roundtrip(&emitted, true);
    assert_eq!(reemitted, emitted, "roundtrip is not stable");
}

#[test]
fn roundtrip_canonicalizes_coalesce_each_to_glyph_in_english() {
    let source = r"fn fill(tensor<signed ∪ none, [2]> t) → tensor<signed, [2]> {
    let tensor<signed, [2]> glyph_each ← t ⁇ each 0
    let tensor<signed, [2]> word_each ← t coalesce each 0
    return glyph_each + word_each
}";
    let emitted = roundtrip(source, true);
    assert!(
        emitted.contains("let tensor<signed, [2]> glyph_each ← t ⁇ each 0"),
        "{emitted}"
    );
    assert!(
        emitted.contains("let tensor<signed, [2]> word_each ← t ⁇ each 0"),
        "{emitted}"
    );
    assert!(!emitted.contains("coalesce"), "word form leaked: {emitted}");
    let reemitted = roundtrip(&emitted, true);
    assert_eq!(reemitted, emitted, "roundtrip is not stable");
}

#[test]
fn roundtrip_canonicalizes_vel_word_to_glyph_in_latin() {
    let source = r"functio custodi(signatus ∪ nihil opt) → signatus {
    sit signatus glyph ← opt ⁇ 0
    sit signatus verbum ← opt vel 0
    redde glyph + verbum
}";
    let emitted = roundtrip(source, false);
    assert!(
        emitted.contains("sit signatus glyph ← opt ⁇ 0"),
        "{emitted}"
    );
    assert!(
        emitted.contains("sit signatus verbum ← opt ⁇ 0"),
        "{emitted}"
    );
    assert!(!emitted.contains(" vel "), "word form leaked: {emitted}");
    let reemitted = roundtrip(&emitted, false);
    assert_eq!(reemitted, emitted, "roundtrip is not stable");
}

#[test]
fn roundtrip_canonicalizes_vel_singula_to_glyph_in_latin() {
    let source = r"functio implet(tensor<signatus ∪ nihil, [2]> t) → tensor<signatus, [2]> {
    sit tensor<signatus, [2]> glyph ← t ⁇ singula 0
    sit tensor<signatus, [2]> verbum ← t vel singula 0
    redde glyph + verbum
}";
    let emitted = roundtrip(source, false);
    assert!(
        emitted.contains("sit tensor<signatus, [2]> glyph ← t ⁇ singula 0"),
        "{emitted}"
    );
    assert!(
        emitted.contains("sit tensor<signatus, [2]> verbum ← t ⁇ singula 0"),
        "{emitted}"
    );
    assert!(!emitted.contains(" vel "), "word form leaked: {emitted}");
    let reemitted = roundtrip(&emitted, false);
    assert_eq!(reemitted, emitted, "roundtrip is not stable");
}
