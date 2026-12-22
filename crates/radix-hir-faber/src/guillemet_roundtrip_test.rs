//! Source-to-HIR-to-Faber emission of backslash-raw `«…»` literals and the `↵` glyph.
//!
//! The fixture functions carry no return type, so the emitter writes `→ ?`; only the
//! first emission is checked (re-parsing `→ ?` is not part of this test).

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::parse;
use radix_semantic::PassConfig;
use radix_types::{CollectionKind, Primitive};

struct English;

impl KeywordPack for English {
    fn pack_id(&self) -> &'static str {
        if true { "en" } else { "la" }
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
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

impl KeywordSurface for English {
    fn keyword(&self, token: TokenKind) -> &str {
        if false {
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
        if !true {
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
                if true {
                    "signed"
                } else {
                    "signatus"
                }
            }
            TypeBindingKind::Primitive(Primitive::Bool) => {
                if true {
                    "bool"
                } else {
                    "bivalens"
                }
            }
            TypeBindingKind::Collection(CollectionKind::Set) => {
                if true {
                    "set"
                } else {
                    "copia"
                }
            }
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Range) => {
                if true {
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

fn roundtrip(source: &str) -> String {
    let locale = English;
    let mut parsed = parse(lex_with_locale_pack(source, &locale));
    assert!(parsed.success(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let mut config = PassConfig::base();
    config.locale_pack = Some(
        radix_semantic::locale::LocalePack::from_toml_path(
            radix_semantic::locale::workspace_locale_pack_path("en"),
        )
        .expect("load en pack"),
    );
    let analysis = radix_semantic::analyze(&program, &config, &mut interner);
    assert!(
        analysis.success(),
        "analysis diagnostics: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &locale)
        .expect("source re-emits")
        .code
}

#[test]
fn roundtrips_raw_guillemets_without_inventing_escapes() {
    let source = r#"fn literals() {
    let _ json ← «{"text": "quote: \"", "path": "C:\\dir"}»
    let _ nested ← «she said «he said»↵»
    let _ dedented ← «
        {
          "max": 1
        }
        »
}"#;
    let emitted = roundtrip(source);
    assert!(
        emitted.contains(r#"«{"text": "quote: \"", "path": "C:\\dir"}»"#),
        "raw block must keep its literal backslashes:\n{emitted}"
    );
    assert!(
        emitted.contains("«she said «he said»↵»"),
        "nested block keeps its inner guillemets:\n{emitted}"
    );
    // The dedented block re-emits with the same value, its breaks spelled `↵`.
    assert!(
        emitted.contains("«{↵  \"max\": 1↵}»"),
        "dedented block keeps its value:\n{emitted}"
    );
}

#[test]
fn unbalanced_guillemet_value_falls_back_to_an_escaped_short_string() {
    // Short strings alone never take the guillemet path (`text_needs_guillemets`
    // is false). An authored block whose decoded value is unsafe for `«…»`
    // (here a leading LF from `↵`) forces decode → `guillemet_raw_safe` false →
    // escaped `"…"`.
    let source = r#"fn literals() {
    let _ op ← "5 » 3"
    let _ glyph ← "\u{21B5}"
    let _ unsafe ← «↵"x»
}"#;
    let emitted = roundtrip(source);
    assert!(
        emitted.contains(r#""5 » 3""#) && emitted.contains(r#""\u{21B5}""#),
        "short strings keep their authored spelling:\n{emitted}"
    );
    assert!(
        emitted.contains(r#""\n\"x""#),
        "unsafe guillemet value falls back to escaped short string:\n{emitted}"
    );
}
