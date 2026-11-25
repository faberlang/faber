//! Parser boundary tests for the carried-reduction keyword rows.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

struct CarriedReductionEnPack;

impl KeywordPack for CarriedReductionEnPack {
    fn pack_id(&self) -> &'static str {
        "en-carried-reduction-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "main" => Some("incipit"),
            "let" => Some("sit"),
            "with" => Some("cum"),
            "stop" => Some("siste"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "int").then_some("numerus")
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        vec![("numerus".to_owned(), "int".to_owned())]
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "incipit" => Some("main"),
            "sit" => Some("let"),
            "cum" => Some("with"),
            "siste" => Some("stop"),
            _ => None,
        }
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &CarriedReductionEnPack))
}

#[test]
fn translated_carried_reduction_words_remain_ordinary_names_outside_their_slots() {
    let result = parse_en(
        "main {\n    let int with ← 1\n    let int stop ← with\n    stop()\n    server.stop()\n}",
    );
    assert!(
        result.success(),
        "ordinary with/stop identifier uses must parse: {:?}",
        result.errors
    );
}
