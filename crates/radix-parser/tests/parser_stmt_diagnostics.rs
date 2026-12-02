//! Diagnostic-identity proof for statement-parser token contracts.
//!
//! Each case parses the smallest source that breaks one punctuation contract
//! and asserts the diagnostic carries its central-registry [`DiagnosticId`]
//! instead of English prose. Rendering belongs to the reader packs; the pack
//! check here proves every locale ships a flat row for the code.

use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_parser::{ParseErrorKind, parse};
use std::fs;
use std::path::PathBuf;

/// Minimal Latin reader pack for the fixtures: `pack_id() == "la"` selects
/// registry-direct keyword claims, so no spellings need recording.
struct LatinPack;

impl KeywordPack for LatinPack {
    fn pack_id(&self) -> &'static str {
        "la"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

const LOCALES: [&str; 8] = ["en", "la", "ar", "hi", "vi", "th-TH", "zh-Hans", "zh-Hant"];

/// Minimal broken source per statement-level token contract.
const STMT_CASES: [(DiagnosticId, &str); 8] = [
    (
        DiagnosticId::ApudCoordinatesStart,
        "itera ex m apud sit cell { }",
    ),
    (
        DiagnosticId::ApudCoordinatesEnd,
        "itera ex m apud [i sit cell { }",
    ),
    (DiagnosticId::SwitchBodyStart, "elige x"),
    (DiagnosticId::SwitchBodyEnd, "elige x { casu 1 { }"),
    (DiagnosticId::MatchBodyStart, "discerne x"),
    (DiagnosticId::MatchBodyEnd, "discerne x { ceterum { }"),
    (DiagnosticId::GuardBodyStart, "custodi"),
    (DiagnosticId::GuardBodyEnd, "custodi { si 1 { }"),
];

fn pack_diagnostic_headers(locale: &str) -> Vec<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale")
        .join(locale)
        .join("pack.toml");
    let text = fs::read_to_string(&path).expect("reader pack is readable");
    text.lines()
        .filter(|line| line.starts_with("[diagnostics."))
        .map(str::to_owned)
        .collect()
}

#[test]
fn statement_token_contracts_name_their_issue() {
    for (id, source) in STMT_CASES {
        let result = parse(lex_with_locale_pack(source, &LatinPack));
        let error = result
            .errors
            .iter()
            .find(|error| error.diagnostic_id == Some(id))
            .unwrap_or_else(|| {
                panic!(
                    "{id:?} ({}): expected parse diagnostic for {source:?}, got {:?}",
                    id.code(),
                    result.errors
                )
            });
        assert_eq!(error.kind, ParseErrorKind::Expected, "{id:?}");
        assert!(
            error.args.iter().all(|arg| arg.name != "expected"),
            "{id:?}: the diagnostic must not also carry an expected-prose argument"
        );
        assert!(
            error.args.iter().all(|arg| arg.name != "legacy_message"),
            "{id:?}: the diagnostic must not carry a legacy message"
        );
    }
}

#[test]
fn statement_issue_slugs_are_unique() {
    let mut codes: Vec<&str> = STMT_CASES.iter().map(|(id, _)| id.code()).collect();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes.len(), STMT_CASES.len());
}

#[test]
fn statement_issue_rows_exist_in_all_locale_packs() {
    for locale in LOCALES {
        let headers = pack_diagnostic_headers(locale);
        for (id, _) in STMT_CASES {
            let header = format!("[diagnostics.{}]", id.code());
            assert!(
                headers.contains(&header),
                "{locale}.{} ({id:?}) must have an explicit flat diagnostic row",
                id.code()
            );
        }
    }
}
