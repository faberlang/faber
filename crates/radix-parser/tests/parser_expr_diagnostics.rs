//! Diagnostic-identity proof for expression-parser token contracts.
//!
//! Each case parses the smallest source that breaks one punctuation contract
//! and asserts the diagnostic carries its central-registry [`DiagnosticId`]
//! instead of English prose. Rendering belongs to the reader packs; the pack
//! check here proves every locale ships exactly one flat row for the code.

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

/// Minimal broken source per expression-level token contract.
const EXPR_CASES: [(DiagnosticId, &str); 28] = [
    (DiagnosticId::ConditionalElseMarker, "sit _ x ← a ✓ b"),
    (DiagnosticId::CallArgumentsEnd, "sit _ x ← f(1"),
    (DiagnosticId::IndexEnd, "sit _ x ← a[1"),
    (DiagnosticId::IndexCoordinateComma, "sit _ x ← a[1, 2"),
    (DiagnosticId::GradientSelectorsEnd, "sit _ x ← loss(x) ∇ [x"),
    (DiagnosticId::OptionalIndexEnd, "sit _ x ← a?[1"),
    (DiagnosticId::OptionalCallArgumentsEnd, "sit _ x ← a?(1"),
    (DiagnosticId::NotNullIndexEnd, "sit _ x ← a![1"),
    (DiagnosticId::NotNullCallArgumentsEnd, "sit _ x ← a!(1"),
    (
        DiagnosticId::TypedConstructorFieldsEnd,
        "sit _ x ← Point { a = 1",
    ),
    (
        DiagnosticId::InferredConstructorElementsEnd,
        "sit _ x ← _ [1",
    ),
    (DiagnosticId::ArrayLiteralEnd, "sit _ x ← [1"),
    (DiagnosticId::ParenthesizedExpressionEnd, "sit _ x ← (1"),
    (
        DiagnosticId::RatioTypeArgumentsEnd,
        "sit _ x ← ratio<g: f32",
    ),
    (DiagnosticId::RatioFieldsStart, "sit _ x ← ratio<g: f32> 1"),
    (
        DiagnosticId::RatioFieldsEnd,
        "sit _ x ← ratio<g: f32> { g = 1.0",
    ),
    (
        DiagnosticId::TypeConstructorFieldsEnd,
        "sit _ x ← pkg.Box { a = 1",
    ),
    (
        DiagnosticId::VariantFieldsEnd,
        "sit _ x ← finge Bonum { a = 1",
    ),
    (
        DiagnosticId::TupleTypeArgumentsStart,
        "sit _ x ← iuncta [1]",
    ),
    (
        DiagnosticId::TupleElementsStart,
        "sit _ x ← iuncta<signatus> 1",
    ),
    (
        DiagnosticId::TupleElementsEnd,
        "sit _ x ← iuncta<signatus> [1",
    ),
    (DiagnosticId::AdOpenerEnd, "sit _ x ← ad 'route'(1"),
    (DiagnosticId::ComputedKeyEnd, "sit _ x ← Point { a = 1, [k"),
    (DiagnosticId::JsonKeySeparator, "sit _ x ← { \"a\" 1 }"),
    (DiagnosticId::JsonObjectEnd, "sit _ x ← { \"a\": 1"),
    (DiagnosticId::JsonArrayEnd, "sit _ x ← { \"a\": [1"),
    (
        DiagnosticId::InferredFieldConstructorEnd,
        "sit _ x ← _ { a = 1",
    ),
    (DiagnosticId::ScriptumEnd, "sit _ x ← scriptum(\"a\""),
];

/// Contracts that no source can surface as a diagnostic. They still route
/// through a registered `DiagnosticId` so the guard can move without
/// reintroducing prose.
///
/// - `RatioTypeArgumentsStart`: the `ratio` constructor claims only when
///   `<` follows.
/// - `ClosureParametersEnd`, `ClosureBodyMarker`: the compact closure
///   parses speculatively and rolls back every error raised before `∴` is
///   consumed, so the parenthesized or type-first reading takes over.
/// - `ArgumentLabelSeparator`: `argument_label_start` already proved the
///   `:` is next.
/// - `CallTypeArgumentsEnd`, `ConstructorTypeArgumentsStart`,
///   `ConstructorTypeArgumentsEnd`: both type-argument lists parse
///   speculatively and a failure restores the cursor, so `<` falls back to
///   comparison.
/// - `ScriptumStart`: `scriptum` is claimed only when `(` follows.
const GUARDED_IDS: [DiagnosticId; 8] = [
    DiagnosticId::RatioTypeArgumentsStart,
    DiagnosticId::ClosureParametersEnd,
    DiagnosticId::ClosureBodyMarker,
    DiagnosticId::ArgumentLabelSeparator,
    DiagnosticId::CallTypeArgumentsEnd,
    DiagnosticId::ConstructorTypeArgumentsStart,
    DiagnosticId::ConstructorTypeArgumentsEnd,
    DiagnosticId::ScriptumStart,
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

fn all_ids() -> Vec<DiagnosticId> {
    EXPR_CASES
        .iter()
        .map(|(id, _)| *id)
        .chain(GUARDED_IDS)
        .collect()
}

#[test]
fn expression_token_contracts_name_their_issue() {
    for (id, source) in EXPR_CASES {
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
fn expression_issue_slugs_are_unique() {
    let mut codes: Vec<&str> = all_ids().into_iter().map(DiagnosticId::code).collect();
    let total = codes.len();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes.len(), total);
}

#[test]
fn expression_issue_rows_exist_once_in_all_locale_packs() {
    for locale in LOCALES {
        let headers = pack_diagnostic_headers(locale);
        for id in all_ids() {
            let header = format!("[diagnostics.{}]", id.code());
            let rows = headers.iter().filter(|line| **line == header).count();
            assert_eq!(
                rows,
                1,
                "{locale}.{} ({id:?}) must have exactly one flat diagnostic row",
                id.code()
            );
        }
    }
}
