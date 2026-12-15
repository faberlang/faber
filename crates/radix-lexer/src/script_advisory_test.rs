//! Tier-2 script coverage for the mixed-script advisory that becomes `W0003`
//! and for NFKC identifier identity: Japanese, Korean, Hebrew, Turkish, and the
//! Slavic, Nordic and Romanian Latin diacritics plus Ukrainian Cyrillic.
//!
//! Every case drives the public `lex()` path, or `lex_with_locale_pack` for
//! pack-declared spellings, and reads `mixed_script_advisories`: the table the
//! driver converts into `W0003`.

use std::collections::HashSet;

use radix_diagnostics::DiagnosticId;
use unicode_normalization::UnicodeNormalization;

use crate::{KeywordPack, LexError, LexErrorKind, LexResult, TokenKind, lex, lex_with_locale_pack};

fn assert_clean(result: &LexResult, source: &str) {
    assert!(
        result.errors.is_empty(),
        "{source}: errors: {:?}",
        result.errors
    );
    assert!(
        result.mixed_script_advisories.is_empty(),
        "{source}: unexpected mixed-script advisories: {:?}",
        result.mixed_script_advisories
    );
}

fn idents(result: &LexResult) -> Vec<String> {
    result
        .tokens
        .iter()
        .filter_map(|token| match token.kind {
            TokenKind::Ident(sym) => Some(result.interner.resolve(sym).to_owned()),
            _ => None,
        })
        .collect()
}

fn advisory_scripts(result: &LexResult) -> Vec<Vec<String>> {
    result
        .mixed_script_advisories
        .iter()
        .map(|advisory| advisory.scripts.clone())
        .collect()
}

fn assert_single_advisory(result: &LexResult, source: &str, expected: &[&str]) {
    assert!(
        result.errors.is_empty(),
        "{source}: errors: {:?}",
        result.errors
    );
    assert!(
        matches!(result.tokens[0].kind, TokenKind::Ident(_)),
        "{source}"
    );
    let expected: Vec<String> = expected.iter().map(ToString::to_string).collect();
    assert_eq!(
        advisory_scripts(result),
        vec![expected],
        "{source}: advisory scripts"
    );
}

// ---------------------------------------------------------------------------
// Japanese: UTS #39 script group (Han + Hiragana + Katakana)
// ---------------------------------------------------------------------------

#[test]
fn japanese_script_group_names_yield_no_mixed_script_advisory() {
    for source in [
        "返す",             // Kanji + Hiragana
        "もし",             // Hiragana
        "文字列",           // Kanji
        "型チェック",       // Kanji + Katakana
        "ひらがなカタカナ", // Hiragana + Katakana
        "カタカナ漢字",     // Katakana + Kanji
        "読み方_2",         // Kanji + Hiragana + Common `_` and digit
    ] {
        let result = lex(source);
        assert_clean(&result, source);
        assert_eq!(idents(&result), vec![source.to_owned()], "{source}");
    }

    // Halfwidth katakana stays Katakana under NFKC.
    let halfwidth = lex("ﾊﾝｶｸ");
    assert_clean(&halfwidth, "ﾊﾝｶｸ");
    assert_eq!(idents(&halfwidth), vec!["ハンカク".to_owned()]);
}

#[test]
fn latin_beside_japanese_scripts_still_advises() {
    assert_single_advisory(&lex("x返す"), "x返す", &["Han", "Hiragana", "Latin"]);
    assert_single_advisory(&lex("変x"), "変x", &["Han", "Latin"]);
    assert_single_advisory(&lex("aカタカナ"), "aカタカナ", &["Katakana", "Latin"]);
    assert_single_advisory(&lex("aも"), "aも", &["Hiragana", "Latin"]);
    assert_single_advisory(
        &lex("もしaカタカナ"),
        "もしaカタカナ",
        &["Hiragana", "Katakana", "Latin"],
    );

    // Full-width Latin is Latin after NFKC: `Ａ変` advises as `A変`.
    let full_width = lex("Ａ変");
    assert_single_advisory(&full_width, "Ａ変", &["Han", "Latin"]);
    assert_eq!(full_width.mixed_script_advisories[0].spelling, "A変");
}

/// Tier-2 surface declaring one Japanese, one Korean and one Hebrew spelling.
struct Tier2ScriptPack;

impl KeywordPack for Tier2ScriptPack {
    fn pack_id(&self) -> &'static str {
        "tier2-script-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "返す" => Some("redeo"),
            "변수" => Some("variabilis"),
            "שלום" => Some("pax"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn tier2_pack_keywords_resolve_without_mixed_script_advisories() {
    let result = lex_with_locale_pack("返す 변수 שלום", &Tier2ScriptPack);
    assert_clean(&result, "返す 변수 שלום");
    for (spelling, latin_key) in [("返す", "redeo"), ("변수", "variabilis"), ("שלום", "pax")]
    {
        assert_eq!(
            result.reader_keyword_latin_keys.get(spelling),
            Some(&latin_key.to_owned()),
            "{spelling} must record its Latin keyword identity"
        );
    }
    assert_eq!(idents(&result), vec!["返す", "변수", "שלום"]);
}

// ---------------------------------------------------------------------------
// Korean
// ---------------------------------------------------------------------------

#[test]
fn hangul_nfc_and_conjoining_jamo_identifiers_tokenize_identically() {
    for source in ["한글", "변수", "한글변수"] {
        let jamo: String = source.nfd().collect();
        assert_ne!(jamo, source, "{source}: NFD must decompose the syllables");
        assert!(
            jamo.chars().all(|c| matches!(c, '\u{1100}'..='\u{11FF}')),
            "{source}: NFD must be conjoining Hangul Jamo, got {jamo:?}"
        );

        let composed = lex(source);
        let decomposed = lex(&jamo);
        assert_clean(&composed, source);
        assert_clean(&decomposed, &jamo);
        assert_eq!(
            idents(&composed),
            idents(&decomposed),
            "{source}: NFC and NFD Jamo must intern identically under NFKC"
        );
        assert_eq!(idents(&composed), vec![source.to_owned()], "{source}");
    }
}

// ---------------------------------------------------------------------------
// Hebrew
// ---------------------------------------------------------------------------

#[test]
fn hebrew_identifiers_are_clean() {
    let result = lex("שלום משתנה");
    assert_clean(&result, "שלום משתנה");
    assert_eq!(idents(&result), vec!["שלום", "משתנה"]);
}

fn only_error<'a>(result: &'a LexResult, source: &str) -> &'a LexError {
    assert_eq!(
        result.errors.len(),
        1,
        "{source}: errors: {:?}",
        result.errors
    );
    &result.errors[0]
}

const TROJAN_BIDI_CONTROLS: [char; 9] = [
    '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}', '\u{202E}', '\u{2066}', '\u{2067}', '\u{2068}',
    '\u{2069}',
];

#[test]
fn bidi_controls_beside_hebrew_identifiers_are_rejected() {
    for control in TROJAN_BIDI_CONTROLS {
        let source = format!("שלום{control}x");
        let result = lex(&source);
        let error = only_error(&result, &source);
        assert_eq!(
            error.diagnostic_id,
            Some(DiagnosticId::BidiControlCharacter),
            "{source}"
        );
        assert!(
            matches!(error.kind, LexErrorKind::CharacterUnexpected),
            "{source}"
        );
        assert!(error.args.iter().any(|arg| arg.name == "char"));
        assert_eq!(
            error.args[0].value,
            format!("U+{:04X}", control as u32),
            "{source}"
        );
    }

    // Directional marks outside the Trojan set are still refused as
    // characters and are named by code point, never rendered raw.
    for mark in ['\u{061C}', '\u{200E}', '\u{200F}'] {
        let source = format!("שלום{mark}x");
        let result = lex(&source);
        let error = only_error(&result, &source);
        assert_eq!(error.diagnostic_id, Some(DiagnosticId::UnexpectedCharacter));
        assert!(
            matches!(error.kind, LexErrorKind::CharacterUnexpected),
            "{source}"
        );
        assert_eq!(
            error.args[0].value,
            format!("U+{:04X}", mark as u32),
            "{source}"
        );
    }
}

// ---------------------------------------------------------------------------
// Turkish
// ---------------------------------------------------------------------------

#[test]
fn turkish_dotted_and_dotless_letters_keep_distinct_nfkc_identities() {
    let source = "İ ı I i ş ğ ç ö ü";
    let result = lex(source);
    assert_clean(&result, source);
    let names = idents(&result);
    assert_eq!(names.len(), 9, "{names:?}");
    assert_eq!(
        names.iter().collect::<HashSet<_>>().len(),
        9,
        "all nine spellings stay pairwise distinct: {names:?}"
    );
    // U+0130 and U+0131 stay themselves under NFKC: neither folds to `I` or
    // `i`, and the decomposed `I` + U+0307 spelling composes back to U+0130.
    assert_eq!(names[0], "İ");
    assert_eq!(names[1], "ı");
    assert_eq!(names[2], "I");
    assert_eq!(names[3], "i");

    for source in ["ş ğ ç ö ü", "İstanbul ıspanak"] {
        let nfd: String = source.nfd().collect();
        let composed = lex(source);
        let decomposed = lex(&nfd);
        assert_clean(&composed, source);
        assert_clean(&decomposed, &nfd);
        assert_eq!(
            idents(&composed),
            idents(&decomposed),
            "{source}: NFC and NFD must intern identically"
        );
    }
}

// ---------------------------------------------------------------------------
// Slavic, Nordic and Romanian Latin diacritics; Ukrainian Cyrillic
// ---------------------------------------------------------------------------

#[test]
fn slavic_nordic_and_romanian_diacritics_intern_identically_in_nfc_and_nfd() {
    #[rustfmt::skip]
    let groups: &[(&str, &[(char, char)])] = &[
        ("Polish", &[('ą', 'a'), ('ć', 'c'), ('ę', 'e'), ('ł', 'l'), ('ń', 'n'), ('ó', 'o'), ('ś', 's'), ('ź', 'z'), ('ż', 'z')]),
        ("Czech", &[('č', 'c'), ('ď', 'd'), ('ě', 'e'), ('ň', 'n'), ('ř', 'r'), ('š', 's'), ('ť', 't'), ('ů', 'u'), ('ž', 'z')]),
        ("Romanian", &[('ă', 'a'), ('â', 'a'), ('î', 'i'), ('ș', 's'), ('ț', 't')]),
        ("Swedish", &[('å', 'a'), ('ä', 'a'), ('ö', 'o')]),
        ("Ukrainian Cyrillic", &[('є', 'е'), ('і', 'и'), ('ї', 'і'), ('ґ', 'г')]),
    ];
    for (label, letters) in groups {
        let composed_source: String = letters.iter().map(|(letter, _)| letter).collect();
        let nfd: String = composed_source.nfd().collect();
        let composed = lex(&composed_source);
        let decomposed = lex(&nfd);
        assert_clean(&composed, &composed_source);
        assert_clean(&decomposed, &nfd);
        assert_eq!(
            idents(&composed),
            idents(&decomposed),
            "{label}: NFC and NFD must intern identically"
        );
        assert_eq!(
            idents(&composed),
            vec![composed_source.clone()],
            "{label}: NFKC keeps the composed letters"
        );

        for &(letter, base) in *letters {
            let source = format!("{letter} {base}");
            let result = lex(&source);
            assert_clean(&result, &source);
            let names = idents(&result);
            assert_eq!(names, vec![letter.to_string(), base.to_string()], "{label}");
            let symbols: Vec<_> = result
                .tokens
                .iter()
                .filter_map(|token| match token.kind {
                    TokenKind::Ident(sym) => Some(sym),
                    _ => None,
                })
                .collect();
            assert_ne!(
                symbols[0], symbols[1],
                "{label}: {letter} must stay distinct from {base}"
            );
        }
    }
}

#[test]
fn latin_plus_ukrainian_cyrillic_homoglyphs_still_advise() {
    let pure = lex("є і ї ґ");
    assert_clean(&pure, "є і ї ґ");
    assert_eq!(idents(&pure), vec!["є", "і", "ї", "ґ"]);

    assert_single_advisory(
        // Latin `i` where Ukrainian `і` (U+0456) is expected.
        &lex("\u{0069}\u{043D}\u{0434}\u{0435}\u{043A}\u{0441}"),
        "iндекс",
        &["Cyrillic", "Latin"],
    );
    assert_single_advisory(
        // Cyrillic stem with a Latin tail.
        &lex("\u{0443}\u{043A}\u{0440}\u{0457}na"),
        "україna",
        &["Cyrillic", "Latin"],
    );
    assert_single_advisory(
        // Latin `e` among Cyrillic homoglyphs.
        &lex("р\u{0065}\u{0444}\u{0435}\u{0440}\u{0430}\u{0442}"),
        "реферат",
        &["Cyrillic", "Latin"],
    );
}

#[test]
fn cross_system_mixes_still_advise() {
    let cases: &[(&str, &[&str])] = &[
        ("aзнач", &["Cyrillic", "Latin"]),
        ("а変", &["Cyrillic", "Han"]),
        ("aאב", &["Hebrew", "Latin"]),
        ("a변수", &["Hangul", "Latin"]),
    ];
    for (source, expected) in cases {
        assert_single_advisory(&lex(source), source, expected);
    }
}
