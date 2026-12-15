use crate::{LexError, LexErrorKind, Span, is_trojan_bidi_control, lex};
use radix_diagnostics::DiagnosticId;

const TROJAN_BIDI_CONTROLS: &[(char, &str)] = &[
    ('\u{202A}', "U+202A"),
    ('\u{202B}', "U+202B"),
    ('\u{202C}', "U+202C"),
    ('\u{202D}', "U+202D"),
    ('\u{202E}', "U+202E"),
    ('\u{2066}', "U+2066"),
    ('\u{2067}', "U+2067"),
    ('\u{2068}', "U+2068"),
    ('\u{2069}', "U+2069"),
];

fn bidi_errors(errors: &[LexError]) -> Vec<&LexError> {
    errors
        .iter()
        .filter(|err| err.diagnostic_id == Some(DiagnosticId::BidiControlCharacter))
        .collect()
}

fn has_arg(err: &LexError, name: &str, value: &str) -> bool {
    err.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

#[test]
fn all_trojan_bidi_controls_are_rejected_in_code() {
    for &(ch, expected_codepoint) in TROJAN_BIDI_CONTROLS {
        assert!(is_trojan_bidi_control(ch));
        let source = format!("let x ← {ch}1");
        let expected_start = source.find(ch).expect("control byte offset") as u32;
        let expected_end = expected_start + ch.len_utf8() as u32;

        let result = lex(&source);
        assert!(
            !result.success(),
            "expected failure for {expected_codepoint}"
        );
        let errors = bidi_errors(&result.errors);
        assert_eq!(errors.len(), 1, "{expected_codepoint}: {:?}", result.errors);
        assert_eq!(errors[0].kind, LexErrorKind::CharacterUnexpected);
        assert_eq!(errors[0].span, Span::new(expected_start, expected_end));
        assert!(
            has_arg(errors[0], "char", expected_codepoint),
            "{:?}",
            errors[0].args
        );
        assert!(
            !errors[0].args.iter().any(|arg| arg.value.contains(ch)),
            "raw control leaked into args: {:?}",
            errors[0].args
        );
    }
}

#[test]
fn all_trojan_bidi_controls_are_rejected_in_comments() {
    for &(ch, expected_codepoint) in TROJAN_BIDI_CONTROLS {
        let source = format!("# comment {ch} hidden\nlet x ← 1\n");
        let expected_start = source.find(ch).expect("control byte offset") as u32;
        let expected_end = expected_start + ch.len_utf8() as u32;

        let result = lex(&source);
        assert!(
            !result.success(),
            "expected failure for {expected_codepoint}"
        );
        let errors = bidi_errors(&result.errors);
        assert_eq!(errors.len(), 1, "{expected_codepoint}: {:?}", result.errors);
        assert_eq!(errors[0].span, Span::new(expected_start, expected_end));
        assert!(
            has_arg(errors[0], "char", expected_codepoint),
            "{:?}",
            errors[0].args
        );
    }
}

#[test]
fn all_trojan_bidi_controls_are_rejected_in_string_literals() {
    for &(ch, expected_codepoint) in TROJAN_BIDI_CONTROLS {
        let cases = [
            format!("let s ← \"prefix {ch} suffix\""),
            format!("let s ← «block {ch} text»"),
            format!("let s ← `template {ch} text`"),
            format!("let s ← 'ascii {ch} text'"),
            format!("let b ← |00 {ch} ff|"),
            format!("let r ← regex /abc{ch}def/"),
        ];

        for source in cases {
            let expected_start = source.find(ch).expect("control byte offset") as u32;
            let expected_end = expected_start + ch.len_utf8() as u32;

            let result = lex(&source);
            assert!(
                !result.success(),
                "expected failure for {expected_codepoint} in {source:?}"
            );
            let errors = bidi_errors(&result.errors);
            assert_eq!(
                errors.len(),
                1,
                "{expected_codepoint} in {source:?}: {:?}",
                result.errors
            );
            assert_eq!(errors[0].span, Span::new(expected_start, expected_end));
            assert!(
                has_arg(errors[0], "char", expected_codepoint),
                "{:?}",
                errors[0].args
            );
        }
    }
}

#[test]
fn multiple_bidi_controls_in_one_comment_or_literal_each_report_their_own_span() {
    let source = "# \u{202E}first \u{2066}second\u{2069}\n";
    let result = lex(source);
    let errors = bidi_errors(&result.errors);
    assert_eq!(errors.len(), 3, "{:?}", result.errors);
    assert!(has_arg(errors[0], "char", "U+202E"));
    assert!(has_arg(errors[1], "char", "U+2066"));
    assert!(has_arg(errors[2], "char", "U+2069"));
    assert!(errors[0].span.end <= errors[1].span.start);
    assert!(errors[1].span.end <= errors[2].span.start);
}

#[test]
fn unaffected_arabic_rtl_source_and_escaped_unicode_literals_are_accepted() {
    let sources = [
        // Normal Arabic identifiers, comments, and literals without BiDi override/isolate controls.
        "# تعليق عربي طبيعي\nليكن عدد المجموع ← 42\n",
        "let text رسالة ← \"مرحبا بالعالم 123\"\n",
        "let text نص ← «نص عربي متعدد الأسطر»\n",
        // Explicit Unicode escape in a string literal is visible and safe.
        "let text escaped ← \"\\u{202E}visible\"\n",
    ];

    for source in sources {
        let result = lex(source);
        assert!(
            result.errors.is_empty(),
            "unaffected source should lex cleanly ({source:?}): {:?}",
            result.errors
        );
    }
}
