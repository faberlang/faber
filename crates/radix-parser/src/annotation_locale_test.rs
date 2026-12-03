//! Reader-surface sealing for registered annotation families.
//!
//! A non-Latin reader pack must not silently reinterpret a canonical Latin
//! annotation spelling as an extension annotation. The pack's own spelling
//! remains valid, while the same family in Latin is a structured parse error.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

struct EnAnnotationPack;

impl KeywordPack for EnAnnotationPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            "const" => Some("fixum"),
            "let" => Some("sit"),
            "kernel" => Some("nucleum"),
            "annotation" => Some("annotatio"),
            "version" => Some("versio"),
            "commands" => Some("imperia"),
            "fragment" => Some("fragment"),
            "lane" => Some("lane"),
            "public" => Some("publica"),
            "true" => Some("verum"),
            "false" => Some("falsum"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "nucleum" => Some("kernel"),
            "annotatio" => Some("annotation"),
            "versio" => Some("version"),
            "imperia" => Some("commands"),
            "fragment" => Some("fragment"),
            "lane" => Some("lane"),
            "publica" => Some("public"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "int").then_some("numerus")
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnAnnotationPack))
}

fn assert_wrong_locale_annotation(source: &str, expected: &str) {
    let result = parse_en(source);
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleAnnotation)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected wrong-locale annotation error, got {:?}",
                result.errors
            )
        });
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "expected" && arg.value == expected),
        "expected reader spelling {expected:?}, got {:?}",
        error.args
    );
}

#[test]
fn en_annotation_spelling_is_sealed_in_both_kernel_forms() {
    assert!(parse_en("@ kernel\nfn probe() { }\n").success());
    assert!(parse_en("@ kernel { }\nfn probe() { }\n").success());
    for source in [
        "@ kernel fragment\nfn probe() { }\n",
        "@ kernel { fragment = true }\nfn probe() { }\n",
        "@ kernel { fragment = false }\nfn probe() { }\n",
    ] {
        assert!(
            parse_en(source)
                .errors
                .iter()
                .any(|error| error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)),
            "expected retired-fragment diagnostic for {source:?}"
        );
    }
    assert_wrong_locale_annotation("@ nucleum\nfn probe() { }\n", "kernel");
    assert_wrong_locale_annotation("@ nucleum { fragment = verum }\nfn probe() { }\n", "kernel");
}

#[test]
fn en_retired_fragment_forms_have_structured_identity_and_span() {
    for source in [
        "kernel probe() fragment { }\n",
        "@ kernel fragment\nfn probe() { }\n",
        "@ kernel { fragment = true }\nfn probe() { }\n",
        "@ kernel { fragment = false }\nfn probe() { }\n",
    ] {
        let result = parse_en(source);
        let error = result
            .errors
            .iter()
            .find(|error| {
                error.kind == crate::ParseErrorKind::AnnotationInvalid
                    && error.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected PARSE018 retirement identity for {source:?}: {:?}",
                    result.errors
                )
            });
        let start = source.find("fragment").unwrap();
        assert_eq!(error.span.start as usize, start);
        assert_eq!(error.span.end as usize, start + "fragment".len());
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == "fragment")
        );
    }
}

struct LocalizedKernelPack;

impl KeywordPack for LocalizedKernelPack {
    fn pack_id(&self) -> &'static str {
        "ar"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "نواة" => Some("nucleum"),
            "جزء" => Some("fragment"),
            "دالة" => Some("functio"),
            "صحيح" => Some("verum"),
            "خطأ" => Some("falsum"),
            _ => None,
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        match key {
            "nucleum" => Some("نواة"),
            "fragment" => Some("جزء"),
            "functio" => Some("دالة"),
            "verum" => Some("صحيح"),
            "falsum" => Some("خطأ"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn localized_fragment_spellings_keep_diagnostic_identity_argument_and_span() {
    for source in [
        "@ نواة جزء\nدالة probe() { }\n",
        "@ نواة { جزء = صحيح }\nدالة probe() { }\n",
        "@ نواة { جزء = خطأ }\nدالة probe() { }\n",
        "نواة probe() جزء { }\n",
    ] {
        let result = parse(lex_with_locale_pack(source, &LocalizedKernelPack));
        let error = result
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::KernelFragmentModeRetired)
            })
            .unwrap_or_else(|| panic!("expected retired diagnostic: {:?}", result.errors));
        assert_eq!(error.kind, crate::ParseErrorKind::AnnotationInvalid);
        let span_start = source.find("جزء").expect("localized fragment spelling");
        assert_eq!(error.span.start as usize, span_start);
        assert_eq!(error.span.end as usize, span_start + "جزء".len());
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == "جزء")
        );
    }
}

#[test]
fn en_removed_lane_spelling_gets_the_migration_issue_and_stays_sealed() {
    for source in [
        "@ kernel lane \"pos\"\nfn probe() { }\n",
        "@ kernel { lane = \"pos\" }\nfn probe() { }\n",
    ] {
        let result = parse_en(source);
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::KernelLaneRemoved)),
            "expected nucleum_lane_removed for {source:?}, got {:?}",
            result.errors
        );
    }
    assert_wrong_locale_annotation("@ nucleum lane \"pos\"\nfn probe() { }\n", "kernel");
    assert_wrong_locale_annotation("@ nucleum { lane = \"pos\" }\nfn probe() { }\n", "kernel");
}

#[test]
fn en_annotation_visibility_spelling_is_sealed() {
    assert!(parse_en("@ public { }\nfn probe() { }\n").success());
    assert_wrong_locale_annotation("@ publica { }\nfn probe() { }\n", "public");
}

#[test]
fn en_kernel_annotation_identity_is_sealed() {
    // The `kernel` spelling owns the annotation position on the en pack,
    // while the Latin `nucleum` spelling stays sealed out of it.
    let result = parse_en("@ kernel\nfn probe() { }\n");
    assert!(
        result.success(),
        "en `@ kernel` annotation must keep parsing: {:?}",
        result.errors
    );
    assert_wrong_locale_annotation("@ nucleum\nfn probe() { }\n", "kernel");
}

#[test]
fn en_annotation_contract_family_spelling_is_sealed() {
    assert!(parse_en("@ annotation { target = fn }\nclass Meta { }\n").success());
    assert!(parse_en("@ annotation\nclass Meta { }\n").success());
    assert_wrong_locale_annotation(
        "@ annotatio { target = fn }\nclass Meta { }\n",
        "annotation",
    );
    assert_wrong_locale_annotation("@ annotatio\nclass Meta { }\n", "annotation");
}

#[test]
fn en_cli_metadata_family_spellings_are_sealed() {
    assert!(parse_en("@ version \"1.0.0\"\nfn probe() { }\n").success());
    assert!(parse_en("@ commands \"jobs\" ex jobs\nfn probe() { }\n").success());
    assert_wrong_locale_annotation("@ versio \"1.0.0\"\nfn probe() { }\n", "version");
    assert_wrong_locale_annotation("@ imperia \"jobs\" ex jobs\nfn probe() { }\n", "commands");
}

#[test]
fn attachment_target_strings_are_rejected_but_user_payloads_remain_strings() {
    for result in [
        parse_en("@ annotation { target = \"fn\" }\nclass Meta { }\n"),
        parse_en("@ annotation { target = 'fn' }\nclass Meta { }\n"),
        parse(radix_lexer::lex(
            "@ annotatio { target = \"functio\" }\ngenus Meta { }\n",
        )),
    ] {
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ParseAnnotatioUnknownTarget)),
            "{:?}",
            result.errors
        );
    }
    let result = parse_en("@ MyAnnot { target = \"fn\" }\nfn probe() { }\n");
    assert!(result.success(), "{:?}", result.errors);
    let contract = parse_en("@ contract { target = \"evm\" }\nclass Arithmetic { }\n");
    assert!(contract.success(), "{:?}", contract.errors);
}
