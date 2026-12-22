//! Reader-surface sealing for registered annotation families.
//!
//! A non-Latin reader pack must not silently reinterpret a canonical Latin
//! annotation spelling as an extension annotation. The pack's own spelling
//! remains valid, while the same family in Latin is a structured parse error.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{
    AnnotationFieldKey, AnnotationFieldValue, AnnotationKind, StmtKind, TypeExprKind,
};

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
            "cli" => Some("cli"),
            "pure" => Some("purus"),
            "deprecated" => Some("obsoletum"),
            "faber" => Some("faber"),
            "option" => Some("optio"),
            "unstable" => Some("nondum"),
            "rename" => Some("verte"),
            "fn" => Some("functio"),
            "name" => Some("nomen"),
            "short" => Some("brevis"),
            "long" => Some("longum"),
            "description" => Some("descriptio"),
            "class" => Some("genus"),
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
            "binding" => Some("binding"),
            "target" => Some("target"),
            "field" => Some("field"),
            "null" => Some("nulla"),
            "operand" => Some("operandus"),
            "rest" => Some("ceteri"),
            "coalesce" => Some("vel"),
            "global" => Some("ubique"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "cli" => Some("cli"),
            "purus" => Some("pure"),
            "obsoletum" => Some("deprecated"),
            "faber" => Some("faber"),
            "optio" => Some("option"),
            "nondum" => Some("unstable"),
            "verte" => Some("rename"),
            "functio" => Some("fn"),
            "nomen" => Some("name"),
            "brevis" => Some("short"),
            "longum" => Some("long"),
            "descriptio" => Some("description"),
            "genus" => Some("class"),
            "nucleum" => Some("kernel"),
            "annotatio" => Some("annotation"),
            "versio" => Some("version"),
            "imperia" => Some("commands"),
            "fragment" => Some("fragment"),
            "lane" => Some("lane"),
            "publica" => Some("public"),
            "binding" => Some("binding"),
            "target" => Some("target"),
            "field" => Some("field"),
            "verum" => Some("true"),
            "falsum" => Some("false"),
            "nulla" => Some("null"),
            "operandus" => Some("operand"),
            "ceteri" => Some("rest"),
            "vel" => Some("coalesce"),
            "ubique" => Some("global"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "signed").then_some("signatus")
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

/// Assert one `wrong_locale_annotation_field` error carrying the authored `field`
/// word and the active-surface `expected` word, for both sealed keys and target values.
fn assert_wrong_locale_annotation_field(result: &ParseResult, field: &str, expected: &str) {
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleAnnotationField)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected wrong-locale annotation field error for {field:?}, got {:?}",
                result.errors
            )
        });
    assert_eq!(error.kind, crate::ParseErrorKind::AnnotationInvalid);
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "field" && arg.value == field),
        "expected authored field word {field:?}, got {:?}",
        error.args
    );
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

#[test]
fn en_annotation_attachment_target_words_are_locale_sealed() {
    // The active spellings parse and keep the canonical identity for the shared decoder.
    assert!(parse_en("@ annotation { target = fn }\nclass Meta { }\n").success());
    assert!(parse_en("@ annotation { target = field }\nclass Meta { }\n").success());
    // The Latin target word under the en surface is a wrong-locale field value.
    assert_wrong_locale_annotation_field(
        &parse_en("@ annotation { target = functio }\nclass Meta { }\n"),
        "functio",
        "fn",
    );
    // A foreign spelling from the attachment-surface table is refused the same way.
    assert_wrong_locale_annotation_field(
        &parse_en("@ annotation { target = función }\nclass Meta { }\n"),
        "función",
        "fn",
    );
}

#[test]
fn la_annotation_attachment_target_words_are_locale_sealed() {
    // Registry-direct (la) accepts the canonical Latin word and the identity `field` word.
    assert!(
        parse(radix_lexer::lex(
            "@ annotatio { target = functio }\ngenus Meta { }\n"
        ))
        .success()
    );
    assert!(
        parse(radix_lexer::lex(
            "@ annotatio { target = field }\ngenus Meta { }\n"
        ))
        .success()
    );
    // The en spelling is a wrong-locale field value on the Latin surface.
    assert_wrong_locale_annotation_field(
        &parse(radix_lexer::lex(
            "@ annotatio { target = fn }\ngenus Meta { }\n",
        )),
        "fn",
        "functio",
    );
    // Retired string-literal targets stay refused on the Latin surface too.
    let string_target = parse(radix_lexer::lex(
        "@ annotatio { target = \"fn\" }\ngenus Meta { }\n",
    ));
    assert!(
        string_target.errors.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ParseAnnotatioUnknownTarget)),
        "{:?}",
        string_target.errors
    );
}

#[test]
fn en_annotation_field_keys_are_locale_sealed() {
    // The en key spelling canonicalizes and parses.
    assert!(parse_en("@ annotation { name = \"wire\" }\nclass Meta { }\n").success());
    // The Latin key spelling under a compiler-owned family is a wrong-locale key.
    assert_wrong_locale_annotation_field(
        &parse_en("@ annotation { nomen = 1 }\nclass Meta { }\n"),
        "nomen",
        "name",
    );
    assert_wrong_locale_annotation_field(
        &parse_en("@ annotation { nombre = 1 }\nclass Meta { }\n"),
        "nombre",
        "name",
    );
    assert_wrong_locale_annotation_field(
        &parse_en("@ annotation { corto = 1 }\nclass Meta { }\n"),
        "corto",
        "short",
    );
    // User-defined contract keys retain authored symbols, even when claimed by the pack.
    for spelling in ["name", "nomen", "nombre", "binding", "target", "role"] {
        let source = format!("@ MyAnnot {{ {spelling} = 1 }}\nfn probe() {{ }}\n");
        let result = parse_en(&source);
        assert!(result.success(), "{:?}", result.errors);
        let annotation = &result.program.as_ref().expect("program").statements[0].annotations[0];
        let AnnotationKind::Braced(braced) = &annotation.kind else {
            panic!("expected braced annotation");
        };
        assert_eq!(
            result.interner.resolve(braced.fields[0].name.name),
            spelling
        );
    }
}

#[test]
fn en_annotation_target_word_keeps_the_canonical_identity_for_the_shared_decoder() {
    // Both sealed target spellings lower through one canonical spelling, so the
    // shared `AnnotationAttachmentTarget` decoder sees `functio`/`field` on every pack.
    let result = parse_en("@ annotation { target = fn }\nclass Meta { }\n");
    let StmtKind::Class(_) = &result.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected class declaration");
    };
    let braced = result.program.as_ref().expect("program").statements[0]
        .annotations
        .iter()
        .find_map(|annotation| match &annotation.kind {
            AnnotationKind::Braced(braced) => Some(braced),
            _ => None,
        })
        .expect("braced annotation marker");
    let target = braced
        .fields
        .iter()
        .find(|field| field.key == Some(AnnotationFieldKey::Target))
        .expect("target field");
    let AnnotationFieldValue::Type(ty) = &target.value else {
        panic!("expected named-type target value");
    };
    let TypeExprKind::Named(name, params) = &ty.kind else {
        panic!("expected named type");
    };
    assert!(params.is_empty());
    assert_eq!(result.interner.resolve(name.name), "functio");
}

#[test]
fn deprecated_braced_fields_are_family_scoped_and_locale_sealed() {
    assert!(parse_en("@ faber deprecated { since = \"1\", note = \"n\", replace = \"r\", retired = \"2\" }\nfn probe() {}\n").success());
    assert!(parse(radix_lexer::lex("@ faber obsoletum { ex = \"1\", ratio = \"n\", pro = \"r\", finis = \"2\" }\nfunctio probe() {}\n")).success());
    for (foreign, expected) in [
        ("ex", "since"),
        ("ratio", "note"),
        ("pro", "replace"),
        ("finis", "retired"),
    ] {
        let source = format!("@ faber deprecated {{ {foreign} = \"x\" }}\nfn probe() {{}}\n");
        assert_wrong_locale_annotation_field(&parse_en(&source), foreign, expected);
    }
    for (foreign, expected) in [
        ("since", "ex"),
        ("note", "ratio"),
        ("replace", "pro"),
        ("retired", "finis"),
    ] {
        let source = format!("@ faber obsoletum {{ {foreign} = \"x\" }}\nfunctio probe() {{}}\n");
        assert_wrong_locale_annotation_field(&parse(radix_lexer::lex(&source)), foreign, expected);
    }
}

#[test]
fn deprecated_unknown_registered_keys_still_obey_locale_seal() {
    assert_wrong_locale_annotation_field(
        &parse_en("@ faber deprecated { brevis = \"v\" }\nfn probe() {}\n"),
        "brevis",
        "short",
    );
    assert_wrong_locale_annotation_field(
        &parse(radix_lexer::lex(
            "@ faber obsoletum { short = \"v\" }\nfunctio probe() {}\n",
        )),
        "short",
        "brevis",
    );
    // A local but unrecognized key remains a malformed deprecation, not a locale error.
    let result = parse_en("@ faber deprecated { short = \"v\" }\nfn probe() {}\n");
    assert!(result.success(), "{:?}", result.errors);
    let AnnotationKind::FaberDeprecated(dep) =
        &result.program.as_ref().unwrap().statements[0].annotations[0].kind
    else {
        panic!("expected deprecation annotation");
    };
    assert!(dep.malformed.is_some());
}

#[test]
fn short_field_keys_follow_reader_locale_in_both_directions() {
    assert!(parse_en("@ option { short = \"v\" }\nfn probe() {}\n").success());
    assert_wrong_locale_annotation_field(
        &parse_en("@ option { brevis = \"v\" }\nfn probe() {}\n"),
        "brevis",
        "short",
    );
    assert!(
        parse(radix_lexer::lex(
            "@ optio { brevis = \"v\" }\nfunctio probe() {}\n"
        ))
        .success()
    );
    assert_wrong_locale_annotation_field(
        &parse(radix_lexer::lex(
            "@ optio { short = \"v\" }\nfunctio probe() {}\n",
        )),
        "short",
        "brevis",
    );
}

#[test]
fn latin_reader_seals_foreign_annotation_families() {
    for (source, authored, expected) in [
        ("@ annotation\ngenus Meta { }\n", "annotation", "annotatio"),
        ("@ kernel\nfunctio probe() { }\n", "kernel", "nucleum"),
        ("@ option\nfunctio probe() { }\n", "option", "optio"),
    ] {
        let result = parse(radix_lexer::lex(source));
        let error = result
            .errors
            .iter()
            .find(|e| {
                e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleAnnotation)
            })
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "annotation" && a.value == authored)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse(radix_lexer::lex("@ custom\nfunctio probe() { }\n")).success());
    assert!(parse(radix_lexer::lex("@ nucleum\nfunctio probe() { }\n")).success());
}

#[test]
fn cli_annotation_value_words_are_locale_sealed() {
    for (source, authored, expected, en) in [
        (
            "@ option { global = verum }\nfn probe() { }\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ option { global = falsum }\nfn probe() { }\n",
            "falsum",
            "false",
            true,
        ),
        (
            "@ optio { ubique = true }\nfunctio probe() { }\n",
            "true",
            "verum",
            false,
        ),
        (
            "@ optio { ubique = false }\nfunctio probe() { }\n",
            "false",
            "falsum",
            false,
        ),
        (
            "@ optio { vel = null }\nfunctio probe() { }\n",
            "null",
            "nulla",
            false,
        ),
        (
            "@ optio flag vel true\nfunctio probe() { }\n",
            "true",
            "verum",
            false,
        ),
        (
            "@ option flag coalesce verum\nfn probe() { }\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ operand { coalesce = verdadero }\nfn probe() { }\n",
            "verdadero",
            "true",
            true,
        ),
        (
            "@ operandus { ceteri = false }\nfunctio probe() { }\n",
            "false",
            "falsum",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let err = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "keyword" && a.value == authored)
        );
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse_en("@ option { global = true }\nfn probe() { }\n").success());
    assert!(parse_en("@ option flag coalesce verum()\nfn probe() { }\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ optio { ubique = verum }\nfunctio probe() { }\n"
        ))
        .success()
    );
    assert!(
        parse(radix_lexer::lex(
            "@ Custom { value = true }\nfunctio probe() { }\n"
        ))
        .success()
    );
    assert!(
        parse(radix_lexer::lex(
            "@ optio { binding = true }\nfunctio probe() { }\n"
        ))
        .success()
    );
    assert!(
        parse(radix_lexer::lex(
            "@ optio { vel = true() }\nfunctio probe() { }\n"
        ))
        .success()
    );
}

#[test]
fn deprecated_payload_value_words_are_locale_sealed() {
    for (source, authored, expected, en) in [
        (
            "@ faber deprecated { note = verum }\nfn probe() {}\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ faber deprecated { retired = falsum }\nfn probe() {}\n",
            "falsum",
            "false",
            true,
        ),
        (
            "@ faber obsoletum { ratio = true }\nfunctio probe() {}\n",
            "true",
            "verum",
            false,
        ),
        (
            "@ faber obsoletum { finis = false }\nfunctio probe() {}\n",
            "false",
            "falsum",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "keyword" && a.value == authored)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(
        parse(radix_lexer::lex(
            "@ Custom { note = true }\nfunctio probe() {}\n"
        ))
        .success()
    );
    assert!(parse_en("@ faber deprecated { note = verum() }\nfn probe() {}\n").success());
}

#[test]
fn positional_and_braced_payload_words_are_locale_sealed() {
    for (source, authored, expected, en) in [
        (
            "@ faber deprecated verum\nfn probe() {}\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ faber obsoletum null\nfunctio probe() {}\n",
            "null",
            "nulla",
            false,
        ),
        (
            "@ unstable verum \"later\"\nfn probe() {}\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ nondum false \"later\"\nfunctio probe() {}\n",
            "false",
            "falsum",
            false,
        ),
        (
            "@ unstable \"later\" verum\nfn probe() {}\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ nondum \"later\" false\nfunctio probe() {}\n",
            "false",
            "falsum",
            false,
        ),
        (
            "@ rename { target = nulla }\nfn probe() {}\n",
            "nulla",
            "null",
            true,
        ),
        (
            "@ verte { target = true }\nfunctio probe() {}\n",
            "true",
            "verum",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "keyword" && a.value == authored)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse_en("@ unstable rust \"later\"\nfn probe() {}\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ verte rs \"name\"\nfunctio probe() {}\n"
        ))
        .success()
    );
    assert!(parse_en("@ faber deprecated \"note\"\nfn probe() {}\n").success());
    // Translation templates and identifier expressions are not finite payload words.
    for source in [
        "@ unstable \"later\" verum()\nfn probe() {}\n",
        "@ rename rs verum.member\nfn probe() {}\n",
    ] {
        let result = parse_en(source);
        assert!(
            result
                .errors
                .iter()
                .all(|e| e.diagnostic_id
                    != Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn contract_target_values_are_locale_sealed() {
    for (source, authored, expected, en) in [
        (
            "@ contract { target = verum }\nfn probe() {}\n",
            "verum",
            "true",
            true,
        ),
        (
            "@ contract { target = falsum }\nfn probe() {}\n",
            "falsum",
            "false",
            true,
        ),
        (
            "@ contract { target = true }\nfunctio probe() {}\n",
            "true",
            "verum",
            false,
        ),
        (
            "@ contract { target = false }\nfunctio probe() {}\n",
            "false",
            "falsum",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "keyword" && a.value == authored)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse_en("@ contract { target = \"evm\" }\nfn probe() {}\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ contract { target = \"evm\" }\nfunctio probe() {}\n"
        ))
        .success()
    );
    assert!(parse_en("@ custom { target = verum }\nfn probe() {}\n").success());
}

#[test]
fn compiler_string_payload_slots_seal_foreign_values() {
    for (source, expected, en) in [
        ("@ cli { name = falsum }\nfn probe() {}\n", "false", true),
        ("@ option { short = verum }\nfn probe() {}\n", "true", true),
        ("@ option { long = falsum }\nfn probe() {}\n", "false", true),
        (
            "@ option flag description verum\nfn probe() {}\n",
            "true",
            true,
        ),
        (
            "@ rename { methodus = falsum }\nfn probe() {}\n",
            "false",
            true,
        ),
        (
            "@ verte { forma = true }\nfunctio probe() {}\n",
            "verum",
            false,
        ),
        (
            "@ cli { nomen = false }\nfunctio probe() {}\n",
            "falsum",
            false,
        ),
        (
            "@ optio { brevis = true }\nfunctio probe() {}\n",
            "verum",
            false,
        ),
        ("@ json { name = falsum }\nfn probe() {}\n", "false", true),
        ("@ cli falsum\nfn probe() {}\n", "false", true),
        ("@ version falsum\nfn probe() {}\n", "false", true),
        ("@ alias falsum\nfn probe() {}\n", "false", true),
        ("@ ad false\nfunctio probe() {}\n", "falsum", false),
        ("@ versio false\nfunctio probe() {}\n", "falsum", false),
        ("@ faber lane false\nfunctio probe() {}\n", "falsum", false),
        (
            "@ unstable { ratio = verum }\nfn probe() {}\n",
            "true",
            true,
        ),
        (
            "@ nondum { ratio = false }\nfunctio probe() {}\n",
            "falsum",
            false,
        ),
        (
            "@ faber { lane = false }\nfunctio probe() {}\n",
            "falsum",
            false,
        ),
        (
            "@ optio flag brevis true\nfunctio probe() {}\n",
            "verum",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse_en("@ custom { name = falsum }\nfn probe() {}\n").success());
    assert!(parse_en("@ custom falsum\nfn probe() {}\n").success());
    assert!(parse_en("@ option { binding = falsum }\nfn probe() {}\n").success());
}

#[test]
fn pure_family_uses_active_locale() {
    assert_wrong_locale_annotation("@ purus\nfn probe() {}\n", "pure");
    assert_wrong_locale_annotation("@ purus {}\nfn probe() {}\n", "pure");
    let result = parse(radix_lexer::lex("@ pure\nfunctio probe() {}\n"));
    assert!(
        result.errors.iter().any(
            |e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleAnnotation)
        ),
        "{:?}",
        result.errors
    );
    for result in [
        parse_en("@ pure {}\nfn probe() {}\n"),
        parse(radix_lexer::lex("@ purus {}\nfunctio probe() {}\n")),
    ] {
        assert!(result.success(), "{:?}", result.errors);
        let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0];
        let AnnotationKind::Braced(braced) = &annotation.kind else {
            panic!("expected braced annotation")
        };
        assert_eq!(braced.family, Some(radix_syntax::AnnotationFamily::Pure));
        assert_eq!(result.interner.resolve(braced.name.name), "purus");
    }
    for result in [
        parse_en("@ pure\nfn probe() {}\n"),
        parse(radix_lexer::lex("@ purus\nfunctio probe() {}\n")),
    ] {
        assert!(result.success(), "{:?}", result.errors);
        let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0];
        let AnnotationKind::Statement(stmt) = &annotation.kind else {
            panic!("expected statement annotation")
        };
        assert_eq!(stmt.family, Some(radix_syntax::AnnotationFamily::Pure));
        assert_eq!(result.interner.resolve(stmt.name.name), "purus");
    }
}

#[test]
fn compiler_directive_seal_does_not_reserve_extension_payloads() {
    for source in [
        "@ custom mone\nfn probe() {}\n",
        "@ custom laxus\nfn probe() {}\n",
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
}

struct SpanishLanePack;

impl KeywordPack for SpanishLanePack {
    fn pack_id(&self) -> &'static str {
        "es"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "carril" => Some("lane"),
            "lane" | "fn" => None,
            "función" => Some("functio"),
            "radix" => Some("radix"),
            _ => EnAnnotationPack.keyword_latin_key(text),
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        match key {
            "lane" => Some("carril"),
            "functio" => Some("función"),
            "radix" => Some("radix"),
            _ => EnAnnotationPack.keyword_spelling(key),
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
    fn type_latin_key(&self, _: &str) -> Option<&str> {
        None
    }
}

#[test]
fn localized_lane_directive_dispatches_by_identity() {
    for family in ["faber", "radix"] {
        let source = format!("@ {family} carril \"mir\"\nfunción probe() {{}}\n");
        let result = parse(lex_with_locale_pack(&source, &SpanishLanePack));
        assert!(result.success(), "{source}: {:?}", result.errors);
        let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0];
        let AnnotationKind::RadixLane(lane) = &annotation.kind else {
            panic!("expected lane directive: {:?}", annotation.kind);
        };
        assert_eq!(result.interner.resolve(lane.lane), "mir");
        let source = format!("@ {family} lane \"mir\"\nfunción probe() {{}}\n");
        let result = parse(lex_with_locale_pack(&source, &SpanishLanePack));
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == "carril")),
            "{source}: {:?}",
            result.errors
        );
    }
    let result = parse(lex_with_locale_pack(
        "@ faber carril \"mir\" extra\nfunción probe() {}\n",
        &SpanishLanePack,
    ));
    assert!(!result.success(), "extra lane argument must be rejected");
}

// A synthetic pack exercises normalization even though the installed packs share these rows.
struct LocalizedContractPack;
impl KeywordPack for LocalizedContractPack {
    fn pack_id(&self) -> &'static str {
        "test"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "pact" => Some("contract"),
            "ranked" => Some("ordering"),
            "shader_rules" => Some("shader_contract"),
            "vertex_rule" => Some("vertex_layout"),
            _ => EnAnnotationPack.keyword_latin_key(text),
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        match key {
            "contract" => Some("pact"),
            "ordering" => Some("ranked"),
            "shader_contract" => Some("shader_rules"),
            "vertex_layout" => Some("vertex_rule"),
            _ => EnAnnotationPack.keyword_spelling(key),
        }
    }
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn localized_contract_words_normalize_only_in_owned_slots() {
    let parse_local = |source| parse(lex_with_locale_pack(source, &LocalizedContractPack));
    for (source, expected_tokens) in [
        (
            "@ faber pact \"ranked\"\nfn probe() {}\n",
            vec!["contract", "ordering"],
        ),
        (
            "@ shader_rules \"vertex_rule\"\nfn probe() {}\n",
            vec!["vertex_layout"],
        ),
    ] {
        let result = parse_local(source);
        assert!(result.success(), "{:?}", result.errors);
        let AnnotationKind::Statement(stmt) =
            &result.program.as_ref().unwrap().statements[0].annotations[0].kind
        else {
            panic!("statement")
        };
        let tokens: Vec<_> = stmt
            .args
            .iter()
            .map(|t| match t.kind {
                TokenKind::Ident(s) | TokenKind::String(s) => result.interner.resolve(s),
                _ => panic!("unexpected token"),
            })
            .collect();
        assert_eq!(tokens, expected_tokens);
    }
    for (source, id, authored, expected) in [
        (
            "@ contract {}\nfn probe() {}\n",
            radix_diagnostics::DiagnosticId::WrongLocaleAnnotation,
            "contract",
            "pact",
        ),
        (
            "@ faber contract \"ranked\"\nfn probe() {}\n",
            radix_diagnostics::DiagnosticId::WrongLocaleKeyword,
            "contract",
            "pact",
        ),
        (
            "@ faber pact \"ordering\"\nfn probe() {}\n",
            radix_diagnostics::DiagnosticId::WrongLocaleKeyword,
            "ordering",
            "ranked",
        ),
        (
            "@ shader_rules \"vertex_layout\"\nfn probe() {}\n",
            radix_diagnostics::DiagnosticId::WrongLocaleKeyword,
            "vertex_layout",
            "vertex_rule",
        ),
    ] {
        let result = parse_local(source);
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(error.args.iter().any(|arg| arg.name
            == if id == radix_diagnostics::DiagnosticId::WrongLocaleAnnotation {
                "annotation"
            } else {
                "keyword"
            }
            && arg.value == authored));
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "expected" && arg.value == expected)
        );
    }
    assert!(parse_local("@ custom \"ordering\"\nfn probe() {}\n").success());
}

// Registry-direct mode falls back to self-claims even when a pack translates a family.
struct RegistryDirectFamilyPack;
impl KeywordPack for RegistryDirectFamilyPack {
    fn pack_id(&self) -> &'static str {
        "la"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "aliased" => Some("alias"),
            "pact" => Some("contract"),
            "shader_rules" => Some("shader_contract"),
            "metadata" => Some("meta"),
            _ => None,
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        match key {
            "alias" => Some("aliased"),
            "contract" => Some("pact"),
            "shader_contract" => Some("shader_rules"),
            "meta" => Some("metadata"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn registry_direct_self_claimed_canonical_families_are_sealed() {
    for (canonical, local) in [
        ("alias", "aliased"),
        ("contract", "pact"),
        ("shader_contract", "shader_rules"),
        ("meta", "metadata"),
    ] {
        let source = format!("@ {canonical} {{}}\nfunctio probe() {{}}\n");
        let result = parse(lex_with_locale_pack(&source, &RegistryDirectFamilyPack));
        let error = result
            .errors
            .iter()
            .find(|e| {
                e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleAnnotation)
            })
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "annotation" && a.value == canonical)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == local)
        );
        let source = format!("@ {local} {{}}\nfunctio probe() {{}}\n");
        let result = parse(lex_with_locale_pack(&source, &RegistryDirectFamilyPack));
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
    let result = parse(lex_with_locale_pack(
        "@ custom {}\nfunctio probe() {}\n",
        &RegistryDirectFamilyPack,
    ));
    assert!(result.success(), "{:?}", result.errors);
}

struct ExplicitSelfClaimPack;
impl KeywordPack for ExplicitSelfClaimPack {
    fn pack_id(&self) -> &'static str {
        "la"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        if text == "contract" {
            Some("contract")
        } else {
            RegistryDirectFamilyPack.keyword_latin_key(text)
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        RegistryDirectFamilyPack.keyword_spelling(key)
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn registry_direct_explicit_self_claim_remains_active() {
    let result = parse(lex_with_locale_pack(
        "@ contract {}\nfunctio probe() {}\n",
        &ExplicitSelfClaimPack,
    ));
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn cli_modifier_words_are_locale_sealed() {
    for (source, authored, expected, en) in [
        (
            "@ option flag brevis \"x\"\nfn probe() {}\n",
            "brevis",
            "short",
            true,
        ),
        (
            "@ option flag longum \"x\"\nfn probe() {}\n",
            "longum",
            "long",
            true,
        ),
        (
            "@ optio flag short \"x\"\nfunctio probe() {}\n",
            "short",
            "brevis",
            false,
        ),
        (
            "@ optio flag coalesce 1\nfunctio probe() {}\n",
            "coalesce",
            "vel",
            false,
        ),
        (
            "@ option flag descriptio \"x\"\nfn probe() {}\n",
            "descriptio",
            "description",
            true,
        ),
        (
            "@ option flag ubique\nfn probe() {}\n",
            "ubique",
            "global",
            true,
        ),
        (
            "@ option flag vel 1\nfn probe() {}\n",
            "vel",
            "coalesce",
            true,
        ),
        (
            "@ operand signed item descriptio \"x\"\nfn probe() {}\n",
            "descriptio",
            "description",
            true,
        ),
        (
            "@ operandus signatus item description \"x\"\nfunctio probe() {}\n",
            "description",
            "descriptio",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "keyword" && a.value == authored)
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse_en("@ option flag short \"x\"\nfn probe() {}\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ optio flag brevis \"x\"\nfunctio probe() {}\n"
        ))
        .success()
    );
}

struct ModifierCollisionPack;
impl KeywordPack for ModifierCollisionPack {
    fn pack_id(&self) -> &'static str {
        "test"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        if text == "brevis" {
            Some("purus")
        } else {
            EnAnnotationPack.keyword_latin_key(text)
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        if key == "purus" {
            Some("brevis")
        } else {
            EnAnnotationPack.keyword_spelling(key)
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn modifier_foreign_word_is_not_masked_by_another_context_claim() {
    let source = "@ option flag brevis \"x\"\nfn probe() {}\n";
    let result = parse(lex_with_locale_pack(source, &ModifierCollisionPack));
    let error = result
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
        .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
    assert!(
        error
            .args
            .iter()
            .any(|a| a.name == "keyword" && a.value == "brevis")
    );
    assert!(
        error
            .args
            .iter()
            .any(|a| a.name == "expected" && a.value == "short")
    );
    assert!(
        parse(lex_with_locale_pack(
            "@ option flag short \"x\"\nfn probe() {}\n",
            &ModifierCollisionPack
        ))
        .success()
    );
}

#[test]
fn foreign_operand_rest_marker_does_not_reserve_type_names() {
    for (source, expected, en) in [
        (
            "@ operand ceteri signed names\nfn probe() {}\n",
            "rest",
            true,
        ),
        (
            "@ operandus rest signatus names\nfunctio probe() {}\n",
            "ceteri",
            false,
        ),
    ] {
        let result = if en {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "expected" && a.value == expected)
        );
    }
    assert!(parse_en("@ operand ceteri names\nfn probe() {}\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ operandus rest names\nfunctio probe() {}\n"
        ))
        .success()
    );
    assert!(parse_en("@ operand rest signed names\nfn probe() {}\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ operandus ceteri signatus names\nfunctio probe() {}\n"
        ))
        .success()
    );
}

struct LocalizedLaneValues;
impl KeywordPack for LocalizedLaneValues {
    fn pack_id(&self) -> &'static str {
        "test"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "flight" => Some("air"),
            "middle" => Some("mir"),
            "direct" => Some("hir-direct"),
            _ => EnAnnotationPack.keyword_latin_key(text),
        }
    }
    fn keyword_spelling(&self, key: &str) -> Option<&str> {
        match key {
            "air" => Some("flight"),
            "mir" => Some("middle"),
            "hir-direct" => Some("direct"),
            _ => EnAnnotationPack.keyword_spelling(key),
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn lane_values_are_sealed_and_normalized_in_both_forms() {
    use radix_syntax::{ExprKind, Literal};
    for (local, canonical) in [
        ("flight", "air"),
        ("middle", "mir"),
        ("direct", "hir-direct"),
    ] {
        for braced in [false, true] {
            let source = if braced {
                format!("@ faber {{ lane = \"{local}\" }}\nfn probe() {{}}\n")
            } else {
                format!("@ faber lane \"{local}\"\nfn probe() {{}}\n")
            };
            let result = parse(lex_with_locale_pack(&source, &LocalizedLaneValues));
            assert!(result.success(), "{source}: {:?}", result.errors);
            let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0].kind;
            let symbol = match annotation {
                AnnotationKind::RadixLane(lane) => lane.lane,
                AnnotationKind::Braced(record) => match &record.fields[0].value {
                    AnnotationFieldValue::Expr(expr) => match expr.kind {
                        ExprKind::Literal(Literal::String(sym)) => sym,
                        _ => panic!("expected string"),
                    },
                    _ => panic!("expected expression"),
                },
                _ => panic!("expected lane annotation"),
            };
            assert_eq!(result.interner.resolve(symbol), canonical);
            let foreign = source.replace(local, canonical);
            let result = parse(lex_with_locale_pack(&foreign, &LocalizedLaneValues));
            let error = result
                .errors
                .iter()
                .find(|e| {
                    e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)
                })
                .unwrap_or_else(|| panic!("{foreign}: {:?}", result.errors));
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "keyword" && arg.value == canonical)
            );
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == local)
            );
        }
    }
    for source in [
        "@ custom \"air\"\nfn probe() {}\n",
        "@ faber { lane = \"air\" + suffix }\nfn probe() {}\n",
        "@ faber { lane = air() }\nfn probe() {}\n",
    ] {
        let result = parse(lex_with_locale_pack(source, &LocalizedLaneValues));
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
    let local = parse(lex_with_locale_pack(
        "@ faber lane flight\nfn probe() {}\n",
        &LocalizedLaneValues,
    ));
    assert!(local.success(), "{:?}", local.errors);
    let foreign = parse(lex_with_locale_pack(
        "@ faber lane air\nfn probe() {}\n",
        &LocalizedLaneValues,
    ));
    assert!(
        foreign.errors.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword))
    );
}

#[test]
fn availability_reason_after_target_seals_foreign_literals() {
    for (source, keyword, expected) in [
        ("@ unstable rust verum\nfn probe() {}\n", "verum", "true"),
        ("@ nondum rs false\nfunctio probe() {}\n", "false", "falsum"),
    ] {
        let result = if keyword == "verum" {
            parse_en(source)
        } else {
            parse(radix_lexer::lex(source))
        };
        let error = result
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleKeyword)
            })
            .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == keyword)
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "expected" && arg.value == expected)
        );
    }
    assert!(parse_en("@ unstable rust \"later\"\nfn probe() {}\n").success());
    assert!(
        parse(radix_lexer::lex(
            "@ nondum rs \"postea\"\nfunctio probe() {}\n"
        ))
        .success()
    );
}

#[test]
fn description_requires_one_text_payload() {
    for payload in ["123", "hello"] {
        let source = format!("@ description {payload}\nfn probe() {{}}\n");
        let result = parse_en(&source);
        let error = result
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExpectedStringLiteral)
            })
            .unwrap_or_else(|| panic!("missing E0149: {:?}", result.errors));
        let start = source.find(payload).unwrap();
        assert_eq!(error.span.start as usize, start);
        assert_eq!(error.span.end as usize, start + payload.len());
    }
    for source in [
        "@ description \"Command\"\nfn probe() {}\n",
        "@ description \"Root\"\nentry {}\n",
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{:?}", result.errors);
    }
    let result = parse_en("@ description\nfn probe() {}\n");
    assert!(
        result.errors.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ExpectedStringLiteral))
    );
    let result = parse_en("@ description \"one\" \"two\"\nfn probe() {}\n");
    assert!(result.errors.iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken)));
}
