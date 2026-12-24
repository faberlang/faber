//! Scan binder conversions re-emit as head syntax and hide their materialized local.

use crate::FaberCodegen;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_lexer::{TokenKind, lex};
use radix_parser::parse;
use radix_semantic::PassConfig;
use radix_types::Primitive;

pub(super) struct LaSurface;

impl KeywordSurface for LaSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Functio => "functio",
            TokenKind::Redde => "redde",
            TokenKind::Via => "via",
            TokenKind::Ex => "ex",
            TokenKind::Apud => "apud",
            TokenKind::Sit => "sit",
            TokenKind::Itera => "itera",
            TokenKind::Incipit => "incipit",
            TokenKind::Nota => "nota",
            TokenKind::Tacet => "tacet",
            TokenKind::De => "de",
            kind => panic!("unexpected keyword {kind:?}"),
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'static str {
        id.canonical_key()
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &'static str {
        match kind {
            TypeBindingKind::ParamSigned => "signatus",
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            TypeBindingKind::Primitive(Primitive::Float) => "fractus",
            TypeBindingKind::Primitive(Primitive::Ascii) => "ascii",
            _ => "type",
        }
    }
}

#[test]
fn scan_head_conversion_reemits_tail_and_skips_only_its_local() {
    let source = "@ nucleum\nfunctio prefixes(tensor<fractus, [4]> xs) → tensor<fractus, [4]> {\n    redde scan via summa ex xs apud [i] filum lane sit value ↦ fractus {\n        redde value\n    }\n}";
    let mut parsed = parse(lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("HIR");
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &analysis.presentation, &LaSurface)
        .expect("emission")
        .code;
    assert!(emitted.contains("sit value ↦ fractus"), "{emitted}");
    assert!(!emitted.contains("__scan_element_"), "{emitted}");
    let reparsed = parse(lex(&emitted));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}

#[test]
fn conversion_tail_preserves_hint_and_recovery() {
    let source = "functio f(signatus n) → ascii[1] { redde n ↦ ascii[1] via code ⊥ '?' }";
    let mut parsed = parse(lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().expect("HIR"),
            &analysis.presentation,
            &LaSurface,
        )
        .expect("emission")
        .code;
    assert!(emitted.contains("n ↦ ascii[1] via code ⊥ '?'"), "{emitted}");
    let reparsed = parse(lex(&emitted));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}

#[test]
fn shaped_conversion_reemits_authored_glyphs_and_tails() {
    let source = "functio probe(fractus src) → fractus {\n    sit fractus dest ↞ src via trunc ⊥ 0\n    redde dest ↠ fractus via trunc ⊥ 1\n}";
    let mut parsed = parse(lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut parsed.interner);
    assert!(!analysis.success());
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().expect("refused HIR"),
            &analysis.presentation,
            &LaSurface,
        )
        .expect("source re-emission")
        .code;
    assert!(
        emitted.contains("sit fractus dest ↞ src via trunc ⊥ 0"),
        "{emitted}"
    );
    assert!(
        emitted.contains("redde dest ↠ fractus via trunc ⊥ 1"),
        "{emitted}"
    );
    let reparsed = parse(lex(&emitted));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
    assert_eq!(reparsed.program.unwrap().shaped_operator_spans.len(), 2);
}

#[test]
fn conversion_assignment_preserves_hints() {
    let source = "functio f(signatus n) → signatus {\n    sit ascii[1] ch ↤ n via code ⊥ '?'\n    sit signatus value ↤ ch via hex ⊥ 256\n    redde value\n}";
    let mut parsed = parse(lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &LaSurface,
        )
        .expect("source re-emission")
        .code;
    assert!(emitted.contains("via code"), "{emitted}");
    assert!(emitted.contains("via hex"), "{emitted}");
    let reparsed = parse(lex(&emitted));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
}
