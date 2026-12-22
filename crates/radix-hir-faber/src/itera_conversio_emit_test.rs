//! Loop-head conversion emission through parsing and semantic analysis.

use crate::{FaberCodegen, scan_binder_conversion_emit_test::LaSurface};
use radix_lexer::lex;
use radix_parser::parse;
use radix_semantic::PassConfig;

fn emit(source: &str) -> String {
    let mut parsed = parse(lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &PassConfig::base(),
        &mut interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &LaSurface,
        )
        .unwrap()
        .code
}

#[test]
fn itera_conversion_heads_reemit_and_reparse() {
    for (source, head) in [
        (
            "incipit { itera ante 2 sit j ↦ signatus ⊥ (1 + 2) { } }",
            "sit j ↦ signatus ⊥ (1 + 2)",
        ),
        (
            "incipit { itera ab 0‥2 sit j ↦ fractus { nota j } }",
            "sit j ↦ fractus",
        ),
        (
            "incipit { itera ab 0‥2 varia j ↦ signatus ⊥ 3 { nota j } }",
            "varia j ↦ signatus ⊥ 3",
        ),
        (
            "incipit { itera ab 0‥2, ab 1‥3 sit i ↦ fractus, j ↦ signatus ⊥ 3 { nota i, j } }",
            "sit j ↦ signatus ⊥ 3",
        ),
        (
            "incipit { itera ante 2 sit j ↦ fractus { nota j } }",
            "sit j ↦ fractus",
        ),
        (
            "incipit { itera ante 2 apud [c] sit j ↦ fractus { nota c, j } }",
            "sit j ↦ fractus",
        ),
        (
            "incipit { itera ante 2 varia j ↦ ascii[1] via code ⊥ '?' { nota j } }",
            "varia j ↦ ascii[1] via code ⊥ '?'",
        ),
        (
            "incipit { itera ex [1, 2] cum [3, 4] sit a ↦ signatus cum b ↦ signatus ⊥ a { nota a, b } }",
            "sit a ↦ signatus cum b ↦ signatus ⊥ a",
        ),
        (
            "incipit { itera ex [1, 2] cum [3, 4] sit a cum b ↦ fractus { nota a, b } }",
            "sit a cum b ↦ fractus",
        ),
        (
            "incipit { itera ante 2, ante 3 sit i ↦ fractus, j ↦ fractus { nota i, j } }",
            "sit j ↦ fractus",
        ),
        (
            "incipit { itera ante 2, ante 3 filum lane sit i ↦ fractus, j ↦ fractus { tacet } }",
            "sit i ↦ fractus, j ↦ fractus",
        ),
        (
            "incipit { itera ex [1, 2] cum [3, 4] sit a ↦ fractus cum b ↦ fractus { nota a, b } }",
            "sit a ↦ fractus cum b ↦ fractus",
        ),
    ] {
        let emitted = emit(source);
        assert_eq!(emitted.matches(head).count(), 1, "{emitted}");
        assert!(!emitted.contains("__itera_element_"), "{emitted}");
        let mut parsed = parse(lex(&emitted));
        assert!(parsed.success(), "{:?}\n{emitted}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let analyzed = radix_semantic::analyze(&program, &PassConfig::base(), &mut parsed.interner);
        assert!(analyzed.success(), "{:?}\n{emitted}", analyzed.diagnostics);
    }
}

#[test]
fn nested_range_conversions_emit_each_binder_once() {
    let emitted =
        emit("incipit { itera ab 0‥2, ab 1‥3 sit i ↦ fractus, j ↦ signatus ⊥ 3 { nota i, j } }");
    assert_eq!(emitted.matches("i ↦ fractus").count(), 1, "{emitted}");
    assert_eq!(emitted.matches("j ↦ signatus ⊥ 3").count(), 1, "{emitted}");
    assert!(!emitted.contains("__itera_element_"), "{emitted}");
}

#[test]
fn itera_missing_witness_refuses_emission() {
    let mut parsed = parse(lex("incipit { itera ante 2 sit j ↦ fractus { nota j } }"));
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let mut analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    assert_eq!(analysis.presentation.loops.converted_binders.len(), 1);
    analysis.presentation.loops.converted_binders.clear();
    let error = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &LaSurface,
        )
        .expect_err("missing witness must refuse emission");
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .unwrap()
            .value,
        "itera_conversion_witness_missing"
    );
}

#[test]
fn range_product_partial_hir_conversion_heads() {
    // ForRange products arise only for one source and multiple binders, so
    // typechecking rejects them. Successful range-mode heads are covered by
    // nested_range_conversions_emit_each_binder_once (ordinary For nodes).
    let mut parsed = parse(lex(
        "incipit { itera ab 0‥2 varia a ↦ signatus ⊥ 3 cum b ↦ fractus { nota a, b } }",
    ));
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(&program, &PassConfig::base(), &mut interner);
    assert!(analysis.diagnostics.iter().any(|d| {
        d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch)
    }));
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &LaSurface,
        )
        .unwrap()
        .code;
    assert!(
        emitted.contains("varia a ↦ signatus ⊥ 3 cum b ↦ fractus"),
        "{emitted}"
    );
    assert!(!emitted.contains("__itera_element_"), "{emitted}");
    // The emitted head must round-trip: reparsing it and re-analyzing yields
    // the same clause/binder shape and the same diagnostic identities, so the
    // product head is a faithful re-emission rather than a shape change.
    let mut reparsed = parse(lex(&emitted));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
    let program = reparsed.program.take().unwrap();
    let reanalyzed = radix_semantic::analyze(&program, &PassConfig::base(), &mut reparsed.interner);
    let codes = |analysis: &radix_semantic::SemanticResult| {
        let mut codes: Vec<&'static str> = analysis
            .diagnostics
            .iter()
            .filter_map(|d| d.diagnostic_id.map(radix_diagnostics::DiagnosticId::code))
            .collect();
        codes.sort_unstable();
        codes.dedup();
        codes
    };
    assert_eq!(
        codes(&reanalyzed),
        codes(&analysis),
        "{:?}\n{emitted}",
        reanalyzed.diagnostics
    );
}

#[test]
fn ordinary_body_conversion_stays_in_body() {
    let emitted = emit("incipit { itera ante 2 sit j { sit _ value ← j ↦ fractus nota value } }");
    assert!(emitted.contains("sit j {"), "{emitted}");
    assert!(emitted.contains("j ↦ fractus"), "{emitted}");
}

#[test]
fn english_mutable_lockstep_roundtrips() {
    use crate::surface::{KeywordSurface, TypeBindingKind};
    use radix_lexer::{TokenKind, lex_with_locale_pack};
    struct En<'a>(radix_semantic::locale::KeywordSurface<'a>);
    impl KeywordSurface for En<'_> {
        fn keyword(&self, kind: TokenKind) -> &str {
            self.0.keyword(kind)
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            self.0.contextual_keyword(id)
        }
        fn type_surface(&self, kind: TypeBindingKind) -> &str {
            self.0.type_surface(kind)
        }
    }
    let pack = radix_semantic::locale::LocalePack::from_toml_path(
        radix_semantic::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let source = "main { for from [1, 2] with [3, 4] let mut a ↦ f32 with b { print a, b } }";
    let mut parsed = parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut config = PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let pack = config.locale_pack.as_ref().unwrap();
    let surface = En(radix_semantic::locale::KeywordSurface::locale(pack));
    let emitted = FaberCodegen::new(&analysis.types, &parsed.interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &surface,
        )
        .unwrap()
        .code;
    assert!(emitted.contains("let mut a ↦ f32 with b"), "{emitted}");
    assert!(!emitted.contains("__itera_element_"), "{emitted}");
    let mut reparsed = parse(lex_with_locale_pack(&emitted, pack));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
    let program = reparsed.program.take().unwrap();
    let result = radix_semantic::analyze(&program, &config, &mut reparsed.interner);
    assert!(result.success(), "{:?}\n{emitted}", result.diagnostics);
}

#[test]
fn mixed_lane_heads_roundtrip_in_both_orders() {
    for (clauses, binders) in [
        ("ante 2 cum ante 2, ante 3", "a ↦ fractus cum b, c"),
        ("ante 3, ante 2 cum ante 2", "c, a cum b ↦ fractus"),
    ] {
        let head = format!("itera {clauses} apud [i, j] filum lane sit {binders}");
        let source = format!("incipit {{ {head} {{ tacet }} }}");
        let emitted = emit(&source);
        assert!(emitted.contains(&head), "{emitted}");
        assert_eq!(emitted.matches("filum lane").count(), 1, "{emitted}");
        assert_eq!(emit(&emitted), emitted);
    }
}

#[test]
fn implied_product_heads_keep_their_origin_on_reemission() {
    for (source, expected) in [
        (
            "incipit { itera ante 2 per 1 sit a cum b { nota a, b } }",
            "itera ante 2 per 1",
        ),
        (
            "incipit { itera ab 0‥2 sit a cum b { nota a, b } }",
            "itera ab 0 ‥ 2",
        ),
    ] {
        let mut parsed = parse(lex(source));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let mut interner = parsed.interner;
        let analysis = radix_semantic::analyze(
            &parsed.program.take().unwrap(),
            &PassConfig::base(),
            &mut interner,
        );
        assert!(analysis.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch)));
        let emitted = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &LaSurface,
            )
            .unwrap()
            .code;
        assert!(emitted.contains(expected), "{emitted}");
        let parsed_again = parse(lex(&emitted));
        assert!(
            parsed_again.success(),
            "{:?}\n{emitted}",
            parsed_again.errors
        );
    }
}
