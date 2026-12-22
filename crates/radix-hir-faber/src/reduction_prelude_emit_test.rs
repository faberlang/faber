//! Reduction prelude witnesses gate recovery of authored binder conversions.
use crate::FaberCodegen;
use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};
use radix_lexer::lex;
use radix_parser::parse;
use radix_semantic::PassConfig;

#[test]
fn reduction_prelude_witness_controls_emission() {
    let source = "functio f(tensor<signatus, [4]> xs) → fractus { redde ∑ ex xs sit x ↦ fractus { redde x } }";
    let parsed = parse(lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &PassConfig::base(),
        &mut interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().unwrap();
    let HirItemKind::Function(f) = &hir.items[0].kind else {
        panic!()
    };
    let HirStatementKind::Return(Some(expr)) = &f.body.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &expr.kind else {
        panic!()
    };
    assert!(!prelude.is_empty());
    let mut codegen = FaberCodegen::new(&analysis.types, &interner);
    let error = codegen
        .generate(hir, &analysis.presentation, &Locale(false))
        .unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "reduction_prelude_witness_missing"),
        "{error:?}"
    );
    let mut presentation = analysis.presentation.clone();
    // Production producer: the same inventory the module driver runs at the
    // artifact boundary before re-emission.
    radix_hir::record_reduction_prelude_witnesses(hir, &mut presentation);
    let emitted = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &presentation, &Locale(false))
        .unwrap()
        .code;
    assert!(emitted.contains("sit x ↦ fractus"), "{emitted}");
    assert!(!emitted.contains("__reducta_raw_"), "{emitted}");
    let reparsed = parse(lex(&emitted));
    assert!(reparsed.success(), "{:?}\n{emitted}", reparsed.errors);
    presentation.reduction_preludes[0].locals.clear();
    let error = FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &presentation, &Locale(false))
        .unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "reduction_prelude_witness_mismatch"),
        "{error:?}"
    );
    let mut orphan_hir = hir.clone();
    let HirItemKind::Function(f) = &mut orphan_hir.items[0].kind else {
        panic!()
    };
    let HirStatementKind::Return(Some(expr)) = &mut f.body.as_mut().unwrap().statements[0].kind
    else {
        panic!()
    };
    let HirExpressionKind::Reduction {
        prelude,
        raw_binding,
        ..
    } = &mut expr.kind
    else {
        panic!()
    };
    prelude.clear();
    *raw_binding = None;
    let error = FaberCodegen::new(&analysis.types, &interner)
        .generate(&orphan_hir, &presentation, &Locale(false))
        .unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "reduction_prelude_witness_orphan"),
        "{error:?}"
    );
}

struct Locale(bool);
impl radix_lexer::KeywordPack for Locale {
    fn pack_id(&self) -> &'static str {
        if self.0 { "en" } else { "la" }
    }
    fn keyword_token_kind(&self, _: &str) -> Option<radix_lexer::TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        if !self.0 {
            return None;
        }
        match text {
            "fn" => Some("functio"),
            "return" => Some("redde"),
            "from" => Some("ex"),
            "with" => Some("cum"),
            "let" => Some("sit"),
            "if" => Some("si"),
            "else" => Some("secus"),
            "then" => Some("ergo"),
            _ => None,
        }
    }
    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if !self.0 {
            return None;
        }
        match text {
            "signed" => Some("signatus"),
            "float" => Some("fractus"),
            "tensor" => Some("tensor"),
            _ => None,
        }
    }
    fn type_surfaces(&self) -> Vec<(String, String)> {
        if self.0 {
            vec![
                ("signatus".into(), "signed".into()),
                ("fractus".into(), "float".into()),
                ("tensor".into(), "tensor".into()),
            ]
        } else {
            vec![]
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}
impl crate::surface::KeywordSurface for Locale {
    fn keyword(&self, kind: radix_lexer::TokenKind) -> &str {
        use radix_lexer::TokenKind::*;
        match (self.0, kind) {
            (_, Via) => "via",
            (true, Apud) => "at",
            (false, Apud) => "apud",
            (true, De) => "ref",
            (false, De) => "de",
            (true, Functio) => "fn",
            (false, Functio) => "functio",
            (true, Redde) => "return",
            (false, Redde) => "redde",
            (true, Ex) => "from",
            (false, Ex) => "ex",
            (true, Sit) => "let",
            (false, Sit) => "sit",
            (true, Si) => "if",
            (false, Si) => "si",
            (true, Secus) => "else",
            (false, Secus) => "secus",
            (true, Ergo) => "then",
            (false, Ergo) => "ergo",
            (_, k) => panic!("unexpected {k:?}"),
        }
    }
    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let key = id.canonical_key();
        if self.0 {
            match key {
                "sit" => "let",
                "cum" => "with",
                "functio" => "fn",
                "redde" => "return",
                "si" => "if",
                "secus" => "else",
                "ergo" => "then",
                _ => key,
            }
        } else {
            key
        }
    }
    fn type_surface(&self, kind: crate::surface::TypeBindingKind) -> &str {
        use radix_types::Primitive;
        match (self.0, kind) {
            (_, crate::surface::TypeBindingKind::TensorFamily(_)) => "tensor",
            (true, crate::surface::TypeBindingKind::ParamSigned) => "signed",
            (false, crate::surface::TypeBindingKind::ParamSigned) => "signatus",
            (true, crate::surface::TypeBindingKind::Primitive(Primitive::Float)) => "float",
            (false, crate::surface::TypeBindingKind::Primitive(Primitive::Float)) => "fractus",
            _ => "type",
        }
    }
}

fn emit_witnessed(source: &str, locale: &Locale) -> String {
    let parsed = parse(radix_lexer::lex_with_locale_pack(source, locale));
    assert!(parsed.success(), "{:?}\n{source}", parsed.errors);
    let mut interner = parsed.interner;
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &PassConfig::base(),
        &mut interner,
    );
    assert!(analysis.success(), "{:?}\n{source}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().unwrap();
    let HirItemKind::Function(f) = &hir.items[0].kind else {
        panic!()
    };
    let HirStatementKind::Return(Some(expr)) = &f.body.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &expr.kind else {
        panic!()
    };
    assert!(!prelude.is_empty(), "{source}");
    let mut presentation = analysis.presentation.clone();
    radix_hir::record_reduction_prelude_witnesses(hir, &mut presentation);
    FaberCodegen::new(&analysis.types, &interner)
        .generate(hir, &presentation, locale)
        .unwrap()
        .code
}

#[test]
fn reduction_prelude_two_emissions_in_both_locales() {
    for english in [false, true] {
        let locale = Locale(english);
        let (fun, ret, from, let_, if_, int, float) = if english {
            ("fn", "return", "from", "let", "if", "signed", "float")
        } else {
            ("functio", "redde", "ex", "sit", "si", "signatus", "fractus")
        };
        for (case, tail) in [
            format!("{{ {let_} {float} y ← x\n {ret} y }}"),
            "∴ x".into(),
            format!("{if_} x ≻ 0 ∴ x"),
        ]
        .into_iter()
        .enumerate()
        {
            let source = format!(
                "{fun} f(tensor<{int}, [4]> xs) → {float} {{ {ret} ∑ {from} xs {let_} x ↦ {float} {tail} }}"
            );
            let first = emit_witnessed(&source, &locale);
            assert!(first.contains(&format!("{let_} x ↦ {float}")), "{first}");
            assert!(!first.contains("__reducta_raw_"), "{first}");
            if case == 0 {
                assert!(
                    first.contains(&format!("{let_} x ↦ {float} {{\n")),
                    "{first}"
                );
                assert!(first.contains(&format!("{let_} {float} y ← x")), "{first}");
            }
            if case == 1 {
                assert!(first.contains("∴ x"), "{first}");
            }
            if case == 2 {
                assert!(
                    first.contains(&format!("↦ {float} {if_} x ≻ 0 ∴ x")),
                    "{first}"
                );
            }
            let second = emit_witnessed(&first, &locale);
            assert_eq!(first, second);
        }
    }
}

#[test]
fn lockstep_reduction_binder_conversions_reemit_in_both_locales() {
    for english in [false, true] {
        let locale = Locale(english);
        let (fun, ret, from, with, let_, if_, int, float) = if english {
            (
                "fn", "return", "from", "with", "let", "if", "signed", "float",
            )
        } else {
            (
                "functio", "redde", "ex", "cum", "sit", "si", "signatus", "fractus",
            )
        };
        let cases = [
            (
                format!(
                    "{fun} f(tensor<{int}, [4]> a, tensor<{int}, [4]> b) → {float} {{ {ret} ∑ {from} a {with} b {let_} x ↦ {float} {with} y ↦ {float} {if_} y ≻ 0.0 ∴ x + y }}"
                ),
                format!("{let_} x ↦ {float} {with} y ↦ {float}"),
            ),
            (
                format!(
                    "{fun} f(tensor<{int}, [4]> a, tensor<{int}, [4]> b) → {float} {{ {ret} ∑ {from} a {with} b {let_} x {with} y ↦ {float} {if_} y ≻ 0.0 ∴ (x ↦ {float}) + y }}"
                ),
                format!("{let_} x {with} y ↦ {float}"),
            ),
            (
                format!(
                    "{fun} f(tensor<{int}, [4]> a, tensor<{int}, [4]> b) → {float} {{ {ret} ∑ {from} a {with} b {let_} x ↦ {float} {with} y ∴ x + (y ↦ {float}) }}"
                ),
                format!("{let_} x ↦ {float} {with} y"),
            ),
        ];
        for (source, expected_head) in cases {
            let first = emit_witnessed(&source, &locale);
            assert!(first.contains(&expected_head), "{first}");
            assert!(!first.contains("__reducta_raw_"), "{first}");
            let second = emit_witnessed(&first, &locale);
            assert_eq!(first, second);
        }
    }
}

#[test]
fn ordinary_reduction_and_sort_keep_their_binder_bodies() {
    for (source, expected) in [
        (
            "functio f(tensor<signatus, [4]> xs) → signatus { redde ∑ ex xs sit x ∴ x }",
            "sit x ∴ x",
        ),
        (
            "functio f(lista<signatus> xs) { sit lista<signatus> a ← ordinata via ascendens ex xs sit p { redde p } }",
            "ordinata via ascendens ex xs sit p",
        ),
    ] {
        let parsed = parse(lex(source));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let mut interner = parsed.interner;
        let analysis = radix_semantic::analyze(
            parsed.program.as_ref().unwrap(),
            &PassConfig::base(),
            &mut interner,
        );
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        let output = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &Locale(false),
            )
            .unwrap()
            .code;
        assert!(output.contains(expected), "{output}");
    }
}

#[test]
fn parameterized_policy_words_are_reemitted_verbatim() {
    for (source, form) in [
        (
            "functio f(tensor<signatus, [4]> xs) → signatus { redde ∑ ex xs sit x ∴ x }",
            "reduction",
        ),
        (
            "@ nucleum\nfunctio f(tensor<fractus, [4]> xs) → tensor<fractus, [4]> { redde scan via summa ex xs apud [i] filum lane sit value { redde value } }",
            "scan",
        ),
        (
            "functio f(lista<signatus> xs) { sit lista<signatus> a ← ordinata via ascendens ex xs sit p { redde p } }",
            "sort",
        ),
    ] {
        let parsed = parse(lex(source));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let mut interner = parsed.interner;
        let analysis = radix_semantic::analyze(
            parsed.program.as_ref().unwrap(),
            &PassConfig::base(),
            &mut interner,
        );
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        if form == "scan" {
            // Check the ordinary operator too: preserving a parameter must not
            // disturb the concrete scan spelling.
            let output = FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &Locale(false),
                )
                .unwrap()
                .code;
            let authored_op = source
                .split("scan via ")
                .nth(1)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap();
            assert!(
                output.contains(&format!("scan via {authored_op}")),
                "{output}"
            );
        }
        let sym = interner.intern("MyPolicy");
        let mut hir = analysis.hir.clone().unwrap();
        let HirItemKind::Function(f) = &mut hir.items[0].kind else {
            panic!()
        };
        let stmt = &mut f.body.as_mut().unwrap().statements[0];
        let expr = match &mut stmt.kind {
            HirStatementKind::Return(Some(expr)) => expr,
            HirStatementKind::Local(local) => local.init.as_mut().unwrap(),
            _ => panic!(),
        };
        let expr = match &mut expr.kind {
            HirExpressionKind::Conversion { source, .. } => source.as_mut(),
            _ => expr,
        };
        match &mut expr.kind {
            HirExpressionKind::Reduction { op, .. } | HirExpressionKind::Scan { op, .. } => {
                *op = radix_hir::HirReductionOp::Param(sym)
            }
            HirExpressionKind::Sort { direction, .. } => {
                *direction = radix_hir::HirSortDirection::Param(sym)
            }
            _ => panic!("{form}: {:?}", expr.kind),
        }
        for locale in [Locale(false), Locale(true)] {
            let output = FaberCodegen::new(&analysis.types, &interner)
                .generate(&hir, &analysis.presentation, &locale)
                .unwrap()
                .code;
            assert!(output.contains("via MyPolicy"), "{form}: {output}");
            assert!(!output.contains('∑'), "{form}: {output}");
        }
    }
}

#[test]
fn three_shape_named_body_round_trips_in_both_locales() {
    for (english, source) in [
        (false, "functio f(signatus x) → signatus ∴ x * 2"),
        (true, "fn f(signed x) → signed ∴ x * 2"),
    ] {
        let locale = Locale(english);
        let emit = |source: &str| {
            let parsed = parse(radix_lexer::lex_with_locale_pack(source, &locale));
            assert!(parsed.success(), "{:?}\n{source}", parsed.errors);
            let mut interner = parsed.interner;
            let analysis = radix_semantic::analyze(
                parsed.program.as_ref().unwrap(),
                &PassConfig::base(),
                &mut interner,
            );
            assert!(analysis.success(), "{:?}\n{source}", analysis.diagnostics);
            FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &locale,
                )
                .unwrap()
                .code
        };
        let first = emit(source);
        assert!(first.contains("x * 2"), "{first}");
        assert_eq!(first, emit(&first));
    }
}

#[test]
fn three_shape_branch_comment_round_trips_in_both_locales() {
    for (english, source) in [
        (
            false,
            "functio f(signatus x) → signatus {\n # before branch\n si x ≺ 0 ∴ 0 # negative\n secus ∴ x\n}",
        ),
        (
            true,
            "fn f(signed x) → signed {\n # before branch\n if x ≺ 0 ∴ 0 # negative\n else ∴ x\n}",
        ),
    ] {
        let locale = Locale(english);
        let emit = |source: &str| {
            let parsed = parse(radix_lexer::lex_with_locale_pack(source, &locale));
            assert!(parsed.success(), "{:?}\n{source}", parsed.errors);
            let mut interner = parsed.interner;
            let analysis = radix_semantic::analyze(
                parsed.program.as_ref().unwrap(),
                &PassConfig::base(),
                &mut interner,
            );
            assert!(analysis.success(), "{:?}\n{source}", analysis.diagnostics);
            FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &locale,
                )
                .unwrap()
                .code
        };
        let first = emit(source);
        assert!(first.contains("# before branch"), "{first}");
        assert!(first.contains("# negative"), "{first}");
        assert!(
            first.contains(if english { "else" } else { "secus" }),
            "{first}"
        );
        assert_eq!(first, emit(&first));
    }
}
