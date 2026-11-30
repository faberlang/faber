//! Reduction prelude witnesses gate recovery of authored binder conversions.
use crate::FaberCodegen;
use radix_hir::{HirExpressionKind, HirItemKind, HirReductionPrelude, HirStatementKind};
use radix_lexer::lex;
use radix_parser::parse;
use radix_semantic::PassConfig;

#[test]
fn reduction_prelude_witness_controls_emission() {
    let source = "functio f(tensor<numerus, [4]> xs) → fractus { redde ∑ ex xs sit x ↦ fractus { redde x } }";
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
    let HirStatementKind::Redde(Some(expr)) = &f.body.as_ref().unwrap().statements[0].kind else {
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
    presentation.reduction_preludes.push(HirReductionPrelude {
        reduction: expr.id,
        locals: prelude.iter().map(|s| s.id).collect(),
    });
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
    let HirStatementKind::Redde(Some(expr)) = &mut f.body.as_mut().unwrap().statements[0].kind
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
            "let" => Some("sit"),
            "if" => Some("si"),
            _ => None,
        }
    }
    fn type_latin_key(&self, text: &str) -> Option<&str> {
        if !self.0 {
            return None;
        }
        match text {
            "int" => Some("numerus"),
            "float" => Some("fractus"),
            "tensor" => Some("tensor"),
            _ => None,
        }
    }
    fn type_surfaces(&self) -> Vec<(String, String)> {
        if self.0 {
            vec![
                ("numerus".into(), "int".into()),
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
            (_, k) => panic!("unexpected {k:?}"),
        }
    }
    fn contextual_keyword(&self, key: &'static str) -> &str {
        if self.0 {
            match key {
                "sit" => "let",
                "functio" => "fn",
                "redde" => "return",
                _ => key,
            }
        } else {
            key
        }
    }
    fn type_surface(&self, kind: crate::surface::TypeBindingKind) -> &str {
        use radix_types::Primitive::*;
        match (self.0, kind) {
            (_, crate::surface::TypeBindingKind::TensorFamily(_)) => "tensor",
            (true, crate::surface::TypeBindingKind::Primitive(Numerus)) => "int",
            (false, crate::surface::TypeBindingKind::Primitive(Numerus)) => "numerus",
            (true, crate::surface::TypeBindingKind::Primitive(Fractus)) => "float",
            (false, crate::surface::TypeBindingKind::Primitive(Fractus)) => "fractus",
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
    let HirStatementKind::Redde(Some(expr)) = &f.body.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &expr.kind else {
        panic!()
    };
    let mut presentation = analysis.presentation.clone();
    presentation.reduction_preludes.push(HirReductionPrelude {
        reduction: expr.id,
        locals: prelude.iter().map(|s| s.id).collect(),
    });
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
            ("fn", "return", "from", "let", "if", "int", "float")
        } else {
            ("functio", "redde", "ex", "sit", "si", "numerus", "fractus")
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
fn ordinary_reduction_and_sort_keep_their_binder_bodies() {
    for (source, expected) in [
        (
            "functio f(tensor<numerus, [4]> xs) → numerus { redde ∑ ex xs sit x ∴ x }",
            "sit x ∴ x",
        ),
        (
            "functio f(lista<numerus> xs) { sit lista<numerus> a ← ordinata via ascendens ex xs sit p { redde p } }",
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
