//! The typed zero of a type is written `Type {}`; the bare form is retired.

use super::ParseResult;
use radix_syntax::{ExprKind, StmtKind};

fn parse_source(source: &str) -> ParseResult {
    crate::test_support::parse_program_la(source)
}

fn issues(result: &ParseResult) -> Vec<radix_diagnostics::DiagnosticId> {
    result
        .errors
        .iter()
        .filter_map(|error| error.diagnostic_id)
        .collect()
}

fn init_is_construct(source: &str) -> bool {
    let result = parse_source(source);
    assert!(result.success(), "{source}: {:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a declaration: {source}");
    };
    matches!(
        decl.init.as_ref().map(|e| &e.kind),
        Some(ExprKind::Construct(_))
    )
}

#[test]
fn sugar_zero_requires_empty_braces() {
    assert!(init_is_construct("sit tf32[2, 3] a ← tf32[2, 3] {}"));
    assert!(init_is_construct("sit vf32[4] v ← vf32[4] {}"));
    assert!(init_is_construct("sit mf32[2, 2] m ← mf32[2, 2] {}"));
}

#[test]
fn long_form_zero_is_a_value_expression() {
    assert!(init_is_construct(
        "sit tensor<f32, [2, 3]> a ← tensor<f32, [2, 3]> {}"
    ));
    assert!(init_is_construct(
        "sit vector<f32, magnitudo 4> v ← vector<f32, magnitudo 4> {}"
    ));
    assert!(init_is_construct(
        "sit matrix<f32, [2, 2]> m ← matrix<f32, [2, 2]> {}"
    ));
    // A vector-element tensor.
    assert!(init_is_construct(
        "sit tensor<vector<f32, magnitudo 4>, [8]> a ← tensor<vector<f32, magnitudo 4>, [8]> {}"
    ));
}

#[test]
fn zero_is_an_ordinary_receiver() {
    let result = parse_source("sit tf32[4] a ← tf32[4] {}.reple(1.5)");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn bare_form_is_retired_with_a_named_diagnostic() {
    for source in [
        "sit tf32[2] a ← tf32[2]",
        "sit tensor<f32, [2]> a ← tensor<f32, [2]>",
        "sit vector<f32, magnitudo 4> v ← vector<f32, magnitudo 4>",
    ] {
        let result = parse_source(source);
        assert!(
            issues(&result)
                .contains(&radix_diagnostics::DiagnosticId::ConstructorRequiresEmptyBraces),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn bracket_suffix_is_not_a_zero() {
    let result = parse_source("sit tf32[2] a ← tf32[2] []");
    assert!(!result.success(), "`Type []` must be refused");
    assert!(
        issues(&result).contains(&radix_diagnostics::DiagnosticId::ConstructorRequiresEmptyBraces),
        "{:?}",
        result.errors
    );
}

#[test]
fn collection_type_zero_is_refused_by_name() {
    let result = parse_source("sit _ a ← lista<f32, magnitudo 4> {}");
    assert!(
        issues(&result).contains(&radix_diagnostics::DiagnosticId::ConstructorTypeNotClaimed),
        "{:?}",
        result.errors
    );
}

#[test]
fn comparison_with_a_type_word_name_still_parses() {
    let result = parse_source("sit signatus vector ← 5\nsit bivalens b ← vector ≺ 7");
    assert!(result.success(), "{:?}", result.errors);
    let result = parse_source("sit signatus tensor ← 5\nsit bivalens b ← tensor ≺ 7");
    assert!(result.success(), "{:?}", result.errors);
    // The retired ASCII form still recovers as a comparison, reporting only itself.
    let result = parse_source("sit signatus vector ← 5\nsit bivalens b ← vector < 7");
    assert_eq!(
        issues(&result),
        vec![radix_diagnostics::DiagnosticId::ComparisonAsciiRetired]
    );
}

#[test]
fn heap_typed_empty_keeps_size_and_policy_slots() {
    let result = parse_source("sit _ h ← heap<signatus, magnitudo 0, via descendens> {}");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Var(decl) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("variable declaration");
    };
    let ExprKind::Construct(ty) = &decl.init.as_ref().unwrap().kind else {
        panic!("typed construction");
    };
    let radix_syntax::TypeExprKind::Named(_, args) = &ty.kind else {
        panic!("heap arguments");
    };
    use radix_syntax::{GenericArgExpr, LiftExtent, ShapeExpr};
    assert!(
        matches!(args.as_slice(), [GenericArgExpr::Type(_), GenericArgExpr::Size(ShapeExpr::Lift(n)), GenericArgExpr::Policy { name, .. }]
        if matches!(&**n, LiftExtent::Literal(0)) && result.interner.resolve(name.name) == "descendens")
    );
}

#[test]
fn heap_direction_refuses_glyphs_wrong_locale_words_and_holes() {
    use radix_diagnostics::DiagnosticId;
    for word in ["∑", "desc", "_"] {
        let result = parse_source(&format!("typus H = heap<signatus, via {word}>"));
        assert!(
            result.errors.iter().any(|error| {
                error.diagnostic_id == Some(DiagnosticId::HeapDirection)
                    && error
                        .args
                        .iter()
                        .any(|arg| arg.name == "direction" && arg.value == word)
            }),
            "{word}: {:?}",
            result.errors
        );
    }
}
