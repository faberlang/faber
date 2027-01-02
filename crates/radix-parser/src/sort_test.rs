//! Parser pins for the contextual `ordinata via Direction` sort expression.

use crate::test_support::{
    ParseExpectation, assert_parse_error_id_la, assert_parse_error_matches_la, parse_ok_la,
    parse_program_la,
};
use radix_syntax::{ExprKind, SortDirection, SortExpr, SortSourceMode, StmtKind};

fn first_sort(source: &str) -> (radix_syntax::Program, radix_lexer::Interner) {
    let result = parse_ok_la(source);
    (result.program.expect("program"), result.interner)
}

fn sort_of(program: &radix_syntax::Program) -> &SortExpr {
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Expr(statement) = &function.body.as_ref().expect("body").statements[0].kind
    else {
        panic!("expected expression statement");
    };
    let ExprKind::Sort(sort) = &statement.expr.kind else {
        panic!("expected Sort node");
    };
    sort
}

#[test]
fn sort_values_and_keys_parse_with_direction_and_source_mode() {
    let (program, _) = first_sort(
        "functio t(lista<signatus> xs) → lista<signatus> { ordinata via ascendens ex xs }",
    );
    let sort = sort_of(&program);
    assert!(
        matches!(&sort.direction, radix_syntax::SortOrder::Word(direction) if *direction == SortDirection::Ascending)
    );
    assert_eq!(sort.source_mode, SortSourceMode::Values);
    assert!(sort.body.is_none());
    assert!(sort.binding.is_none());

    let (program, _) = first_sort(
        "functio t(tabula<textus, signatus> m) → lista<textus> { ordinata via descendens de m }",
    );
    let sort = sort_of(&program);
    assert!(
        matches!(&sort.direction, radix_syntax::SortOrder::Word(direction) if *direction == SortDirection::Descending)
    );
    assert_eq!(sort.source_mode, SortSourceMode::Keys);
}

#[test]
fn sort_body_binds_the_element_and_returns_the_key() {
    let (program, interner) = first_sort(
        "functio t(lista<signatus> xs) → lista<signatus> { ordinata via ascendens ex xs sit p { redde p } }",
    );
    let sort = sort_of(&program);
    assert_eq!(interner.resolve(sort.binding.as_ref().unwrap().name), "p");
    assert!(sort.body.is_some());
}

#[test]
fn sort_head_requires_via_source_and_parses_unknown_word_as_param() {
    for (source, id) in [
        (
            "functio t(lista<signatus> xs) → lista<signatus> { ordinata ex xs }",
            radix_diagnostics::DiagnosticId::SortRequiresVia,
        ),
        (
            "functio t(lista<signatus> xs) → lista<signatus> { ordinata via ascendens xs }",
            radix_diagnostics::DiagnosticId::SortRequiresSource,
        ),
    ] {
        assert_parse_error_id_la(source, id);
    }

    let (program, interner) = first_sort(
        "functio t(lista<signatus> xs) → lista<signatus> { ordinata via incognitum ex xs }",
    );
    let sort = sort_of(&program);
    assert!(matches!(
        &sort.direction,
        radix_syntax::SortOrder::Param(ident) if interner.resolve(ident.name) == "incognitum"
    ));
}

#[test]
fn sort_via_rejects_claimed_non_direction_keyword() {
    let source = "functio t(lista<signatus> xs) → lista<signatus> { ordinata via ex ex xs }";
    crate::test_support::assert_parse_error_id_la(
        source,
        radix_diagnostics::DiagnosticId::ParseSortUnknownDirection,
    );
    assert_parse_error_matches_la(
        source,
        ParseExpectation::Arg {
            name: "directions",
            value: "ascendens, descendens",
        },
    );
}

#[test]
fn itera_binder_is_not_claimed_as_a_sort_body() {
    // The bare sort source is refused (`itera_source_sort_reduce_unbound`,
    // prior work); the loop still parses, and the binder stays the loop's.
    let result = parse_program_la(
        "functio t(tabula<textus, signatus> m) → vacuum { itera ex ordinata via ascendens de m sit k { scribe k } }",
    );
    assert_eq!(result.errors.len(), 1, "{:?}", result.errors);
    assert!(
        result.errors[0].diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopSourceSortReduceUnbound)
    );
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::For(itera) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera statement");
    };
    let ExprKind::Sort(sort) = &itera.clauses[0].sources[0].kind else {
        panic!("expected sort source");
    };
    assert!(sort.body.is_none(), "the loop binder stays the loop's");
    assert_eq!(itera.bindings.len(), 1);
}

#[test]
fn sort_words_and_list_method_remain_contextual_identifiers() {
    for source in [
        "functio t(signatus ordinata) → signatus { redde ordinata }",
        "functio t(signatus ascendens) → signatus { redde ascendens }",
        "functio t(signatus descendens) → signatus { redde descendens }",
        "functio t(lista<signatus> xs) → vacuum { xs.ordina() }",
        "functio t(lista<signatus> xs) → lista<signatus> { redde xs.ordinata() }",
    ] {
        assert!(
            parse_program_la(source).success(),
            "source did not parse: {source}"
        );
    }
}

#[test]
fn sort_via_rejects_operator_glyph() {
    assert_parse_error_id_la(
        "functio t(lista<signatus> xs) → lista<signatus> { ordinata via ∑ ex xs }",
        radix_diagnostics::DiagnosticId::ParseSortUnknownDirection,
    );
}

#[test]
fn sort_key_brackets_stay_arrays_and_parenthesized_commas_stay_refused() {
    let (program, _) = first_sort(
        "functio t(lista<Persona> ps) → lista<Persona> { ordinata via ascendens ex ps sit p { redde [p.nomen, p.aetas] } }",
    );
    let sort = sort_of(&program);
    let body = sort.body.as_ref().expect("key body");
    let StmtKind::Return(statement) = &body.statements[0].kind else {
        panic!("expected return");
    };
    let ExprKind::Array(array) = &statement.value.as_ref().expect("return value").kind else {
        panic!("expected array-shaped bracket key");
    };
    assert_eq!(array.elements.len(), 2);

    assert_parse_error_id_la(
        "functio t(lista<Persona> ps) → lista<Persona> { ordinata via ascendens ex ps sit p { redde (p.nomen, p.aetas) } }",
        radix_diagnostics::DiagnosticId::ParenthesizedExpressionEnd,
    );
}

#[test]
fn sort_triangle_keys_and_trailing_ranges_parse_faithfully() {
    use radix_syntax::{SortKeyDirection, SortRangeMode};

    let cases = [
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ex libri secundum [annus ▼, titulus ▲, id ▲] ab 20 ‥ 40 }",
            vec![
                ("annus", SortKeyDirection::DescNullsLast),
                ("titulus", SortKeyDirection::AscNullsLast),
                ("id", SortKeyDirection::AscNullsLast),
            ],
            Some(SortRangeMode::Range),
        ),
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ex libri secundum [pretium △] ante 20 }",
            vec![("pretium", SortKeyDirection::AscNullsFirst)],
            Some(SortRangeMode::Exclusive),
        ),
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ex libri secundum [pretium ▽] usque 19 }",
            vec![("pretium", SortKeyDirection::DescNullsFirst)],
            Some(SortRangeMode::Inclusive),
        ),
    ];

    for (source, expected_keys, expected_range) in cases {
        let result = parse_ok_la(source);
        let program = result.program.expect("program");
        let interner = result.interner;
        let StmtKind::Func(function) = &program.statements[0].kind else {
            panic!("expected function");
        };
        let StmtKind::Expr(statement) = &function.body.as_ref().expect("body").statements[0].kind
        else {
            panic!("expected expression statement");
        };
        let ExprKind::SortKeys(sort) = &statement.expr.kind else {
            panic!("expected SortKeys node");
        };
        assert_eq!(sort.source_mode, SortSourceMode::Values);
        let actual_keys: Vec<_> = sort
            .keys
            .iter()
            .map(|k| (interner.resolve(k.key.name), k.direction))
            .collect();
        assert_eq!(actual_keys, expected_keys);
        assert_eq!(sort.range.as_ref().map(|r| r.mode), expected_range);
    }

    assert!(
        parse_program_la("functio t(signatus secundum) → signatus { redde secundum }").success(),
        "`secundum` stays an ordinary identifier outside the sort slot"
    );
}

#[test]
fn sort_triangle_keys_reject_bad_heads_duplicate_dirs_arrows_and_empty() {
    for (source, id) in [
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ab 20 ‥ 40 ex libri }",
            radix_diagnostics::DiagnosticId::SortRangeBeforeSource,
        ),
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ex libri secundum [annus ▼ ▲] }",
            radix_diagnostics::DiagnosticId::SortKeyDuplicateDirection,
        ),
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ex libri secundum [annus ↑] }",
            radix_diagnostics::DiagnosticId::SortKeyMissingDirection,
        ),
        (
            "functio t(lista<Liber> libri) → lista<Liber> { ordinata ex libri secundum [] }",
            radix_diagnostics::DiagnosticId::SortKeysEmpty,
        ),
    ] {
        assert_parse_error_id_la(source, id);
    }
}
