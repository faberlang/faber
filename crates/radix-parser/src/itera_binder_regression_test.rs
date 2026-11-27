use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, parse_ok_la, parse_program_la,
};
use crate::{ParseError, ParseErrorKind, ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{BindingPattern, ExprKind, IfBody, IteraMode, StmtKind};

struct LoopHeadEnPack;

impl KeywordPack for LoopHeadEnPack {
    fn pack_id(&self) -> &'static str {
        "en-loop-head-test"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "for" => Some("itera"),
            "from" => Some("ex"),
            "range" => Some("ab"),
            "and" => Some("et"),
            "let" => Some("sit"),
            "mut" => Some("varia"),
            "at" => Some("apud"),
            "ref" => Some("de"),
            "exclusive" => Some("ante"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "itera" => Some("for"),
            "ex" => Some("from"),
            "ab" => Some("range"),
            "et" => Some("and"),
            "sit" => Some("let"),
            "varia" => Some("mut"),
            "apud" => Some("at"),
            "de" => Some("ref"),
            "ante" => Some("exclusive"),
            _ => None,
        }
    }
}

fn parse_ok_en(source: &str) -> ParseResult {
    let result = parse(lex_with_locale_pack(source, &LoopHeadEnPack));
    assert!(
        result.success(),
        "expected English loop parse for {source}, got {:?}",
        result.errors
    );
    result
}

fn assert_en_issue(source: &str, issue: &str) {
    let result = parse(lex_with_locale_pack(source, &LoopHeadEnPack));
    assert!(
        !result.success(),
        "expected English parse refusal for {source}"
    );
    assert!(
        result.errors.iter().any(|error| {
            error
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue)
        }),
        "expected issue {issue} for {source}, got {:?}",
        result.errors
    );
}

#[test]
fn rejects_de_var_reproduction_with_fixed_repair() {
    assert_parse_error_matches_la(
        "itera de ys varia y { y ← y + 5 }",
        ParseExpectation::Args(&[
            ("issue", "itera_de_requires_fixum"),
            ("expected", "the fixed form `sit`"),
        ]),
    );
}

#[test]
fn parses_three_lockstep_sources_and_binders_inside_one_clause() {
    let result = parse_ok_la("itera ex ks et vs et ts apud [i] sit k et v et t { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 1);
    assert_eq!(stmt.clauses[0].sources.len(), 3);
    assert_eq!(stmt.bindings.len(), 1);
    assert_eq!(stmt.bindings[0].len(), 3);
    assert_eq!(stmt.apud[0].len(), 1);
}

#[test]
fn comma_opens_nested_clauses_and_binders_stay_grouped() {
    let result = parse_ok_la("itera ex xs, ab 0‥n sit x, i { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 2);
    assert!(matches!(stmt.clauses[0].mode, IteraMode::Ex));
    assert!(matches!(stmt.clauses[1].mode, IteraMode::Ab));
    assert_eq!(
        stmt.bindings.iter().map(Vec::len).collect::<Vec<_>>(),
        [1, 1]
    );
}

#[test]
fn parses_parenthesized_boolean_source_without_consuming_and_as_separator() {
    for result in [
        parse_ok_la("itera ex (left et right) sit value { tacet }"),
        parse_ok_en("for from (left and right) let value { }"),
    ] {
        let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected itera");
        };
        assert!(matches!(
            stmt.clauses[0].sources[0].kind,
            ExprKind::Paren(_)
        ));
    }
}

#[test]
fn english_head_uses_from_range_and_clause_binder_groups() {
    let result = parse_ok_en("for from xs and ys, range 0‥n x and y, i { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 2);
    assert_eq!(stmt.clauses[0].sources.len(), 2);
    assert_eq!(
        stmt.bindings.iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 1]
    );
}

#[test]
fn empty_constructor_loop_sources_are_parenthesized_before_the_body_brace() {
    let result = parse_ok_en("for from (Empty {}) value { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(
        stmt.clauses[0].sources[0].kind,
        ExprKind::Paren(_)
    ));
}

#[test]
fn a_binderless_head_discards_every_source_and_opens_the_body_at_its_brace() {
    for (source, expected_group_sizes) in [
        ("for from xs { }", vec![1]),
        ("for range 0‥n { }", vec![1]),
        ("for from xs and ys { }", vec![2]),
        ("for ref map { }", vec![1]),
        ("for from xs, range 0‥n { }", vec![1, 1]),
    ] {
        let result = parse_ok_en(source);
        let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected itera for {source}");
        };
        assert_eq!(
            stmt.bindings.iter().map(Vec::len).collect::<Vec<_>>(),
            expected_group_sizes,
            "wrong implicit discard shape for {source}"
        );
        assert!(
            stmt.bindings
                .iter()
                .flatten()
                .all(|binding| matches!(binding, BindingPattern::NameHole(_)))
        );
    }

    let latin = parse_ok_la("itera ex xs et ys, ab 0‥n { tacet }");
    let StmtKind::Itera(stmt) = &latin.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected Latin itera");
    };
    assert_eq!(
        stmt.bindings.iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 1]
    );
}

#[test]
fn de_comma_head_has_its_own_refusal() {
    assert_parse_error_matches_la(
        "itera de ks, ex vs sit k { tacet }",
        ParseExpectation::Args(&[("issue", "itera_de_comma_clause")]),
    );
    assert_parse_error_matches_la(
        "itera ex xs, de ys sit x { tacet }",
        ParseExpectation::Args(&[("issue", "itera_de_comma_clause")]),
    );
    assert_en_issue("for ref map, from xs let key { }", "itera_de_comma_clause");
    assert_en_issue("for from xs, ref map let x { }", "itera_de_comma_clause");
}

#[test]
fn bare_comma_source_has_its_own_refusal() {
    assert_parse_error_matches_la(
        "itera ex xs, ys sit x { tacet }",
        ParseExpectation::Args(&[("issue", "itera_bare_comma_source")]),
    );
    assert_en_issue("for from xs, ys let x { }", "itera_bare_comma_source");
}

#[test]
fn refuses_underscore_binder_in_itera_head() {
    assert_parse_error_matches_la(
        "itera ex 0‥3 sit _ { tacet }",
        ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
    );
    assert_en_issue("for range 0‥3 let _ { }", "underscore_name_refused");
    assert_en_issue(
        "for from xs and ys let x and _ { }",
        "underscore_name_refused",
    );
}

#[test]
fn parses_single_clause_apud_and_lane_binders() {
    let result = parse_ok_la("itera ex t apud [i, j] filum lane sit v { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.apud[0].len(), 2);
    assert_eq!(
        result.interner.resolve(stmt.filum.as_ref().unwrap().name),
        "lane"
    );
}

#[test]
fn range_clauses_require_an_explicit_mode_after_each_comma() {
    let result = parse_ok_la("itera ab 0‥m, ab 0‥n sit i, j { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 2);
    assert!(stmt.clauses.iter().all(|clause| clause.sources.len() == 1));
}

#[test]
fn range_joined_sources_are_preserved_for_semantic_refusal() {
    let result = parse_ok_en("for range 0‥n and 1‥m let i and j { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 2);
}

#[test]
fn mixed_from_source_is_preserved_for_semantic_refusal() {
    let result = parse_ok_en("for from xs and 0‥n let x and i { }");
    assert!(result.program.is_some());
}

#[test]
fn binder_clause_count_mismatch_is_preserved_for_semantic_refusal() {
    let result = parse_ok_la("itera ex xs sit a, b { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 1);
    assert_eq!(stmt.bindings.len(), 2);
}

#[test]
fn pattern_binders_are_retained_for_lockstep_refusal() {
    let result = parse_ok_en("for from xs and ys let [x] and y { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(stmt.bindings[0][0], BindingPattern::Array { .. }));
}

#[test]
fn at_names_are_assigned_clause_by_clause() {
    let result = parse_ok_en("for from xs and ys, from zs at [i, ii] let x and y, z { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.apud.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1]);
    assert_eq!(result.interner.resolve(stmt.apud[0][0].name), "i");
    assert_eq!(result.interner.resolve(stmt.apud[1][0].name), "ii");
}

#[test]
fn parses_every_required_en_shape() {
    for source in [
        "for from xs let x { }",
        "for range 0‥n let i { }",
        "for from xs, range 0‥n let x, i { }",
        "for range 0‥n, from xs let i, x { }",
        "for range 0‥n, range 0‥m let i, j { }",
        "for from xs, from ys let x, y { }",
        "for from xs and ys let x and y { }",
        "for from xs and ys and zs let x and y and z { }",
        "for from xs and ys, from zs let x and y, z { }",
        "for from xs and ys, from zs at [i, ii] let x and y, z { }",
    ] {
        assert!(
            parse_ok_en(source).program.is_some(),
            "failed to parse {source}"
        );
    }
}

#[test]
fn parses_every_required_latin_shape() {
    for source in [
        "itera ex xs sit x { tacet }",
        "itera ab 0‥n sit i { tacet }",
        "itera ex xs, ab 0‥n sit x, i { tacet }",
        "itera ab 0‥n, ex xs sit i, x { tacet }",
        "itera ab 0‥n, ab 0‥m sit i, j { tacet }",
        "itera ex xs, ex ys sit x, y { tacet }",
        "itera ex xs et ys sit x et y { tacet }",
        "itera ex xs et ys et zs sit x et y et z { tacet }",
        "itera ex xs et ys, ex zs sit x et y, z { tacet }",
        "itera ex xs et ys, ex zs apud [i, ii] sit x et y, z { tacet }",
    ] {
        assert!(
            parse_ok_la(source).program.is_some(),
            "failed to parse {source}"
        );
    }
}

#[test]
fn legacy_comma_sources_are_not_accepted_as_zip_or_product() {
    for source in [
        "itera ex xs, ys sit x, y { tacet }",
        "itera ab 0‥m, 0‥n sit i, j { tacet }",
    ] {
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Args(&[("issue", "itera_bare_comma_source")]),
        );
    }
}

#[test]
fn mode_and_source_groups_are_clause_local() {
    let result = parse_ok_la("itera ex a et b, ab 0‥n, ex c sit x et y, i, z { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 3);
    assert_eq!(stmt.clauses[0].sources.len(), 2);
    assert_eq!(
        stmt.bindings.iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 1, 1]
    );
}

#[test]
fn source_separator_does_not_leak_into_nested_boolean_expression() {
    let result = parse_ok_la("itera ex (a et b) et c sit x et y { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 2);
    assert!(matches!(
        stmt.clauses[0].sources[0].kind,
        ExprKind::Paren(_)
    ));
}

#[test]
fn mutable_policy_covers_every_clause_binder() {
    let result = parse_ok_en("for from xs, range 0‥n let mut x, i { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(
        stmt.mutability,
        radix_syntax::AstMutability::Mutable
    ));
}

#[test]
fn de_remains_single_clause_and_fixed() {
    let result = parse_ok_la("itera de map sit key { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 1);
    assert!(matches!(stmt.clauses[0].mode, IteraMode::De));
}

#[test]
fn de_comma_has_dedicated_refusal() {
    assert_parse_error_matches_la(
        "itera de xs, ex ys sit x { tacet }",
        ParseExpectation::Args(&[("issue", "itera_de_comma_clause")]),
    );
}

#[test]
fn patterns_remain_available_for_single_source_forms() {
    let result = parse_ok_la("itera ex xs sit [a, b] { nota a }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(stmt.bindings[0][0], BindingPattern::Array { .. }));
}

#[test]
fn more_than_two_sources_and_clauses_are_supported() {
    let result = parse_ok_la("itera ex a et b et c, ex d, ab 0‥n sit x et y et z, q, i { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 3);
    assert_eq!(stmt.clauses[0].sources.len(), 3);
}

#[test]
fn one_source_boolean_value_needs_parentheses() {
    let result = parse_ok_en("for from (left and right) let x { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(
        stmt.clauses[0].sources[0].kind,
        ExprKind::Paren(_)
    ));
}

#[test]
fn source_count_mismatch_remains_syntax_for_checker() {
    let result = parse_ok_la("itera ex a et b sit x { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 2);
    assert_eq!(stmt.bindings[0].len(), 1);
}

#[test]
fn nested_clause_order_is_outer_first() {
    let result = parse_ok_la("itera ab 0‥n, ex xs sit i, x { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(stmt.clauses[0].mode, IteraMode::Ab));
    assert!(matches!(stmt.clauses[1].mode, IteraMode::Ex));
}

#[test]
fn parser_keeps_independent_range_clauses() {
    let result = parse_ok_en("for range 0‥n, range 0‥m let i, j { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 2);
    assert!(
        stmt.clauses
            .iter()
            .all(|clause| matches!(clause.mode, IteraMode::Ab))
    );
}

#[test]
fn parser_keeps_nested_source_groups_independent() {
    let result = parse_ok_en("for from xs and ys, from zs let x and y, z { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 2);
    assert_eq!(stmt.clauses[1].sources.len(), 1);
    assert_eq!(
        stmt.bindings.iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 1]
    );
}

#[test]
fn parser_accepts_three_source_lockstep_proof() {
    let result = parse_ok_en("for from xs and ys and zs let x and y and z { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 3);
    assert_eq!(stmt.bindings[0].len(), 3);
}

#[test]
fn parser_preserves_clausewise_coordinates() {
    let result = parse_ok_la("itera ex xs et ys, ex zs apud [i, ii] sit x et y, z { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.apud.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1]);
}

#[test]
fn syntax_does_not_infer_mode_from_source_expression() {
    let result = parse_ok_la("itera ex 0‥n sit i { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(stmt.clauses[0].mode, IteraMode::Ex));
}

#[test]
fn a_bare_comma_does_not_join_two_sources() {
    assert_parse_error_matches_la(
        "itera ex a, b sit x, y { tacet }",
        ParseExpectation::Args(&[("issue", "itera_bare_comma_source")]),
    );
}

#[test]
fn clause_binder_names_are_not_flattened() {
    let result = parse_ok_la("itera ex a et b, ex c sit x et y, z { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    let names: Vec<_> = stmt.bindings.iter().map(Vec::len).collect();
    assert_eq!(names, [2, 1]);
}

#[test]
fn no_range_product_without_repeated_mode() {
    assert_parse_error_matches_la(
        "itera ab 0‥n, 0‥m sit i, j { tacet }",
        ParseExpectation::Args(&[("issue", "itera_bare_comma_source")]),
    );
}

#[test]
fn en_and_latin_surface_spellings_share_the_same_ast_grouping() {
    let english = parse_ok_en("for from a and b, range 0‥n let x and y, i { }");
    let latin = parse_ok_la("itera ex a et b, ab 0‥n sit x et y, i { tacet }");
    let StmtKind::Itera(en) = &english.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected English itera");
    };
    let StmtKind::Itera(la) = &latin.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected Latin itera");
    };
    assert_eq!(en.clauses.len(), la.clauses.len());
    assert_eq!(en.bindings.iter().map(Vec::len).collect::<Vec<_>>(), [2, 1]);
    assert_eq!(la.bindings.iter().map(Vec::len).collect::<Vec<_>>(), [2, 1]);
}

#[test]
fn semantic_refusals_are_not_hidden_by_parser_recovery() {
    let result = parse_ok_en("for from xs and ys let [x] and y { }");
    assert!(result.program.is_some());
}

#[test]
fn keyword_and_is_logical_inside_source_parentheses() {
    let result = parse_ok_en("for from (left and right) let x { }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(
        stmt.clauses[0].sources[0].kind,
        ExprKind::Paren(_)
    ));
}

#[test]
fn malformed_clause_binder_shape_remains_a_named_checker_case() {
    let result = parse_ok_la("itera ex xs sit a, b { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.bindings.len(), 2);
}

#[test]
fn parse_standalone_range_loop() {
    let result = parse_ok_en("for range 0‥n let i { }");
    assert!(result.program.is_some());
}

#[test]
fn parse_standalone_from_loop() {
    let result = parse_ok_en("for from xs let x { }");
    assert!(result.program.is_some());
}

#[test]
fn comma_binder_groups_match_source_clause_count() {
    let result = parse_ok_la("itera ex xs, ex ys sit x, y { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), stmt.bindings.len());
}

#[test]
fn lockstep_binder_and_connective_matches_sources() {
    let result = parse_ok_la("itera ex xs et ys sit x et y { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), stmt.bindings[0].len());
}

#[test]
fn any_number_of_lockstep_sources_is_retained() {
    let result = parse_ok_la("itera ex a et b et c et d sit w et x et y et z { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 4);
}

#[test]
fn any_number_of_clauses_is_retained() {
    let result = parse_ok_la("itera ex a, ex b, ex c sit x, y, z { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 3);
}

#[test]
fn fixed_de_loop_is_not_a_comma_clause() {
    assert_parse_error_matches_la(
        "itera de xs, ex ys sit x { tacet }",
        ParseExpectation::Args(&[("issue", "itera_de_comma_clause")]),
    );
}

#[test]
fn parser_accepts_fixed_de_single_source() {
    let result = parse_ok_la("itera de xs sit x { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses.len(), 1);
}

#[test]
fn mixed_mode_head_keeps_outer_to_inner_order() {
    let result = parse_ok_la("itera ab 0‥n, ex xs sit i, x { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(matches!(stmt.clauses[0].mode, IteraMode::Ab));
    assert!(matches!(stmt.clauses[1].mode, IteraMode::Ex));
}

fn argument<'a>(error: &'a ParseError, name: &str) -> Option<&'a str> {
    error
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn assert_binder_type_before_name(result: &ParseResult, type_name: &str, binder: &str) {
    let error = result
        .errors
        .iter()
        .find(|error| error.kind == ParseErrorKind::BlockAbsent)
        .unwrap_or_else(|| panic!("expected PARSE022, got {:?}", result.errors));
    assert_eq!(
        argument(error, "issue"),
        Some("itera_binder_type_before_name")
    );
    assert_eq!(argument(error, "type"), Some(type_name));
    assert_eq!(argument(error, "binder"), Some(binder));
}

#[test]
fn type_written_before_the_binder_name_reports_the_conversion_form() {
    let latin = parse_program_la("itera ante 16 sit f32 j { tacet }");
    assert_binder_type_before_name(&latin, "f32", "j");

    for source in [
        "for exclusive 16 let f32 j { }",
        "for exclusive 16 let mut f32 j { }",
    ] {
        let result = parse(lex_with_locale_pack(source, &LoopHeadEnPack));
        assert_binder_type_before_name(&result, "f32", "j");
    }
}

#[test]
fn untyped_binder_heads_do_not_report_the_type_before_name_issue() {
    let result = parse(lex_with_locale_pack(
        "for from xs let i and j { }",
        &LoopHeadEnPack,
    ));
    assert!(
        result.success(),
        "expected English binder group parse, got {:?}",
        result.errors
    );

    for source in [
        "itera ex xs sit i ergo tacet",
        "itera ex xs sit i { tacet }",
    ] {
        let result = parse_program_la(source);
        assert!(
            result.success(),
            "expected Latin binder parse for {source}, got {:?}",
            result.errors
        );
    }
}

// Head-binder conversion tails (2026-11-26 ruling): a named binder may carry
// the ordinary `↦` tail; every other binder kind refuses it by name.

#[test]
fn parses_named_binder_conversion_tails_in_every_head_form() {
    for source in [
        "itera ante 16 sit j ↦ f32 { tacet }",
        "itera ex xs sit j ↦ u32 via hex { tacet }",
        "itera ex xs sit j ↦ i32 ⊥ d { tacet }",
        "itera ex xs sit j ↦ 0‥10 { tacet }",
        "itera ex xs et ys sit x ↦ f32 et y { tacet }",
        "itera ex xs, ante 5 sit j ↦ f32, i { tacet }",
        "itera ante 16 varia j ↦ f32 { tacet }",
        "itera ante 16 sit j ↦ f32 ergo tacet",
    ] {
        let result = parse_program_la(source);
        let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected itera for {source}");
        };
        assert!(
            result.success(),
            "expected {source} to parse, got {:?}",
            result.errors
        );
        assert_eq!(
            stmt.conversions.len(),
            stmt.bindings.len(),
            "conversions must mirror the binder groups for {source}"
        );
        assert!(
            stmt.conversions[0][0].is_some(),
            "first binder of {source} must carry a tail"
        );
    }
}

#[test]
fn tail_clauses_stop_before_the_body_block() {
    // Each head ends its tail before `{`: the recovery, the interval target,
    // and the via hint must not swallow the body block.
    for source in [
        "itera ex xs sit j ↦ i32 ⊥ d { tacet }",
        "itera ex xs sit j ↦ 0‥10 { tacet }",
        "itera ex xs sit j ↦ u32 via hex { tacet }",
    ] {
        let result = parse_program_la(source);
        let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected itera for {source}");
        };
        assert!(
            result.success(),
            "expected {source} to parse, got {:?}",
            result.errors
        );
        assert!(
            matches!(stmt.body, IfBody::Block(_)),
            "body block must survive the tail for {source}"
        );
    }
}

#[test]
fn lockstep_tail_sits_only_on_its_own_binder() {
    let result = parse_program_la("itera ex xs et ys sit x ↦ f32 et y { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(stmt.conversions[0][0].is_some());
    assert!(stmt.conversions[0][1].is_none());
}

#[test]
fn comma_nest_keeps_tails_in_their_own_clause() {
    let result = parse_program_la("itera ex xs, ante 5 sit j ↦ f32, i { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(stmt.conversions[0][0].is_some());
    assert!(stmt.conversions[1][0].is_none());
}

#[test]
fn tail_after_a_pattern_or_hole_binder_is_refused_by_name() {
    for source in [
        "itera ex xs sit [a, b] ↦ f32 { tacet }",
        "itera ex xs sit {a} ↦ f32 { tacet }",
        "itera ex xs sit ? ↦ f32 { tacet }",
    ] {
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Args(&[("issue", "itera_binder_conversio_requires_name")]),
        );
    }
}

#[test]
fn carried_reducta_refuses_a_binder_tail() {
    assert_parse_error_matches_la(
        "redde reducta ex xs cum 0 ut s sit s ↦ f32 { tacet }",
        ParseExpectation::Args(&[("issue", "reducta_carry_binder_conversio_refused")]),
    );
}

#[test]
fn type_before_name_still_reports_the_conversion_form() {
    assert_parse_error_matches_la(
        "itera ante 16 sit f32 j { tacet }",
        ParseExpectation::Args(&[("issue", "itera_binder_type_before_name")]),
    );
}

#[test]
fn postfix_conversion_expression_parses_unchanged() {
    let result = parse_program_la("sit _ x ← 0 ↦ f32");
    assert!(
        result.success(),
        "expected expression conversion parse, got {:?}",
        result.errors
    );
}
