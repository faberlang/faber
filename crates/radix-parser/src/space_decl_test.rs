//! Parser tests for `spatium` / `space` declarations, axes, constraints,
//! and expression methods (#3027).

use crate::{ParseResult, parse};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{
    ExprKind, GenericParamKind, SpaceConstraintPolarity, SpaceDecl, StmtKind,
    SyntaxBuiltinTypeHead, Visitor, walk_stmt,
};

struct EnSpacePack;

impl KeywordPack for EnSpacePack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "space" => Some("spatium"),
            "point" => Some("punctum"),
            "with" => Some("cum"),
            "without" => Some("sine"),
            "axis" => Some("axis"),
            "size" => Some("magnitudo"),
            "fn" => Some("functio"),
            "and" => Some("et"),
            "or" => Some("aut"),
            "not" => Some("non"),
            "let" => Some("sit"),
            "const" => Some("fixum"),
            "mut" => Some("varia"),
            "return" => Some("redde"),
            "if" => Some("si"),
            "else" => Some("secus"),
            "for" => Some("itera"),
            "from" => Some("ex"),
            "true" => Some("verum"),
            "false" => Some("falsum"),
            "pass" => Some("tacet"),
            "class" => Some("genus"),
            "faber" => Some("faber"),
            "public" => Some("publica"),
            "tag" => Some("tag"),
            "exclusive" => Some("ante"),
            "inclusive" => Some("usque"),
            "step" => Some("per"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signed" => Some("signatus"),
            "unsigned" => Some("insignatus"),
            "bool" => Some("bivalens"),
            "string" => Some("textus"),
            "list" => Some("lista"),
            "tensor" => Some("tensor"),
            "void" => Some("vacuum"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

struct LaSpacePack;

impl KeywordPack for LaSpacePack {
    fn pack_id(&self) -> &'static str {
        "la"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "spatium" | "punctum" | "cum" | "sine" | "axis" | "magnitudo" | "functio" | "et"
            | "aut" | "non" | "sit" | "fixum" | "varia" | "redde" | "si" | "secus" | "itera"
            | "ex" | "verum" | "falsum" | "tacet" | "genus" | "faber" | "publica" | "ante"
            | "usque" | "per" => radix_lexer::lookup_keyword_spec(text).map(|spec| spec.text),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signatus" => Some("signatus"),
            "insignatus" => Some("insignatus"),
            "bivalens" => Some("bivalens"),
            "textus" => Some("textus"),
            "lista" => Some("lista"),
            "tensor" => Some("tensor"),
            "vacuum" => Some("vacuum"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnSpacePack))
}

fn parse_la(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &LaSpacePack))
}

fn slice_span(source: &str, span: radix_lexer::Span) -> &str {
    &source[span.start as usize..span.end as usize]
}

fn single_space<'a>(result: &'a ParseResult) -> &'a SpaceDecl {
    assert!(
        result.success(),
        "expected parse success, got: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 1, "expected single statement");
    match &program.statements[0].kind {
        StmtKind::Space(space) => space,
        other => panic!("expected StmtKind::Space, got {other:?}"),
    }
}

#[test]
fn family_declarations_and_applications_in_both_locales() {
    use radix_syntax::{SpaceExprKind, SpaceParamKind};
    for (source, latin) in [
        (
            "space Worker<space T, point P, size N>(point<T> team, P owner) { axis unsigned slot ∈ exclusive N }",
            false,
        ),
        (
            "spatium Worker<spatium T, punctum P, magnitudo N>(punctum<T> team, P owner) { axis insignatus slot ∈ ante N }",
            true,
        ),
    ] {
        let parsed = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        let space = single_space(&parsed);
        assert_eq!(space.type_params[0].space_kind, Some(SpaceParamKind::Space));
        assert_eq!(space.type_params[1].space_kind, Some(SpaceParamKind::Point));
        assert_eq!(space.type_params[2].kind, GenericParamKind::Size);
        assert_eq!(space.value_params.len(), 2);
    }
    for (source, latin) in [
        (
            "space S = (Worker<size 8>(team) × Other) → Staff(team)",
            false,
        ),
        (
            "spatium S = (Worker<magnitudo 8>(team) × Other) → Staff(team)",
            true,
        ),
    ] {
        let parsed = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        let space = single_space(&parsed);
        let SpaceExprKind::Mapping { domain, codomain } = &space.derived.as_ref().unwrap().kind
        else {
            panic!("mapping")
        };
        assert!(matches!(domain.kind, SpaceExprKind::Paren(_)));
        assert!(matches!(codomain.kind, SpaceExprKind::Apply { .. }));
    }
    for (source, latin) in [
        ("space S = Worker<point<Team>, size 8>(team)", false),
        ("spatium S = Worker<punctum<Team>, magnitudo 8>(team)", true),
    ] {
        let parsed = if latin {
            parse_la(source)
        } else {
            parse_en(source)
        };
        let space = single_space(&parsed);
        assert!(matches!(
            space.derived.as_ref().unwrap().kind,
            SpaceExprKind::Apply { .. }
        ));
    }
}

#[test]
fn family_point_type_and_malformed_binders() {
    for source in [
        "fn use(point<Staff(team)> p) → void {}",
        "space Bad<size N, space T> {}",
        "space Bad<space> {}",
        "space Bad() {}",
        "space Bad(point<Team> team coalesce null) {}",
    ] {
        let result = parse_en(source);
        if source.starts_with("fn ") {
            assert!(result.success(), "{:?}", result.errors);
        } else {
            assert!(!result.success(), "unexpected success for {source}");
        }
    }
}

#[test]
fn parses_patch_space_example_en() {
    let source = "\
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3

    fn samples() → size ∴ edge * edge * channels
}
";
    let result = parse_en(source);
    let space = single_space(&result);

    assert_eq!(result.interner.resolve(space.name.name), "Patch");
    assert_eq!(space.type_params.len(), 1);
    assert_eq!(space.type_params[0].kind, GenericParamKind::Size);
    assert_eq!(
        result.interner.resolve(space.type_params[0].name.name),
        "Side"
    );

    assert_eq!(space.axes.len(), 2);
    assert_eq!(result.interner.resolve(space.axes[0].name.name), "edge");
    assert_eq!(
        space.axes[0].ty.builtin_head,
        Some(SyntaxBuiltinTypeHead::Unsigned)
    );
    assert!(matches!(
        &space.axes[0].domain.kind,
        ExprKind::Array(arr) if arr.elements.len() == 3
    ));
    assert_eq!(
        slice_span(source, space.axes[0].span),
        "axis size edge ∈ [2, 4, 8]"
    );

    assert_eq!(result.interner.resolve(space.axes[1].name.name), "channels");
    assert_eq!(
        space.axes[1].ty.builtin_head,
        Some(SyntaxBuiltinTypeHead::Unsigned)
    );
    assert!(matches!(
        &space.axes[1].domain.kind,
        ExprKind::Array(arr) if arr.elements.len() == 3
    ));
    assert_eq!(
        slice_span(source, space.axes[1].span),
        "axis size channels ∈ [1, 3, 4]"
    );

    assert_eq!(space.constraints.len(), 2);
    assert_eq!(space.constraints[0].polarity, SpaceConstraintPolarity::With);
    assert_eq!(
        slice_span(source, space.constraints[0].keyword_span),
        "with"
    );
    assert_eq!(
        slice_span(source, space.constraints[0].span),
        "with Side % edge ≡ 0"
    );
    assert_eq!(
        slice_span(source, space.constraints[0].predicate.span),
        "Side % edge ≡ 0"
    );

    assert_eq!(
        space.constraints[1].polarity,
        SpaceConstraintPolarity::Without
    );
    assert_eq!(
        slice_span(source, space.constraints[1].keyword_span),
        "without"
    );
    assert_eq!(
        slice_span(source, space.constraints[1].span),
        "without edge ≡ 4 and channels ≡ 3"
    );
    assert_eq!(
        slice_span(source, space.constraints[1].predicate.span),
        "edge ≡ 4 and channels ≡ 3"
    );

    assert_eq!(space.methods.len(), 1);
    assert_eq!(
        result.interner.resolve(space.methods[0].name.name),
        "samples"
    );
    assert_eq!(
        space.methods[0].ret.builtin_head,
        Some(SyntaxBuiltinTypeHead::Unsigned)
    );
    assert_eq!(
        slice_span(source, space.methods[0].body.span),
        "edge * edge * channels"
    );
    assert_eq!(
        slice_span(source, space.methods[0].span),
        "fn samples() → size ∴ edge * edge * channels"
    );
}

#[test]
fn parses_patch_space_example_la_and_registry_direct() {
    let source = "\
spatium Patch<magnitudo Side> {
    axis magnitudo edge ∈ [2, 4, 8]
    axis magnitudo channels ∈ [1, 3, 4]

    cum Side % edge ≡ 0
    sine edge ≡ 4 et channels ≡ 3

    functio samples() → magnitudo ∴ edge * edge * channels
}
";
    for result in [
        parse_la(source),
        crate::test_support::parse_program_registry_direct(source),
    ] {
        let space = single_space(&result);
        assert_eq!(result.interner.resolve(space.name.name), "Patch");
        assert_eq!(space.type_params.len(), 1);
        assert_eq!(space.type_params[0].kind, GenericParamKind::Size);
        assert_eq!(
            result.interner.resolve(space.type_params[0].name.name),
            "Side"
        );
        assert_eq!(space.axes.len(), 2);
        assert_eq!(
            space.axes[0].ty.builtin_head,
            Some(SyntaxBuiltinTypeHead::Unsigned)
        );
        assert_eq!(space.constraints.len(), 2);
        assert_eq!(space.constraints[0].polarity, SpaceConstraintPolarity::With);
        assert_eq!(slice_span(source, space.constraints[0].keyword_span), "cum");
        assert_eq!(
            space.constraints[1].polarity,
            SpaceConstraintPolarity::Without
        );
        assert_eq!(
            slice_span(source, space.constraints[1].keyword_span),
            "sine"
        );
        assert_eq!(space.methods.len(), 1);
        assert_eq!(
            result.interner.resolve(space.methods[0].name.name),
            "samples"
        );
        assert_eq!(
            space.methods[0].ret.builtin_head,
            Some(SyntaxBuiltinTypeHead::Unsigned)
        );
    }
}

#[test]
fn parses_empty_annotated_and_commented_spaces() {
    let empty = parse_en("space Empty {}");
    let empty_space = single_space(&empty);
    assert!(empty_space.type_params.is_empty());
    assert!(empty_space.axes.is_empty());
    assert!(empty_space.constraints.is_empty());
    assert!(empty_space.methods.is_empty());

    let commented = "\
space Grid {
    # first axis
    @ public
    axis bool active ∈ [true, false]

    # keep active only
    with active

    fn count() → signed ∴ 1
    # trailing comment
}
";
    let result = parse_en(commented);
    let space = single_space(&result);
    assert_eq!(space.axes.len(), 1);
    assert_eq!(space.axes[0].annotations.len(), 1);
    assert_eq!(
        space.axes[0].ty.builtin_head,
        Some(SyntaxBuiltinTypeHead::Boolean)
    );
    assert_eq!(space.constraints.len(), 1);
    assert_eq!(space.methods.len(), 1);
    assert_eq!(
        space.methods[0].ret.builtin_head,
        Some(SyntaxBuiltinTypeHead::Signed)
    );
}

#[test]
fn preserves_contextual_readings_outside_spaces() {
    let en_source = "\
fn reduce_axis(axis signed dim, tensor<f32, [4, 4]> t) → tensor<f32, [4]> {
    let signed space ← 1
    let signed without ← 2
    let signed axis ← 3
    space ← 4
    let bool ws ← ' '.space()
    for from xs with ys let x with y {
        pass
    }
    return t.mean(axis dim)
}

class Holder {
    let signed space
    fn space() → signed {
        return 1
    }
}
";
    let en_result = parse_en(en_source);
    assert!(
        en_result.success(),
        "contextual English uses failed: {:?}",
        en_result.errors
    );
    let en_prog = en_result.program.as_ref().expect("program");
    assert_eq!(en_prog.statements.len(), 2);
    assert!(matches!(&en_prog.statements[0].kind, StmtKind::Func(_)));
    assert!(matches!(&en_prog.statements[1].kind, StmtKind::Class(_)));

    let la_source = "\
functio reducere(axis signatus dim, tensor<f32, [4, 4]> t) → tensor<f32, [4]> {
    sit signatus spatium ← 1
    sit signatus sine ← 2
    spatium ← 3
    sit bivalens ws ← ' '.space()
    itera ex xs cum ys sit x cum y {
        tacet
    }
    redde t.mean(axis dim)
}
";
    let la_result = parse_la(la_source);
    assert!(
        la_result.success(),
        "contextual Latin uses failed: {:?}",
        la_result.errors
    );
}

#[test]
fn space_inside_block_is_rejected_as_not_top_level() {
    let source = "\
fn outer() → signed {
    space Inner {
        axis size x ∈ [1, 2]
    }
    return 1
}
";
    let result = parse_en(source);
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::DeclarationNotTopLevel)),
        "expected DeclarationNotTopLevel, got: {:?}",
        result.errors
    );
}

#[test]
fn recovers_from_missing_domain_to_next_top_level_declaration() {
    let en_source = "\
space Broken {
    axis size edge ∈
    with edge ≡ 2
}

fn after() → signed {
    return 1
}
";
    let en_result = parse_en(en_source);
    assert!(
        en_result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceAxisMissingDomain)),
        "expected SpaceAxisMissingDomain, got: {:?}",
        en_result.errors
    );
    let en_prog = en_result.program.as_ref().expect("program");
    assert!(
        en_prog
            .statements
            .iter()
            .any(|stmt| matches!(&stmt.kind, StmtKind::Func(f) if en_result.interner.resolve(f.name.name) == "after")),
        "expected recovery to top-level `fn after`"
    );

    let la_source = "\
spatium Fracta {
    axis magnitudo edge ∈
}

functio post() → signatus {
    redde 1
}
";
    let la_result = parse_la(la_source);
    assert!(
        la_result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceAxisMissingDomain)),
        "expected SpaceAxisMissingDomain in la, got: {:?}",
        la_result.errors
    );
    let la_prog = la_result.program.as_ref().expect("program");
    assert!(
        la_prog
            .statements
            .iter()
            .any(|stmt| matches!(&stmt.kind, StmtKind::Func(f) if la_result.interner.resolve(f.name.name) == "post")),
        "expected recovery to top-level `functio post`"
    );
}

#[test]
fn reports_localized_diagnostics_for_malformed_axes_constraints_and_methods() {
    // Missing `∈` in axis
    let missing_elem =
        parse_en("space S { axis size edge [2, 4] }\nfn next() → signed { return 1 }");
    assert!(
        missing_elem
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceAxisMembershipExpected)),
        "got: {:?}",
        missing_elem.errors
    );
    assert!(
        missing_elem
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Func(_)))
    );

    // Missing predicate in constraint (before member and before `}`)
    let missing_pred =
        parse_en("space S {\n    with\n    without edge ≡ 3\n}\nspace Next { axis size k ∈ [1] }");
    assert!(
        missing_pred
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceConstraintMissingPredicate)),
        "got: {:?}",
        missing_pred.errors
    );
    assert!(
        missing_pred
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Space(sp) if missing_pred.interner.resolve(sp.name.name) == "Next"))
    );

    // Broken incomplete predicate (`with edge ≡` before `fn` method)
    let broken_pred = parse_en(
        "space S {\n    with edge ≡\n    fn samples() → size ∴ 1\n}\nfn after() → signed { return 1 }",
    );
    assert!(
        broken_pred
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::ExpectedExpression)),
        "got: {:?}",
        broken_pred.errors
    );
    assert!(
        broken_pred
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Func(f) if broken_pred.interner.resolve(f.name.name) == "after"))
    );

    // Method with parameters
    let method_params =
        parse_en("space S { fn bad(signed x) → size ∴ x }\nfn after() → signed { return 1 }");
    assert!(
        method_params
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceMethodParamsNotAllowed)),
        "got: {:?}",
        method_params.errors
    );

    // Method missing return type
    let missing_ret = parse_en("space S { fn bad() ∴ 1 }\nfn after() → signed { return 1 }");
    assert!(
        missing_ret
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceMethodReturnTypeRequired)),
        "got: {:?}",
        missing_ret.errors
    );
    assert!(
        missing_ret
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Func(_)))
    );

    // Method with block body instead of `∴`
    let block_body =
        parse_en("space S { fn bad() → size { return 1 } }\nfn after() → signed { return 1 }");
    assert!(
        block_body
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceMethodThereforeBodyRequired)),
        "got: {:?}",
        block_body.errors
    );
    assert!(
        block_body
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Func(f) if block_body.interner.resolve(f.name.name) == "after"))
    );

    // Missing `{` and missing `}`
    let missing_open = parse_en("space S\nfn after() → signed { return 1 }");
    assert!(
        missing_open
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceBodyStart)),
        "got: {:?}",
        missing_open.errors
    );
    assert!(
        missing_open
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Func(_)))
    );

    let missing_close =
        parse_en("space Broken {\n    axis size x ∈ [1]\nspace Good {\n    axis size y ∈ [2]\n}");
    assert!(
        missing_close
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceBodyEnd)),
        "got: {:?}",
        missing_close.errors
    );
    assert!(
        missing_close
            .program
            .as_ref()
            .expect("program")
            .statements
            .iter()
            .any(|s| matches!(&s.kind, StmtKind::Space(sp) if missing_close.interner.resolve(sp.name.name) == "Good"))
    );

    // Unexpected member inside space
    let unexpected =
        parse_en("space S { let signed x ← 1\nwith true }\nfn after() → signed { return 1 }");
    assert!(
        unexpected
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::SpaceUnexpectedMember)),
        "got: {:?}",
        unexpected.errors
    );
}

#[test]
fn visitor_walks_space_axes_constraints_and_methods() {
    struct Recorder {
        events: Vec<&'static str>,
    }
    impl Visitor for Recorder {
        fn visit_space_decl(&mut self, space: &SpaceDecl) {
            self.events.push("space");
            radix_syntax::walk_space_decl(self, space);
        }
        fn visit_space_axis(&mut self, axis: &radix_syntax::SpaceAxis) {
            self.events.push("axis");
            radix_syntax::walk_space_axis(self, axis);
        }
        fn visit_space_constraint(&mut self, constraint: &radix_syntax::SpaceConstraint) {
            self.events.push("constraint");
            radix_syntax::walk_space_constraint(self, constraint);
        }
        fn visit_space_method(&mut self, method: &radix_syntax::SpaceMethod) {
            self.events.push("method");
            radix_syntax::walk_space_method(self, method);
        }
    }

    let result = parse_en(
        "\
space Patch<size Side> {
    axis size edge ∈ [2, 4]
    with Side % edge ≡ 0
    fn samples() → size ∴ edge * edge
}
",
    );
    let program = result.program.as_ref().expect("program");
    let mut rec = Recorder { events: Vec::new() };
    walk_stmt(&mut rec, &program.statements[0]);
    assert_eq!(rec.events, vec!["space", "axis", "constraint", "method"]);
}

fn derived_expr<'a>(result: &'a ParseResult) -> &'a radix_syntax::SpaceExpr {
    let space = single_space(result);
    assert!(space.axes.is_empty());
    assert!(space.constraints.is_empty());
    assert!(space.methods.is_empty());
    space.derived.as_ref().expect("derived space expression")
}

#[test]
fn space_relation_operands_and_chains_en_la() {
    use radix_syntax::SpaceExprKind;
    for (source, result) in [
        ("space R = A ↔\n B\n", parse_en("space R = A ↔\n B\n")),
        ("spatium R = A ↔\n B\n", parse_la("spatium R = A ↔\n B\n")),
    ] {
        let SpaceExprKind::Relation { left, right } = &derived_expr(&result).kind else {
            panic!("expected relation");
        };
        assert_eq!(slice_span(source, left.span), "A");
        assert_eq!(slice_span(source, right.span), "B");
    }
    for (source, glyph) in [
        ("space R = A ↔ B ↔ C", "↔"),
        ("space R = A ↔ B → C", "→"),
        ("space R = A → B ↔ C", "↔"),
        ("space R = A → B → C ↔ D", "↔"),
        ("spatium R = A ↔ B → C", "→"),
    ] {
        let result = if source.starts_with("space") {
            parse_en(source)
        } else {
            parse_la(source)
        };
        let error = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::SpaceRelationChain))
            .expect("chain diagnostic");
        assert_eq!(slice_span(source, error.span), glyph);
    }
    for source in [
        "space R = (A ↔ B) → C",
        "space R = A ↔ (B → C)",
        "space R = A ↔ A",
    ] {
        assert!(parse_en(source).success(), "{source}");
    }
}

#[test]
fn space_mapping_operands_spans_and_locale_parity() {
    use radix_syntax::SpaceExprKind;
    for (source, result) in [
        (
            "space Logic = pkg.Frame<size 8>→Pixel→Color\n",
            parse_en("space Logic = pkg.Frame<size 8>→Pixel→Color\n"),
        ),
        (
            "spatium Logic = pkg.Frame<magnitudo 8>→Pixel→Color\n",
            parse_la("spatium Logic = pkg.Frame<magnitudo 8>→Pixel→Color\n"),
        ),
    ] {
        let expr = derived_expr(&result);
        let SpaceExprKind::Mapping { domain, codomain } = &expr.kind else {
            panic!("mapping")
        };
        assert!(slice_span(source, domain.span).starts_with("pkg.Frame<"));
        assert_eq!(slice_span(source, codomain.span), "Pixel→Color");
        assert!(matches!(domain.kind, SpaceExprKind::Specialize { .. }));
        assert!(matches!(codomain.kind, SpaceExprKind::Mapping { .. }));
    }
    let point = parse_en("fn f(point<A→B> p) → point<A→B> { return p }\n");
    assert!(point.success(), "{:?}", point.errors);
    let outside = parse_en("let signed x ← A → B\n");
    assert!(!outside.success());
}

#[test]
fn space_mapping_multiline_continuations_and_point_grouping() {
    use radix_syntax::{SpaceExprKind, TypeExprKind};

    for result in [
        parse_en("space S = A\n    → B\n    → C\n"),
        parse_en("space S = A →\n    B →\n    C\n"),
        parse_la("spatium S = A\n    → B\n    → C\n"),
        parse_la("spatium S = A →\n    B →\n    C\n"),
    ] {
        let SpaceExprKind::Mapping { domain, codomain } = &derived_expr(&result).kind else {
            panic!("expected outer mapping");
        };
        assert!(matches!(&domain.kind, SpaceExprKind::Named(path)
            if result.interner.resolve(path[0].name) == "A"));
        let SpaceExprKind::Mapping { domain, codomain } = &codomain.kind else {
            panic!("expected right-associated mapping");
        };
        assert!(matches!(&domain.kind, SpaceExprKind::Named(path)
            if result.interner.resolve(path[0].name) == "B"));
        assert!(matches!(&codomain.kind, SpaceExprKind::Named(path)
            if result.interner.resolve(path[0].name) == "C"));
    }

    for result in [
        parse_en("fn f(point<(A → B) → C> left, point<A → (B → C)> right) {}\n"),
        parse_la("functio f(punctum<(A → B) → C> left, punctum<A → (B → C)> right) {}\n"),
    ] {
        assert!(result.success(), "{:?}", result.errors);
        let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected function");
        };
        let TypeExprKind::Point(left) = &func.params[0].ty.kind else {
            panic!("expected point type");
        };
        assert!(
            matches!(&left.kind, SpaceExprKind::Mapping { domain, codomain }
            if matches!(&domain.kind, SpaceExprKind::Paren(inner)
                if matches!(&inner.kind, SpaceExprKind::Mapping { .. }))
                && matches!(&codomain.kind, SpaceExprKind::Named(_)))
        );
        let TypeExprKind::Point(right) = &func.params[1].ty.kind else {
            panic!("expected point type");
        };
        assert!(
            matches!(&right.kind, SpaceExprKind::Mapping { domain, codomain }
            if matches!(&domain.kind, SpaceExprKind::Named(_))
                && matches!(&codomain.kind, SpaceExprKind::Paren(inner)
                    if matches!(&inner.kind, SpaceExprKind::Mapping { .. })))
        );
    }
}

#[test]
fn space_point_algebra_derived_specialization_and_refinement_en_la() {
    use radix_syntax::{GenericArgExpr, ShapeExpr, SpaceExprKind};

    let spec = parse_en("space Small = Patch<size 8>\n");
    let expr = derived_expr(&spec);
    let SpaceExprKind::Specialize { base, args } = &expr.kind else {
        panic!("expected Specialize, got {:?}", expr.kind);
    };
    assert!(matches!(
        &base.kind,
        SpaceExprKind::Named(path) if path.len() == 1 && spec.interner.resolve(path[0].name) == "Patch"
    ));
    assert!(matches!(
        args.as_slice(),
        [GenericArgExpr::Size(ShapeExpr::Lift(_))]
    ));

    let qualified = parse_en("space Grid = pkg.Patch<8, 16>\n");
    let expr = derived_expr(&qualified);
    let SpaceExprKind::Specialize { base, args } = &expr.kind else {
        panic!("expected Specialize, got {:?}", expr.kind);
    };
    let SpaceExprKind::Named(path) = &base.kind else {
        panic!("expected Named, got {:?}", base.kind);
    };
    assert_eq!(path.len(), 2);
    assert_eq!(qualified.interner.resolve(path[0].name), "pkg");
    assert_eq!(qualified.interner.resolve(path[1].name), "Patch");
    assert_eq!(args.len(), 2);

    let refined = parse_en("space Small = Patches { with edge ≼ 4 }\n");
    let expr = derived_expr(&refined);
    let SpaceExprKind::Refine { base, refinement } = &expr.kind else {
        panic!("expected Refine, got {:?}", expr.kind);
    };
    assert!(matches!(
        &base.kind,
        SpaceExprKind::Named(path) if path.len() == 1 && refined.interner.resolve(path[0].name) == "Patches"
    ));
    assert_eq!(refinement.constraints.len(), 1);
    assert_eq!(
        refinement.constraints[0].polarity,
        SpaceConstraintPolarity::With
    );

    let stacked_la = parse_la(
        "\
spatium Parva = Patches<magnitudo 16> {
    # inline refinement comment
    cum edge ≼ 4
    sine channels ≡ 3
}
",
    );
    let expr = derived_expr(&stacked_la);
    let SpaceExprKind::Refine { base, refinement } = &expr.kind else {
        panic!("expected Refine, got {:?}", expr.kind);
    };
    assert!(matches!(&base.kind, SpaceExprKind::Specialize { .. }));
    assert_eq!(refinement.constraints.len(), 2);
    assert_eq!(
        refinement.constraints[0].polarity,
        SpaceConstraintPolarity::With
    );
    assert_eq!(
        refinement.constraints[1].polarity,
        SpaceConstraintPolarity::Without
    );
}

#[test]
fn space_point_algebra_binary_precedence_and_associativity() {
    use radix_syntax::{SpaceBinOp, SpaceExpr, SpaceExprKind};

    fn render(interner: &radix_lexer::Interner, expr: &SpaceExpr) -> String {
        match &expr.kind {
            SpaceExprKind::Named(path) => path
                .iter()
                .map(|ident| interner.resolve(ident.name))
                .collect::<Vec<_>>()
                .join("."),
            SpaceExprKind::Paren(inner) => format!("({})", render(interner, inner)),
            SpaceExprKind::Specialize { base, .. } => {
                format!("{}<..>", render(interner, base))
            }
            SpaceExprKind::Apply { base, .. } => format!("{}(..)", render(interner, base)),
            SpaceExprKind::Binder {
                op,
                binder,
                domain,
                body,
            } => {
                let sym = match op {
                    radix_syntax::SpaceBinderOp::Sum => "∑",
                    radix_syntax::SpaceBinderOp::Product => "∏",
                };
                format!(
                    "({sym} {} ∈ {} {{ {} }})",
                    interner.resolve(binder.name),
                    render(interner, domain),
                    render(interner, body)
                )
            }
            SpaceExprKind::Refine { base, .. } => {
                format!("{}{{..}}", render(interner, base))
            }
            SpaceExprKind::Mapping { domain, codomain } => {
                format!(
                    "({} → {})",
                    render(interner, domain),
                    render(interner, codomain)
                )
            }
            SpaceExprKind::Relation { left, right } => {
                format!("({} ↔ {})", render(interner, left), render(interner, right))
            }
            SpaceExprKind::Binary { left, op, right } => {
                let sym = match op {
                    SpaceBinOp::Product => "×",
                    SpaceBinOp::Intersection => "∩",
                    SpaceBinOp::Union => "∪",
                    SpaceBinOp::Difference => "∖",
                };
                format!(
                    "[{} {} {}]",
                    render(interner, left),
                    sym,
                    render(interner, right)
                )
            }
        }
    }

    let cases = [
        ("space S = A × B\n", "[A × B]"),
        ("space S = A ∩ B\n", "[A ∩ B]"),
        ("space S = A ∪ B\n", "[A ∪ B]"),
        ("space S = A ∖ B\n", "[A ∖ B]"),
        ("space S = A ∖ B ∖ C\n", "[[A ∖ B] ∖ C]"),
        ("space S = A ∪ B ∖ C\n", "[[A ∪ B] ∖ C]"),
        ("space S = A ∖ B ∪ C\n", "[[A ∖ B] ∪ C]"),
        ("space S = A ∪ B ∩ C × D\n", "[A ∪ [B ∩ [C × D]]]"),
        ("space S = A × B ∩ C ∪ D\n", "[[[A × B] ∩ C] ∪ D]"),
        ("space S = A × B { with edge ≡ 2 }\n", "[A × B{..}]"),
        ("space S = (A × B) { with edge ≡ 2 }\n", "([A × B]){..}"),
        ("space S = (A ∪ B) × C\n", "[([A ∪ B]) × C]"),
        ("space S = Frame→Pixel→Color\n", "(Frame → (Pixel → Color))"),
        (
            "space S = (Left × Right) → Bit\n",
            "(([Left × Right]) → Bit)",
        ),
        ("space S = A ∪ B → C ∖ D\n", "([A ∪ B] → [C ∖ D])"),
        ("space S = A → (B → C)\n", "(A → ((B → C)))"),
        ("space S = (A → B) → C\n", "(((A → B)) → C)"),
        (
            "space S = A { with edge ≡ 2 } → B ∩ C × D\n",
            "(A{..} → [B ∩ [C × D]])",
        ),
    ];

    for (source, expected) in cases {
        let result = parse_en(source);
        let expr = derived_expr(&result);
        assert_eq!(render(&result.interner, expr), expected, "for `{source}`");
    }
}

#[test]
fn space_binders_parse_precedence_nesting_and_locales() {
    use radix_syntax::{SpaceBinOp, SpaceBinderOp, SpaceExpr, SpaceExprKind};

    fn render(interner: &radix_lexer::Interner, expr: &SpaceExpr) -> String {
        match &expr.kind {
            SpaceExprKind::Named(path) => path
                .iter()
                .map(|ident| interner.resolve(ident.name))
                .collect::<Vec<_>>()
                .join("."),
            SpaceExprKind::Paren(inner) => format!("({})", render(interner, inner)),
            SpaceExprKind::Specialize { base, .. } => format!("{}<..>", render(interner, base)),
            SpaceExprKind::Apply { base, .. } => format!("{}(..)", render(interner, base)),
            SpaceExprKind::Refine { base, .. } => format!("{}{{..}}", render(interner, base)),
            SpaceExprKind::Binder {
                op,
                binder,
                domain,
                body,
            } => {
                let sym = match op {
                    SpaceBinderOp::Sum => "∑",
                    SpaceBinderOp::Product => "∏",
                };
                format!(
                    "({sym} {} ∈ {} {{ {} }})",
                    interner.resolve(binder.name),
                    render(interner, domain),
                    render(interner, body)
                )
            }
            SpaceExprKind::Mapping { domain, codomain } => {
                format!(
                    "({} → {})",
                    render(interner, domain),
                    render(interner, codomain)
                )
            }
            SpaceExprKind::Relation { left, right } => {
                format!("({} ↔ {})", render(interner, left), render(interner, right))
            }
            SpaceExprKind::Binary { left, op, right } => {
                let sym = match op {
                    SpaceBinOp::Product => "×",
                    SpaceBinOp::Intersection => "∩",
                    SpaceBinOp::Union => "∪",
                    SpaceBinOp::Difference => "∖",
                };
                format!(
                    "[{} {} {}]",
                    render(interner, left),
                    sym,
                    render(interner, right)
                )
            }
        }
    }

    let cases = [
        (
            "space S = ∑ t ∈ Team { Roster(t) }\n",
            "(∑ t ∈ Team { Roster(..) })",
        ),
        (
            "space S = ∏ t ∈ Team { Roster(t) }\n",
            "(∏ t ∈ Team { Roster(..) })",
        ),
        (
            "space S = ∑ t ∈ Team { Roster(t) } → Slot\n",
            "((∑ t ∈ Team { Roster(..) }) → Slot)",
        ),
        (
            "space S = Team → ∑ t ∈ Team { Roster(t) }\n",
            "(Team → (∑ t ∈ Team { Roster(..) }))",
        ),
        (
            "space S = ∑ t ∈ Team { Roster(t) → Slot }\n",
            "(∑ t ∈ Team { (Roster(..) → Slot) })",
        ),
        (
            "space S = ∑ t ∈ Team { Roster(t) } ↔ Slot\n",
            "((∑ t ∈ Team { Roster(..) }) ↔ Slot)",
        ),
        (
            "space S = ∑ t ∈ Team { Roster(t) ↔ Slot }\n",
            "(∑ t ∈ Team { (Roster(..) ↔ Slot) })",
        ),
        (
            "space S = ∑ t ∈ Team { Roster(t) } × Extra\n",
            "[(∑ t ∈ Team { Roster(..) }) × Extra]",
        ),
        (
            "space S = ∑ t ∈ Team { ∏ s ∈ Roster(t) { Slot(t, s) } }\n",
            "(∑ t ∈ Team { (∏ s ∈ Roster(..) { Slot(..) }) })",
        ),
        (
            "space S = ∑ t ∈ Team { (Roster(t) → Slot) }\n",
            "(∑ t ∈ Team { ((Roster(..) → Slot)) })",
        ),
        (
            "space S = ∑ t ∈ (Team { with id ≺ 2 }) { Roster(t) }\n",
            "(∑ t ∈ (Team{..}) { Roster(..) })",
        ),
        (
            "space S = ∑ t ∈ A × B { Roster(t) }\n",
            "(∑ t ∈ [A × B] { Roster(..) })",
        ),
        (
            "space S = ∑ t ∈ A → B { Roster(t) }\n",
            "(∑ t ∈ (A → B) { Roster(..) })",
        ),
    ];

    for (source, expected) in cases {
        let result = parse_en(source);
        assert!(
            result.success(),
            "source: {source}\nerrors: {:?}",
            result.errors
        );
        let expr = derived_expr(&result);
        assert_eq!(render(&result.interner, expr), expected, "for `{source}`");
    }

    let latin = "spatium S = ∑ t ∈ Team { Roster(t) } → Slot\n";
    let result_la = parse_la(latin);
    assert!(result_la.success(), "{:?}", result_la.errors);
    let expr_la = derived_expr(&result_la);
    assert_eq!(
        render(&result_la.interner, expr_la),
        "((∑ t ∈ Team { Roster(..) }) → Slot)"
    );
}

#[test]
fn space_binders_reject_malformed_domain_arity_and_numeric_bodies() {
    let cases = [
        (
            "space S = ∑ t { Roster(t) }\n",
            DiagnosticId::SpaceBinderDomainExpected,
        ),
        (
            "space S = ∑ t ∈ { Roster(t) }\n",
            DiagnosticId::SpaceBinderDomainExpected,
        ),
        (
            "space S = ∏ t { Roster(t) }\n",
            DiagnosticId::SpaceBinderDomainExpected,
        ),
        (
            "space S = ∏ t ∈ { Roster(t) }\n",
            DiagnosticId::SpaceBinderDomainExpected,
        ),
        (
            "space S = ∑ ∈ Team { Roster(t) }\n",
            DiagnosticId::SpaceBinderArity,
        ),
        (
            "space S = ∑ { Roster(t) }\n",
            DiagnosticId::SpaceBinderArity,
        ),
        (
            "space S = ∑ t, u ∈ Team { Roster(t) }\n",
            DiagnosticId::SpaceBinderArity,
        ),
        (
            "space S = ∑ t u ∈ Team { Roster(t) }\n",
            DiagnosticId::SpaceBinderArity,
        ),
        (
            "space S = ∏ (t, u) ∈ Team { Roster(t) }\n",
            DiagnosticId::SpaceBinderArity,
        ),
        (
            "space S = ∑ [t, u] ∈ Team { Roster(t) }\n",
            DiagnosticId::SpaceBinderArity,
        ),
        (
            "space S = ∑ t ∈ Team { 1 }\n",
            DiagnosticId::SpaceExprExpected,
        ),
        (
            "space S = ∑ t ∈ Team { t + 1 }\n",
            DiagnosticId::SpaceBinderBodyDelimiter,
        ),
        (
            "space S = ∏ t ∈ Team { Roster(t) + 1 }\n",
            DiagnosticId::SpaceBinderBodyDelimiter,
        ),
        (
            "space S = ∑ t ∈ Team\n",
            DiagnosticId::SpaceBinderBodyDelimiter,
        ),
        (
            "space S = ∑ t ∈ Team { Roster(t)\n",
            DiagnosticId::SpaceBinderBodyDelimiter,
        ),
    ];

    for (source, expected) in cases {
        let result = parse_en(source);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.diagnostic_id == Some(expected)),
            "source: {source}\nexpected: {expected:?}\nerrors: {:?}",
            result.errors
        );
    }

    let numeric = "fn total(list<signed> xs) → signed { return ∑ from xs let x ∴ x }\n";
    let parsed_num = parse_en(numeric);
    assert!(parsed_num.success(), "{:?}", parsed_num.errors);
    assert!(
        parsed_num
            .program
            .as_ref()
            .is_some_and(|p| format!("{p:?}").contains("Reduce(")),
        "ordinary numeric sum did not stay on Reduce path"
    );
}

#[test]
fn space_point_algebra_multiline_differences_and_no_newline_refinement() {
    use radix_syntax::{SpaceBinOp, SpaceExprKind};

    let leading_op = parse_en(
        "\
space S = A
    ∖ B
    ∖ C
",
    );
    let expr = derived_expr(&leading_op);
    let SpaceExprKind::Binary {
        left,
        op: SpaceBinOp::Difference,
        right,
    } = &expr.kind
    else {
        panic!("expected left-assoc difference, got {:?}", expr.kind);
    };
    assert!(matches!(
        &left.kind,
        SpaceExprKind::Binary {
            op: SpaceBinOp::Difference,
            ..
        }
    ));
    assert!(matches!(
        &right.kind,
        SpaceExprKind::Named(p) if leading_op.interner.resolve(p[0].name) == "C"
    ));

    let trailing_op = parse_en(
        "\
space S = A ∖
    B ∖
    C
",
    );
    let expr = derived_expr(&trailing_op);
    assert!(matches!(
        &expr.kind,
        SpaceExprKind::Binary {
            op: SpaceBinOp::Difference,
            left,
            ..
        } if matches!(&left.kind, SpaceExprKind::Binary { op: SpaceBinOp::Difference, .. })
    ));

    // A `{` on a new line after a space name is a block statement, not a refinement.
    let newline_brace = parse_en(
        "\
space Small = Patches
{
    let signed x ← 1
}
",
    );
    assert!(newline_brace.success(), "{:?}", newline_brace.errors);
    let stmts = &newline_brace.program.as_ref().expect("program").statements;
    assert_eq!(stmts.len(), 2);
    assert!(matches!(
        &stmts[0].kind,
        StmtKind::Space(s) if matches!(
            s.derived.as_ref().map(|d| &d.kind),
            Some(SpaceExprKind::Named(_))
        )
    ));
    assert!(matches!(&stmts[1].kind, StmtKind::Block(_)));
}

#[test]
fn space_point_algebra_point_types_and_nested_generic_closers() {
    use radix_syntax::{GenericArgExpr, SpaceBinOp, SpaceExprKind, TypeExprKind};

    let nested = parse_en(
        "\
fn f(point<Patch<size 8>> p, list<point<Patch<size 16>>> ps) → point<A ∖ B> {
    return point<Patches { with edge ≼ 4 }> { edge ← 4 }
}
",
    );
    assert!(nested.success(), "{:?}", nested.errors);
    let stmts = &nested.program.as_ref().expect("program").statements;
    let StmtKind::Func(func) = &stmts[0].kind else {
        panic!("expected FuncDecl");
    };
    assert!(matches!(&func.params[0].ty.kind, TypeExprKind::Point(_)));
    let TypeExprKind::Named(list_ident, list_args) = &func.params[1].ty.kind else {
        panic!("expected list<...>, got {:?}", func.params[1].ty.kind);
    };
    assert_eq!(nested.interner.resolve(list_ident.name), "list");
    let [GenericArgExpr::Type(inner_ty)] = list_args.as_slice() else {
        panic!("expected single type arg");
    };
    let TypeExprKind::Point(inner_space) = &inner_ty.kind else {
        panic!("expected Point inside list, got {:?}", inner_ty.kind);
    };
    assert!(matches!(
        &inner_space.kind,
        SpaceExprKind::Specialize { .. }
    ));

    let ret_ty = func.ret.as_ref().expect("return type");
    let TypeExprKind::Point(ret_space) = &ret_ty.kind else {
        panic!("expected Point return type, got {:?}", ret_ty.kind);
    };
    assert!(matches!(
        &ret_space.kind,
        SpaceExprKind::Binary {
            op: SpaceBinOp::Difference,
            ..
        }
    ));

    // Latin `punctum<...>` and `lista<punctum<...>>`
    let la = parse_la(
        "\
functio f(lista<punctum<Patch<magnitudo 16>>> ps) → punctum<A ∖ B> {
    redde punctum<Patch<magnitudo 16>> { edge ← 4 }
}
",
    );
    assert!(la.success(), "{:?}", la.errors);

    // Bare `point` without `<` stays an ordinary Named type.
    let bare = parse_en("fn f(point p) → point { return p }\n");
    assert!(bare.success(), "{:?}", bare.errors);
    let StmtKind::Func(bare_fn) = &bare.program.as_ref().expect("program").statements[0].kind
    else {
        panic!("expected FuncDecl");
    };
    assert!(matches!(
        &bare_fn.params[0].ty.kind,
        TypeExprKind::Named(id, args) if bare.interner.resolve(id.name) == "point" && args.is_empty()
    ));
}

#[test]
fn space_point_algebra_point_constructors_and_calls() {
    use radix_syntax::{SpaceExprKind, TypeExprKind};

    let result = parse_en(
        "\
fn demo(signed x) → void {
    let _ p ← point<Patch<size 8>> { edge ← 4, channels ← 1 }
    let _ empty ← point<A ∖ B> {}
    let _ derived_pt ← point<Patch<size 8>> { edge ← 4 } from p
    let _ c1 ← point(x)
    let _ c2 ← point<signed>(x)
    let _ c3 ← point<list<signed>>(x)
    let _ v ← point + 1
}
",
    );
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Func(func) = &result.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected FuncDecl");
    };
    let stmts = &func.body.as_ref().expect("body").statements;
    assert_eq!(stmts.len(), 7);

    let init_kind = |idx: usize| -> &ExprKind {
        let StmtKind::Var(var) = &stmts[idx].kind else {
            panic!("expected var at {idx}");
        };
        &var.init.as_ref().expect("init").kind
    };

    let ExprKind::Ascribe(p_ascribe) = init_kind(0) else {
        panic!("expected point constructor");
    };
    assert!(matches!(
        &p_ascribe.ty.kind,
        TypeExprKind::Point(space) if matches!(&space.kind, SpaceExprKind::Specialize { .. })
    ));
    let ExprKind::Object(obj) = &p_ascribe.expr.kind else {
        panic!("expected Object");
    };
    assert_eq!(obj.fields.len(), 2);

    assert!(matches!(
        init_kind(1),
        ExprKind::Ascribe(asc) if matches!(&asc.ty.kind, TypeExprKind::Point(_))
    ));
    assert!(matches!(
        init_kind(2),
        ExprKind::Ascribe(asc) if matches!(&asc.expr.kind, ExprKind::Object(o) if o.fields.len() == 2)
    ));
    assert!(matches!(init_kind(3), ExprKind::Call(c) if c.type_args.is_empty()));
    assert!(matches!(init_kind(4), ExprKind::Call(c) if c.type_args.len() == 1));
    assert!(matches!(init_kind(5), ExprKind::Call(c) if c.type_args.len() == 1));
    assert!(matches!(init_kind(6), ExprKind::Binary(_)));
}

#[test]
fn space_point_algebra_loop_body_disambiguation() {
    let result = parse_en(
        "\
fn loops(signed Patches) → void {
    for from Patches let p {
        let signed x ← 1
    }
    for from (point<Patches> { edge ← 4 }) let p {
        let signed y ← 2
    }
}
",
    );
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Func(func) = &result.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected FuncDecl");
    };
    let stmts = &func.body.as_ref().expect("body").statements;
    assert_eq!(stmts.len(), 2);
    assert!(matches!(&stmts[0].kind, StmtKind::For(_)));
    let StmtKind::For(second_loop) = &stmts[1].kind else {
        panic!("expected For");
    };
    assert!(matches!(
        &second_loop.clauses[0].sources[0].kind,
        ExprKind::Paren(inner) if matches!(
            &inner.kind,
            ExprKind::Ascribe(asc) if matches!(&asc.ty.kind, radix_syntax::TypeExprKind::Point(_))
        )
    ));

    // Unparenthesized `for from point<Patches> { ... }` must not let constructor
    // parsing consume the loop body brace; `point_angle_followed_by_brace` backs off.
    let unparen =
        parse_en("fn bad() → void {\n    for from point<Patches> { let signed x ← 1 }\n}\n");
    assert!(!unparen.success());
}

#[test]
fn space_point_algebra_malformed_recovery_preserves_next_decl() {
    let cases = [
        (
            "space Broken =\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "space Broken = A ∖\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "space Broken = A →\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "space Broken = → B\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "space Broken = A ∖\nfn after() → signed { return 1 }\n",
            DiagnosticId::SpaceExprExpected,
            false,
        ),
        (
            "space Broken = ()\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "space Broken = (A\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprParenthesisEnd,
            true,
        ),
        (
            "space Broken = Patches {}\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceRefinementEmpty,
            true,
        ),
        (
            "space Broken = Patches { axis size x ∈ [1] }\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceRefinementConstraintExpected,
            true,
        ),
        (
            "space Broken = Patches {\n    with edge ≼ 4\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceRefinementEnd,
            true,
        ),
        (
            "let _ p ← point<> { edge ← 4 }\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "let _ p ← point<A ∖> { edge ← 4 }\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "let _ p ← point<A →> { edge ← 4 }\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::SpaceExprExpected,
            true,
        ),
        (
            "let _ p ← point<Patch<size 8>> { edge ← }\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::ExpectedExpression,
            true,
        ),
        (
            "let _ p ← point<Patch<size 8>> {\n    edge ← 4\nspace Next {\n    axis size n ∈ [1]\n}\n",
            DiagnosticId::TypeConstructorFieldsEnd,
            true,
        ),
    ];

    for (source, expected_diag, next_is_space) in cases {
        let result = parse_en(source);
        assert!(
            result
                .errors
                .iter()
                .any(|err| err.diagnostic_id == Some(expected_diag)),
            "expected {expected_diag:?} for:\n{source}\ngot: {:?}",
            result.errors
        );
        let stmts = &result.program.as_ref().expect("program").statements;
        if next_is_space {
            assert!(
                stmts.iter().any(
                    |s| matches!(&s.kind, StmtKind::Space(sp) if result.interner.resolve(sp.name.name) == "Next")
                ),
                "expected `Next` space declaration preserved for:\n{source}\nstmts: {stmts:?}"
            );
        } else {
            assert!(
                stmts.iter().any(
                    |s| matches!(&s.kind, StmtKind::Func(f) if result.interner.resolve(f.name.name) == "after")
                ),
                "expected `after` function preserved for:\n{source}\nstmts: {stmts:?}"
            );
        }
    }
}

#[test]
fn space_point_algebra_visitor_walks_derived_and_point_type() {
    struct Recorder {
        events: Vec<&'static str>,
    }
    impl Visitor for Recorder {
        fn visit_space_decl(&mut self, space: &SpaceDecl) {
            self.events.push("space_decl");
            radix_syntax::walk_space_decl(self, space);
        }
        fn visit_space_expr(&mut self, space: &radix_syntax::SpaceExpr) {
            self.events.push("space_expr");
            radix_syntax::walk_space_expr(self, space);
        }
        fn visit_space_constraint(&mut self, constraint: &radix_syntax::SpaceConstraint) {
            self.events.push("constraint");
            radix_syntax::walk_space_constraint(self, constraint);
        }
    }

    let result = parse_en(
        "\
space Derived = A ∖ B { with edge ≼ 4 }
let point<Derived> p ← point<Derived> { edge ← 4 }
",
    );
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let mut rec = Recorder { events: Vec::new() };
    for stmt in &program.statements {
        walk_stmt(&mut rec, stmt);
    }
    assert_eq!(
        rec.events,
        vec![
            "space_decl",
            "space_expr", // A ∖ B { ... }
            "space_expr", // A
            "space_expr", // B { ... }
            "space_expr", // B
            "constraint", // with edge ≼ 4
            "space_expr", // Derived in var type
            "space_expr", // Derived in point constructor
        ]
    );
}

#[test]
fn space_axis_accepts_implied_zero_ranges_in_en_and_la() {
    use radix_syntax::{Literal, RangeKind};

    let en = parse_en(
        "\
space Grid<size Width> {
    axis unsigned ex4 ∈ exclusive 4
    axis unsigned in3 ∈ inclusive 3
    axis unsigned ex0 ∈ exclusive 0
    axis unsigned in0 ∈ inclusive 0
    axis unsigned exw ∈ exclusive Width
    axis unsigned exs ∈ exclusive 8 step 2
    axis unsigned ins ∈ inclusive 8 step 2
    axis unsigned exp4 ∈ 0 ‥ 4
    axis unsigned exp3 ∈ 0 … 3
}
",
    );
    assert!(en.success(), "{:?}", en.errors);
    let en_prog = en.program.as_ref().expect("program");
    let StmtKind::Space(en_space) = &en_prog.statements[0].kind else {
        panic!("expected space declaration");
    };
    let expected = [
        ("ex4", true, false, false),
        ("in3", true, true, false),
        ("ex0", true, false, false),
        ("in0", true, true, false),
        ("exw", true, false, false),
        ("exs", true, false, true),
        ("ins", true, true, true),
        ("exp4", false, false, false),
        ("exp3", false, true, false),
    ];
    assert_eq!(en_space.axes.len(), expected.len());
    for (axis, (name, implied, inclusive, has_step)) in en_space.axes.iter().zip(expected) {
        assert_eq!(en.interner.resolve(axis.name.name), name);
        let ExprKind::Range(range) = &axis.domain.kind else {
            panic!(
                "expected range domain for {name}, got {:?}",
                axis.domain.kind
            );
        };
        assert_eq!(range.implied_start, implied, "{name}");
        assert!(!range.descending, "{name}");
        assert_eq!(
            matches!(range.kind, RangeKind::Inclusive),
            inclusive,
            "{name}"
        );
        assert_eq!(range.step.is_some(), has_step, "{name}");
        assert!(
            matches!(range.start.kind, ExprKind::Literal(Literal::Int(0))),
            "{name}: expected zero start, got {:?}",
            range.start.kind
        );
    }

    let la = parse_la(
        "\
spatium Crates<magnitudo Latitudo> {
    axis insignatus ex4 ∈ ante 4
    axis insignatus in3 ∈ usque 3
    axis insignatus ex0 ∈ ante 0
    axis insignatus in0 ∈ usque 0
    axis insignatus exw ∈ ante Latitudo
    axis insignatus exs ∈ ante 8 per 2
    axis insignatus ins ∈ usque 8 per 2
    axis insignatus exp4 ∈ 0 ‥ 4
    axis insignatus exp3 ∈ 0 … 3
}
",
    );
    assert!(la.success(), "{:?}", la.errors);
    let la_prog = la.program.as_ref().expect("program");
    let StmtKind::Space(la_space) = &la_prog.statements[0].kind else {
        panic!("expected space declaration");
    };
    assert_eq!(la_space.axes.len(), expected.len());
    for (axis, (name, implied, inclusive, has_step)) in la_space.axes.iter().zip(expected) {
        assert_eq!(la.interner.resolve(axis.name.name), name);
        let ExprKind::Range(range) = &axis.domain.kind else {
            panic!(
                "expected range domain for {name}, got {:?}",
                axis.domain.kind
            );
        };
        assert_eq!(range.implied_start, implied, "la {name}");
        assert!(!range.descending, "la {name}");
        assert_eq!(
            matches!(range.kind, RangeKind::Inclusive),
            inclusive,
            "la {name}"
        );
        assert_eq!(range.step.is_some(), has_step, "la {name}");
        assert!(
            matches!(range.start.kind, ExprKind::Literal(Literal::Int(0))),
            "la {name}: expected zero start, got {:?}",
            range.start.kind
        );
    }
}

#[test]
fn space_axis_implied_ranges_refuse_infinity_and_preserve_ordinary_syntax() {
    for source in [
        "space S { axis unsigned x ∈ exclusive ∞ }",
        "space S { axis unsigned x ∈ inclusive ∞ }",
    ] {
        let result = parse_en(source);
        assert!(
            result
                .errors
                .iter()
                .any(|err| err.diagnostic_id == Some(DiagnosticId::ImpliedRangeInfinityRefused)),
            "{source}: {:?}",
            result.errors
        );
    }

    let la_inf = parse_la("spatium S { axis insignatus x ∈ ante ∞ }");
    assert!(
        la_inf
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::ImpliedRangeInfinityRefused)),
        "{:?}",
        la_inf.errors
    );

    // Non-axis positions inside a space declaration still reject implied range words with E0211.
    for source in [
        "space S { axis unsigned x ∈ [0, 1]\nwith exclusive 4 }",
        "space S { axis unsigned x ∈ [0, 1]\nfn f() → size ∴ inclusive 3 }",
    ] {
        let result = parse_en(source);
        assert!(
            result
                .errors
                .iter()
                .any(|err| err.diagnostic_id == Some(DiagnosticId::RangeStartRequired)),
            "{source}: {:?}",
            result.errors
        );
    }

    // Ordinary calls, indexes, binary operators, explicit ranges, and bare identifiers stay intact.
    let ordinary = parse_en(
        "\
space Ordinary {
    axis signed call_dom ∈ exclusive(4)
    axis signed idx_dom ∈ inclusive[0]
    axis signed add_dom ∈ exclusive + 1
    axis signed sub_dom ∈ inclusive - 1
    axis signed tight_sub ∈ exclusive -1
    axis signed exp_rng ∈ exclusive ‥ 4
    axis signed bare_id ∈ exclusive
}
",
    );
    assert!(ordinary.success(), "{:?}", ordinary.errors);
    let program = ordinary.program.as_ref().expect("program");
    let StmtKind::Space(space) = &program.statements[0].kind else {
        panic!("expected space declaration");
    };
    assert!(matches!(space.axes[0].domain.kind, ExprKind::Call(..)));
    assert!(matches!(space.axes[1].domain.kind, ExprKind::Index(..)));
    assert!(matches!(space.axes[2].domain.kind, ExprKind::Binary(..)));
    assert!(matches!(space.axes[3].domain.kind, ExprKind::Binary(..)));
    assert!(matches!(space.axes[4].domain.kind, ExprKind::Binary(..)));
    assert!(
        matches!(&space.axes[5].domain.kind, ExprKind::Range(r) if !r.implied_start),
        "expected explicit range, got {:?}",
        space.axes[5].domain.kind
    );
    assert!(matches!(space.axes[6].domain.kind, ExprKind::Ident(..)));
}

#[test]
fn for_from_specialized_space_parses_without_ascii_comparison_error() {
    use radix_syntax::{GenericArgExpr, ShapeExpr, SpaceExprKind};

    let result = parse_en("for from Pixels<size N> let p { }");
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let StmtKind::For(loop_stmt) = &program.statements[0].kind else {
        panic!("expected For, got {:?}", program.statements[0].kind);
    };
    let ExprKind::SpaceSpecialize(space) = &loop_stmt.clauses[0].sources[0].kind else {
        panic!(
            "expected SpaceSpecialize, got {:?}",
            loop_stmt.clauses[0].sources[0].kind
        );
    };
    let SpaceExprKind::Specialize { base, args } = &space.kind else {
        panic!("expected Specialize, got {:?}", space.kind);
    };
    assert!(matches!(&base.kind, SpaceExprKind::Named(path) if path.len() == 1));
    assert_eq!(args.len(), 1);
    assert!(matches!(&args[0], GenericArgExpr::Size(ShapeExpr::Lift(_))));

    // Latin surface (`itera ex Pixels<magnitudo N> sit p { }`)
    let la_result = parse_la("itera ex Pixels<magnitudo N> sit p { }");
    assert!(la_result.success(), "{:?}", la_result.errors);
    let la_program = la_result.program.as_ref().expect("program");
    let StmtKind::For(la_loop) = &la_program.statements[0].kind else {
        panic!("expected For");
    };
    assert!(matches!(
        la_loop.clauses[0].sources[0].kind,
        ExprKind::SpaceSpecialize(_)
    ));

    // Qualified multi-arg concrete + symbolic source
    let multi = parse_en("for from pkg.Pixels<size 2, size M> let p { }");
    assert!(multi.success(), "{:?}", multi.errors);
    let StmtKind::For(multi_loop) = &multi.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected For");
    };
    let ExprKind::SpaceSpecialize(multi_space) = &multi_loop.clauses[0].sources[0].kind else {
        panic!("expected SpaceSpecialize");
    };
    let SpaceExprKind::Specialize { base, args } = &multi_space.kind else {
        panic!("expected Specialize");
    };
    assert!(matches!(&base.kind, SpaceExprKind::Named(path) if path.len() == 2));
    assert_eq!(args.len(), 2);

    // No-binder loop body `{ }` must not be swallowed as a space refinement block.
    let no_binder = parse_en("for from Pixels<size N> { }");
    assert!(no_binder.success(), "{:?}", no_binder.errors);
    let StmtKind::For(nb_loop) = &no_binder.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected For");
    };
    assert!(matches!(
        nb_loop.clauses[0].sources[0].kind,
        ExprKind::SpaceSpecialize(_)
    ));

    // Nested generic argument
    let nested = parse_en("for from Outer<Inner<size 2>> let p { }");
    assert!(nested.success(), "{:?}", nested.errors);
    let StmtKind::For(nested_loop) = &nested.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected For");
    };
    assert!(matches!(
        nested_loop.clauses[0].sources[0].kind,
        ExprKind::SpaceSpecialize(_)
    ));
}

#[test]
fn for_from_space_specialize_preserves_comparisons_and_generic_calls() {
    // Actual ASCII comparison in source position still reports E0381.
    let cmp_source = parse_en("for from a < b let x { }");
    assert!(!cmp_source.success());
    assert!(
        cmp_source
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)),
        "{:?}",
        cmp_source.errors
    );

    // Non-terminator after `>` does not falsely commit SpaceSpecialize.
    let cmp_pair = parse_en("for from a < b, c > d let x { }");
    assert!(!cmp_pair.success());
    assert!(
        cmp_pair
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)),
        "{:?}",
        cmp_pair.errors
    );

    // Actual ASCII comparison in filter position still reports E0381.
    let cmp_filter = parse_en("for from xs let x if x < 3 { }");
    assert!(!cmp_filter.success());
    assert!(
        cmp_filter
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)),
        "{:?}",
        cmp_filter.errors
    );

    // Generic function call returning an iterable stays ExprKind::Call.
    let call_source = parse_en("for from foo<signed>(x) let y { }");
    assert!(call_source.success(), "{:?}", call_source.errors);
    let StmtKind::For(call_loop) = &call_source.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected For");
    };
    assert!(
        matches!(call_loop.clauses[0].sources[0].kind, ExprKind::Call(_)),
        "got {:?}",
        call_loop.clauses[0].sources[0].kind
    );
}
