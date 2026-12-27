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
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signed" => Some("signatus"),
            "unsigned" => Some("insignatus"),
            "bool" => Some("bivalens"),
            "string" => Some("textus"),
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
            | "ex" | "verum" | "falsum" | "tacet" | "genus" | "faber" | "publica" => {
                radix_lexer::lookup_keyword_spec(text).map(|spec| spec.text)
            }
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signatus" => Some("signatus"),
            "insignatus" => Some("insignatus"),
            "bivalens" => Some("bivalens"),
            "textus" => Some("textus"),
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
