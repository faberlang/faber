//! Field map parser shape and contextual keyword regressions.
use crate::test_support::{parse_ok_la, parse_program_la};
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, StmtKind};

struct English;
impl KeywordPack for English {
    fn pack_id(&self) -> &'static str {
        "en-map-test"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "map" => Some("mapa"),
            "from" => Some("ex"),
            "and" => Some("et"),
            "at" => Some("apud"),
            "let" => Some("sit"),
            "return" => Some("redde"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
    fn keyword_spelling(&self, _: &str) -> Option<&str> {
        None
    }
}
fn en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &English))
}
fn expression(result: &ParseResult) -> &radix_syntax::Expr {
    let StmtKind::Expr(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expression")
    };
    &stmt.expr
}
#[test]
fn map_clause_shapes() {
    for (source, english) in [
        ("map from r let x { return x }", true),
        ("mapa ex r sit x { redde x }", false),
    ] {
        let parsed = if english {
            en(source)
        } else {
            parse_ok_la(source)
        };
        assert!(parsed.success(), "{:?}", parsed.errors);
        let ExprKind::Map(map) = &expression(&parsed).kind else {
            panic!("map")
        };
        assert_eq!(map.sources.len(), 1);
        let ExprKind::Ident(source) = &map.sources[0].kind else {
            panic!("source")
        };
        assert_eq!(parsed.interner.resolve(source.name), "r");
        assert_eq!(map.binders.len(), 1);
        assert_eq!(parsed.interner.resolve(map.binders[0].name), "x");
        assert!(map.apud.is_none() && map.conversion.is_none());
    }
    for (source, english) in [
        (
            "map from a and b at [i, j] let x and y → T { return x }",
            true,
        ),
        (
            "mapa ex a et b apud [i, j] sit x et y → T { redde x }",
            false,
        ),
    ] {
        let parsed = if english {
            en(source)
        } else {
            parse_ok_la(source)
        };
        assert!(parsed.success(), "{:?}", parsed.errors);
        let ExprKind::Map(map) = &expression(&parsed).kind else {
            panic!("map")
        };
        assert_eq!(map.sources.len(), 2);
        assert_eq!(
            map.binders
                .iter()
                .map(|x| parsed.interner.resolve(x.name))
                .collect::<Vec<_>>(),
            ["x", "y"]
        );
        assert_eq!(map.apud.as_ref().unwrap().len(), 2);
        assert!(map.conversion.is_some());
    }
}
#[test]
fn map_context_and_comma_refusal() {
    let member = en("xs.map(f)");
    assert!(member.success(), "{:?}", member.errors);
    let ExprKind::Call(call) = &expression(&member).kind else {
        panic!("call")
    };
    assert!(matches!(call.callee.kind, ExprKind::Member(_)));
    let generic = en("map<K, V> {}");
    assert!(generic.success(), "{:?}", generic.errors);
    let ExprKind::Ascribe(ascription) = &expression(&generic).kind else {
        panic!("typed constructor")
    };
    let radix_syntax::TypeExprKind::Named(name, args) = &ascription.ty.kind else {
        panic!("named map type")
    };
    assert_eq!(generic.interner.resolve(name.name), "map");
    assert_eq!(args.len(), 2);
    for source in [
        "mapa ex a, b sit x { redde x }",
        "mapa ex a et b sit x, y { redde x }",
    ] {
        let parsed = parse_program_la(source);
        assert!(
            parsed
                .errors
                .iter()
                .any(|e| e.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::MapHeadCommaRefused)),
            "{:?}",
            parsed.errors
        );
    }
}

#[test]
fn map_visitor_preserves_order_and_grouped_logical_source() {
    use radix_syntax::{Visitor, walk_expr, walk_type_expr};
    struct Names<'a> {
        interner: &'a radix_lexer::Interner,
        names: Vec<String>,
        maps: usize,
    }
    impl Visitor for Names<'_> {
        fn visit_map_expr(&mut self, map: &radix_syntax::MapExpr) {
            self.maps += 1;
            radix_syntax::walk_map_expr(self, map);
        }
        fn visit_ident(&mut self, ident: &radix_syntax::Ident) {
            self.names
                .push(self.interner.resolve(ident.name).to_owned());
        }
        fn visit_expr(&mut self, expr: &radix_syntax::Expr) {
            walk_expr(self, expr);
        }
        fn visit_type_expr(&mut self, ty: &radix_syntax::TypeExpr) {
            walk_type_expr(self, ty);
        }
    }
    let parsed = parse_ok_la("mapa ex (a et b) et c apud [i] sit x et y → T { redde x }");
    let ExprKind::Map(map) = &expression(&parsed).kind else {
        panic!("map")
    };
    assert_eq!(map.sources.len(), 2);
    let mut names = Names {
        interner: &parsed.interner,
        names: vec![],
        maps: 0,
    };
    names.visit_expr(expression(&parsed));
    assert_eq!(names.maps, 1);
    assert_eq!(names.names, ["a", "b", "c", "i", "x", "y", "T", "x"]);
}

#[test]
fn map_stop_is_contextual_only_in_its_body() {
    let parsed = parse_ok_la("mapa ex r sit x { siste }\nsiste");
    let ExprKind::Map(map) = &expression(&parsed).kind else {
        panic!("map")
    };
    assert!(matches!(map.body.statements[0].kind, StmtKind::Stop));
    assert!(matches!(
        parsed.program.as_ref().unwrap().statements[1].kind,
        StmtKind::Expr(_)
    ));
}
