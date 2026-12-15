use crate::{parse, test_support};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{GenericArgExpr, ShapeExpr, StmtKind, TypeExprKind};

struct English;
impl KeywordPack for English {
    fn pack_id(&self) -> &'static str {
        "en"
    }
    fn keyword_token_kind(&self, text: &str) -> Option<TokenKind> {
        match text {
            "fn" => Some(TokenKind::Functio),
            "return" => Some(TokenKind::Redde),
            _ => None,
        }
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            "return" => Some("redde"),
            "size" => Some("magnitudo"),
            _ => None,
        }
    }
    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "tensor" => Some("tensor"),
            "list" => Some("lista"),
            "f32" => Some("fractus"),
            "queue" => Some("queue"),
            "stack" => Some("stack"),
            "string" => Some("textus"),
            "ascii" => Some("ascii"),
            _ => None,
        }
    }
    fn type_surfaces(&self) -> Vec<(String, String)> {
        vec![
            ("tensor".into(), "tensor".into()),
            ("lista".into(), "list".into()),
            ("fractus".into(), "f32".into()),
            ("queue".into(), "queue".into()),
            ("stack".into(), "stack".into()),
            ("textus".into(), "string".into()),
            ("ascii".into(), "ascii".into()),
        ]
    }
    fn keyword_spelling(&self, _: &str) -> Option<&str> {
        None
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn assoc_size_projection_bracketed_atoms() {
    for (source, english) in [
        (
            "fn f(tensor<f32, [M.D, N]> x, list<f32, [M.D]> y, A.B z, queue<f32, [M.D]> q, stack<f32, [M.D]> s, string[M.D] t, ascii[M.D] a) {}",
            true,
        ),
        (
            "functio f(tensor<f32, [M.D, N]> x, lista<f32, [M.D]> y, A.B z, queue<f32, [M.D]> q, stack<f32, [M.D]> s, textus[M.D] t, ascii[M.D] a) {}",
            false,
        ),
    ] {
        let parsed = if english {
            parse(lex_with_locale_pack(source, &English))
        } else {
            test_support::parse_program_la(source)
        };
        assert!(parsed.success(), "{:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let TypeExprKind::Tensor(_, ShapeExpr::Tuple(dims)) = &f.params[0].ty.kind else {
            panic!("{:?}", f.params[0].ty)
        };
        assert_eq!(dims.len(), 2);
        assert!(matches!(&dims[1], ShapeExpr::Var(_)));
        let TypeExprKind::Named(_, args) = &f.params[1].ty.kind else {
            panic!("{:?}", f.params[1].ty)
        };
        let [_, GenericArgExpr::Size(ShapeExpr::Tuple(cap))] = args.as_slice() else {
            panic!("{args:?}")
        };
        for term in [&dims[0], &cap[0]] {
            let ShapeExpr::Proj {
                base,
                member,
                span,
                symbol,
            } = term
            else {
                panic!("{term:?}")
            };
            assert_eq!(parsed.interner.resolve(base.name), "M");
            assert_eq!(parsed.interner.resolve(member.name), "D");
            assert_eq!(&source[span.start as usize..span.end as usize], "M.D");
            assert_eq!(
                radix_types::parse_assoc_size(parsed.interner.resolve(*symbol)),
                Some(("M", "D"))
            );
        }
        assert!(matches!(&f.params[2].ty.kind, TypeExprKind::Qualified(..)));
        for param in &f.params[3..] {
            let TypeExprKind::Named(_, args) = &param.ty.kind else {
                panic!("{:?}", param.ty)
            };
            let Some(GenericArgExpr::Size(ShapeExpr::Tuple(dims))) = args.last() else {
                panic!("{args:?}")
            };
            let [ShapeExpr::Proj { span, .. }] = dims.as_slice() else {
                panic!("{dims:?}")
            };
            assert_eq!(&source[span.start as usize..span.end as usize], "M.D");
        }
        let bad = source.replace("M.D, N", "M., N");
        let recovered = if english {
            parse(lex_with_locale_pack(&bad, &English))
        } else {
            test_support::parse_program_la(&bad)
        };
        assert!(!recovered.errors.is_empty());
        let StmtKind::Func(recovered_f) = &recovered.program.as_ref().unwrap().statements[0].kind
        else {
            panic!()
        };
        let TypeExprKind::Tensor(_, ShapeExpr::Tuple(recovered_dims)) =
            &recovered_f.params[0].ty.kind
        else {
            panic!()
        };
        assert_eq!(recovered_dims.len(), 2);
        assert!(
            matches!(&recovered_dims[1], ShapeExpr::Var(ident) if recovered.interner.resolve(ident.name) == "N")
        );
    }
}

#[test]
fn assoc_size_projection_marked_arguments() {
    for (source, english) in [
        ("fn f(Slot<size M.D> x, A.B y) {}", true),
        ("functio f(Slot<magnitudo M.D> x, A.B y) {}", false),
    ] {
        let parsed = if english {
            parse(lex_with_locale_pack(source, &English))
        } else {
            test_support::parse_program_la(source)
        };
        assert!(parsed.success(), "{:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let TypeExprKind::Named(_, args) = &f.params[0].ty.kind else {
            panic!()
        };
        let [GenericArgExpr::Size(ShapeExpr::Lift(extent))] = args.as_slice() else {
            panic!("{args:?}")
        };
        let radix_syntax::LiftExtent::Proj {
            base,
            member,
            span,
            symbol,
        } = &**extent
        else {
            panic!()
        };
        assert_eq!(&source[span.start as usize..span.end as usize], "M.D");
        assert_eq!(parsed.interner.resolve(base.name), "M");
        assert_eq!(parsed.interner.resolve(member.name), "D");
        assert_eq!(
            radix_types::parse_assoc_size(parsed.interner.resolve(*symbol)),
            Some(("M", "D"))
        );
        assert!(matches!(f.params[1].ty.kind, TypeExprKind::Qualified(..)));
        let bad = source.replace("M.D", "M.");
        let parsed = if english {
            parse(lex_with_locale_pack(&bad, &English))
        } else {
            test_support::parse_program_la(&bad)
        };
        assert!(!parsed.errors.is_empty());
    }
    let parsed = test_support::parse_program_la("incipit { sit _ x ← f<magnitudo M.D>() }");
    assert!(parsed.success(), "{:?}", parsed.errors);
    let StmtKind::Entry(entry) = &parsed.program.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let radix_syntax::IfBody::Block(block) = &entry.body else {
        panic!()
    };
    let StmtKind::Var(var) = &block.statements[0].kind else {
        panic!()
    };
    let radix_syntax::ExprKind::Call(call) = &var.init.as_ref().unwrap().kind else {
        panic!()
    };
    assert!(
        matches!(&call.type_args[0], GenericArgExpr::Size(ShapeExpr::Lift(x)) if matches!(&**x, radix_syntax::LiftExtent::Proj { .. }))
    );
}

#[test]
fn assoc_size_projection_value_reads() {
    use radix_syntax::ExprKind;
    for (source, english, marker) in [
        ("fn f() { return size M.D + 1 }", true, "size"),
        (
            "functio f() { redde magnitudo M.D + 1 }",
            false,
            "magnitudo",
        ),
    ] {
        let parsed = if english {
            parse(lex_with_locale_pack(source, &English))
        } else {
            test_support::parse_program_la(source)
        };
        assert!(parsed.success(), "{:?}", parsed.errors);
        let StmtKind::Func(f) = &parsed.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let StmtKind::Return(ret) = &f.body.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let ExprKind::Binary(binary) = &ret.value.as_ref().unwrap().kind else {
            panic!()
        };
        let ExprKind::Member(member) = &binary.lhs.kind else {
            panic!()
        };
        let (span, symbol) = member.size_projection.unwrap();
        assert_eq!(
            &source[binary.lhs.span.start as usize..binary.lhs.span.end as usize],
            format!("{marker} M.D")
        );
        assert_eq!(
            &source[member.object.span.start as usize..member.object.span.end as usize],
            "M"
        );
        assert_eq!(&source[span.start as usize..span.end as usize], marker);
        assert_eq!(
            &source[member.member.span.start as usize..member.member.span.end as usize],
            "D"
        );
        assert_eq!(
            radix_types::parse_assoc_size(parsed.interner.resolve(symbol)),
            Some(("M", "D"))
        );

        let bare_source = source.replace(&format!("{marker} M.D"), "M.D");
        let bare = if english {
            parse(lex_with_locale_pack(&bare_source, &English))
        } else {
            test_support::parse_program_la(&bare_source)
        };
        assert!(bare.success(), "{:?}", bare.errors);
        let StmtKind::Func(f) = &bare.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let StmtKind::Return(ret) = &f.body.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let ExprKind::Binary(binary) = &ret.value.as_ref().unwrap().kind else {
            panic!()
        };
        assert!(
            matches!(&binary.lhs.kind, ExprKind::Member(member) if member.size_projection.is_none())
        );
    }
    assoc_size_projection_marked_arguments();
    let declaration = test_support::parse_program_la("implendum A { fixum magnitudo D }");
    assert!(declaration.success(), "{:?}", declaration.errors);
    let StmtKind::Interface(interface) = &declaration.program.as_ref().unwrap().statements[0].kind
    else {
        panic!()
    };
    assert_eq!(interface.sizes.len(), 1);
    assert_eq!(
        declaration.interner.resolve(interface.sizes[0].name.name),
        "D"
    );
    let lift = test_support::parse_program_la("functio f(tensor<f32, [magnitudo n]> x) {}");
    assert!(lift.success(), "{:?}", lift.errors);
    let StmtKind::Func(f) = &lift.program.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let TypeExprKind::Tensor(_, ShapeExpr::Tuple(dims)) = &f.params[0].ty.kind else {
        panic!()
    };
    assert!(
        matches!(&dims[0], ShapeExpr::Lift(extent) if matches!(&**extent, radix_syntax::LiftExtent::Name(_)))
    );
}
