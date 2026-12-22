use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
use radix_lexer::{KeywordId, TokenKind, lex_with_locale_pack};
use radix_semantic::locale::{
    KeywordSurface as PackSurface, LocalePack, workspace_locale_pack_path,
};
use radix_syntax::{ExprKind, GenericArgExpr, LiftExtent, ShapeExpr, StmtKind, TypeExprKind};

struct Surface<'a>(PackSurface<'a>);
impl KeywordSurface for Surface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }
    fn contextual_keyword(&self, id: KeywordId) -> &str {
        self.0.contextual_keyword(id)
    }
    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        self.0.type_surface(kind)
    }
}

#[test]
fn assoc_size_projection_roundtrip() {
    for (locale, source, marker) in [
        (
            "en",
            "interface Forma { const size D }\nclass Box { let signed D }\nfn field(Box b) → signed { return b.D }\nclass Slot<size N> {}\nfn consume<size N>() {}\nfn forward<M implements Forma, size N>(Slot<size M.D> a, tensor<f32, [M.D, N]> b, list<f32, [M.D]> c) → signed { consume<size M.D>()\n consume<size N>()\n return size M.D }",
            "size",
        ),
        (
            "la",
            "implendum Forma { fixum magnitudo D }\ngenus Box { sit signatus D }\nfunctio field(Box b) → signatus { redde b.D }\ngenus Slot<magnitudo N> {}\nfunctio consume<magnitudo N>() {}\nfunctio forward<M implet Forma, magnitudo N>(Slot<magnitudo M.D> a, tensor<f32, [M.D, N]> b, lista<f32, [M.D]> c) → signatus { consume<magnitudo M.D>()\n consume<magnitudo N>()\n redde magnitudo M.D }",
            "magnitudo",
        ),
    ] {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let mut text = source.to_owned();
        for _ in 0..2 {
            let mut parsed = radix_parser::parse(lex_with_locale_pack(
                &text,
                config.locale_pack.as_ref().unwrap(),
            ));
            assert!(parsed.success(), "{locale}: {:?}\n{text}", parsed.errors);
            let program = parsed.program.take().unwrap();
            let field = program
                .statements
                .iter()
                .find_map(|s| match &s.kind {
                    StmtKind::Func(f) if parsed.interner.resolve(f.name.name) == "field" => Some(f),
                    _ => None,
                })
                .unwrap();
            let StmtKind::Return(ret) = &field.body.as_ref().unwrap().statements[0].kind else {
                panic!()
            };
            let ExprKind::Member(read) = &ret.value.as_ref().unwrap().kind else {
                panic!()
            };
            assert!(read.size_projection.is_none());
            assert_eq!(parsed.interner.resolve(read.member.name), "D");
            let ExprKind::Ident(object) = &read.object.kind else {
                panic!()
            };
            assert_eq!(parsed.interner.resolve(object.name), "b");
            let f = program
                .statements
                .iter()
                .find_map(|s| match &s.kind {
                    StmtKind::Func(f) if parsed.interner.resolve(f.name.name) == "forward" => {
                        Some(f)
                    }
                    _ => None,
                })
                .unwrap();
            let TypeExprKind::Named(_, args) = &f.params[0].ty.kind else {
                panic!()
            };
            let [GenericArgExpr::Size(ShapeExpr::Lift(arg))] = args.as_slice() else {
                panic!("{args:?}")
            };
            let LiftExtent::Proj {
                base, member, span, ..
            } = &**arg
            else {
                panic!()
            };
            assert_eq!(
                (
                    parsed.interner.resolve(base.name),
                    parsed.interner.resolve(member.name)
                ),
                ("M", "D")
            );
            assert_eq!(&text[span.start as usize..span.end as usize], "M.D");
            let TypeExprKind::Tensor(_, ShapeExpr::Tuple(dims)) = &f.params[1].ty.kind else {
                panic!()
            };
            let ShapeExpr::Proj {
                base, member, span, ..
            } = &dims[0]
            else {
                panic!()
            };
            assert_eq!(
                (
                    parsed.interner.resolve(base.name),
                    parsed.interner.resolve(member.name)
                ),
                ("M", "D")
            );
            assert_eq!(&text[span.start as usize..span.end as usize], "M.D");
            let TypeExprKind::Named(_, args) = &f.params[2].ty.kind else {
                panic!()
            };
            let Some(GenericArgExpr::Size(ShapeExpr::Tuple(cap))) = args.last() else {
                panic!()
            };
            let [
                ShapeExpr::Proj {
                    base, member, span, ..
                },
            ] = cap.as_slice()
            else {
                panic!()
            };
            assert_eq!(
                (
                    parsed.interner.resolve(base.name),
                    parsed.interner.resolve(member.name)
                ),
                ("M", "D")
            );
            assert_eq!(&text[span.start as usize..span.end as usize], "M.D");
            let StmtKind::Expr(stmt) = &f.body.as_ref().unwrap().statements[0].kind else {
                panic!()
            };
            let ExprKind::Call(call) = &stmt.expr.kind else {
                panic!()
            };
            let [GenericArgExpr::Size(ShapeExpr::Lift(arg))] = call.type_args.as_slice() else {
                panic!()
            };
            let LiftExtent::Proj {
                base, member, span, ..
            } = &**arg
            else {
                panic!()
            };
            assert_eq!(
                (
                    parsed.interner.resolve(base.name),
                    parsed.interner.resolve(member.name)
                ),
                ("M", "D")
            );
            assert_eq!(&text[span.start as usize..span.end as usize], "M.D");
            let ret = f
                .body
                .as_ref()
                .unwrap()
                .statements
                .iter()
                .find_map(|s| match &s.kind {
                    StmtKind::Return(r) => Some(r),
                    _ => None,
                })
                .unwrap();
            let ExprKind::Member(read) = &ret.value.as_ref().unwrap().kind else {
                panic!()
            };
            let (marker_span, sym) = read.size_projection.unwrap();
            assert_eq!(
                &text[marker_span.start as usize..marker_span.end as usize],
                marker
            );
            assert_eq!(parsed.interner.resolve(read.member.name), "D");
            assert_eq!(
                radix_types::parse_assoc_size(parsed.interner.resolve(sym)),
                Some(("M", "D"))
            );
            let mut interner = parsed.interner;
            let analysis = radix_semantic::analyze(&program, &config, &mut interner);
            assert!(
                analysis.success(),
                "{locale}: {:?}\n{text}",
                analysis.diagnostics
            );
            let surface = Surface(PackSurface::locale(config.locale_pack.as_ref().unwrap()));
            let output = FaberCodegen::new(&analysis.types, &interner)
                .generate(
                    analysis.hir.as_ref().unwrap(),
                    &analysis.presentation,
                    &surface,
                )
                .unwrap()
                .code;
            assert_eq!(
                output.matches(&format!("{marker} M.D")).count(),
                3,
                "{output}"
            );
            assert!(!output.contains(&format!("{marker} {marker}")), "{output}");
            assert!(output.contains("[M.D"), "{output}");
            assert!(
                output.contains(&format!("consume<{marker} M.D>")),
                "{output}"
            );
            assert!(output.contains(&format!("consume<{marker} N>")), "{output}");
            assert!(output.contains("b.D"), "{output}");
            assert!(!output.contains(&format!("{marker} b.D")), "{output}");
            assert!(!output.contains('\0'), "{output:?}");
            text = output;
        }
    }
}
