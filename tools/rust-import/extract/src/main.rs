#![feature(rustc_private)]
extern crate rustc_ast as a;
extern crate rustc_driver;
extern crate rustc_hir as hir;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_span;
use a::{ExprKind as E, ItemKind as I, PatKind as P, TyKind as T};
use rustc_driver::{Callbacks, Compilation};
use rustc_interface::interface::Compiler;
use rustc_middle::ty::{TyCtxt, TypeckResults};
use rustc_span::Span;
use serde_json::{Value as V, json};
fn path(p: &a::Path) -> String {
    p.segments
        .iter()
        .map(|s| s.ident.name.to_string())
        .collect::<Vec<_>>()
        .join("::")
}
fn unsupported(v: &impl std::fmt::Debug) -> V {
    json!([
        "unsupported",
        format!("{v:?}").split([' ', '(', '{']).next().unwrap()
    ])
}
fn ty(t: &a::Ty) -> V {
    match &t.kind {
        T::Ref(_, x, m) => json!([
            if *m == a::Mutability::Mut {
                "mut"
            } else {
                "ref"
            },
            ty(x)
        ]),
        T::Array(x, len) => json!(["array", ty(x), expr(&len.value)]),
        T::Slice(x) => json!(["slice", ty(x)]),
        T::Tup(xs) => json!(["tuple", xs.iter().map(|x| ty(x)).collect::<Vec<_>>()]),
        T::Path(None, p) => {
            let mut args = vec![];
            for seg in &p.segments {
                if let Some(g) = &seg.args {
                    let a::GenericArgs::AngleBracketed(ts) = &**g else {
                        return unsupported(&t.kind);
                    };
                    for arg in &ts.args {
                        args.push(match arg {
                            a::AngleBracketedArg::Arg(a::GenericArg::Type(t)) => ty(t),
                            _ => unsupported(arg),
                        })
                    }
                }
            }
            json!(["named", path(p), args])
        }
        _ => unsupported(&t.kind),
    }
}
fn pat(p: &a::Pat) -> V {
    match &p.kind {
        P::Ident(m, n, None) => json!(["bind", n.name.as_str(), m.1 == a::Mutability::Mut]),
        P::Struct(_, n, fields, _) => json!([
            "struct",
            path(n),
            fields
                .iter()
                .map(|f| json!([f.ident.name.as_str(), pat(&f.pat)]))
                .collect::<Vec<_>>()
        ]),
        P::Slice(ps) => json!(["slice", ps.iter().map(pat).collect::<Vec<_>>()]),
        P::Tuple(ps) => json!(["tuple", ps.iter().map(pat).collect::<Vec<_>>()]),
        P::TupleStruct(None, n, ps) => {
            json!(["variant", path(n), ps.iter().map(pat).collect::<Vec<_>>()])
        }
        P::Ref(p, _, a::Mutability::Not) => json!(["ref", pat(p)]),
        P::Wild => json!(["_"]),
        P::Expr(e) => json!(["literal", expr(e)]),
        _ => unsupported(&p.kind),
    }
}
fn node(s: Span, v: V) -> V {
    json!({"at":[s.lo().0,s.hi().0],"node":v})
}
fn block(b: &a::Block) -> Vec<V> {
    b.stmts
        .iter()
        .map(|s| {
            node(
                s.span,
                match &s.kind {
                    a::StmtKind::Expr(e) => json!(["value", expr(e)]),
                    a::StmtKind::Semi(e) => json!(["semi", expr(e)]),
                    a::StmtKind::Let(local) => match &local.kind {
                        a::LocalKind::Init(x) => {
                            json!(["let", pat(&local.pat), local.ty.as_deref().map(ty), expr(x)])
                        }
                        a::LocalKind::InitElse(x, b) => json!([
                            "let-else",
                            pat(&local.pat),
                            local.ty.as_deref().map(ty),
                            expr(x),
                            block(b)
                        ]),
                        _ => unsupported(&local.kind),
                    },
                    _ => unsupported(&s.kind),
                },
            )
        })
        .collect()
}
fn tokens(s: &a::tokenstream::TokenStream) -> Vec<V> {
    s.iter()
        .map(|t| match t {
            a::tokenstream::TokenTree::Token(t, _) => match &t.kind {
                a::token::TokenKind::Literal(l) => json!(["lit", l.symbol.as_str()]),
                a::token::TokenKind::Ident(n, _) => json!(["name", n.as_str()]),
                k => json!(["punct", format!("{k:?}")]),
            },
            a::tokenstream::TokenTree::Delimited(_, _, d, inner) => {
                json!(["group", format!("{d:?}"), tokens(inner)])
            }
        })
        .collect()
}
fn expr(e: &a::Expr) -> V {
    let data = match &e.kind {
        E::Path(None, p) => json!(["path", path(p)]),
        E::Lit(l) => json!(["lit", format!("{:?}", l.kind), l.symbol.as_str()]),
        E::Call(f, xs) => json!([
            "call",
            expr(f),
            xs.iter().map(|x| expr(x)).collect::<Vec<_>>()
        ]),
        E::MethodCall(m) => json!([
            "method",
            expr(&m.receiver),
            m.seg.ident.name.as_str(),
            m.args.iter().map(|x| expr(x)).collect::<Vec<_>>()
        ]),
        E::Field(x, n) => json!(["field", expr(x), n.name.as_str()]),
        E::Index(x, y, _) => json!(["index", expr(x), expr(y)]),
        E::ForLoop(l) if l.label.is_none() => {
            json!(["for", pat(&l.pat), expr(&l.iter), block(&l.body)])
        }
        E::Binary(op, x, y) => json!(["binary", format!("{:?}", op.node), expr(x), expr(y)]),
        E::Unary(op, x) => json!(["unary", format!("{op:?}"), expr(x)]),
        E::AddrOf(a::BorrowKind::Ref, m, x) => json!(["borrow", *m == a::Mutability::Mut, expr(x)]),
        E::Try(x) => json!(["try", expr(x)]),
        E::MacCall(m) => json!(["macro", path(&m.path), tokens(&m.args.tokens)]),
        E::Tup(xs) => json!(["tuple", xs.iter().map(|x| expr(x)).collect::<Vec<_>>()]),
        E::Array(xs) => json!(["array", xs.iter().map(|x| expr(x)).collect::<Vec<_>>()]),
        E::Closure(c) => json!([
            "closure",
            c.fn_decl
                .inputs
                .iter()
                .map(|p| pat(&p.pat))
                .collect::<Vec<_>>(),
            expr(&c.body)
        ]),
        E::Block(b, None) => json!(["block", block(b)]),
        E::Assign(x, y, _) => json!(["assign", expr(x), expr(y)]),
        E::If(cond, b, otherwise) => {
            json!(["if", expr(cond), block(b), otherwise.as_deref().map(expr)])
        }
        E::Match(x, arms, _) => json!([
            "match",
            expr(x),
            arms.iter()
                .map(|arm| json!([
                    pat(&arm.pat),
                    arm.guard.as_ref().map(|g| expr(&g.cond)),
                    arm.body.as_deref().map(expr)
                ]))
                .collect::<Vec<_>>()
        ]),
        E::Let(p, x, ..) => json!(["let", pat(p), expr(x)]),
        E::Ret(value) => json!(["return", value.as_deref().map(expr)]),
        E::Struct(s) if matches!(s.rest, a::StructRest::None) => json!([
            "struct",
            path(&s.path),
            s.fields
                .iter()
                .map(|f| json!([f.ident.name.as_str(), expr(&f.expr)]))
                .collect::<Vec<_>>()
        ]),
        E::Paren(x) => json!(["paren", expr(x)]),
        E::Range(Some(x), Some(y), a::RangeLimits::HalfOpen) => json!(["range", expr(x), expr(y)]),
        _ => unsupported(&e.kind),
    };
    node(e.span, data)
}
fn function(f: &a::Fn) -> V {
    json!([
        "fn",
        f.ident.name.as_str(),
        f.sig
            .decl
            .inputs
            .iter()
            .map(|p| json!([pat(&p.pat), ty(&p.ty)]))
            .collect::<Vec<_>>(),
        match &f.sig.decl.output {
            a::FnRetTy::Ty(t) => ty(t),
            _ => V::Null,
        },
        f.body.as_deref().map(block),
        f.sig.header.has_qualifiers() || !f.generics.params.is_empty()
    ])
}
fn assoc(items: &[Box<a::AssocItem>]) -> Vec<V> {
    items
        .iter()
        .map(|x| {
            node(
                x.span,
                match &x.kind {
                    a::AssocItemKind::Fn(f) => function(f),
                    k => unsupported(k),
                },
            )
        })
        .collect()
}
fn item(i: &a::Item) -> V {
    node(
        i.span,
        match &i.kind {
            I::Use(u) => json!(["use", path(&u.prefix)]),
            I::Struct(n, _, fields) => json!([
                "class",
                n.name.as_str(),
                fields
                    .fields()
                    .iter()
                    .map(|x| json!([x.ident.map(|i| i.name.to_string()), ty(&x.ty)]))
                    .collect::<Vec<_>>()
            ]),
            I::TyAlias(t) => json!(["type", t.ident.name.as_str(), t.ty.as_deref().map(ty)]),
            I::Const(t) => json!([
                "const",
                t.ident.name.as_str(),
                ty(&t.ty),
                t.body.as_deref().map(expr)
            ]),
            I::Fn(f) => function(f),
            I::Impl(i) => json!([
                "impl",
                ty(&i.self_ty),
                i.of_trait.as_ref().map(|tr| path(&tr.trait_ref.path)),
                assoc(&i.items)
            ]),
            I::Trait(t) => json!(["trait", t.ident.name.as_str(), assoc(&t.items)]),
            I::Enum(n, _, d) => json!([
                "enum",
                n.name.as_str(),
                d.variants
                    .iter()
                    .map(|v| json!([
                        v.ident.name.as_str(),
                        v.data
                            .fields()
                            .iter()
                            .map(|x| json!([x.ident.map(|n| n.name.to_string()), ty(&x.ty)]))
                            .collect::<Vec<_>>()
                    ]))
                    .collect::<Vec<_>>()
            ]),
            _ => unsupported(&i.kind),
        },
    )
}
struct Facts<'tcx>(TyCtxt<'tcx>, &'tcx TypeckResults<'tcx>);
impl<'tcx> hir::intravisit::Visitor<'tcx> for Facts<'tcx> {
    fn visit_expr(&mut self, e: &'tcx hir::Expr<'tcx>) {
        let sm = self.0.sess.source_map();
        if !e.span.from_expansion() {
            let f = sm.lookup_source_file(e.span.lo());
            let name = f.name.prefer_local_unconditionally().to_string();
            if name.starts_with("src/") {
                let method = self
                    .1
                    .type_dependent_def_id(e.hir_id)
                    .map(|d| self.0.def_path_str(d));
                println!(
                    "{}",
                    json!([
                        name,
                        e.span.lo().0 - f.start_pos.0,
                        e.span.hi().0 - f.start_pos.0,
                        self.1.expr_ty(e).to_string(),
                        method
                    ])
                );
            }
        }
        hir::intravisit::walk_expr(self, e)
    }
}
struct Export;
impl Callbacks for Export {
    fn after_crate_root_parsing(&mut self, c: &Compiler, k: &mut a::Crate) -> Compilation {
        if std::env::var_os("TYPED").is_some() {
            return Compilation::Continue;
        }
        if c.sess.dcx().has_errors().is_none() {
            println!(
                "{}",
                serde_json::to_string_pretty(&k.items.iter().map(|i| item(i)).collect::<Vec<_>>())
                    .unwrap()
            );
        }
        Compilation::Stop
    }
    fn after_analysis<'tcx>(&mut self, _: &Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        use hir::intravisit::Visitor;
        for id in tcx.hir_body_owners() {
            if tcx.def_kind(id).is_fn_like() {
                Facts(tcx, tcx.typeck(id)).visit_body(tcx.hir_body_owned_by(id));
            }
        }
        Compilation::Stop
    }
}
fn main() {
    rustc_driver::compiler_entrypoint(&std::env::args().collect::<Vec<_>>(), &mut Export);
}
