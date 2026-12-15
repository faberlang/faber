//! Receiver parenthesization for postfix forms: a method
//! call, field access or index whose receiver binds looser than the postfix
//! chain prints the receiver in parentheses; atomic receivers stay bare. Authored rounding glyphs remain
//! distinct from ordinary method calls in formatted sink payloads.

use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_types::{DefId, TypeTable, USER_DEF_ID_BASE};

struct TestSurface;

impl KeywordSurface for TestSurface {
    fn keyword(&self, _kind: TokenKind) -> &'static str {
        "keyword"
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'static str {
        id.canonical_key()
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "type"
    }
}

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty: None,
        span: Span::new(0, 0),
    }
}

fn float(value: f64) -> HirExpression {
    expr(HirExpressionKind::Literal(HirLiteral::Float(value)))
}

fn int(value: u64) -> HirExpression {
    expr(HirExpressionKind::Literal(HirLiteral::Int(value)))
}

fn neg(inner: HirExpression) -> HirExpression {
    expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)))
}

struct Ctx {
    interner: Interner,
    names: FxHashMap<DefId, Symbol>,
}

impl Ctx {
    fn new() -> Self {
        Self {
            interner: Interner::new(),
            names: FxHashMap::default(),
        }
    }

    fn path(&mut self, name: &str) -> HirExpression {
        let next: u32 = self.names.len().try_into().expect("test def ids fit");
        let def_id = DefId(USER_DEF_ID_BASE + next);
        let sym = self.interner.intern(name);
        self.names.insert(def_id, sym);
        expr(HirExpressionKind::Path(def_id))
    }

    fn method(&mut self, receiver: HirExpression, name: &str) -> HirExpression {
        let sym = self.interner.intern(name);
        expr(HirExpressionKind::MethodCall(
            Box::new(receiver),
            sym,
            Vec::new(),
            Vec::<HirCallArg>::new(),
            None,
        ))
    }

    fn field(&mut self, object: HirExpression, name: &str) -> HirExpression {
        let sym = self.interner.intern(name);
        expr(HirExpressionKind::Field(Box::new(object), sym))
    }

    fn render(&self, expr: &HirExpression) -> String {
        self.render_with_glyph_ids(expr, &[])
    }

    fn render_with_glyph_ids(&self, expr: &HirExpression, glyph_ids: &[HirId]) -> String {
        let types = TypeTable::new();
        let mut codegen = crate::FaberCodegen::new(&types, &self.interner);
        for id in glyph_ids {
            codegen
                .presentation
                .expr_surface
                .insert_flag(*id, crate::state::ExprWitnessFlags::GLYPH);
        }
        let mut writer = CodeWriter::new();
        codegen.write_expr(expr, &self.names, &TestSurface, &mut writer);
        writer.finish()
    }
}

fn sum(lhs: HirExpression, rhs: HirExpression) -> HirExpression {
    expr(HirExpressionKind::Binary(
        HirBinOp::Add,
        Box::new(lhs),
        Box::new(rhs),
    ))
}

#[test]
fn math_prefix_receiver_is_parenthesized_before_postfix_method() {
    let mut ctx = Ctx::new();
    let x = ctx.path("x");
    let sin = ctx.method(x, "sin");
    let sin = HirExpression {
        id: HirId(2),
        ..sin
    };
    let cos = ctx.method(sin, "cos");
    let cos = HirExpression {
        id: HirId(3),
        ..cos
    };

    assert_eq!(
        ctx.render_with_glyph_ids(&cos, &[HirId(2)]),
        "(sin x).cos()"
    );
}

#[test]
fn math_prefix_word_is_tight_before_a_grouped_operand() {
    // TeX style: `sin x` for an atom, `sin(x + y)` / `sin(-x)` when grouped.
    let mut ctx = Ctx::new();
    let x = ctx.path("x");
    let atom = HirExpression {
        id: HirId(2),
        ..ctx.method(x, "sin")
    };
    assert_eq!(ctx.render_with_glyph_ids(&atom, &[HirId(2)]), "sin x");

    let x = ctx.path("x");
    let y = ctx.path("y");
    let grouped = HirExpression {
        id: HirId(2),
        ..ctx.method(sum(x, y), "sin")
    };
    assert_eq!(
        ctx.render_with_glyph_ids(&grouped, &[HirId(2)]),
        "sin(x + y)"
    );

    let x = ctx.path("x");
    let negated = HirExpression {
        id: HirId(2),
        ..ctx.method(neg(x), "sin")
    };
    assert_eq!(ctx.render_with_glyph_ids(&negated, &[HirId(2)]), "sin(-x)");

    let x = ctx.path("x");
    let inner_cos = HirExpression {
        id: HirId(3),
        ..ctx.method(x, "cos")
    };
    let nested = HirExpression {
        id: HirId(4),
        ..ctx.method(inner_cos, "sin")
    };
    assert_eq!(
        ctx.render_with_glyph_ids(&nested, &[HirId(3), HirId(4)]),
        "sin cos x"
    );

    let x = ctx.path("x");
    let y = ctx.path("y");
    let inner_cos_sum = HirExpression {
        id: HirId(5),
        ..ctx.method(sum(x, y), "cos")
    };
    let nested_sum = HirExpression {
        id: HirId(6),
        ..ctx.method(inner_cos_sum, "sin")
    };
    assert_eq!(
        ctx.render_with_glyph_ids(&nested_sum, &[HirId(5), HirId(6)]),
        "sin cos(x + y)"
    );
}

#[test]
fn authored_transpose_glyph_formats_with_one_space_and_parenthesizes_compound_receivers() {
    let mut ctx = Ctx::new();
    let a = ctx.path("a");
    let b = ctx.path("b");
    let receiver = sum(a, b);
    let transpose = HirExpression {
        id: HirId(2),
        ..ctx.method(receiver, "transpose")
    };
    assert_eq!(
        ctx.render_with_glyph_ids(&transpose, &[HirId(2)]),
        "(a + b) ⊺"
    );

    let atomic_receiver = ctx.path("a");
    let atomic = HirExpression {
        id: HirId(3),
        ..ctx.method(atomic_receiver, "transpose")
    };
    assert_eq!(ctx.render_with_glyph_ids(&atomic, &[HirId(3)]), "a ⊺");

    let ordinary_receiver = ctx.path("a");
    let ordinary = ctx.method(ordinary_receiver, "transpose");
    assert_eq!(ctx.render(&ordinary), "a.transpose()");
}

#[test]
fn authored_imaginary_glyph_formats_postfix_receivers() {
    let mut ctx = Ctx::new();
    let a = ctx.path("a");
    let b = ctx.path("b");
    let compound = HirExpression {
        id: HirId(2),
        ..ctx.method(sum(a, b), "__faber_glyph_imaginary")
    };
    assert_eq!(
        ctx.render_with_glyph_ids(&compound, &[HirId(2)]),
        "(a + b) ⅈ"
    );
    let b = ctx.path("b");
    let atomic = HirExpression {
        id: HirId(3),
        ..ctx.method(b, "__faber_glyph_imaginary")
    };
    assert_eq!(ctx.render_with_glyph_ids(&atomic, &[HirId(3)]), "b ⅈ");
    assert_eq!(ctx.render(&atomic), "b.__faber_glyph_imaginary()");
}

#[test]
fn receiver_of_field_access_is_parenthesized() {
    let mut ctx = Ctx::new();
    let x = ctx.path("x");
    let access = ctx.field(neg(x), "re");
    assert_eq!(ctx.render(&access), "(-x).re");
}

#[test]
fn receiver_of_index_is_parenthesized() {
    let mut ctx = Ctx::new();
    let a = ctx.path("a");
    let b = ctx.path("b");
    let indexed = expr(HirExpressionKind::Index(
        Box::new(sum(a, b)),
        Box::new(int(0)),
    ));
    assert_eq!(ctx.render(&indexed), "(a + b)[0]");
}

#[test]
fn receiver_rounding_call_in_formatted_sink_payload() {
    let mut ctx = Ctx::new();
    let console = ctx.path("console");
    let sink = ctx.field(console, "out");
    let one = ctx.interner.intern("§");
    let two = ctx.interner.intern("§ §");
    let write = |template, args| {
        expr(HirExpressionKind::SinkInto {
            sink: Box::new(sink.clone()),
            item: Box::new(expr(HirExpressionKind::FormatCall(template, args))),
        })
    };
    let mut nearest = ctx.method(neg(float(2.5)), "round");
    nearest.id = HirId(2);
    let heading = write(one, vec![nearest.clone()]);
    assert_eq!(
        ctx.render_with_glyph_ids(&heading, &[HirId(2)]),
        r#"console.out ⇇ scriptum("§", ⌊-2.5⌉)"#
    );
    let trailing = write(two, vec![int(1), nearest]);
    assert_eq!(
        ctx.render(&trailing),
        r#"console.out ⇇ scriptum("§ §", 1, (-2.5).round())"#
    );
    let x = ctx.path("x");
    let floor = ctx.method(x, "floor");
    let bare = write(one, vec![floor]);
    assert_eq!(
        ctx.render(&bare),
        r#"console.out ⇇ scriptum("§", x.floor())"#
    );
}

#[test]
fn math_atom_glyph_requires_authored_marker() {
    let mut ctx = Ctx::new();
    let text = ctx.interner.intern(radix_lexer::MathAtom::Pi.digits());
    let literal = expr(HirExpressionKind::Literal(HirLiteral::FloatText {
        value: std::f64::consts::PI,
        text,
        atom: None,
    }));
    assert_eq!(ctx.render_with_glyph_ids(&literal, &[HirId(1)]), "π");
    assert_ne!(ctx.render(&literal), "π");
}

#[test]
fn extrema_glyph_precedence_and_explicit_method() {
    let mut ctx = Ctx::new();
    let a = ctx.path("a");
    let b = ctx.path("b");
    let c = ctx.path("c");
    let max = ctx.interner.intern("maximus");
    let make = |id, lhs: HirExpression, rhs: HirExpression| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::MethodCall(
            Box::new(lhs),
            max,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: rhs.span,
                expr: rhs,
            }],
            None,
        ),
        ty: None,
        span: Span::new(0, 0),
    };
    let right = make(3, b.clone(), c.clone());
    let tree = make(2, a.clone(), right);
    assert_eq!(
        ctx.render_with_glyph_ids(&tree, &[HirId(2), HirId(3)]),
        "a ⊔ (b ⊔ c)"
    );
    let left = make(3, a.clone(), b.clone());
    let tree = make(2, left, c);
    assert_eq!(
        ctx.render_with_glyph_ids(&tree, &[HirId(2), HirId(3)]),
        "a ⊔ b ⊔ c"
    );
    let explicit = make(2, a, b);
    assert_eq!(ctx.render(&explicit), "a.maximus(b)");
}
