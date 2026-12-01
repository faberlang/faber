//! Roundtrip emission tests for `HirExpressionKind::ShapedCompare` in both
//! glyph (`⊏`/`⊑`/`⊐`/`⊒`) and method (`below`/`beloweq`/`above`/`aboveeq`) forms.

use crate::FaberCodegen;
use crate::state::ExprWitnessFlags;
use crate::surface::{KeywordSurface, TypeBindingKind};
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::shaped_compare::{
    ShapedCompare, ShapedCompareOp, ShapedCompareOperands, ShapedCompareType, ShapedFamily,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

struct EnSurface;

impl KeywordSurface for EnSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Et => "and",
            TokenKind::Aut => "or",
            _ => "keyword",
        }
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        id.canonical_key()
    }

    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "type"
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        Some(canonical.to_owned())
    }
}

fn render_compare(op: ShapedCompareOp, as_glyph: bool, scalar_left: bool) -> String {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_ty = types.primitive(Primitive::Bool);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim4]));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));

    let mut interner = Interner::new();
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let a_def = DefId(1);
    let b_def = DefId(2);

    let left = if scalar_left {
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(0.0)),
            ty: Some(f32_ty),
            span: Span::default(),
        }
    } else {
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(a_def),
            ty: Some(tensor_ty),
            span: Span::default(),
        }
    };
    let right = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(b_def),
        ty: Some(tensor_ty),
        span: Span::default(),
    };
    let operands = if scalar_left {
        ShapedCompareOperands::ScalarShape {
            left: Box::new(left),
            right: Box::new(right),
        }
    } else {
        ShapedCompareOperands::Shapes {
            left: Box::new(left),
            right: Box::new(right),
        }
    };

    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::ShapedCompare(ShapedCompare {
            op,
            ty: ShapedCompareType {
                family: ShapedFamily::Tensor,
                element: f32_ty,
                shape,
            },
            operands,
        }),
        ty: Some(bool_ty),
        span: Span::default(),
    };

    let mut names = handroll::FxHashMap::default();
    names.insert(a_def, a_sym);
    names.insert(b_def, b_sym);

    let mut codegen = FaberCodegen::new(&types, &interner);
    if as_glyph {
        codegen
            .presentation
            .expr_surface
            .insert_flag(HirId(1), ExprWitnessFlags::GLYPH);
    }
    let mut writer = CodeWriter::new();
    let env = crate::expr::EmitEnv {
        names: &names,
        surface: &EnSurface,
    };
    codegen.write_expr_env(&expr, &env, &mut writer);
    writer.finish()
}

#[test]
fn shaped_compare_reemits_glyphs_methods_and_scalar_broadcast() {
    assert_eq!(render_compare(ShapedCompareOp::Below, true, false), "a ⊏ b");
    assert_eq!(
        render_compare(ShapedCompareOp::BelowEq, true, false),
        "a ⊑ b"
    );
    assert_eq!(render_compare(ShapedCompareOp::Above, true, false), "a ⊐ b");
    assert_eq!(
        render_compare(ShapedCompareOp::AboveEq, true, false),
        "a ⊒ b"
    );

    assert_eq!(
        render_compare(ShapedCompareOp::Below, false, false),
        "a.below(b)"
    );
    assert_eq!(
        render_compare(ShapedCompareOp::BelowEq, false, false),
        "a.beloweq(b)"
    );
    assert_eq!(
        render_compare(ShapedCompareOp::Above, false, false),
        "a.above(b)"
    );
    assert_eq!(
        render_compare(ShapedCompareOp::AboveEq, false, false),
        "a.aboveeq(b)"
    );

    // Scalar-left broadcast always emits as glyph even without explicit flag.
    assert_eq!(
        render_compare(ShapedCompareOp::BelowEq, false, true),
        "0.0 ⊑ b"
    );
    assert_eq!(
        render_compare(ShapedCompareOp::Below, true, true),
        "0.0 ⊏ b"
    );
}
