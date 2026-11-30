use super::*;
use crate::surface::TypeBindingKind;
use radix_hir::{HirBlock, HirExpression, HirId, HirLiteral, HirStatement, HirStatementKind};
use radix_lexer::Span;

struct TestSurface;

impl KeywordSurface for TestSurface {
    fn keyword(&self, _kind: TokenKind) -> &'static str {
        "keyword"
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &'static str {
        match kind {
            // Explicit arms for the tensor family so the new kind is not
            // silently swallowed; this stub emits "type" for every kind.
            #[allow(clippy::match_same_arms)]
            TypeBindingKind::TensorFamily(
                radix_types::TensorFamilyKind::Tensor
                | radix_types::TensorFamilyKind::Vector
                | radix_types::TensorFamilyKind::Matrix
                | radix_types::TensorFamilyKind::Sparse
                | radix_types::TensorFamilyKind::Atomic
                | radix_types::TensorFamilyKind::Range,
            ) => "type",
            _ => "type",
        }
    }
}

fn literal_int(id: u32, value: u64, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span,
    }
}

#[test]
fn dot_glyph_emits_canonical_dot_operator() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let codegen = FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.binop_to_faber(radix_hir::HirBinOp::Dot, &TestSurface),
        "⋅"
    );
}

#[test]
fn ordering_glyph_emits_canonical_inclusive_pair() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let codegen = FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.binop_to_faber(radix_hir::HirBinOp::Lt, &TestSurface),
        "≺"
    );
    assert_eq!(
        codegen.binop_to_faber(radix_hir::HirBinOp::Gt, &TestSurface),
        "≻"
    );
    assert_eq!(
        codegen.binop_to_faber(radix_hir::HirBinOp::LtEq, &TestSurface),
        "≼"
    );
    assert_eq!(
        codegen.binop_to_faber(radix_hir::HirBinOp::GtEq, &TestSurface),
        "≽"
    );
}

#[test]
fn emit_rejects_legacy_context_dependent_cede_hir() {
    let cede_span = Span { start: 10, end: 20 };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::LegacySuspend(Box::new(literal_int(
                        3,
                        1,
                        Span { start: 15, end: 16 },
                    ))),
                    ty: None,
                    span: cede_span,
                }),
                span: cede_span,
            }],
            None,
            Span { start: 0, end: 24 },
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let interner = Interner::new();

    let err = FaberCodegen::new(&types, &interner)
        .generate(&hir, &empty_presentation(), &TestSurface)
        .expect_err("legacy Cede HIR must fail closed before Faber emission");

    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "legacy_cede_reached_faber_codegen"),
        "missing legacy cede issue arg: {:?}",
        err.args
    );
}

#[test]
fn emit_accepts_current_yield_hir() {
    let span = Span::default();
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Yield(Box::new(literal_int(3, 1, span))),
                    ty: None,
                    span,
                }),
                span,
            }],
            None,
            span,
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let interner = Interner::new();
    let output = FaberCodegen::new(&types, &interner)
        .generate(&hir, &empty_presentation(), &TestSurface)
        .expect("current yield is supported");
    assert!(output.code.contains("keyword 1"), "{}", output.code);
}
