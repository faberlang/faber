use super::*;
use radix_lexer::Interner;
use radix_types::{IndexExpr, RuntimeExtentId, TypeTable};

/// Latin reader surface: only the size-lift keyword is ever consulted here.
struct LaSurface;

impl crate::KeywordSurface for LaSurface {
    fn keyword(&self, kind: radix_lexer::TokenKind) -> &str {
        match kind {
            radix_lexer::TokenKind::Magnitudo => "magnitudo",
            other => panic!("unexpected keyword: {other:?}"),
        }
    }

    fn type_surface(&self, _kind: crate::TypeBindingKind) -> &'static str {
        "tensor"
    }
}

fn figura(codegen: &crate::FaberCodegen<'_>, index: IndexId) -> String {
    codegen.format_figura(index, &LaSurface)
}

#[test]
fn format_figura_affine_and_exact_division_without_changing_precedence() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let symbol = interner.intern("D");
    let d = types.intern_index(IndexExpr::Param(symbol));
    let divided = types.intern_index(IndexExpr::Divide {
        numerator: d,
        divisor: 2,
    });
    let shifted = types.intern_index(IndexExpr::Affine {
        base: divided,
        offset: -1,
    });
    assert_eq!(
        figura(&crate::FaberCodegen::new(&types, &interner), shifted),
        "(D) / 2 - 1"
    );
}

#[test]
fn format_figura_parameter_axis_preserves_a_wildcard_extent() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    assert_eq!(
        figura(&crate::FaberCodegen::new(&types, &interner), runtime),
        "_"
    );
}

#[test]
fn format_scalar_expression_extent_fails_closed() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarExpression {
        expression: 0,
    }));
    assert_eq!(
        figura(&crate::FaberCodegen::new(&types, &interner), runtime),
        "<error>"
    );
}
