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

#[test]
fn format_shape_preserves_grouping_for_symbolic_subtraction() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let s = types.intern_index(IndexExpr::Param(interner.intern("S")));
    let e = types.intern_index(IndexExpr::Param(interner.intern("E")));
    let m = types.intern_index(IndexExpr::Param(interner.intern("M")));

    let e_plus_m = types.intern_index(IndexExpr::Add { lhs: e, rhs: m });
    let s_minus_grouped_add = types.intern_index(IndexExpr::Subtract {
        lhs: s,
        rhs: e_plus_m,
    });
    let s_minus_e = types.intern_index(IndexExpr::Subtract { lhs: s, rhs: e });
    let left_assoc_sub = types.intern_index(IndexExpr::Subtract {
        lhs: s_minus_e,
        rhs: m,
    });
    let e_minus_m = types.intern_index(IndexExpr::Subtract { lhs: e, rhs: m });
    let right_assoc_sub = types.intern_index(IndexExpr::Subtract {
        lhs: s,
        rhs: e_minus_m,
    });
    let e_plus_one = types.intern_index(IndexExpr::Affine { base: e, offset: 1 });
    let s_minus_affine = types.intern_index(IndexExpr::Subtract {
        lhs: s,
        rhs: e_plus_one,
    });
    let s_plus_e = types.intern_index(IndexExpr::Add { lhs: s, rhs: e });
    let sum_sem = types.intern_index(IndexExpr::Add {
        lhs: s_plus_e,
        rhs: m,
    });

    let codegen = crate::FaberCodegen::new(&types, &interner);
    assert_eq!(figura(&codegen, s_minus_grouped_add), "S - (E + M)");
    assert_eq!(figura(&codegen, left_assoc_sub), "S - E - M");
    assert_eq!(figura(&codegen, right_assoc_sub), "S - (E - M)");
    assert_eq!(figura(&codegen, s_minus_affine), "S - (E + 1)");
    assert_eq!(figura(&codegen, sum_sem), "S + E + M");
}
