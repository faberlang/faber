use super::*;
use crate::TypeTable;

#[test]
fn index_linear_constant_delta_requires_cancellation() {
    let mut t = TypeTable::new();
    let w = t.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let other = t.intern_index(IndexExpr::Param(radix_lexer::Symbol(2)));
    let next = t.intern_index(IndexExpr::Affine { base: w, offset: 1 });
    let twice = t.intern_index(IndexExpr::Scale { base: w, factor: 2 });
    let half = t.intern_index(IndexExpr::Divide {
        numerator: w,
        divisor: 2,
    });
    assert_eq!(index_terms_linear_const_delta(w, next, &t), Some(-1));
    assert_eq!(index_terms_linear_const_delta(next, w, &t), Some(1));
    assert_eq!(index_terms_linear_const_delta(twice, next, &t), None);
    assert_eq!(index_terms_linear_const_delta(half, w, &t), None);
    assert_eq!(index_terms_linear_const_delta(w, other, &t), None);
    let hole_a = t.intern_index(IndexExpr::Infer(IndexVar(1)));
    let hole_b = t.intern_index(IndexExpr::Infer(IndexVar(2)));
    assert_eq!(index_terms_linear_const_delta(hole_a, hole_b, &t), None);
}
