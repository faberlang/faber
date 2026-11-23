use super::*;
use radix_types::{IndexExpr, IntPolicy, NumericWidth};

#[test]
fn a_witness_ended_range_declines_before_lowering() {
    let mut types = TypeTable::new();
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n);
    let errors = reject_witness_ranged_types(&types).expect_err("witness range declines");
    assert_eq!(errors[0].issue, "ranged_witness_store_not_built");
}
