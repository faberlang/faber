use super::match_native_popcount;
use radix_kir::ir::{ArithOp, Constant, Rounding, StorePolicy};
use radix_kir::{Expr, ScalarType, VarId};

fn constant(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::U64,
        value,
    })
}

fn op(op: ArithOp, left: Expr, right: Expr) -> Expr {
    Expr::Arith(op, Box::new(left), Box::new(right))
}

fn step(value: Expr, shift: i128) -> Expr {
    op(
        ArithOp::Add,
        value.clone(),
        op(ArithOp::Shr, value, constant(shift)),
    )
}

fn expansion(mask: i128, shift: i128, other_input: bool) -> (Expr, Expr) {
    let input = op(
        ArithOp::BitAnd,
        Expr::Var(VarId(1)),
        constant(4_294_967_295),
    );
    let rhs_input = if other_input {
        Expr::Var(VarId(2))
    } else {
        input.clone()
    };
    let pairs = op(
        ArithOp::Sub,
        input.clone(),
        op(
            ArithOp::BitAnd,
            op(ArithOp::Shr, rhs_input, constant(1)),
            constant(mask),
        ),
    );
    let nibbles = op(
        ArithOp::Add,
        op(ArithOp::BitAnd, pairs.clone(), constant(858_993_459)),
        op(
            ArithOp::BitAnd,
            op(ArithOp::Shr, pairs, constant(2)),
            constant(858_993_459),
        ),
    );
    let bytes = op(ArithOp::BitAnd, step(nibbles, 4), constant(252_645_135));
    let result = op(ArithOp::BitAnd, step(step(bytes, 8), shift), constant(63));
    (result, input)
}

#[test]
fn matches_native_expansion_and_final_conversion() {
    let (result, input) = expansion(1_431_655_765, 16, false);
    assert_eq!(match_native_popcount(&result), Some(&input));
    let converted = Expr::Convert {
        value: Box::new(result),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    assert_eq!(match_native_popcount(&converted), Some(&input));
}

#[test]
fn rejects_changed_mask_shift_and_input() {
    for result in [
        expansion(1_431_655_764, 16, false).0,
        expansion(1_431_655_765, 15, false).0,
        expansion(1_431_655_765, 16, true).0,
    ] {
        assert_eq!(match_native_popcount(&result), None);
    }
}
