use super::Facts;
use crate::build::expr;
use crate::ir::{ArithOp, Expr};
use crate::param::Param;
use crate::types::{ScalarType, Type};

fn scalar(name: &str, ty: ScalarType) -> Param {
    Param::Scalar {
        name: name.into(),
        ty: Type::Scalar(ty),
    }
}

#[test]
fn nonnegative_bitwise_and_variable_shifts_have_conservative_ranges() {
    let params = [
        scalar("x", ScalarType::U32),
        scalar("y", ScalarType::U32),
        scalar("signed", ScalarType::I64),
    ];
    let mut facts = Facts::analyze(&vec![], &params, None);
    let x = expr::scalar_of("x");
    let y = expr::scalar_of("y");
    let signed = expr::scalar_of("signed");
    let lit = |v| expr::lit_int(ScalarType::I64, v);
    for op in [ArithOp::BitOr, ArithOp::BitXor] {
        let range = |facts: &mut Facts, a, b| facts.range(&Expr::arith(op, a, b));
        assert_eq!(
            range(&mut facts, x.clone(), y.clone()),
            (Some(0), Some(u32::MAX.into()))
        );
        assert_eq!(range(&mut facts, lit(0), lit(0)), (Some(0), Some(0)));
        assert_eq!(range(&mut facts, lit(8), lit(1)), (Some(0), Some(15)));
        assert_eq!(
            range(&mut facts, lit(i128::MAX), lit(1)),
            (Some(0), Some(i128::MAX))
        );
        assert_eq!(range(&mut facts, signed.clone(), x.clone()), (None, None));
        assert_eq!(range(&mut facts, x.clone(), signed.clone()), (None, None));
        let word = Expr::arith(op, x.clone(), y.clone());
        assert!(facts.proven_in(&expr::mul(word, lit(2)), 0, i128::from(u32::MAX) * 2));
    }
    let shift = |a, b| Expr::arith(ArithOp::Shr, a, b);
    assert_eq!(
        facts.range(&shift(x.clone(), y.clone())),
        (Some(0), Some(u32::MAX.into()))
    );
    assert_eq!(facts.range(&shift(signed.clone(), y)), (None, None));
    assert_eq!(facts.range(&shift(x, signed)), (None, None));
}

#[test]
fn bitwise_mask_bound_covers_all_small_intervals_and_open_ends() {
    use super::non_negative_bitor_xor;
    assert_eq!(
        non_negative_bitor_xor((Some(0), None), (Some(0), Some(1))),
        (Some(0), None)
    );
    assert_eq!(
        non_negative_bitor_xor((None, Some(1)), (Some(0), Some(1))),
        (None, None)
    );
    assert_eq!(
        non_negative_bitor_xor((Some(-1), Some(1)), (Some(0), Some(1))),
        (None, None)
    );
    for a in 0..64_i128 {
        for b in 0..64_i128 {
            let (_, Some(hi)) = non_negative_bitor_xor((Some(0), Some(a)), (Some(0), Some(b)))
            else {
                panic!("bounded operands")
            };
            assert!(a | b <= hi && a ^ b <= hi, "{a}, {b}, {hi}");
        }
    }
}
