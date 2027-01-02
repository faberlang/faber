use super::*;
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{add, convert, div, group_size_x, group_x, lit_int, mul, thread_x};
use radix_kir::param::Access;

#[test]
fn proof_checks_table_prefix_and_intermediate_limits() {
    let mut kernel = KernelBuilder::new("proof");
    let prefix = kernel.buffer("prefix", ScalarType::U8, Access::Read);
    let lane = add(
        mul(
            convert(group_x(), ScalarType::U64),
            convert(group_size_x(), ScalarType::U64),
        ),
        convert(thread_x(), ScalarType::U64),
    );
    let group = div(convert(lane, ScalarType::U32), lit_int(ScalarType::U32, 4));
    let lookup = prefix.load(group);
    let address = add(convert(lookup, ScalarType::I64), Expr::Var(VarId(99)));
    let args = (VarId(99), 4, 2, 2, 7, 11);
    assert!(prove_index(&address, args.0, args.1, args.2, args.3, args.4, args.5).is_ok());
    assert!(
        proven_index(&address, args.0, args.1, args.2, args.3, args.4, args.5)
            .unwrap()
            .text
            .contains("uint")
    );
    assert!(prove_index(&address, args.0, args.1, args.2, 1, args.4, args.5).is_err());
    assert!(prove_index(&address, args.0, args.1, args.2, args.3, args.4, 10).is_err());
    let overflow = add(
        lit_int(ScalarType::U64, i128::from(u32::MAX)),
        lit_int(ScalarType::U64, 1),
    );
    assert!(prove_index(&overflow, args.0, args.1, args.2, args.3, args.4, u32::MAX).is_err());
    let negative = lit_int(ScalarType::I64, -1);
    assert!(prove_index(&negative, args.0, args.1, args.2, args.3, args.4, args.5).is_err());
}

#[test]
fn remap_accepts_only_the_declared_group_partition() {
    let lane = add(
        mul(
            convert(group_x(), ScalarType::U64),
            convert(group_size_x(), ScalarType::U64),
        ),
        convert(thread_x(), ScalarType::U64),
    );
    let group = div(
        convert(lane.clone(), ScalarType::U32),
        lit_int(ScalarType::U32, 254),
    );
    let masked = Expr::arith(ArithOp::BitAnd, group.clone(), lit_int(ScalarType::U32, 31));
    let prefix = add(
        Expr::ScalarOf("start".into()),
        Expr::arith(ArithOp::Shr, group.clone(), lit_int(ScalarType::U32, 5)),
    );
    let e = Expr::arith(ArithOp::Rem, lane, lit_int(ScalarType::U32, 254));
    let expression = add(add(masked, prefix), e);
    assert!(prove_remap(&expression, 254, 32).is_ok());
    assert!(prove_remap(&expression, 254, 16).is_err());
    assert!(prove_remap(&group, 254, 32).is_err());
    assert!(prove_remap(&Expr::ScalarOf("start".into()), 254, 32).is_err());
    assert!(prove_remap(&expression, 254, 3).is_err());
}
