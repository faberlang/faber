use super::{decode_expr, encode_expr};
use crate::nodes::{AirExpr, AirValueId};
use radix_lexer::Interner;
use radix_types::{TypeId, routed_contraction::RoutedContraction};

#[test]
fn routed_contraction_round_trip() {
    let mut interner = Interner::new();
    let param = interner.intern("E");
    let expr = AirExpr::RoutedContraction {
        contract: Box::new(RoutedContraction {
            bank: TypeId(1),
            ids: TypeId(2),
            gates: TypeId(3),
            x: TypeId(4),
            result: TypeId(5),
            extents: [
                radix_types::routed_contraction::RoutedAxis::Parameter(param),
                radix_types::routed_contraction::RoutedAxis::Literal(3),
                radix_types::routed_contraction::RoutedAxis::Literal(4),
                radix_types::routed_contraction::RoutedAxis::Literal(5),
                radix_types::routed_contraction::RoutedAxis::Literal(6),
            ],
        }),
        args: vec![AirValueId(1), AirValueId(2), AirValueId(3), AirValueId(4)],
    };
    let encoded = encode_expr(&expr, &interner).unwrap();
    let decoded = decode_expr(&encoded, &mut interner).unwrap();
    assert_eq!(encode_expr(&decoded, &interner).unwrap(), encoded);
    let mut runtime = expr;
    let AirExpr::RoutedContraction { contract, .. } = &mut runtime else {
        unreachable!()
    };
    contract.extents[4] = radix_types::routed_contraction::RoutedAxis::Runtime;
    let encoded = encode_expr(&runtime, &interner).unwrap();
    let decoded = decode_expr(&encoded, &mut interner).unwrap();
    assert_eq!(encode_expr(&decoded, &interner).unwrap(), encoded);
}
