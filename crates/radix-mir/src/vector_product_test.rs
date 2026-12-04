use super::{MirBinOp, MirComplexOp, ProductOp};

#[test]
fn product_ops_map_to_matching_scalar_and_complex_ops() {
    assert!(matches!(ProductOp::Add.binary(), MirBinOp::Add));
    assert!(matches!(ProductOp::Add.complex(), MirComplexOp::Add));
    assert!(matches!(ProductOp::Sub.binary(), MirBinOp::Sub));
    assert!(matches!(ProductOp::Sub.complex(), MirComplexOp::Sub));
    assert!(matches!(ProductOp::Mul.binary(), MirBinOp::Mul));
    assert!(matches!(ProductOp::Mul.complex(), MirComplexOp::Mul));
    assert!(matches!(ProductOp::Div.complex(), MirComplexOp::Div));
}
