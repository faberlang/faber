use super::RecordTensor;

#[test]
fn record_field_alignment_respects_all_address_terms() {
    for (base, stride, offset, element, expected) in [
        (16, 66, 64, None, 2),
        (16, 54, 52, None, 2),
        (1, 66, 64, None, 1),
        (16, 64, 0, None, 4),
        (2, 64, 0, None, 2),
        (16, 6, 0, None, 2),
        (16, 64, 2, None, 2),
        (16, 64, 1, None, 1),
        (16, 64, 0, Some(2), 2),
        (16, 64, 0, Some(4), 4),
    ] {
        let record = RecordTensor {
            stride,
            base_align: base,
            fields: vec![],
        };
        assert_eq!(record.field_alignment(offset, element), expected);
    }
}

#[test]
fn packed_load_alignment_is_capped_by_width() {
    use radix_kir::types::AccessWidth;
    use radix_kir::{AlignFact, Expr};
    for (width, expected) in [
        (AccessWidth::W1, 1),
        (AccessWidth::W2, 2),
        (AccessWidth::W4, 4),
    ] {
        let load = super::Body::packed_load("p", super::int_const(0), width, 4);
        assert!(
            matches!(load, Expr::PackedLoad { align: AlignFact::Bytes(n), .. } if n == expected)
        );
    }
}
