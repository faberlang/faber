use super::*;
use radix_types::{BitsWidth, NumericWidth as W, Primitive, Type, WordBitOp};

#[test]
fn word_bit_catalog_and_widths() {
    use IntrinsicReceiver as R;
    use IntrinsicReturnKind as Ret;
    let rows = [
        ("clz", WordBitOp::Clz, 0, Ret::SameWidthUnsigned),
        ("ctz", WordBitOp::Ctz, 0, Ret::SameWidthUnsigned),
        ("ones", WordBitOp::Ones, 0, Ret::SameWidthUnsigned),
        ("rotl", WordBitOp::Rotl, 1, Ret::SameAsReceiver),
        ("rotr", WordBitOp::Rotr, 1, Ret::SameAsReceiver),
        ("bswap", WordBitOp::Bswap, 0, Ret::SameAsReceiver),
        ("inverte", WordBitOp::Reverse, 0, Ret::SameAsReceiver),
    ];
    for (name, op, arity, ret) in rows {
        let row = lookup_method(R::WordBits, name, arity).unwrap();
        assert_eq!(row.mir_kind, IntrinsicMirKind::WordBit(op));
        assert_eq!(row.return_kind, ret);
        assert_eq!(
            row.params,
            if arity == 0 {
                &[][..]
            } else {
                &[IntrinsicParamKind::IntIndex][..]
            }
        );
        assert!(!is_mutating_receiver(row));
    }
    let int = |w| Type::SizedNumeric(Primitive::Int, w);
    for (source, result) in [
        (W::I8, W::U8),
        (W::I32, W::U32),
        (W::I64, W::U64),
        (W::SignedBits(13), W::UnsignedBits(13)),
        (W::UnsignedBits(1), W::UnsignedBits(1)),
        (W::UnsignedBits(13), W::UnsignedBits(13)),
        (W::U64, W::U64),
    ] {
        assert_eq!(receivers_for_type(&int(source)), &[R::WordBits, R::Numeric]);
        assert_eq!(same_width_unsigned(&int(source)), Some(int(result)));
        assert!(lookup_method_for_type(&int(source), "abs", 0).is_some());
    }
    for width in [BitsWidth::B32, BitsWidth::Width(13), BitsWidth::Width(1)] {
        let ty = Type::Bits(width);
        assert_eq!(receivers_for_type(&ty), &[R::WordBits]);
        assert_eq!(same_width_unsigned(&ty), Some(ty));
    }
    for ty in [
        int(W::Inf),
        int(W::D64),
        int(W::SignedBits(1)),
        int(W::UnsignedBits(65)),
        Type::Bits(BitsWidth::Width(0)),
        Type::Bits(BitsWidth::Width(65)),
        Type::Primitive(Primitive::Int),
        Type::Primitive(Primitive::Float),
        Type::ModularWord(W::U32),
        Type::SaturatingWord(W::U32),
    ] {
        assert!(!receivers_for_type(&ty).contains(&R::WordBits));
        assert_eq!(same_width_unsigned(&ty), None);
        assert!(lookup_method_for_type(&ty, "clz", 0).is_none());
    }
}
