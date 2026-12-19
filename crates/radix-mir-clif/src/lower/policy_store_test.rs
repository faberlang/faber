use super::{NumericWidth, PolicyStore, Type, policy_store};

#[test]
fn policy_store_accepts_only_full_64_bit_words() {
    for width in [NumericWidth::I64, NumericWidth::U64] {
        assert!(matches!(
            policy_store(&Type::ModularWord(width)),
            Some(PolicyStore::Modular)
        ));
    }
    assert!(matches!(
        policy_store(&Type::SaturatingWord(NumericWidth::I64)),
        Some(PolicyStore::Saturating { low, high })
            if low == i128::from(i64::MIN) && high == i128::from(i64::MAX)
    ));
    assert!(matches!(
        policy_store(&Type::SaturatingWord(NumericWidth::U64)),
        Some(PolicyStore::Saturating { low: 0, high }) if high == i128::from(u64::MAX)
    ));
    for width in [NumericWidth::I8, NumericWidth::U32, NumericWidth::Inf] {
        assert!(policy_store(&Type::ModularWord(width)).is_none());
        assert!(policy_store(&Type::SaturatingWord(width)).is_none());
    }
    assert!(
        policy_store(&Type::SizedNumeric(
            radix_types::Primitive::Int,
            NumericWidth::U64
        ))
        .is_none()
    );
}
