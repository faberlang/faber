use crate::dense::{DenseKind, DenseStorage, dense_kind_of_type};
use crate::tensor_build::decode_dense_tensor;
use crate::value::Value;
use radix_types::{FloatFormat, NumericWidth, Primitive, TypeTable};

#[test]
fn dense_kind_of_type_maps_f16_and_bf16() {
    let mut types = TypeTable::new();
    let f16_ty = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_ty = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
    assert_eq!(dense_kind_of_type(&types, f16_ty), Some(DenseKind::F16));
    assert_eq!(dense_kind_of_type(&types, bf16_ty), Some(DenseKind::BF16));
    assert_eq!(DenseKind::F16.width(), 2);
    assert_eq!(DenseKind::BF16.width(), 2);
}

#[test]
fn filled_exact_half_positive_zero_defers_and_negative_zero_or_nonzero_packs_u16() {
    for (kind, format, neg_zero_bits, one_half_bits) in [
        (DenseKind::F16, FloatFormat::F16, 0x8000_u16, 0x3800_u16),
        (DenseKind::BF16, FloatFormat::BF16, 0x8000_u16, 0x3f00_u16),
    ] {
        let zeros = DenseStorage::filled_exact(&Value::Float(0.0), kind, 16).expect("zero fill");
        assert!(zeros.is_deferred_zeros());
        assert_eq!(zeros.kind(), Some(kind));
        assert_eq!(zeros.len(), 16);
        assert_eq!(zeros.backing_bytes(), 0);
        assert_eq!(zeros.get(0), Some(Value::Float(0.0)));
        assert_eq!(zeros.get(16), None);

        let neg_zeros =
            DenseStorage::filled_exact(&Value::Float(-0.0), kind, 4).expect("neg zero fill");
        assert!(!neg_zeros.is_deferred_zeros());
        assert_eq!(neg_zeros.backing_bytes(), 8);
        let neg_bits = neg_zeros.with_le_bytes(0..4, |b| b.into_owned()).unwrap();
        assert_eq!(neg_bits, neg_zero_bits.to_le_bytes().repeat(4));
        let Some(Value::Float(read_neg)) = neg_zeros.get(2) else {
            panic!("expected float");
        };
        assert_eq!(read_neg.to_bits(), (-0.0_f64).to_bits());

        let halves = DenseStorage::filled_exact(&Value::Float(0.5), kind, 6).expect("0.5 fill");
        assert!(!halves.is_deferred_zeros());
        assert_eq!(halves.backing_bytes(), 12);
        let half_bytes = halves.with_le_bytes(0..6, |b| b.into_owned()).unwrap();
        assert_eq!(half_bytes, one_half_bits.to_le_bytes().repeat(6));
        assert_eq!(halves.get(5), Some(Value::Float(0.5)));

        // Non-exact host values return None so callers keep boxed precision.
        assert_eq!(
            DenseStorage::filled_exact(&Value::Float(1.001), kind, 4),
            None
        );
        assert_eq!(DenseStorage::filled_exact(&Value::Int(0), kind, 4), None);
        let _ = format;
    }
}

#[test]
fn half_get_set_roundtrips_special_values_and_rounding() {
    for (kind, format, subnormal, inf_bits, neg_inf_bits, nan_bits, rounded_1_001) in [
        (
            DenseKind::F16,
            FloatFormat::F16,
            0x0001_u16,
            0x7c00_u16,
            0xfc00_u16,
            0x7e00_u16,
            1.000_976_562_5_f64,
        ),
        (
            DenseKind::BF16,
            FloatFormat::BF16,
            0x0001_u16,
            0x7f80_u16,
            0xff80_u16,
            0x7fc0_u16,
            1.0_f64,
        ),
    ] {
        let mut storage = DenseStorage::zeros(kind, 6);
        assert_eq!(storage.backing_bytes(), 12);

        let sub_val = format.decode_to_f64(u64::from(subnormal));
        assert!(storage.set(0, &Value::Float(sub_val)));
        assert!(storage.set(1, &Value::Float(f64::INFINITY)));
        assert!(storage.set(2, &Value::Float(f64::NEG_INFINITY)));
        assert!(storage.set(3, &Value::Float(f64::NAN)));
        assert!(storage.set(4, &Value::Float(1.001)));
        assert!(storage.set(5, &Value::Float(-0.0)));
        assert!(!storage.set(0, &Value::Int(1)));
        assert!(!storage.set(6, &Value::Float(0.0)));

        assert_eq!(storage.get(0), Some(Value::Float(sub_val)));
        assert_eq!(storage.get(1), Some(Value::Float(f64::INFINITY)));
        assert_eq!(storage.get(2), Some(Value::Float(f64::NEG_INFINITY)));
        let Some(Value::Float(nan)) = storage.get(3) else {
            panic!("expected NaN float");
        };
        assert!(nan.is_nan());
        assert_eq!(storage.get(4), Some(Value::Float(rounded_1_001)));
        let Some(Value::Float(neg_zero)) = storage.get(5) else {
            panic!("expected -0.0 float");
        };
        assert_eq!(neg_zero.to_bits(), (-0.0_f64).to_bits());

        let bytes = storage.with_le_bytes(0..6, |b| b.into_owned()).unwrap();
        assert_eq!(&bytes[0..2], &subnormal.to_le_bytes());
        assert_eq!(&bytes[2..4], &inf_bits.to_le_bytes());
        assert_eq!(&bytes[4..6], &neg_inf_bits.to_le_bytes());
        assert_eq!(&bytes[6..8], &nan_bits.to_le_bytes());
        assert_eq!(&bytes[10..12], &0x8000_u16.to_le_bytes());
    }
}

#[test]
fn half_decode_dense_tensor_handles_le_and_be_and_write_le_bytes() {
    for (kind, patterns) in [
        (DenseKind::F16, [0x0000_u16, 0x3800, 0xc000, 0x7c00]),
        (DenseKind::BF16, [0x0000_u16, 0x3f00, 0xc000, 0x7f80]),
    ] {
        let le_bytes: Vec<u8> = patterns.iter().flat_map(|b| b.to_le_bytes()).collect();
        let be_bytes: Vec<u8> = patterns.iter().flat_map(|b| b.to_be_bytes()).collect();

        let le_tensor = decode_dense_tensor(le_bytes.clone(), kind, false, vec![2, 2]).unwrap();
        let be_tensor = decode_dense_tensor(be_bytes, kind, true, vec![2, 2]).unwrap();
        assert_eq!(le_tensor.data.kind(), Some(kind));
        assert_eq!(le_tensor.data.backing_bytes(), 8);
        assert_eq!(le_tensor.data, be_tensor.data);
        assert_eq!(le_tensor.data.get(1), Some(Value::Float(0.5)));
        assert_eq!(le_tensor.data.get(2), Some(Value::Float(-2.0)));
        assert_eq!(le_tensor.data.get(3), Some(Value::Float(f64::INFINITY)));

        // Writing LE bytes over deferred zeros materializes 2 B/element storage.
        let mut deferred = DenseStorage::fresh_zeros(kind, 4);
        assert!(!deferred.write_le_bytes(0..2, &[0, 1, 2]));
        let mut deferred = DenseStorage::fresh_zeros(kind, 4);
        assert!(deferred.write_le_bytes(0..4, &le_bytes));
        assert!(!deferred.is_deferred_zeros());
        assert_eq!(
            deferred.with_le_bytes(0..4, |b| b.into_owned()).unwrap(),
            le_bytes
        );
    }
}
