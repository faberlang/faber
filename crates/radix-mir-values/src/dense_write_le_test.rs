//! Focused unit tests for [`DenseStorage::write_le_bytes`] across numeric and boolean codecs.

use super::{DenseKind, DenseStorage};

/// Wrap `payload` between sentinel bytes so tests always pass an unaligned input slice (`&[1..]`).
fn unaligned(payload: &[u8]) -> Vec<u8> {
    let mut padded = Vec::with_capacity(payload.len() + 2);
    padded.push(0xaa);
    padded.extend_from_slice(payload);
    padded.push(0x55);
    padded
}

#[test]
fn write_le_bytes_float_preserves_bit_patterns_alignment_and_bounds() {
    // f32: boundary values, signed zeros, infinities, subnormal, quiet NaN, signaling NaN, neg NaN.
    let f32_bits: [u32; 10] = [
        0.0_f32.to_bits(),
        (-0.0_f32).to_bits(),
        f32::MIN.to_bits(),
        f32::MAX.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        1,           // smallest positive subnormal
        0x7fc0_1234, // quiet NaN with payload
        0x7f80_1235, // signaling NaN with payload
        0xffc0_0001, // negative quiet NaN with payload
    ];
    let f32_sentinel = 123.5_f32.to_bits();
    let f32_bytes: Vec<u8> = f32_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f32_padded = unaligned(&f32_bytes);
    let f32_input = &f32_padded[1..1 + f32_bytes.len()];
    let mut f32_store = DenseStorage::F32(vec![f32::from_bits(f32_sentinel); f32_bits.len() + 4]);
    assert!(f32_store.write_le_bytes(2..2 + f32_bits.len(), f32_input));
    let actual_f32: Vec<u32> = f32_store
        .slice::<f32>()
        .unwrap()
        .iter()
        .copied()
        .map(f32::to_bits)
        .collect();
    assert_eq!(actual_f32[..2], [f32_sentinel; 2]);
    assert_eq!(actual_f32[2..2 + f32_bits.len()], f32_bits);
    assert_eq!(actual_f32[2 + f32_bits.len()..], [f32_sentinel; 2]);
    // Empty write and malformed length/ranges leave contents untouched.
    assert!(f32_store.write_le_bytes(2..2, &[]));
    assert!(!f32_store.write_le_bytes(2..2 + f32_bits.len(), &f32_input[..f32_bytes.len() - 1]));
    assert!(!f32_store.write_le_bytes(2..2 + f32_bits.len(), &f32_padded[..f32_bytes.len() + 1]));
    assert!(!f32_store.write_le_bytes(2..3 + f32_bits.len(), f32_input));
    assert!(!f32_store.write_le_bytes(4..3, &[]));
    let after_f32: Vec<u32> = f32_store
        .slice::<f32>()
        .unwrap()
        .iter()
        .copied()
        .map(f32::to_bits)
        .collect();
    assert_eq!(after_f32, actual_f32);

    // f64: boundary values, signed zeros, infinities, subnormal, quiet NaN, signaling NaN, neg NaN.
    let f64_bits: [u64; 10] = [
        0.0_f64.to_bits(),
        (-0.0_f64).to_bits(),
        f64::MIN.to_bits(),
        f64::MAX.to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        1,
        0x7ff8_1234_5678_9abc,
        0x7ff0_0000_0000_0001,
        0xfff8_0000_0000_0001,
    ];
    let f64_sentinel = (-987.25_f64).to_bits();
    let f64_bytes: Vec<u8> = f64_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f64_padded = unaligned(&f64_bytes);
    let f64_input = &f64_padded[1..1 + f64_bytes.len()];
    let mut f64_store = DenseStorage::F64(vec![f64::from_bits(f64_sentinel); f64_bits.len() + 4]);
    assert!(f64_store.write_le_bytes(2..2 + f64_bits.len(), f64_input));
    assert!(!f64_store.write_le_bytes(1..3, &f64_input[..15]));
    let actual_f64: Vec<u64> = f64_store
        .slice::<f64>()
        .unwrap()
        .iter()
        .copied()
        .map(f64::to_bits)
        .collect();
    assert_eq!(actual_f64[..2], [f64_sentinel; 2]);
    assert_eq!(actual_f64[2..2 + f64_bits.len()], f64_bits);
    assert_eq!(actual_f64[2 + f64_bits.len()..], [f64_sentinel; 2]);
}

#[test]
fn write_le_bytes_int_preserves_values_alignment_and_bounds() {
    // i32
    let i32_vals = [i32::MIN, -1, 0, 1, i32::MAX];
    let i32_bytes: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i32_padded = unaligned(&i32_bytes);
    let mut i32_store = DenseStorage::I32(vec![77; i32_vals.len() + 4]);
    assert!(i32_store.write_le_bytes(2..2 + i32_vals.len(), &i32_padded[1..1 + i32_bytes.len()]));
    assert!(!i32_store.write_le_bytes(0..2, &i32_padded[1..8]));
    let actual_i32 = i32_store.slice::<i32>().unwrap();
    assert_eq!(&actual_i32[..2], &[77, 77]);
    assert_eq!(&actual_i32[2..2 + i32_vals.len()], &i32_vals);
    assert_eq!(&actual_i32[2 + i32_vals.len()..], &[77, 77]);

    // i64
    let i64_vals = [i64::MIN, -1, 0, 1, i64::MAX];
    let i64_bytes: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i64_padded = unaligned(&i64_bytes);
    let mut i64_store = DenseStorage::I64(vec![-99; i64_vals.len() + 4]);
    assert!(i64_store.write_le_bytes(2..2 + i64_vals.len(), &i64_padded[1..1 + i64_bytes.len()]));
    assert!(!i64_store.write_le_bytes(0..2, &i64_padded[1..16]));
    let actual_i64 = i64_store.slice::<i64>().unwrap();
    assert_eq!(&actual_i64[..2], &[-99, -99]);
    assert_eq!(&actual_i64[2..2 + i64_vals.len()], &i64_vals);
    assert_eq!(&actual_i64[2 + i64_vals.len()..], &[-99, -99]);

    // u8
    let u8_vals = [0_u8, 1, 0x7f, 0x80, u8::MAX];
    let u8_padded = unaligned(&u8_vals);
    let mut u8_store = DenseStorage::U8(vec![0x33; u8_vals.len() + 4]);
    assert!(u8_store.write_le_bytes(2..2 + u8_vals.len(), &u8_padded[1..1 + u8_vals.len()]));
    assert!(!u8_store.write_le_bytes(0..2, &[1, 2, 3]));
    let actual_u8 = u8_store.slice::<u8>().unwrap();
    assert_eq!(&actual_u8[..2], &[0x33, 0x33]);
    assert_eq!(&actual_u8[2..2 + u8_vals.len()], &u8_vals);
    assert_eq!(&actual_u8[2 + u8_vals.len()..], &[0x33, 0x33]);

    // u32 (including deferred zeros materialization)
    let u32_vals = [0_u32, 1, 0x7fff_ffff, 0x8000_0000, u32::MAX];
    let u32_bytes: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u32_padded = unaligned(&u32_bytes);
    let mut u32_store = DenseStorage::fresh_zeros(DenseKind::U32, u32_vals.len() + 4);
    assert!(u32_store.write_le_bytes(2..2 + u32_vals.len(), &u32_padded[1..1 + u32_bytes.len()]));
    assert!(!u32_store.is_deferred_zeros());
    assert!(!u32_store.write_le_bytes(0..2, &u32_padded[1..8]));
    let actual_u32 = u32_store.slice::<u32>().unwrap();
    assert_eq!(&actual_u32[..2], &[0, 0]);
    assert_eq!(&actual_u32[2..2 + u32_vals.len()], &u32_vals);
    assert_eq!(&actual_u32[2 + u32_vals.len()..], &[0, 0]);

    // u64
    let u64_vals = [
        0_u64,
        1,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        u64::MAX,
    ];
    let u64_bytes: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u64_padded = unaligned(&u64_bytes);
    let mut u64_store = DenseStorage::U64(vec![0x1234_5678_9abc_def0; u64_vals.len() + 4]);
    assert!(u64_store.write_le_bytes(2..2 + u64_vals.len(), &u64_padded[1..1 + u64_bytes.len()]));
    assert!(!u64_store.write_le_bytes(0..2, &u64_padded[1..16]));
    let actual_u64 = u64_store.slice::<u64>().unwrap();
    assert_eq!(
        &actual_u64[..2],
        &[0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0]
    );
    assert_eq!(&actual_u64[2..2 + u64_vals.len()], &u64_vals);
    assert_eq!(
        &actual_u64[2 + u64_vals.len()..],
        &[0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0]
    );
}

#[test]
fn write_le_bytes_bool_rejects_late_invalid_byte_atomically() {
    let initial = [true, false, true, false, true];
    let mut store = DenseStorage::Bool(initial.to_vec());

    // Late invalid byte `2` must fail without altering earlier elements in the subrange.
    assert!(!store.write_le_bytes(1..4, &[0, 1, 2]));
    assert_eq!(store.slice::<bool>().unwrap(), &initial);

    // Invalid length and ranges also leave backing untouched.
    assert!(!store.write_le_bytes(1..4, &[0, 1]));
    assert!(!store.write_le_bytes(3..6, &[0, 1, 0]));
    assert!(!store.write_le_bytes(3..2, &[]));
    assert_eq!(store.slice::<bool>().unwrap(), &initial);

    // Empty write succeeds without modifying elements.
    assert!(store.write_le_bytes(2..2, &[]));
    assert_eq!(store.slice::<bool>().unwrap(), &initial);

    // Valid unaligned subrange write updates only the requested range.
    let padded_flip = unaligned(&[1, 0, 1]);
    assert!(store.write_le_bytes(1..4, &padded_flip[1..4]));
    assert_eq!(
        store.slice::<bool>().unwrap(),
        &[true, true, false, true, true]
    );

    // Deferred zeros reject a late invalid byte without mutating any slot.
    let mut deferred = DenseStorage::fresh_zeros(DenseKind::Bool, 4);
    assert!(!deferred.write_le_bytes(0..4, &[0, 1, 0, 2]));
    assert_eq!(
        deferred.slice::<bool>().unwrap(),
        &[false, false, false, false]
    );
}
