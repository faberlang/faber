//! `DenseStorage::PackedWords` codec tests (prior work Phase 2 wave 1).
//!
//! Widths across every straddle/carrier regime (`u1`, `i2`, `u4`, `u6`,
//! `i7`, `u12`, `i24`, `u33`, `u34`, `i48`, `u63`, `i63`), pack/unpack through
//! 1-word, 2-word straddle and 3-word straddle fields, two's-complement
//! sign-extension, out-of-range store rejection, trailing-padding zeroing,
//! `b32`/`b8` (`le|be`) round-trips, and zero-extent shapes.

use crate::dense::{DenseCell, DenseKind, DenseStorage};
use crate::tensor_build::decode_packed_tensor;
use crate::value::{TensorValue, Value};

/// Every width the issue names, as `(bits, signed)`.
const WIDTHS: [(u8, bool); 12] = [
    (1, false),
    (2, true),
    (4, false),
    (6, false),
    (7, true),
    (12, false),
    (24, true),
    (33, false),
    (34, false),
    (48, true),
    (63, false),
    (63, true),
];

fn max_of(bits: u8, signed: bool) -> i64 {
    if signed {
        (1_i128 << (bits - 1)).saturating_sub(1).try_into().unwrap()
    } else {
        ((1_u128 << bits) - 1).try_into().unwrap()
    }
}

fn min_of(bits: u8, signed: bool) -> i64 {
    if signed {
        (-(1_i128 << (bits - 1))).try_into().unwrap()
    } else {
        0
    }
}

/// Deterministic in-range values including both extremes (and `-1` for
/// signed widths, which is all-ones in two's complement).
fn sample_values(bits: u8, signed: bool, count: usize) -> Vec<Value> {
    let (min, max) = (min_of(bits, signed), max_of(bits, signed));
    (0..count)
        .map(|index| {
            let value = match index % 5 {
                0 => min,
                1 => max,
                2 if signed => -1,
                // Small varied values (kept below every width's maximum).
                _ => (i64::try_from(index).unwrap() * 7 + 3) % 1000,
            };
            Value::Int(value.max(min).min(max))
        })
        .collect()
}

/// Independent oracle: assemble the packed image bit-by-bit, element values
/// given as `i64` (two's complement taken for negatives).
fn oracle_words(bits: u8, dims: &[u64], values: &[i64]) -> Vec<u32> {
    let inner = *dims.last().expect("rank >= 1");
    let row_words = (inner * u64::from(bits) + 31) / 32;
    let outer = dims.iter().product::<u64>() / inner.max(1);
    let mut bits_image = vec![false; (row_words * outer * 32) as usize];
    for (index, value) in values.iter().enumerate() {
        let row = (index as u64 / inner.max(1)) as usize;
        let col = (index as u64 % inner.max(1)) as usize;
        let start = row * (row_words as usize) * 32 + col * usize::from(bits);
        #[expect(clippy::cast_sign_loss, reason = "the low K bits are the encoding")]
        let raw = (*value as u64) & ((1_u64 << bits) - 1);
        for k in 0..usize::from(bits) {
            bits_image[start + k] = (raw >> k) & 1 == 1;
        }
    }
    bits_image
        .chunks(32)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0_u32, |word, (bit, set)| word | u32::from(*set) << bit)
        })
        .collect()
}

fn round_trip(bits: u8, signed: bool, dims: &[u64]) {
    let elements = dims.iter().product::<u64>();
    if elements == 0 {
        return;
    }
    let values = sample_values(bits, signed, elements as usize);
    let storage = DenseStorage::packed_from_values(bits, signed, dims, values.clone())
        .unwrap_or_else(|| panic!("pack {bits} bits, dims {dims:?}"));

    let expected_words = radix_types::packed_tensor_word_count(dims, bits).unwrap();
    let words = storage.to_words_b32().unwrap();
    assert_eq!(
        u64::try_from(words.len()).unwrap(),
        expected_words,
        "word count for {bits} bits, dims {dims:?}"
    );

    // The stored image matches a bit-by-bit assembly of the same elements.
    let raw: Vec<i64> = values
        .iter()
        .map(|value| match value {
            Value::Int(v) => *v,
            _ => panic!("sample values are ints"),
        })
        .collect();
    assert_eq!(
        words,
        oracle_words(bits, dims, &raw),
        "bit image for {bits} bits, dims {dims:?}"
    );

    // Every element unpacks to its original value, in row-major order.
    let unpacked = storage.to_packed_values().unwrap();
    assert_eq!(
        unpacked, values,
        "round trip for {bits} bits, dims {dims:?}"
    );
    assert_eq!(storage.len(), elements as usize);
}

#[test]
fn every_named_width_round_trips_across_straddle_regimes() {
    // Shapes chosen per regime: one word per row, a 2-word straddling element,
    // and a 3-word straddling element (odd K >= 35 at a 31-bit offset).
    for (bits, signed) in WIDTHS {
        round_trip(bits, signed, &[2, 8]);
        round_trip(bits, signed, &[1, 5]);
        round_trip(bits, signed, &[2, 3, 7]);
        // The K=63 col-1 element starts at bit 63: words 1..=3, a 3-word
        // straddle held in two slid 64-bit windows.
        round_trip(bits, signed, &[1, 2]);
    }
}

#[test]
fn negative_values_sign_extend_on_read() {
    for (bits, signed) in WIDTHS.iter().copied().filter(|(_, signed)| *signed) {
        let dims = [2_u64, 5];
        let mut storage = DenseStorage::packed_zeros(bits, signed, &dims).unwrap();
        let min = min_of(bits, signed);
        assert!(storage.set(0, &Value::Int(-1)));
        assert!(storage.set(1, &Value::Int(min)));
        assert!(storage.set(2, &Value::Int(min + 1)));
        assert_eq!(storage.get(0), Some(Value::Int(-1)));
        assert_eq!(storage.get(1), Some(Value::Int(min)));
        assert_eq!(storage.get(2), Some(Value::Int(min + 1)));
    }
}

#[test]
fn unsigned_reads_widen_to_nonnegative_int_carriers() {
    let dims = [1_u64, 4];
    let mut storage = DenseStorage::packed_zeros(6, false, &dims).unwrap();
    assert!(storage.set(3, &Value::UInt(63)));
    assert_eq!(storage.get(3), Some(Value::Int(63)));
    // An unsigned field also accepts a fitting signed carrier.
    assert!(storage.set(2, &Value::Int(42)));
    assert_eq!(storage.get(2), Some(Value::Int(42)));
}

#[test]
fn out_of_range_stores_are_rejected_without_side_effects() {
    let mut storage = DenseStorage::packed_zeros(4, false, &[1, 8]).unwrap();
    assert!(storage.set(0, &Value::Int(15)));
    // 2^K is out of range for [0, 2^K - 1].
    assert!(!storage.set(1, &Value::Int(16)));
    // Negative values never fit an unsigned field.
    assert!(!storage.set(1, &Value::Int(-1)));
    // Out-of-bounds index.
    assert!(!storage.set(8, &Value::Int(1)));
    // A rejected store changed nothing.
    assert_eq!(storage.get(0), Some(Value::Int(15)));
    assert_eq!(storage.get(1), Some(Value::Int(0)));

    let mut signed = DenseStorage::packed_zeros(7, true, &[1, 8]).unwrap();
    // 2^(K-1) and -2^(K-1) - 1 are out of range for [-64, 63].
    assert!(!signed.set(0, &Value::Int(64)));
    assert!(!signed.set(0, &Value::Int(-65)));
    assert!(
        !signed.set(0, &Value::UInt(1)),
        "signed fields take Int only"
    );
    assert!(!signed.set(0, &Value::Float(1.0)), "floats are refused");
    assert!(signed.set(1, &Value::Int(-64)));
    assert_eq!(signed.get(1), Some(Value::Int(-64)));

    let mut wide = DenseStorage::packed_zeros(63, false, &[1, 2]).unwrap();
    // 2^63 fits no u63 field ([0, 2^63 - 1]).
    assert!(!wide.set(0, &Value::UInt(1_u64 << 63)));
    assert!(wide.set(1, &Value::Int(max_of(63, false))));
    assert_eq!(wide.get(1), Some(Value::Int(max_of(63, false))));
}

#[test]
fn trailing_padding_bits_stay_zero_after_writes_and_exports() {
    // 5 x 6 = 30 bits: one word per row with 2 padding bits.
    let mut storage = DenseStorage::packed_zeros(6, false, &[2, 5]).unwrap();
    for index in 0..10 {
        assert!(storage.set(index, &Value::Int(63)));
    }
    for word in storage.to_words_b32().unwrap() {
        assert_eq!(*word, 0x3FFF_FFFF_u32, "only the low 30 bits are payload");
    }
    // 3 x 12 = 36 bits: two words per row with 28 padding bits in the second.
    let mut straddle = DenseStorage::packed_zeros(12, false, &[1, 3]).unwrap();
    for index in 0..3 {
        assert!(straddle.set(index, &Value::Int(4095)));
    }
    let words = straddle.to_words_b32().unwrap();
    assert_eq!(words.len(), 2);
    assert_eq!(words[0], u32::MAX);
    assert_eq!(words[1], 0xF, "the second word holds 4 payload bits only");

    // Byte exports carry the same zeroed padding on both byte orders.
    for big_endian in [false, true] {
        let bytes = straddle.to_bytes_le_be(big_endian).unwrap();
        assert_eq!(bytes.len(), 8);
        let rebuilt =
            DenseStorage::packed_from_bytes(12, false, &[1, 3], &bytes, big_endian).unwrap();
        assert_eq!(rebuilt.to_words_b32().unwrap(), words);
    }
}

#[test]
fn word_constructor_normalizes_dirty_padding() {
    // A device download (or a user `list<b32>`) may carry garbage in the
    // padding bits; the storage invariant is zero padding either way. One u6
    // row of 5 elements is a single word with 2 padding bits.
    let dirty = vec![0xFFFF_FFFF];
    let storage = DenseStorage::packed_from_words(6, false, &[1, 5], dirty).unwrap();
    assert_eq!(storage.to_words_b32().unwrap(), &[0x3FFF_FFFF_u32]);
    // Payload bits survive the normalization.
    assert_eq!(storage.get(0), Some(Value::Int(63)));

    // The word count itself is validated against `packed_tensor_word_count`.
    assert!(DenseStorage::packed_from_words(6, false, &[1, 5], Vec::new()).is_none());
    assert!(DenseStorage::packed_from_words(6, false, &[1, 5], vec![0; 2]).is_none());
}

#[test]
fn word_and_byte_codecs_round_trip_every_width() {
    for (bits, signed) in WIDTHS {
        let dims = [2_u64, 9];
        let elements = dims.iter().product::<u64>() as usize;
        let values = sample_values(bits, signed, elements);
        let storage = DenseStorage::packed_from_values(bits, signed, &dims, values).unwrap();
        let words = storage.to_words_b32().unwrap().to_vec();

        // `list<b32>` round trip (words as the runner's `b32` carrier).
        let from_words =
            DenseStorage::packed_from_words(bits, signed, &dims, words.clone()).unwrap();
        assert_eq!(from_words.to_words_b32().unwrap(), words);

        // `list<b8>` round trip on both byte orders; the length is exactly
        // four bytes per word.
        for big_endian in [false, true] {
            let bytes = storage.to_bytes_le_be(big_endian).unwrap();
            assert_eq!(bytes.len(), words.len() * 4);
            let rebuilt = DenseStorage::packed_from_bytes(bits, signed, &dims, &bytes, big_endian)
                .unwrap_or_else(|| panic!("byte decode {bits} bits be={big_endian}"));
            assert_eq!(rebuilt.to_words_b32().unwrap(), words);
            assert_eq!(
                rebuilt.to_packed_values().unwrap(),
                storage.to_packed_values().unwrap()
            );
        }

        // An empty word list never matches a nonempty shape.
        assert!(DenseStorage::packed_from_words(bits, signed, &dims, Vec::new()).is_none());
    }
}

#[test]
fn per_word_byte_order_is_selected_by_the_flag() {
    // One u4 row of [7, 5, 3, 1, 0xF, 0, 0, 0] packs to a known word.
    let values: Vec<Value> = [7, 5, 3, 1, 15, 0, 0, 0]
        .iter()
        .map(|v| Value::Int(*v))
        .collect();
    let packed = DenseStorage::packed_from_values(4, false, &[1, 8], values).unwrap();
    let word = packed.to_words_b32().unwrap()[0];
    let expected = 7 | 5 << 4 | 3 << 8 | 1 << 12 | 15 << 16;
    assert_eq!(word, expected);

    let le = packed.to_bytes_le_be(false).unwrap();
    assert_eq!(le, word.to_le_bytes().to_vec());
    let be = packed.to_bytes_le_be(true).unwrap();
    assert_eq!(be, word.to_be_bytes().to_vec());
}

#[test]
fn zero_extent_shapes_hold_zero_words() {
    for dims in [&[0_u64, 8][..], &[2, 0], &[0]] {
        let storage = DenseStorage::packed_zeros(6, false, dims).unwrap();
        assert_eq!(storage.len(), 0);
        assert!(storage.to_words_b32().unwrap().is_empty());
        assert_eq!(storage.get(0), None);
        assert!(storage.to_packed_values().unwrap().is_empty());
        assert_eq!(
            u64::try_from(storage.to_bytes_le_be(false).unwrap().len()).unwrap(),
            4 * radix_types::packed_tensor_word_count(dims, 6).unwrap()
        );
    }
    // Empty dims (rank zero) have no packed representation.
    assert!(DenseStorage::packed_zeros(6, false, &[]).is_none());
}

#[test]
fn constructions_reject_out_of_range_widths() {
    let dims = [1_u64, 8];
    for bits in [0_u8, 64, 65, 128] {
        assert!(
            DenseStorage::packed_zeros(bits, false, &dims).is_none(),
            "u{bits}"
        );
        assert!(
            DenseStorage::packed_zeros(bits, true, &dims).is_none(),
            "i{bits}"
        );
        assert!(TensorValue::packed_zeros(bits, false, &dims).is_none());
        assert!(decode_packed_tensor(vec![0; 64], bits, false, false, vec![1, 8]).is_err());
    }
    // Signed `i1` is not an admitted packed type.
    assert!(DenseStorage::packed_zeros(1, true, &dims).is_none());
    assert!(TensorValue::packed_zeros(1, true, &dims).is_none());
    assert!(decode_packed_tensor(vec![0; 64], 1, true, false, vec![1, 8]).is_err());

    // Every constructor uses the same width gate.
    assert!(DenseStorage::packed_from_words(0, false, &dims, Vec::new()).is_none());
    assert!(DenseStorage::packed_from_bytes(65, false, &dims, &[], false).is_none());
    assert!(DenseStorage::packed_from_values(128, false, &dims, vec![Value::Int(0); 8]).is_none());
    assert!(TensorValue::packed_from_words_b32(0, false, &dims, Vec::new()).is_none());
    assert!(TensorValue::packed_from_bytes(65, false, &dims, &[], false).is_none());
    assert!(TensorValue::packed_from_values(1, true, &dims, vec![Value::Int(0); 8]).is_none());

    // Admitted boundaries still construct and read back.
    for (bits, signed) in [(1_u8, false), (2, true), (63, false), (63, true)] {
        let storage = DenseStorage::packed_zeros(bits, signed, &dims).unwrap();
        assert_eq!(storage.to_packed_values().unwrap(), vec![Value::Int(0); 8]);
        assert!(TensorValue::packed_zeros(bits, signed, &dims).is_some());
    }
}

#[test]
fn element_list_constructor_validates_count_and_ranges() {
    let dims = [1_u64, 8];
    // Wrong element count.
    assert!(DenseStorage::packed_from_values(4, false, &dims, vec![Value::Int(1); 7]).is_none());
    // Any out-of-range element refuses the whole construction.
    let mixed: Vec<Value> = (0..8)
        .map(|index| Value::Int(if index == 4 { 16 } else { index }))
        .collect();
    assert!(DenseStorage::packed_from_values(4, false, &dims, mixed).is_none());
    // A correct list packs row-major with zeroed padding.
    let values: Vec<Value> = (0..8).map(|index| Value::Int(index)).collect();
    let storage = DenseStorage::packed_from_values(4, false, &dims, values.clone()).unwrap();
    assert_eq!(storage.to_packed_values().unwrap(), values);
}

#[test]
fn packed_cell_borrowed_word_image_is_little_endian() {
    let cell = DenseCell::new(
        DenseStorage::packed_from_words(6, false, &[2, 5], vec![0x1234_5678, 0x0abc_def0]).unwrap(),
    );
    let image = cell.with_packed_word_bytes_le(<[u8]>::to_vec);
    if cfg!(target_endian = "little") {
        assert_eq!(
            image,
            Some(vec![0x78, 0x56, 0x34, 0x12, 0xf0, 0xde, 0xbc, 0x0a])
        );
    } else {
        assert_eq!(image, None);
    }
    assert_eq!(
        DenseCell::new(DenseStorage::U32(vec![1])).with_packed_word_bytes_le(<[u8]>::to_vec),
        None
    );
}

#[test]
fn packed_cell_word_write_bytes_le_validates_and_normalizes() {
    let cell = DenseCell::new(DenseStorage::packed_zeros(6, false, &[2_u64, 5]).unwrap());
    assert!(cell.packed_write_word_bytes_le(0, &[0x78, 0x56, 0x34, 0x12, 0xff, 0xff, 0xff, 0xff]));
    assert_eq!(
        cell.with_words_b32(|words| words.to_vec()),
        Some(vec![0x1234_5678, 0x3fff_ffff])
    );
    assert!(!cell.packed_write_word_bytes_le(1, &[1, 2, 3]));
    assert!(!cell.packed_write_word_bytes_le(usize::MAX, &[1, 2, 3, 4]));
    assert_eq!(
        cell.with_words_b32(|words| words.to_vec()),
        Some(vec![0x1234_5678, 0x3fff_ffff])
    );
    let ordinary = DenseCell::new(DenseStorage::F32(vec![1.0]));
    assert!(!ordinary.packed_write_word_bytes_le(0, &[]));
}

#[test]
fn packed_word_write_bytes_le_validates_and_normalizes() {
    let mut storage = DenseStorage::packed_zeros(6, false, &[2_u64, 5]).unwrap();
    assert!(
        storage.packed_write_word_bytes_le(0, &[0x78, 0x56, 0x34, 0x12, 0xff, 0xff, 0xff, 0xff])
    );
    assert_eq!(storage.to_words_b32().unwrap(), &[0x1234_5678, 0x3fff_ffff]);
    let before = storage.to_words_b32().unwrap().to_vec();
    assert!(!storage.packed_write_word_bytes_le(0, &[1, 2, 3]));
    assert!(!storage.packed_write_word_bytes_le(2, &[1, 2, 3, 4]));
    assert!(!storage.packed_write_word_bytes_le(usize::MAX, &[1, 2, 3, 4]));
    assert_eq!(storage.to_words_b32().unwrap(), before);
    assert!(storage.packed_write_word_bytes_le(2, &[]));
    let mut scalar = DenseStorage::F32(vec![1.0]);
    assert!(!scalar.packed_write_word_bytes_le(0, &[]));
    assert_eq!(scalar.slice::<f32>(), Some(&[1.0][..]));
}

#[test]
fn packed_word_write_updates_partial_and_whole_ranges() {
    // Two same-shaped packed storages: A is the target, B the patch source.
    let dims = [2_u64, 3];
    let values = |offset: i64| {
        (0..6)
            .map(|index| Value::Int(offset + i64::try_from(index).unwrap()))
            .collect::<Vec<_>>()
    };
    let mut target = DenseStorage::packed_from_values(12, false, &dims, values(0)).unwrap();
    let patch = DenseStorage::packed_from_values(12, false, &dims, values(100)).unwrap();
    let patch_words = patch.to_words_b32().unwrap().to_vec();
    let before = target.to_words_b32().unwrap().to_vec();
    // 3 x 12 = 36 bits per row: 2 words per row, 4 words total.
    assert_eq!(patch_words.len(), 4);

    // A partial range replaces exactly the words it spans: B's row 1 lands
    // on A's row 1; A's row 0 keeps its word image.
    assert!(target.packed_write_words(2, &patch_words[2..4]));
    let words = target.to_words_b32().unwrap();
    assert_eq!(&words[..2], &before[..2]);
    assert_eq!(&words[2..], &patch_words[2..]);
    let mut expected = values(0);
    expected[3..6].clone_from_slice(&values(100)[3..6]);
    assert_eq!(target.to_packed_values().unwrap(), expected);

    // A whole-buffer write replaces every word and every element.
    assert!(target.packed_write_words(0, &patch_words));
    assert_eq!(target.to_words_b32().unwrap(), &patch_words);
    assert_eq!(target.to_packed_values().unwrap(), values(100));

    // An empty write is a valid no-op at the one-past-the-end offset.
    assert!(target.packed_write_words(patch_words.len(), &[]));
    assert_eq!(target.to_words_b32().unwrap(), &patch_words);
}

#[test]
fn packed_word_write_normalizes_dirty_row_padding() {
    // A dirty download sets both rows' 2 padding bits; normalization masks
    // them back to zero while keeping the all-ones payload.
    let mut storage = DenseStorage::packed_zeros(6, false, &[2_u64, 5]).unwrap();
    assert!(storage.packed_write_words(0, &[u32::MAX; 2]));
    assert_eq!(storage.to_words_b32().unwrap(), &[0x3FFF_FFFF_u32; 2]);
    assert_eq!(
        storage.to_packed_values().unwrap(),
        vec![Value::Int(63); 10]
    );

    // Only rows the range touches are re-masked: a dirty word confined to
    // row 1 leaves rows 0 and 2 exactly as they were.
    let dims = [3_u64, 5];
    let values: Vec<Value> = (0..15).map(|index| Value::Int(index)).collect();
    let mut storage = DenseStorage::packed_from_values(6, false, &dims, values).unwrap();
    let before = storage.to_words_b32().unwrap().to_vec();
    assert!(storage.packed_write_words(1, &[u32::MAX]));
    let words = storage.to_words_b32().unwrap();
    assert_eq!(words[0], before[0]);
    assert_eq!(words[1], 0x3FFF_FFFF_u32, "row 1's padding re-zeroed");
    assert_eq!(words[2], before[2]);

    // A range crossing a row boundary masks the first row's final word,
    // but preserves the untouched final word of the next row.
    let mut crossing = DenseStorage::packed_zeros(12, false, &[2_u64, 3]).unwrap();
    assert!(crossing.packed_write_words(1, &[u32::MAX, u32::MAX]));
    assert_eq!(crossing.to_words_b32().unwrap(), &[0, 0xF, u32::MAX, 0]);

    // A wide-padding row masks its trailing word down to the 4 payload bits.
    let mut straddle = DenseStorage::packed_zeros(12, false, &[1_u64, 3]).unwrap();
    assert!(straddle.packed_write_words(0, &[u32::MAX; 2]));
    assert_eq!(straddle.to_words_b32().unwrap(), &[u32::MAX, 0xF]);
    assert_eq!(
        straddle.to_packed_values().unwrap(),
        vec![Value::Int(4095); 3]
    );
}

#[test]
fn packed_word_write_rejections_change_nothing() {
    let values: Vec<Value> = (0..10).map(|index| Value::Int(index)).collect();
    let mut storage =
        DenseStorage::packed_from_values(6, false, &[2_u64, 5], values.clone()).unwrap();
    let before = storage.to_words_b32().unwrap().to_vec();

    // Wrong storage: scalar and deferred backings carry no word range.
    let mut scalars = DenseStorage::F32(vec![1.0; 4]);
    assert!(!scalars.packed_write_words(0, &[0]));
    assert_eq!(scalars.slice::<f32>(), Some(&[1.0; 4][..]));
    let mut fresh = DenseStorage::FreshZeros {
        kind: DenseKind::F32,
        len: 4,
    };
    assert!(!fresh.packed_write_words(0, &[0]));

    // Out-of-range ranges: past the end and across it; an overflowing
    // start; and an out-of-bounds empty range.
    assert!(!storage.packed_write_words(3, &[0]));
    assert!(!storage.packed_write_words(1, &[0, 0]));
    assert!(!storage.packed_write_words(usize::MAX, &[0]));
    assert!(!storage.packed_write_words(3, &[]));
    // Zero-extent packed storage accepts only an empty write at zero.
    let mut empty = DenseStorage::packed_zeros(6, false, &[2_u64, 0]).unwrap();
    assert!(!empty.packed_write_words(0, &[0]));
    assert!(empty.packed_write_words(0, &[]));

    // Direct construction can leave a nonempty buffer with zero-width rows.
    for (bits, inner_cols) in [(6, 0), (0, 5)] {
        let mut invalid = DenseStorage::PackedWords {
            bits,
            signed: false,
            inner_cols,
            words: vec![17, 23],
        };
        assert!(!invalid.packed_write_words(0, &[42]));
        assert_eq!(invalid.to_words_b32().unwrap(), &[17, 23]);
    }

    // Every rejected write left the packed image and its elements unchanged.
    assert_eq!(storage.to_words_b32().unwrap(), &before);
    assert_eq!(storage.to_packed_values().unwrap(), values);
}

#[test]
fn packed_facts_and_backing_accounting() {
    let storage = DenseStorage::packed_zeros(12, true, &[3, 5]).unwrap();
    let facts = storage.packed_facts().unwrap();
    assert_eq!((facts.bits, facts.signed, facts.inner_cols), (12, true, 5));
    // ceil(5 * 12 / 32) = ceil(60/32) = 2 words per inner row.
    assert_eq!(facts.row_words(), Some(2));
    assert_eq!(storage.backing_bytes(), 3 * 2 * 4);
    // Scalar/byte transport that assumes byte-aligned elements is refused.
    assert!(storage.slice::<u32>().is_none());
    assert!(storage.with_le_bytes(0..1, |_| ()).is_none());
}

#[test]
fn packed_float_words_roundtrip_straddles_and_padding() {
    use radix_types::FloatFormat;

    // 4-bit FP4 (float[2, 1]): 8 elements fit in 1 word; 2x5 has 20 bits per row (12 zero padding bits).
    let fp4 = FloatFormat::new(true, 2, 1).unwrap();
    let fp4_vals = vec![
        Value::Float(0.0),
        Value::Float(0.5),
        Value::Float(1.0),
        Value::Float(1.5),
        Value::Float(-1.5),
        Value::Float(-1.0),
        Value::Float(-0.5),
        Value::Float(-0.0),
        Value::Float(1.0),
        Value::Float(1.5),
    ];
    let mut storage =
        DenseStorage::packed_float_from_values(fp4, &[2, 5], fp4_vals.clone()).unwrap();
    assert_eq!(storage.len(), 10);
    assert_eq!(storage.to_words_b32().unwrap().len(), 2);
    for (idx, expected) in fp4_vals.iter().enumerate() {
        let got = storage.get(idx).unwrap();
        let (Value::Float(a), Value::Float(b)) = (got, expected) else {
            panic!("expected float");
        };
        assert_eq!(a.to_bits(), b.to_bits(), "fp4 idx {idx}");
    }
    // Mutating element 4 updates only its 4-bit lane.
    assert!(storage.set(4, &Value::Float(1.0)));
    assert_eq!(storage.get(4), Some(Value::Float(1.0)));
    assert_eq!(storage.get(3), Some(Value::Float(1.5)));
    assert_eq!(storage.get(5), Some(Value::Float(-1.0)));

    // 6-bit float[3, 2]: cross-word straddle at col 5 (bits 30..36 across words 0 and 1).
    let fp6 = FloatFormat::new(true, 3, 2).unwrap();
    let fp6_vals: Vec<Value> = [0.0, 0.25, 0.5, 1.0, 1.5, 2.5, -3.5, 7.0]
        .into_iter()
        .map(Value::Float)
        .collect();
    let storage6 = DenseStorage::packed_float_from_values(fp6, &[1, 8], fp6_vals.clone()).unwrap();
    assert_eq!(storage6.to_words_b32().unwrap().len(), 2);
    // Trailing 16 padding bits of word 1 must be zero (8 * 6 = 48 bits -> 16 bits used in word 1).
    assert_eq!(storage6.to_words_b32().unwrap()[1] >> 16, 0);
    for (idx, expected) in fp6_vals.iter().enumerate() {
        assert_eq!(storage6.get(idx), Some(expected.clone()), "fp6 idx {idx}");
    }

    // 8-bit OCP UE8M0 (float[0, 8, 0]): exact byte packing, 4 elements per 32-bit word.
    let ue8m0 = FloatFormat::new(false, 8, 0).unwrap();
    let ue8m0_vals = vec![
        Value::Float(0.5),
        Value::Float(1.0),
        Value::Float(2.0),
        Value::Float(4.0),
    ];
    let storage8 = DenseStorage::packed_float_from_values(ue8m0, &[4], ue8m0_vals.clone()).unwrap();
    assert_eq!(
        storage8.to_words_b32().unwrap(),
        &[0x7E_u32 | (0x7F << 8) | (0x80 << 16) | (0x81 << 24)]
    );
    for (idx, expected) in ue8m0_vals.iter().enumerate() {
        assert_eq!(storage8.get(idx), Some(expected.clone()), "ue8m0 idx {idx}");
    }
}

#[test]
fn packed_type_detection_matches_layout_for_aliases_and_wrappers() {
    use radix_types::{BitsWidth, DefId, NumericWidth, Primitive, Type, TypeTable};
    let mut types = TypeTable::new();
    let int = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let alias = types.intern(Type::Alias(DefId(321), int));
    let bits = types.intern(Type::Bits(BitsWidth::Width(33)));
    let wrapper = types.intern(Type::SaturatingWord(NumericWidth::UnsignedBits(6)));
    assert_eq!(super::packed_int_of_type(&types, alias), Some((6, false)));
    assert_eq!(super::packed_int_of_type(&types, bits), Some((33, false)));
    assert_eq!(super::packed_int_of_type(&types, wrapper), None);
}
