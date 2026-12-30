//! Unit tests for the standalone `runtime/clif` packed-bytes tensor entry points.

use super::*;
use crate::packed_byte_list::packed_new_from;
use crate::tensor::{
    __faber_clif_v1_packed_tensor_flatten, __faber_clif_v1_packed_tensor_to_bytes,
    __faber_clif_v1_packed_tensor_to_words, __faber_clif_v1_tensor_from_bytes,
    __faber_clif_v1_tensor_get, __faber_clif_v1_tensor_length,
};
use crate::{TAG_BITS, TAG_INT, list_new_from, list_ref, test_arena_ptr};

const TAG_B8: i32 = TAG_BITS;
const TAG_B32: i32 = TAG_BITS + 2;

const KIND_F32: i64 = 0;
const KIND_U32: i64 = 5;
const KIND_I8: i64 = 10;
const KIND_I16: i64 = 11;
const KIND_U16: i64 = 12;

fn shape_list(arena: *const Arena, dims: &[i64]) -> *mut List {
    let cells: Vec<(i32, i64)> = dims.iter().map(|&d| (TAG_INT, d)).collect();
    list_new_from(arena, &cells)
}

fn byte_cell_list(arena: *const Arena, bytes: &[u8]) -> *mut List {
    let cells: Vec<(i32, i64)> = bytes.iter().map(|&b| (TAG_B8, i64::from(b))).collect();
    list_new_from(arena, &cells)
}

fn list_cells(list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: callers only pass live list handles allocated in the test arena.
    unsafe { list_ref(list) }.items.as_slice().to_vec()
}

fn pack_rows_3bit(values: &[i64]) -> Vec<u32> {
    let raw = |value: i64| (value & 7) as u32;
    let mut words = Vec::with_capacity(4);
    for row in 0..2 {
        let mut first = 0u32;
        for col in 0..10 {
            first |= raw(values[row * 11 + col]) << (3 * col);
        }
        // Element 10 spans the 32-bit boundary: low 2 bits in word 0, high bit in word 1.
        first |= (raw(values[row * 11 + 10]) & 0b011) << 30;
        words.push(first);
        words.push(raw(values[row * 11 + 10]) >> 2);
    }
    words
}

fn encode_words(words: &[u32], big_endian: bool) -> Vec<u8> {
    words
        .iter()
        .flat_map(|word| {
            if big_endian {
                word.to_be_bytes()
            } else {
                word.to_le_bytes()
            }
        })
        .collect()
}

/// Decodes `u32` and `f32` images in both byte orders (plus empty shapes)
/// through `__faber_clif_v1_tensor_from_packed_bytes`.
#[test]
fn tensor_from_packed_bytes_decodes_u32_and_f32_le_and_be() {
    let arena = test_arena_ptr();

    // Empty tensor decodes from an empty packed byte list.
    // SAFETY: live arena, packed byte list, and shape list for the call.
    let empty = unsafe {
        __faber_clif_v1_tensor_from_packed_bytes(
            arena,
            packed_new_from(arena, &[]),
            shape_list(arena, &[0, 4]),
            KIND_U32,
            0,
        )
    };
    assert_ne!(empty, 0);
    // SAFETY: live arena and registered tensor handle.
    assert_eq!(unsafe { __faber_clif_v1_tensor_length(arena, empty) }, 0);

    // U32 LE & BE with nontrivial bit patterns including the high bit.
    let u32_vals: [u32; 4] = [0x0102_0304, 0xdead_beef, 0x8000_0001, u32::MAX];
    let u32_le: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u32_be: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    for (image, flags) in [(u32_le, 0), (u32_be, 1)] {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, &image),
                shape_list(arena, &[2, 2]),
                KIND_U32,
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (idx, &expected) in u32_vals.iter().enumerate() {
            let row = (idx / 2) as i64;
            let col = (idx % 2) as i64;
            // SAFETY: live arena and registered handle with valid coordinates.
            let got = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[row, col]))
            };
            assert_eq!(got as u32, expected, "u32 flags={flags} idx={idx}");
        }
    }

    // F32 LE & BE preserving sign of zero, normal values, and subnormal bit patterns.
    let f32_vals: [f32; 4] = [-0.0, 1.5, -42.25, f32::from_bits(0x0000_0001)];
    let f32_le: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_be: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    for (image, flags) in [(f32_le, 0), (f32_be, 1)] {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, &image),
                shape_list(arena, &[4]),
                KIND_F32,
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (idx, &expected) in f32_vals.iter().enumerate() {
            // SAFETY: live arena and registered handle with valid coordinates.
            let got_bits = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[idx as i64]))
            };
            let got_f32 = f64::from_bits(got_bits as u64) as f32;
            assert_eq!(
                got_f32.to_bits(),
                expected.to_bits(),
                "f32 flags={flags} idx={idx}"
            );
        }
    }
}

/// Narrow integer kinds `i8` (10), `i16` (11), and `u16` (12) widen to `i64`
/// cells with sign extension for signed kinds and zero extension for `u16`.
#[test]
fn tensor_from_packed_bytes_widens_i8_i16_and_u16() {
    let arena = test_arena_ptr();

    let i8_vals: [i8; 4] = [i8::MIN, -1, 0, i8::MAX];
    let i8_bytes: Vec<u8> = i8_vals.iter().map(|v| v.to_ne_bytes()[0]).collect();
    for flags in [0, 1] {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, &i8_bytes),
                shape_list(arena, &[4]),
                KIND_I8,
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (idx, &expected) in i8_vals.iter().enumerate() {
            // SAFETY: live arena and registered handle with valid coordinates.
            let got = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[idx as i64]))
            };
            assert_eq!(got, i64::from(expected), "i8 flags={flags} idx={idx}");
        }
    }

    let i16_vals: [i16; 5] = [i16::MIN, -258, 0, 0x1234, i16::MAX];
    let i16_le: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i16_be: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    for (image, flags) in [(i16_le, 0), (i16_be, 1)] {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, &image),
                shape_list(arena, &[5]),
                KIND_I16,
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (idx, &expected) in i16_vals.iter().enumerate() {
            // SAFETY: live arena and registered handle with valid coordinates.
            let got = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[idx as i64]))
            };
            assert_eq!(got, i64::from(expected), "i16 flags={flags} idx={idx}");
        }
    }

    let u16_vals: [u16; 5] = [0, 1, 0x0102, 0x8000, u16::MAX];
    let u16_le: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u16_be: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    for (image, flags) in [(u16_le, 0), (u16_be, 1)] {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, &image),
                shape_list(arena, &[5]),
                KIND_U16,
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (idx, &expected) in u16_vals.iter().enumerate() {
            // SAFETY: live arena and registered handle with valid coordinates.
            let got = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[idx as i64]))
            };
            assert_eq!(got, i64::from(expected), "u16 flags={flags} idx={idx}");
        }
    }
}

/// `__faber_clif_v1_tensor_from_packed_bytes` enforces exact byte-length
/// equality (`count * encoded_element_width == image.len()`), matching
/// `__faber_clif_v1_byte_list_tensor` and `__faber_clif_v1_byte_view_tensor`.
///
/// By contrast, the sibling polymorphic-list entry
/// `__faber_clif_v1_tensor_from_bytes` delegates directly to
/// `tensor_from_image`, which only checks `count > image_len / width` and
/// therefore tolerates trailing bytes. Both sides of that difference are
/// asserted here.
#[test]
fn tensor_from_packed_bytes_requires_exact_length_unlike_from_bytes() {
    let arena = test_arena_ptr();
    let f32_bytes = [0u8; 16];
    let mut f32_long = f32_bytes.to_vec();
    f32_long.push(0xaa);

    let cases: [(&[i64], i64, &[u8], &str); 7] = [
        (&[4], KIND_F32, &f32_bytes[..15], "f32 short"),
        (&[4], KIND_F32, &f32_long, "f32 trailing byte"),
        (&[4], KIND_I8, &[1, 2, 3], "i8 short"),
        (&[4], KIND_I8, &[1, 2, 3, 4, 5], "i8 trailing byte"),
        (&[3], KIND_I16, &[0; 5], "i16 short"),
        (&[3], KIND_U16, &[0; 7], "u16 trailing byte"),
        (&[0, 4], KIND_U32, &[0xaa], "empty shape non-empty bytes"),
    ];
    for (shape, kind, image, label) in cases {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, image),
                shape_list(arena, shape),
                kind,
                0,
            )
        };
        assert_eq!(handle, 0, "expected length rejection for {label}");
    }

    // Sibling `__faber_clif_v1_tensor_from_bytes` checks `count > image_len / width`,
    // so the same over-long 17-byte f32 image returns a non-zero handle there.
    // SAFETY: live arena, byte list, and shape list for the call.
    let from_bytes_long = unsafe {
        __faber_clif_v1_tensor_from_bytes(
            arena,
            byte_cell_list(arena, &f32_long),
            shape_list(arena, &[4]),
            KIND_F32,
            0,
        )
    };
    assert_ne!(
        from_bytes_long, 0,
        "sibling __faber_clif_v1_tensor_from_bytes intentionally tolerates trailing bytes"
    );
}

/// Decodes row-padded packed integer tensors through
/// `__faber_clif_v1_packed_tensor_from_packed_bytes`, verifying padding
/// zeroing, per-word endianness (LE and BE), empty shapes, and exact byte
/// length enforcement.
#[test]
fn packed_tensor_from_packed_bytes_zeroes_padding_decodes_endian_and_checks_length() {
    let arena = test_arena_ptr();

    // Zero-extent shape accepts the empty byte list and yields no words.
    // SAFETY: live arena, packed byte list, and shape list for the call.
    let empty = unsafe {
        __faber_clif_v1_packed_tensor_from_packed_bytes(
            arena,
            packed_new_from(arena, &[]),
            shape_list(arena, &[0]),
            3,
            1,
            0,
        )
    };
    assert_ne!(empty, 0);
    // SAFETY: live arena and registered packed handle.
    assert!(list_cells(unsafe { __faber_clif_v1_packed_tensor_to_words(arena, empty) }).is_empty());

    // Shape [2, 11], width 3, signed: 33 bits per row -> 2 words/row with 31 trailing
    // padding bits in word 1 of each row.
    let values: Vec<i64> = (0..22).map(|index| (index % 8) as i64 - 4).collect();
    let expected_cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    let clean_words = pack_rows_3bit(&values);
    let clean_word_cells: Vec<(i32, i64)> = clean_words
        .iter()
        .map(|&w| (TAG_B32, i64::from(w)))
        .collect();
    let mut dirty_words = clean_words.clone();
    dirty_words[1] |= 0xFFFF_FFFE;
    dirty_words[3] |= 0xFFFF_FFFE;

    for big_endian in [0, 1] {
        let is_be = big_endian != 0;
        let dirty_bytes = encode_words(&dirty_words, is_be);
        let clean_bytes: Vec<(i32, i64)> = encode_words(&clean_words, is_be)
            .into_iter()
            .map(|b| (TAG_B8, i64::from(b)))
            .collect();
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_packed_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, &dirty_bytes),
                shape_list(arena, &[2, 11]),
                3,
                1,
                big_endian,
            )
        };
        assert_ne!(handle, 0, "big_endian={big_endian}");
        // SAFETY: live arena and registered packed handle.
        unsafe {
            assert_eq!(
                list_cells(__faber_clif_v1_packed_tensor_to_words(arena, handle)),
                clean_word_cells,
                "trailing row padding bits must be zeroed (big_endian={big_endian})"
            );
            assert_eq!(
                list_cells(__faber_clif_v1_packed_tensor_to_bytes(
                    arena, handle, big_endian
                )),
                clean_bytes,
                "exported bytes must reflect zeroed padding and word order (big_endian={big_endian})"
            );
            assert_eq!(
                list_cells(__faber_clif_v1_packed_tensor_flatten(
                    arena, handle, TAG_INT
                )),
                expected_cells,
                "flattened signed values must match (big_endian={big_endian})"
            );
        }
    }

    // Wrong endian hint decodes different logical values (endianness is per word).
    let be_bytes = encode_words(&clean_words, true);
    // SAFETY: live arena, packed byte list, and shape list for the call.
    let swapped = unsafe {
        __faber_clif_v1_packed_tensor_from_packed_bytes(
            arena,
            packed_new_from(arena, &be_bytes),
            shape_list(arena, &[2, 11]),
            3,
            1,
            0,
        )
    };
    assert_ne!(swapped, 0);
    // SAFETY: live arena and registered packed handle.
    assert_ne!(
        list_cells(unsafe { __faber_clif_v1_packed_tensor_flatten(arena, swapped, TAG_INT) }),
        expected_cells
    );

    // Unsigned packed layout: shape [1, 3], width 5 -> 15 used bits, 17 padding bits zeroed in BE.
    let unsigned_word = 0b00011_00010_00001_u32;
    let dirty_unsigned_be = encode_words(&[unsigned_word | 0xFFFF_8000], true);
    // SAFETY: live arena, packed byte list, and shape list for the call.
    let unsigned = unsafe {
        __faber_clif_v1_packed_tensor_from_packed_bytes(
            arena,
            packed_new_from(arena, &dirty_unsigned_be),
            shape_list(arena, &[1, 3]),
            5,
            0,
            1,
        )
    };
    assert_ne!(unsigned, 0);
    // SAFETY: live arena and registered packed handle.
    assert_eq!(
        list_cells(unsafe { __faber_clif_v1_packed_tensor_to_words(arena, unsigned) }),
        vec![(TAG_B32, i64::from(unsigned_word))]
    );

    // Exact length `4 * word_count` is required: short, over-long, and non-multiple-of-4 return 0.
    let expected_len = clean_words.len() * 4;
    let mut over_one = be_bytes.clone();
    over_one.push(0xaa);
    let mut over_word = be_bytes.clone();
    over_word.extend_from_slice(&[0; 4]);
    let mismatches: [(&[i64], &[u8], &str); 5] = [
        (&[2, 11], &be_bytes[..expected_len - 1], "short by 1 byte"),
        (&[2, 11], &be_bytes[..expected_len - 4], "short by 1 word"),
        (&[2, 11], &over_one, "over-long by 1 byte"),
        (&[2, 11], &over_word, "over-long by 1 word"),
        (&[0], &[0; 4], "zero-extent shape with 4 bytes"),
    ];
    for (shape, image, label) in mismatches {
        // SAFETY: live arena, packed byte list, and shape list for the call.
        let handle = unsafe {
            __faber_clif_v1_packed_tensor_from_packed_bytes(
                arena,
                packed_new_from(arena, image),
                shape_list(arena, shape),
                3,
                1,
                1,
            )
        };
        assert_eq!(handle, 0, "expected length rejection for {label}");
    }
}
