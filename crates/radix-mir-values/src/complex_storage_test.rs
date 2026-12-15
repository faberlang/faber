//! Packed `[re, im]` complex storage: ruled layout, round trips, and refusals.

use super::{DenseStorage, Value};
use crate::complex_abi::{ComplexAbiLayout, decode_packed, encode_packed};
use radix_types::FloatFormat;

fn complex(re: f64, im: f64) -> Value {
    Value::Complex(re, im)
}

#[test]
fn complex_storage_append_preserves_packed_image_and_rejects_bad_values() {
    let mut storage = DenseStorage::complex_from_values(FloatFormat::F32, vec![]).unwrap();
    assert!(storage.complex_push(&complex(1.0, -2.0)));
    assert!(storage.complex_push(&complex(3.5, 4.0)));
    assert_eq!(storage.len(), 2);
    assert_eq!(
        storage.complex_bytes().unwrap(),
        &[0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 96, 64, 0, 0, 128, 64]
    );
    assert!(!storage.complex_push(&Value::Int(9)));
    assert_eq!(storage.len(), 2);
    assert_eq!(storage.get(1), Some(complex(3.5, 4.0)));
    let mut other = DenseStorage::zeros(super::DenseKind::F32, 0);
    assert!(!other.complex_push(&complex(1.0, 2.0)));
    assert_eq!(other.len(), 0);

    let mut narrow = DenseStorage::complex_from_values(FloatFormat::F16, vec![]).unwrap();
    for _ in 0..3 {
        assert!(narrow.complex_push(&complex(1.0, -2.0)));
    }
    assert_eq!(
        narrow.complex_bytes().unwrap(),
        &[0, 60, 0, 192, 0, 60, 0, 192, 0, 60, 0, 192]
    );
    assert_eq!(narrow.get(2), Some(complex(1.0, -2.0)));
    assert_eq!((narrow.complex_bytes().unwrap().as_ptr() as usize) % 8, 0);
}

#[test]
fn complex_storage_is_contiguous_real_then_imaginary() {
    let storage = DenseStorage::complex_from_values(
        FloatFormat::F32,
        vec![complex(1.0, 2.0), complex(-3.5, 4.25)],
    )
    .expect("f32 carrier");
    assert_eq!(storage.len(), 2);
    let layout = storage.complex_layout().expect("packed complex layout");
    assert_eq!(layout.size(), 8);
    assert_eq!(storage.complex_bytes().map(<[u8]>::len), Some(16));

    // Each element is the real component then the imaginary component, rounded to f32.
    let mut expected = Vec::new();
    for (re, im) in [(1.0, 2.0), (-3.5, 4.25)] {
        encode_packed(re, im, layout, false, &mut expected).expect("encode");
    }
    assert_eq!(storage.complex_bytes(), Some(expected.as_slice()));
    assert_eq!(storage.get(0), Some(complex(1.0, 2.0)));
    assert_eq!(storage.get(1), Some(complex(-3.5, 4.25)));
    assert_eq!(storage.get(2), None);
}

#[test]
fn complex_storage_round_trips_every_admitted_width() {
    for (format, width) in [
        (FloatFormat::F16, 2),
        (FloatFormat::BF16, 2),
        (FloatFormat::F32, 4),
        (FloatFormat::F64, 8),
    ] {
        let mut storage =
            DenseStorage::complex_from_values(format, vec![complex(1.5, -2.25), complex(0.0, 3.0)])
                .expect("component carrier");
        assert_eq!(storage.len(), 2, "{format:?}");
        assert_eq!(
            storage.complex_bytes().map(<[u8]>::len),
            Some(2 * 2 * width),
            "{format:?}"
        );
        let layout = storage.complex_layout().expect("layout");
        // Component writes replace the whole `[re, im]` pair and keep the stride.
        assert!(storage.set(1, &complex(-7.0, 8.5)), "{format:?}");
        let pair = decode_packed(
            &storage.complex_bytes().expect("bytes")[layout.size()..2 * layout.size()],
            layout,
            false,
        )
        .expect("decode");
        assert_eq!(
            pair.0.to_bits(),
            format.decode_to_f64(format.encode_f64(-7.0)).to_bits()
        );
        assert_eq!(
            pair.1.to_bits(),
            format.decode_to_f64(format.encode_f64(8.5)).to_bits()
        );
        assert_eq!(
            storage.get(0),
            Some(complex(
                format.decode_to_f64(format.encode_f64(1.5)),
                format.decode_to_f64(format.encode_f64(-2.25))
            )),
            "{format:?}"
        );
    }
}

#[test]
fn complex_storage_exposes_native_little_endian_bytes_and_bulk_writes() {
    let mut storage = DenseStorage::complex_from_values(
        FloatFormat::F64,
        vec![complex(1.0, 2.0), complex(3.0, 4.0)],
    )
    .expect("f64 carrier");
    assert_eq!(
        storage.with_byte_slice(0..1, <[u8]>::to_vec),
        Some({
            let mut bytes = Vec::new();
            encode_packed(
                1.0,
                2.0,
                ComplexAbiLayout::new(FloatFormat::F64).expect("layout"),
                false,
                &mut bytes,
            )
            .expect("encode");
            bytes
        })
    );
    assert_eq!(storage.with_byte_slice(0..3, <[u8]>::to_vec), None);

    let mut replacement = Vec::new();
    let layout = ComplexAbiLayout::new(FloatFormat::F64).expect("layout");
    encode_packed(9.0, -9.0, layout, false, &mut replacement).expect("encode");
    assert!(storage.write_le_bytes(0..1, &replacement));
    assert_eq!(storage.get(0), Some(complex(9.0, -9.0)));
    // A partial pair is refused without changing the stored element.
    assert!(!storage.write_le_bytes(0..1, &replacement[..8]));
    assert_eq!(storage.get(0), Some(complex(9.0, -9.0)));
}

#[test]
fn complex_storage_refuses_unsupported_values_and_formats() {
    assert_eq!(
        DenseStorage::complex_from_values(FloatFormat::F32, vec![Value::Float(1.0)]),
        None
    );
    // `float[4, 7]` is 12 bits wide: no contiguous component boundary.
    let narrow = FloatFormat::new(true, 4, 7).expect("valid format");
    assert_eq!(
        DenseStorage::complex_from_values(narrow, vec![complex(1.0, 2.0)]),
        None
    );
    // Empty storage still carries the layout.
    let empty = DenseStorage::complex_from_values(FloatFormat::F32, Vec::new()).expect("carrier");
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.complex_layout().map(ComplexAbiLayout::size), Some(8));
}

#[test]
fn complex_storage_is_not_a_scalar_kind() {
    let storage = DenseStorage::complex_from_values(FloatFormat::F32, vec![complex(1.0, 2.0)])
        .expect("carrier");
    assert_eq!(storage.kind(), None);
    assert_eq!(storage.with_le_bytes(0..1, |bytes| bytes.len()), Some(8));
    assert_eq!(storage.backing_bytes(), 8);
}

#[test]
fn complex_storage_allocation_is_aligned_for_every_admitted_component() {
    for format in [
        FloatFormat::F16,
        FloatFormat::BF16,
        FloatFormat::F32,
        FloatFormat::F64,
    ] {
        let storage = DenseStorage::complex_from_values(format, vec![complex(1.0, 2.0)])
            .expect("component carrier");
        let layout = storage.complex_layout().expect("layout");
        let pointer = storage.complex_bytes().expect("bytes").as_ptr() as usize;
        assert_eq!(
            pointer % layout.alignment(),
            0,
            "{format:?}: {pointer} is not {}-aligned",
            layout.alignment()
        );
    }
}

#[test]
fn complex_list_cell_roundtrip_and_refusals() {
    use super::ComplexListCell;
    for format in [
        FloatFormat::F16,
        FloatFormat::BF16,
        FloatFormat::F32,
        FloatFormat::F64,
    ] {
        let mut cell = ComplexListCell::from_values(format, vec![complex(1.0, -2.0)]).unwrap();
        assert_eq!(cell.get(0), Some(complex(1.0, -2.0)));
        assert!(cell.push(&complex(3.0, 4.0)));
        assert!(cell.set(1, &complex(-1.0, 2.0)));
        assert!(!cell.set(2, &complex(0.0, 0.0)));
        assert!(!cell.push(&Value::Int(0)));
        assert_eq!(cell.len(), 2);
        assert_eq!(
            cell.bytes().unwrap().as_ptr() as usize % cell.layout().unwrap().alignment(),
            0
        );
        let copy = ComplexListCell::from_le_bytes(format, cell.bytes().unwrap()).unwrap();
        assert_eq!(copy.bytes().unwrap(), cell.bytes().unwrap());
        assert_eq!(copy.get(1), Some(complex(-1.0, 2.0)));
        assert!(ComplexListCell::from_le_bytes(format, &cell.bytes().unwrap()[1..]).is_none());
    }
    let cell = ComplexListCell::from_values(FloatFormat::F32, vec![complex(1.0, -2.0)]).unwrap();
    assert_eq!(cell.bytes().unwrap(), &[0, 0, 128, 63, 0, 0, 0, 192]);
    let unsupported = FloatFormat::new(true, 4, 7).unwrap();
    assert!(ComplexListCell::from_values(unsupported, vec![]).is_none());
    assert!(ComplexListCell::from_le_bytes(unsupported, &[]).is_none());
}

#[test]
fn complex_list_value_display_equality_and_copy() {
    use crate::value::{FieldOrder, StructFieldOrder, values_equal};
    use radix_lexer::{Interner, Span};
    use std::{cell::RefCell, rc::Rc};

    let cell = super::ComplexListCell::from_values(
        FloatFormat::F32,
        vec![complex(1.0, 2.0), complex(-3.0, 4.0)],
    )
    .unwrap();
    let value = Value::ComplexList(Rc::new(RefCell::new(cell)));
    let boxed = Value::Array(Rc::new(RefCell::new(vec![
        complex(1.0, 2.0),
        complex(-3.0, 4.0),
    ])));
    let order = StructFieldOrder::default();
    assert_eq!(
        value
            .display(
                &Interner::new(),
                FieldOrder::new(&order, &order),
                Span::default()
            )
            .unwrap(),
        "[1.0 + 2.0i, -3.0 + 4.0i]"
    );
    assert!(values_equal(&value, &boxed));
    let copy = value.deep_copy();
    assert!(!value.shares_storage(&copy));
    assert!(values_equal(&value, &copy));
    let Value::ComplexList(cell) = &copy else {
        panic!("packed copy")
    };
    assert!(cell.borrow_mut().set(0, &complex(8.0, 9.0)));
    assert!(!values_equal(&value, &copy));
    assert!(value.shares_storage(&value.clone()));
}

#[test]
fn complex_list_cell_ops_preserve_packed_bytes() {
    use super::ComplexListCell;

    let mut cell = ComplexListCell::from_values(
        FloatFormat::F32,
        vec![
            complex(1.0, 2.0),
            complex(3.0, -4.0),
            complex(-5.0, 6.0),
            complex(7.0, 8.0),
        ],
    )
    .unwrap();
    assert_eq!(cell.format(), Some(FloatFormat::F32));
    assert_eq!(cell.first(), Some(complex(1.0, 2.0)));
    assert_eq!(cell.last(), Some(complex(7.0, 8.0)));

    let sliced = cell.slice(1, 3).unwrap();
    assert_eq!(
        sliced.to_values(),
        vec![complex(3.0, -4.0), complex(-5.0, 6.0)]
    );
    assert_eq!(sliced.bytes().unwrap(), &cell.bytes().unwrap()[8..24]);
    assert!(cell.slice(3, 1).is_none());
    assert!(cell.slice(0, 5).is_none());

    let stepped = cell.slice_stepped(0, 4, 2).unwrap();
    assert_eq!(
        stepped.to_values(),
        vec![complex(1.0, 2.0), complex(-5.0, 6.0)]
    );
    assert!(cell.slice_stepped(0, 4, 0).is_none());

    let permuted = cell.permute(&[2, 0, 3, 1]).unwrap();
    assert_eq!(
        permuted.to_values(),
        vec![
            complex(-5.0, 6.0),
            complex(1.0, 2.0),
            complex(7.0, 8.0),
            complex(3.0, -4.0),
        ]
    );
    assert!(cell.permute(&[4]).is_none());

    let storage = cell.to_dense_storage();
    assert_eq!(storage.complex_bytes().unwrap(), cell.bytes().unwrap());

    cell.reverse_in_place();
    assert_eq!(
        cell.to_values(),
        vec![
            complex(7.0, 8.0),
            complex(-5.0, 6.0),
            complex(3.0, -4.0),
            complex(1.0, 2.0),
        ]
    );

    assert_eq!(cell.remove_first(), Some(complex(7.0, 8.0)));
    assert_eq!(cell.pop(), Some(complex(1.0, 2.0)));
    assert_eq!(
        cell.to_values(),
        vec![complex(-5.0, 6.0), complex(3.0, -4.0)]
    );
    assert_eq!(cell.pop(), Some(complex(3.0, -4.0)));
    assert_eq!(cell.remove_first(), Some(complex(-5.0, 6.0)));
    assert!(cell.is_empty());
    assert_eq!(cell.first(), None);
    assert_eq!(cell.last(), None);
    assert_eq!(cell.pop(), None);
    assert_eq!(cell.remove_first(), None);
}
