//! Upload-representation guards for `encode_upload`.

use super::*;

fn scalar(scalar: ScalarKind) -> ElementKind {
    ElementKind {
        scalar,
        lanes: None,
    }
}

#[test]
fn equal_width_float_backing_does_not_upload_as_i32() {
    let data = DenseCell::new(DenseStorage::F32(vec![1.0]));
    assert!(encode_upload(scalar(ScalarKind::I32), &data, Span::default()).is_err());
}

#[test]
fn negative_i64_does_not_upload_as_u64() {
    let data = DenseCell::new(DenseStorage::I64(vec![-1]));
    assert!(encode_upload(scalar(ScalarKind::U64), &data, Span::default()).is_err());
}

#[test]
fn scalar_f64_backing_does_not_upload_as_f32x2() {
    let data = DenseCell::new(DenseStorage::F64(vec![1.0]));
    let vector = ElementKind {
        scalar: ScalarKind::F32,
        lanes: Some(2),
    };
    assert!(encode_upload(vector, &data, Span::default()).is_err());
}

#[test]
fn packed_words_upload_raw_and_refuse_mismatched_kind() {
    let data = DenseCell::new(DenseStorage::packed_zeros(6, false, &[2, 5]).unwrap());
    let kind = scalar(ScalarKind::PackedWord {
        bits: 6,
        signed: false,
    });
    let (bytes, _, _) = encode_upload(kind, &data, Span::default()).expect("packed upload");
    assert_eq!(bytes, data.to_bytes_le_be(false).unwrap());
    assert_eq!(
        bytes.len(),
        4 * radix_types::packed_tensor_word_count(&[2, 5], 6).unwrap() as usize
    );
    assert!(
        encode_upload(
            scalar(ScalarKind::PackedWord {
                bits: 7,
                signed: false,
            }),
            &data,
            Span::default(),
        )
        .is_err()
    );
}

#[test]
fn packed_words_upload_stages_row_padded_word_bytes_as_typed() {
    // Two 6-bit rows of five elements: two words (eight bytes), while ten
    // logical elements would reserve forty. Distinct nonzero words make a
    // wrong length or a per-element encoding visible in the staged bytes.
    let words = vec![0x1234_5678, 0x0abc_def0];
    let data =
        DenseCell::new(DenseStorage::packed_from_words(6, false, &[2, 5], words.clone()).unwrap());
    let kind = scalar(ScalarKind::PackedWord {
        bits: 6,
        signed: false,
    });
    let expected = vec![0x78, 0x56, 0x34, 0x12, 0xf0, 0xde, 0xbc, 0x0a];
    let (bytes, typed, auxiliary) =
        encode_upload(kind, &data, Span::default()).expect("packed upload");
    assert_eq!(bytes, expected);
    assert_eq!(bytes.len(), 8);
    assert!(
        typed,
        "a packed word image is typed storage, not boxed elements"
    );
    assert_eq!(auxiliary, 0);

    // The same word image under the other signedness is not this element.
    let error = encode_upload(
        scalar(ScalarKind::PackedWord {
            bits: 6,
            signed: true,
        }),
        &data,
        Span::default(),
    )
    .expect_err("signedness must match the backing");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert!(error.args.contains(&(
        "reason".to_owned(),
        "packed_tensor_backing_not_packed".to_owned()
    )));
}
