use super::{
    DenseDecodeError, decode_dense_tensor, decode_dense_tensor_slice, decode_packed_tensor,
    decode_packed_tensor_slice, shape_expr_uses_nil_carrier,
};
use crate::dense::DenseKind;
use crate::value::Value;
use radix_lexer::Symbol;
use radix_mir_core::MirShapeExpr;
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn shape_expr_uses_nil_carrier_handles_direct_and_nested_nil_carriers() {
    let outer_field = Symbol(1);
    let inner_field = Symbol(2);

    let direct_expr = MirShapeExpr::TensorAxis {
        argument: 0,
        axis: 0,
    };
    assert!(shape_expr_uses_nil_carrier(&direct_expr, &[Value::Nil]));
    assert!(!shape_expr_uses_nil_carrier(&direct_expr, &[Value::Int(4)]));

    let nested_expr = MirShapeExpr::TensorFieldAxis {
        argument: 0,
        fields: vec![outer_field, inner_field],
        axis: 0,
    };
    let mut map = handroll::FxHashMap::default();
    map.insert(outer_field, Value::Nil);
    let record = Value::Record(Rc::new(RefCell::new(map)), Rc::from([outer_field]));
    assert!(
        shape_expr_uses_nil_carrier(&nested_expr, &[record]),
        "intermediate Nil field in TensorFieldAxis must count as a nil carrier"
    );
}

#[test]
fn decode_dense_tensor_slice_matches_owned_and_checks_length() {
    let words: [u32; 3] = [0x0102_0304, 0xdead_beef, 0x8000_0001];
    let floats: [f32; 3] = [-0.0, 1.5, -42.25];
    for big in [false, true] {
        let u32_bytes: Vec<u8> = words
            .iter()
            .flat_map(|w| {
                if big {
                    w.to_be_bytes()
                } else {
                    w.to_le_bytes()
                }
            })
            .collect();
        let owned = decode_dense_tensor(u32_bytes.clone(), DenseKind::U32, big, vec![3]).unwrap();
        let borrowed = decode_dense_tensor_slice(&u32_bytes, DenseKind::U32, big, vec![3]).unwrap();
        assert_eq!(owned.data, borrowed.data);
        assert_eq!(owned.shape, borrowed.shape);

        let f32_bytes: Vec<u8> = floats
            .iter()
            .flat_map(|f| {
                if big {
                    f.to_be_bytes()
                } else {
                    f.to_le_bytes()
                }
            })
            .collect();
        let owned_f = decode_dense_tensor(f32_bytes.clone(), DenseKind::F32, big, vec![3]).unwrap();
        let borrowed_f =
            decode_dense_tensor_slice(&f32_bytes, DenseKind::F32, big, vec![3]).unwrap();
        assert_eq!(owned_f.data, borrowed_f.data);
        assert_eq!(owned_f.shape, borrowed_f.shape);
    }

    let u8_bytes = [0_u8, 1, 127, 255];
    let owned_u8 =
        decode_dense_tensor(u8_bytes.to_vec(), DenseKind::U8, false, vec![2, 2]).unwrap();
    let borrowed_u8 =
        decode_dense_tensor_slice(&u8_bytes, DenseKind::U8, false, vec![2, 2]).unwrap();
    assert_eq!(owned_u8.data, borrowed_u8.data);

    assert_eq!(
        decode_dense_tensor_slice(&u8_bytes[..3], DenseKind::U8, false, vec![2, 2]),
        Err(DenseDecodeError::Length)
    );
    assert_eq!(
        decode_dense_tensor_slice(&[], DenseKind::U32, false, vec![-1]),
        Err(DenseDecodeError::Length)
    );
}

#[test]
fn decode_packed_tensor_slice_matches_owned_and_checks_length() {
    let le: Vec<u8> = [0x1234_5678_u32, 0x9abc_def0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    for big in [false, true] {
        let owned = decode_packed_tensor(le.clone(), 4, false, big, vec![2, 3]).unwrap();
        let borrowed = decode_packed_tensor_slice(&le, 4, false, big, vec![2, 3]).unwrap();
        assert_eq!(owned.data, borrowed.data);
        assert_eq!(owned.shape, borrowed.shape);
    }
    assert_eq!(
        decode_packed_tensor_slice(&le[..7], 4, false, false, vec![2, 3]),
        Err(DenseDecodeError::Length)
    );
    assert_eq!(
        decode_packed_tensor_slice(&le, 1, true, false, vec![2, 3]),
        Err(DenseDecodeError::Length)
    );
}
