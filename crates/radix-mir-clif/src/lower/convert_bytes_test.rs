use super::convert::{Seq, sequence_conversion};
use super::convert_bytes::{
    BytesTensor, TensorBytes, bytes_tensor_conversion, tensor_bytes_conversion,
};
use crate::abi;
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn half_scalar_byte_plans_cover_both_half_widths_and_views() {
    let mut table = TypeTable::new();
    let b8 = table.intern(Type::Bits(BitsWidth::B8));
    let bytes = table.intern(Type::Array(b8));
    let two = table.intern_index(IndexExpr::Literal(2));
    let oct2 = table.intern(Type::BoundedBytes { capacity: two });
    let three = table.intern_index(IndexExpr::Literal(3));
    let oct3 = table.intern(Type::BoundedBytes { capacity: three });
    let view2 = table.intern(Type::Ref(radix_types::SemanticMutability::Immutable, oct2));
    let f16_ty = table.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_ty = table.sized_numeric(Primitive::Float, NumericWidth::BF16);

    assert_eq!(
        sequence_conversion(&table, bytes, f16_ty),
        Some(Seq::ReadHalf { bf16: false })
    );
    assert_eq!(
        sequence_conversion(&table, bytes, bf16_ty),
        Some(Seq::ReadHalf { bf16: true })
    );
    assert_eq!(
        sequence_conversion(&table, view2, f16_ty),
        Some(Seq::ViewReadHalf { bf16: false })
    );
    assert_eq!(
        sequence_conversion(&table, view2, bf16_ty),
        Some(Seq::ViewReadHalf { bf16: true })
    );
    assert_eq!(
        sequence_conversion(&table, f16_ty, oct2),
        Some(Seq::WriteHalf { bf16: false })
    );
    assert_eq!(
        sequence_conversion(&table, bf16_ty, oct2),
        Some(Seq::WriteHalf { bf16: true })
    );
    assert_eq!(sequence_conversion(&table, f16_ty, oct3), None);
}

#[test]
fn vector_byte_window_plans_cover_full_fixed_width_set() {
    let mut table = TypeTable::new();
    let b8 = table.intern(Type::Bits(BitsWidth::B8));
    let bytes = table.intern(Type::Array(b8));
    let lanes = table.intern_index(IndexExpr::Literal(4));

    let cases = [
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I8),
            1,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U8),
            1,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I16),
            2,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U16),
            2,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I32),
            4,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U32),
            4,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::I64),
            8,
            2,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Int, NumericWidth::U64),
            8,
            1,
            false,
            false,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::F16),
            2,
            3,
            true,
            false,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::BF16),
            2,
            3,
            true,
            true,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::F32),
            4,
            3,
            true,
            false,
        ),
        (
            table.sized_numeric(Primitive::Float, NumericWidth::F64),
            8,
            3,
            true,
            false,
        ),
        (table.intern(Type::Bits(BitsWidth::B8)), 1, 0, false, false),
        (table.intern(Type::Bits(BitsWidth::B16)), 2, 0, false, false),
        (table.intern(Type::Bits(BitsWidth::B32)), 4, 0, false, false),
        (table.intern(Type::Bits(BitsWidth::B64)), 8, 0, false, false),
    ];

    for (elem, byte_width, kind, float, bf16) in cases {
        let vec_ty = table.intern(Type::Vector(elem, lanes));
        let oct_cap = table.intern_index(IndexExpr::Literal(u64::from(byte_width) * 4));
        let oct_ty = table.intern(Type::BoundedBytes { capacity: oct_cap });
        assert_eq!(
            sequence_conversion(&table, oct_ty, vec_ty),
            Some(Seq::DecodeVector {
                bytes: byte_width,
                kind,
                bf16,
                lanes: 4,
            })
        );
        assert_eq!(
            sequence_conversion(&table, vec_ty, oct_ty),
            Some(Seq::EncodeVector {
                bytes: byte_width,
                float,
                bf16,
            })
        );
        assert_eq!(
            sequence_conversion(&table, vec_ty, bytes),
            Some(Seq::EncodeVector {
                bytes: byte_width,
                float,
                bf16,
            })
        );
    }

    let i4 = table.sized_numeric(Primitive::Int, NumericWidth::signed_int(4).unwrap());
    let packed_vec = table.intern(Type::Vector(i4, lanes));
    assert_eq!(sequence_conversion(&table, bytes, packed_vec), None);
    assert_eq!(sequence_conversion(&table, packed_vec, bytes), None);
}

#[test]
fn half_and_bits_tensor_byte_plans_align_with_runtime_kinds() {
    let mut table = TypeTable::new();
    let b8 = table.intern(Type::Bits(BitsWidth::B8));
    let bytes = table.intern(Type::Array(b8));
    let two = table.intern_index(IndexExpr::Literal(2));
    let shape = table.intern_index(IndexExpr::Tuple(vec![two, two]));

    let f16_ty = table.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_ty = table.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let b16_ty = table.intern(Type::Bits(BitsWidth::B16));

    let f16_tensor = table.intern(Type::Tensor(f16_ty, shape));
    let bf16_tensor = table.intern(Type::Tensor(bf16_ty, shape));
    let b16_tensor = table.intern(Type::Tensor(b16_ty, shape));

    assert_eq!(
        bytes_tensor_conversion(&table, bytes, f16_tensor),
        Some(BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_F16,
            wide: true,
        })
    );
    assert_eq!(
        bytes_tensor_conversion(&table, bytes, bf16_tensor),
        Some(BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_BF16,
            wide: true,
        })
    );
    assert_eq!(
        bytes_tensor_conversion(&table, bytes, b16_tensor),
        Some(BytesTensor::Dense {
            kind: abi::device::TENSOR_KIND_U16,
            wide: true,
        })
    );
    assert_eq!(
        tensor_bytes_conversion(&table, f16_tensor, bytes),
        Some(TensorBytes::Dense {
            element: f16_ty,
            bytes: 2,
            float: true,
            wide: true,
        })
    );
    assert_eq!(
        tensor_bytes_conversion(&table, bf16_tensor, bytes),
        Some(TensorBytes::Dense {
            element: bf16_ty,
            bytes: 2,
            float: true,
            wide: true,
        })
    );
    assert_eq!(
        tensor_bytes_conversion(&table, b16_tensor, bytes),
        Some(TensorBytes::Dense {
            element: b16_ty,
            bytes: 2,
            float: false,
            wide: true,
        })
    );
}
