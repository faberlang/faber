//! Byte-image conversion plans for tensors: dense cells, packed cells, complex components,
//! and fixed-layout record rows.
//!
//! These classifiers inspect semantic type IDs and return a plan for `list<b8> ↦ tensor` or
//! `tensor ↦ list<b8>`. `capability.rs` and `lower::store` share the plans so preflight and
//! emission agree on the supported type pairs. Complex tensor components are planned only for
//! byte-aligned formats over a bounded byte buffer.

use super::convert::list_element;
use super::{BitsWidth, NumericWidth, Primitive, Type, TypeId, TypeTable, abi, resolve};

/// Byte encoding plan for dense or packed tensor cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorBytes {
    Complex {
        element: TypeId,
        format: radix_types::FloatFormat,
    },
    Dense {
        element: TypeId,
        bytes: u32,
        float: bool,
        wide: bool,
    },
    Packed {
        bits: u8,
        signed: bool,
    },
}

fn packed_byte_element(table: &TypeTable, element: TypeId) -> Option<(u8, bool)> {
    abi::device::packed_kind_of(super::packed_tensor_kind_code(table, element)?)
}

/// Plan `tensor<E, shape> ↦ list<b8>` for dense and packed cells supported by the host bridge.
pub(crate) fn tensor_bytes_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<TensorBytes> {
    let Type::Tensor(element, _) = resolve(table, source) else {
        return None;
    };
    if !matches!(list_element(table, target), Some(to) if matches!(resolve(table, to), Type::Bits(BitsWidth::B8)))
    {
        return None;
    }
    if let Some(format @ (radix_types::FloatFormat::F32 | radix_types::FloatFormat::F64)) =
        table.complex_float_format(*element)
    {
        if super::complex::is_b8_buffer(table, target)
            && super::complex::target_collection_bound_supported(table, target)
        {
            return Some(TensorBytes::Complex {
                element: *element,
                format,
            });
        }
        return None;
    }
    if let Some((bits, signed)) = packed_byte_element(table, *element) {
        return Some(TensorBytes::Packed { bits, signed });
    }
    let (bytes, float) = match resolve(table, *element) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => (8, true),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => (4, true),
        ty if super::is_trapping_i64(ty) || super::is_trapping_u64(ty) => (8, false),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32) => (4, false),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16 | NumericWidth::U16) => (2, false),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8) => (1, false),
        _ => return None,
    };
    Some(TensorBytes::Dense {
        element: *element,
        bytes,
        float,
        wide: bytes > 1,
    })
}

/// A byte image conversion plan: dense or packed cells, or fixed-layout record rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BytesTensor {
    Complex {
        kind: i64,
        format: radix_types::FloatFormat,
    },
    Dense {
        kind: i64,
        wide: bool,
    },
    Packed {
        bits: u8,
        signed: bool,
    },
    Record {
        element: TypeId,
    },
}

/// Plan `list<b8> ↦ tensor<E, dims>`: the bytes of the list are the tensor's row-major elements.
/// Record rows use the interpreter's fixed MIR layout and are little-endian only.
/// The source is any byte list: unbounded, bounded, or the opaque byte type.
pub(crate) fn bytes_tensor_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<BytesTensor> {
    let element = list_element(table, source)?;
    if !matches!(resolve(table, element), Type::Bits(BitsWidth::B8)) {
        return None;
    }
    let plan = bytes_tensor_target(table, target)?;
    if matches!(plan, BytesTensor::Complex { .. }) && !super::complex::is_b8_buffer(table, source) {
        return None;
    }
    Some(plan)
}

/// Plan `ref list<b8, size N> ↦ tensor<E, dims>`: the view's window decoded as the tensor's
/// row-major elements, the view-source twin of [`bytes_tensor_conversion`]. Record rows stay
/// unplanned, so a view decodes only into dense scalar cells.
pub(crate) fn bytes_view_tensor_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<BytesTensor> {
    if !super::is_byte_view_ref(table, source) {
        return None;
    }
    match bytes_tensor_target(table, target)? {
        plan @ BytesTensor::Dense { .. } => Some(plan),
        BytesTensor::Record { .. } | BytesTensor::Packed { .. } | BytesTensor::Complex { .. } => {
            None
        }
    }
}

/// The tensor half of a byte-image conversion: a dense kind, packed layout, or record element.
fn bytes_tensor_target(table: &TypeTable, target: TypeId) -> Option<BytesTensor> {
    let Type::Tensor(element, _) = resolve(table, target) else {
        return None;
    };
    if let Some(format @ (radix_types::FloatFormat::F32 | radix_types::FloatFormat::F64)) =
        table.complex_float_format(*element)
    {
        return Some(BytesTensor::Complex {
            kind: super::tensor_kind_code(table, *element)?,
            format,
        });
    }
    if let Some((bits, signed)) = packed_byte_element(table, *element) {
        return Some(BytesTensor::Packed { bits, signed });
    }
    if matches!(resolve(table, *element), Type::Struct(_)) {
        return Some(BytesTensor::Record { element: *element });
    }
    // The small integer widths have no dense kind of their own: the bridge decodes them into
    // the widened `i64` backing under their own codes.
    let kind = match resolve(table, *element) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8) => abi::device::TENSOR_KIND_I8,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16) => abi::device::TENSOR_KIND_I16,
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16) => abi::device::TENSOR_KIND_U16,
        _ => super::dense_kind_code(table, *element)?,
    };
    (kind != abi::device::DENSE_KIND_BOOL).then_some(BytesTensor::Dense {
        kind,
        wide: !matches!(
            kind,
            abi::device::DENSE_KIND_U8 | abi::device::TENSOR_KIND_I8
        ),
    })
}
