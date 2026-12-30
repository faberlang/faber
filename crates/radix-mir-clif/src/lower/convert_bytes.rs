//! Byte-image conversion plans for tensors: dense cells, packed cells, complex components,
//! and fixed-layout record rows.
//!
//! These classifiers inspect semantic type IDs and return a plan for `list<b8> ↦ tensor` or
//! `tensor ↦ list<b8>`. `capability.rs` and `lower::store` share the plans so preflight and
//! emission agree on the supported type pairs. Complex tensor components are planned only for
//! byte-aligned formats over a bounded byte buffer.

use super::convert::{Seq, SequenceValue, list_element};
use super::{
    BitsWidth, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirConversion,
    NumericWidth, Primitive, Rep, Type, TypeId, TypeTable, abi, resolve, trap_text, types,
};
use crate::lower::conversion_payload::label;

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
    if let Some(format) = super::complex::byte_aligned_complex_format(table, *element) {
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
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16) => (2, true),
        ty if super::is_trapping_i64(ty) || super::is_trapping_u64(ty) => (8, false),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32) => (4, false),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16 | NumericWidth::U16) => (2, false),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8) => (1, false),
        Type::Bits(BitsWidth::B64) => (8, false),
        Type::Bits(BitsWidth::B32) => (4, false),
        Type::Bits(BitsWidth::B16) => (2, false),
        Type::Bits(BitsWidth::B8) => (1, false),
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
    if let Some(format) = super::complex::byte_aligned_complex_format(table, *element) {
        return Some(BytesTensor::Complex {
            kind: super::complex_tensor_flat_kind(table, *element),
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
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16) | Type::Bits(BitsWidth::B16) => {
            abi::device::TENSOR_KIND_U16
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => abi::device::TENSOR_KIND_F16,
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => abi::device::TENSOR_KIND_BF16,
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

/// Plan `list<b8> ↦ f16 | bf16`.
pub(super) fn read_half_scalar(target: &Type) -> Option<Seq> {
    match target {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => {
            Some(Seq::ReadHalf { bf16: false })
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => {
            Some(Seq::ReadHalf { bf16: true })
        }
        _ => None,
    }
}

/// Plan `f16 | bf16 ↦ octeti<2>`.
pub(super) fn write_half_scalar(
    table: &TypeTable,
    source: &Type,
    capacity: &radix_types::IndexId,
) -> Option<Seq> {
    let radix_types::IndexExpr::Literal(2) = table.get_index(*capacity) else {
        return None;
    };
    match source {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => {
            Some(Seq::WriteHalf { bf16: false })
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => {
            Some(Seq::WriteHalf { bf16: true })
        }
        _ => None,
    }
}

/// Classify a fixed-width byte-layout scalar element for vector byte-window codecs:
/// returns `(bytes, rewidth_kind, float, bf16)`.
fn vector_byte_element(table: &TypeTable, elem: TypeId) -> Option<(u32, i64, bool, bool)> {
    match resolve(table, elem) {
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::I8 => Some((1, 2, false, false)),
            NumericWidth::U8 => Some((1, 1, false, false)),
            NumericWidth::I16 => Some((2, 2, false, false)),
            NumericWidth::U16 => Some((2, 1, false, false)),
            NumericWidth::I32 => Some((4, 2, false, false)),
            NumericWidth::U32 => Some((4, 1, false, false)),
            NumericWidth::I64 => Some((8, 2, false, false)),
            NumericWidth::U64 => Some((8, 1, false, false)),
            _ => None,
        },
        Type::SizedNumeric(Primitive::Float, width) => match width {
            NumericWidth::F16 => Some((2, 3, true, false)),
            NumericWidth::BF16 => Some((2, 3, true, true)),
            NumericWidth::F32 => Some((4, 3, true, false)),
            NumericWidth::F64 => Some((8, 3, true, false)),
            _ => None,
        },
        Type::Bits(width) => match width {
            BitsWidth::B8 => Some((1, 0, false, false)),
            BitsWidth::B16 => Some((2, 0, false, false)),
            BitsWidth::B32 => Some((4, 0, false, false)),
            BitsWidth::B64 => Some((8, 0, false, false)),
            _ => None,
        },
        _ => None,
    }
}

/// Plan `octeti<N> ↦ vector<T, K>` and `vector<T, K> ↦ octeti<N> | list<b8>`.
pub(super) fn vector_byte_window(table: &TypeTable, source: TypeId, target: TypeId) -> Option<Seq> {
    let target_ty = resolve(table, target);
    if matches!(
        resolve(table, source),
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::BoundedBytes { .. }
            | Type::Primitive(Primitive::Bytes)
    ) && list_element(table, source)
        .is_some_and(|el| matches!(resolve(table, el), Type::Bits(BitsWidth::B8)))
        && let Type::Vector(elem, width) = target_ty
        && let Some((bytes, kind, _, bf16)) = vector_byte_element(table, *elem)
        && let radix_types::IndexExpr::Literal(lanes) = table.get_index(*width)
        && let Ok(lanes) = u16::try_from(*lanes)
    {
        return Some(Seq::DecodeVector {
            bytes,
            kind,
            bf16,
            lanes,
        });
    }
    if let Type::Vector(elem, _) = resolve(table, source)
        && let Some((bytes, _, float, bf16)) = vector_byte_element(table, *elem)
        && (matches!(
            target_ty,
            Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes)
        ) || matches!(target_ty, Type::Array(to) if matches!(resolve(table, *to), Type::Bits(BitsWidth::B8))))
    {
        return Some(Seq::EncodeVector { bytes, float, bf16 });
    }
    None
}

impl FunctionLower<'_, '_> {
    pub(super) fn sequence_read_scalar_flags(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        source_rep: Rep,
        bytes: u32,
        signed: bool,
        float: bool,
        extra_flags: i64,
    ) -> Lowered<SequenceValue> {
        Ok({
            let big = self.byte_order_flag(conversion, "byte read without a byte order")?;
            let flags = big | if signed { 2 } else { 0 } | if float { 4 } else { 0 } | extra_flags;
            let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
            let flags = self.builder.ins().iconst(types::I32, flags);
            let (read_sym, len_sym) = if source_rep == Rep::PackedBytes {
                (
                    &abi::PACKED_BYTE_LIST_READ_SCALAR,
                    &abi::PACKED_BYTE_LIST_LEN,
                )
            } else {
                (&abi::LIST_READ_SCALAR, &abi::LIST_LEN)
            };
            let bits = self
                .call_runtime(read_sym, &[value, width, flags])?
                .ok_or_else(|| Decline::new("byte read result"))?;
            let length = self
                .call_runtime(len_sym, &[value])?
                .ok_or_else(|| Decline::new("length result"))?;
            let need = self.builder.ins().iconst(types::I64, i64::from(bytes));
            let wrong = self.builder.ins().icmp(IntCC::NotEqual, length, need);
            let failure = Some((
                wrong,
                super::convert::Failure::Site {
                    message: trap_text::BYTES_ENDIAN_WIDTH_MISMATCH,
                    variant: "Failed",
                    from: "bytes",
                    to: label::INT,
                },
            ));
            if float {
                let float = self
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlagsData::new(), bits);
                (float, failure, Rep::Float)
            } else {
                (bits, failure, Rep::Int)
            }
        })
    }

    pub(super) fn sequence_view_read_scalar_flags(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        bytes: u32,
        signed: bool,
        float: bool,
        extra_flags: i64,
    ) -> Lowered<SequenceValue> {
        Ok({
            let window = self.static_byte_view_len(conversion, "byte view read")?;
            let want = if float { Rep::Float } else { Rep::Int };
            if window != u64::from(bytes) {
                let zero = self.builder.ins().iconst(types::I64, 0);
                let failed = self.builder.ins().icmp(IntCC::Equal, zero, zero);
                let value = if float {
                    self.builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), zero)
                } else {
                    zero
                };
                (
                    value,
                    Some((
                        failed,
                        super::convert::Failure::Site {
                            message: trap_text::BYTES_ENDIAN_WIDTH_MISMATCH,
                            variant: "Failed",
                            from: "bytes",
                            to: label::INT,
                        },
                    )),
                    want,
                )
            } else {
                let big = self.byte_order_flag(conversion, "byte read without a byte order")?;
                let flags =
                    big | if signed { 2 } else { 0 } | if float { 4 } else { 0 } | extra_flags;
                let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
                let flags = self.builder.ins().iconst(types::I32, flags);
                let bits = self
                    .call_runtime(&abi::BYTE_VIEW_READ_SCALAR, &[value, width, flags])?
                    .ok_or_else(|| Decline::new("byte view read result"))?;
                if float {
                    let float = self
                        .builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), bits);
                    (float, None, want)
                } else {
                    (bits, None, want)
                }
            }
        })
    }

    pub(super) fn sequence_write_scalar_flags(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        bytes: u32,
        float: bool,
        extra_flags: i64,
    ) -> Lowered<SequenceValue> {
        Ok({
            let big = self.byte_order_flag(conversion, "byte write without a byte order")?;
            let bits = if float {
                self.builder
                    .ins()
                    .bitcast(types::I64, MemFlagsData::new(), value)
            } else {
                value
            };
            let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
            let flags = self
                .builder
                .ins()
                .iconst(types::I32, big | if float { 4 } else { 0 } | extra_flags);
            (
                self.call_runtime(&abi::PACKED_BYTE_LIST_SCALAR_BYTES, &[bits, width, flags])?
                    .ok_or_else(|| Decline::new("byte write result"))?,
                None,
                Rep::PackedBytes,
            )
        })
    }

    pub(super) fn emit_half_or_vector_seq(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        rep: Rep,
        plan: Seq,
    ) -> Lowered<SequenceValue> {
        match plan {
            Seq::ReadHalf { bf16 } => self.sequence_read_scalar_flags(
                conversion,
                value,
                rep,
                2,
                false,
                true,
                if bf16 { 8 } else { 0 },
            ),
            Seq::ViewReadHalf { bf16 } => {
                if rep != Rep::ByteView {
                    return Err(Decline::new("byte view read source"));
                }
                self.sequence_view_read_scalar_flags(
                    conversion,
                    value,
                    2,
                    false,
                    true,
                    if bf16 { 8 } else { 0 },
                )
            }
            Seq::WriteHalf { bf16 } => self.sequence_write_scalar_flags(
                conversion,
                value,
                2,
                true,
                if bf16 { 8 } else { 0 },
            ),
            Seq::DecodeVector {
                bytes,
                kind,
                bf16,
                lanes,
            } => {
                let big =
                    self.byte_order_flag(conversion, "vector byte decode without a byte order")?;
                let flags = big | (kind << 1) | if bf16 { 8 } else { 0 };
                let from = self.builder.ins().iconst(types::I32, 8);
                let to = self.builder.ins().iconst(types::I32, i64::from(bytes) * 8);
                let flags = self.builder.ins().iconst(types::I32, flags);
                let decoded = if rep == Rep::PackedBytes {
                    self.call_runtime(&abi::PACKED_BYTE_LIST_REWIDTH, &[value, to, flags])?
                } else {
                    self.call_runtime(&abi::LIST_REWIDTH, &[value, from, to, flags])?
                }
                .ok_or_else(|| Decline::new("vector decode result"))?;
                let len_sym = if rep == Rep::PackedBytes {
                    &abi::PACKED_BYTE_LIST_LEN
                } else {
                    &abi::LIST_LEN
                };
                let length = self
                    .call_runtime(len_sym, &[value])?
                    .ok_or_else(|| Decline::new("length result"))?;
                let need_bytes = i64::from(lanes) * i64::from(bytes);
                let need = self.builder.ins().iconst(types::I64, need_bytes);
                let wrong = self.builder.ins().icmp(IntCC::NotEqual, length, need);
                Ok((
                    decoded,
                    Some((
                        wrong,
                        super::convert::Failure::Site {
                            message: trap_text::BYTES_ENDIAN_WIDTH_MISMATCH,
                            variant: "Failed",
                            from: "bytes",
                            to: label::INT,
                        },
                    )),
                    Rep::List,
                ))
            }
            Seq::EncodeVector { bytes, float, bf16 } => {
                let big =
                    self.byte_order_flag(conversion, "vector byte encode without a byte order")?;
                let flags = big | if float { 4 } else { 0 } | if bf16 { 8 } else { 0 };
                let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
                let flags = self.builder.ins().iconst(types::I32, flags);
                let encoded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_ENCODE_BYTES, &[value, width, flags])?
                    .ok_or_else(|| Decline::new("vector encode result"))?;
                Ok((encoded, None, Rep::PackedBytes))
            }
            _ => Err(Decline::new("unexpected sequence plan")),
        }
    }

    /// Encode a dense tensor's logical elements to bytes, routing `i32`, `u32` and `f32` directly
    /// through `TENSOR_TO_PACKED_BYTES` and keeping `TENSOR_FLATTEN` + `LIST_ENCODE_BYTES` for all
    /// other dense element widths.
    pub(super) fn dense_tensor_bytes_call(
        &mut self,
        conversion: &MirConversion,
        tensor: super::Value,
        element: TypeId,
        bytes: u32,
        float: bool,
        wide: bool,
    ) -> Lowered<(super::Value, Rep)> {
        let resolved = resolve(self.state.input.types, element);
        let big = if wide {
            self.byte_order_flag(conversion, "tensor byte conversion without a byte order")?
        } else {
            0
        };
        let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
        let bf16_flag = if matches!(
            resolved,
            Type::SizedNumeric(Primitive::Float, NumericWidth::BF16)
        ) {
            8
        } else {
            0
        };
        let flags = self
            .builder
            .ins()
            .iconst(types::I32, big | if float { 4 } else { 0 } | bf16_flag);
        if matches!(
            resolved,
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32 | NumericWidth::I32)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        ) {
            let packed = self
                .call_runtime(
                    &abi::device::TENSOR_TO_PACKED_BYTES,
                    &[tensor, width, flags],
                )?
                .ok_or_else(|| Decline::new("tensor byte encoding result"))?;
            Ok((packed, Rep::PackedBytes))
        } else {
            let list = self.dense_tensor_list(tensor, element)?;
            let raw = self
                .call_runtime(&abi::LIST_ENCODE_BYTES, &[list, width, flags])?
                .ok_or_else(|| Decline::new("tensor byte encoding result"))?;
            Ok((raw, Rep::List))
        }
    }

    pub(super) fn outside_ranged_packed_length(
        &mut self,
        list: super::Value,
        min: u64,
        max: Option<u64>,
    ) -> Lowered<Option<(super::Value, super::convert::Failure)>> {
        let length = self.inline_packed_byte_list_len(list)?;
        self.outside_ranged_from_length(length, min, max)
    }

    pub(super) fn over_packed_capacity(
        &mut self,
        list: super::Value,
        capacity: Option<u64>,
        failure: super::convert::Failure,
    ) -> Lowered<Option<(super::Value, super::convert::Failure)>> {
        let Some(capacity) = capacity else {
            return Ok(None);
        };
        let length = self.inline_packed_byte_list_len(list)?;
        let bound = self.builder.ins().iconst(
            types::I64,
            i64::try_from(capacity).map_err(|_| Decline::new("capacity"))?,
        );
        let over = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, length, bound);
        Ok(Some((over, failure)))
    }

    pub(super) fn sequence_retag(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        rep: Rep,
        tag: i64,
        capacity: Option<u64>,
    ) -> Lowered<SequenceValue> {
        use super::convert::Failure;
        let target_rep = super::rep_of(self.state.input.types, conversion.target_ty)?;
        let tag = self.builder.ins().iconst(types::I32, tag);
        let (retagged, out_rep) = match (rep, target_rep) {
            (Rep::PackedBytes, Rep::PackedBytes) => (
                self.call_runtime(&abi::PACKED_BYTE_LIST_CLONE, &[value])?
                    .ok_or_else(|| Decline::new("packed byte list clone result"))?,
                Rep::PackedBytes,
            ),
            (Rep::PackedBytes, Rep::List) => {
                let expanded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                    .ok_or_else(|| Decline::new("packed byte list expansion"))?;
                (
                    self.call_runtime(&abi::LIST_RETAG, &[expanded, tag])?
                        .ok_or_else(|| Decline::new("retag result"))?,
                    Rep::List,
                )
            }
            (Rep::List, Rep::PackedBytes) => (
                self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[value])?
                    .ok_or_else(|| Decline::new("packed byte list compact result"))?,
                Rep::PackedBytes,
            ),
            _ => (
                self.call_runtime(&abi::LIST_RETAG, &[value, tag])?
                    .ok_or_else(|| Decline::new("retag result"))?,
                Rep::List,
            ),
        };
        let bound_failure = Failure::Site {
            message: trap_text::LIST_TO_BOUNDED_FAILED,
            variant: "Failed",
            from: label::LIST,
            to: label::LIST,
        };
        let failed = if rep == Rep::PackedBytes {
            self.over_packed_capacity(value, capacity, bound_failure)?
        } else {
            self.over_capacity(value, capacity, bound_failure)?
        };
        Ok((retagged, failed, out_rep))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sequence_elements(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        rep: Rep,
        width: u32,
        signed: bool,
        float: bool,
        capacity: Option<u64>,
    ) -> Lowered<SequenceValue> {
        use super::convert::Failure;
        let target_rep = super::rep_of(self.state.input.types, conversion.target_ty)?;
        let is_inf = width == 0;
        let source_list = if rep == Rep::PackedBytes {
            self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                .ok_or_else(|| Decline::new("packed byte list expansion"))?
        } else {
            value
        };
        let width = self.builder.ins().iconst(types::I32, i64::from(width));
        let result = if is_inf {
            self.call_runtime(&abi::LIST_CONVERT_INF, &[source_list])?
        } else if float {
            self.call_runtime(&abi::LIST_CONVERT_FLOAT, &[source_list, width])?
        } else {
            let signed = self.builder.ins().iconst(types::I32, i64::from(signed));
            self.call_runtime(&abi::LIST_CONVERT_INTEGER, &[source_list, width, signed])?
        }
        .ok_or_else(|| Decline::new("numeric list result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let mut failed = self.builder.ins().icmp(IntCC::Equal, result, zero);
        let bound_failure = Failure::Site {
            message: trap_text::LIST_TO_BOUNDED_FAILED,
            variant: "Failed",
            from: label::LIST,
            to: label::LIST,
        };
        let over = if rep == Rep::PackedBytes {
            self.over_packed_capacity(value, capacity, bound_failure)?
        } else {
            self.over_capacity(value, capacity, bound_failure)?
        };
        if let Some((over, _)) = over {
            failed = self.builder.ins().bor(failed, over);
        }
        let (result, out_rep) = if target_rep == Rep::PackedBytes {
            let good = self.builder.create_block();
            let bad = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder.append_block_param(done, types::I64);
            self.builder.ins().brif(failed, bad, &[], good, &[]);
            self.builder.switch_to_block(good);
            let packed = self
                .call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[result])?
                .ok_or_else(|| Decline::new("packed numeric list result"))?;
            self.builder
                .ins()
                .jump(done, &[cranelift_codegen::ir::BlockArg::Value(packed)]);
            self.builder.switch_to_block(bad);
            self.builder
                .ins()
                .jump(done, &[cranelift_codegen::ir::BlockArg::Value(zero)]);
            self.builder.switch_to_block(done);
            (self.builder.block_params(done)[0], Rep::PackedBytes)
        } else {
            (result, Rep::List)
        };
        let failure = if capacity.is_some() {
            Failure::Site {
                message: trap_text::LIST_TO_BOUNDED_FAILED,
                variant: "Failed",
                from: label::LIST,
                to: label::LIST,
            }
        } else {
            Failure::conversion("Failed", "valor", "lista")
        };
        Ok((result, Some((failed, failure)), out_rep))
    }

    fn sequence_copy_handle(
        &mut self,
        value: super::Value,
        source_rep: Rep,
        target_rep: Rep,
    ) -> Lowered<(super::Value, Rep)> {
        let start = self.builder.ins().iconst(types::I64, 0);
        let end = self.builder.ins().iconst(types::I64, i64::MAX);
        Ok(match (source_rep, target_rep) {
            (Rep::PackedBytes, Rep::PackedBytes) => (
                self.call_runtime(&abi::PACKED_BYTE_LIST_SLICE, &[value, start, end])?
                    .ok_or_else(|| Decline::new("copy result"))?,
                Rep::PackedBytes,
            ),
            (Rep::List, Rep::PackedBytes) => (
                self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[value])?
                    .ok_or_else(|| Decline::new("packed byte list compact result"))?,
                Rep::PackedBytes,
            ),
            (Rep::PackedBytes, Rep::List) => (
                self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                    .ok_or_else(|| Decline::new("packed byte list expand result"))?,
                Rep::List,
            ),
            _ => (
                self.call_runtime(&abi::LIST_SLICE, &[value, start, end])?
                    .ok_or_else(|| Decline::new("copy result"))?,
                Rep::List,
            ),
        })
    }

    pub(super) fn sequence_copy(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        rep: Rep,
        capacity: Option<u64>,
    ) -> Lowered<SequenceValue> {
        use super::convert::Failure;
        let target_rep = super::rep_of(self.state.input.types, conversion.target_ty)?;
        let (copied, out_rep) = self.sequence_copy_handle(value, rep, target_rep)?;
        let bounded_bytes_failure = matches!(
            resolve(self.state.input.types, conversion.target_ty.semantic_id()),
            Type::BoundedBytes { .. }
        ) && matches!(
            resolve(self.state.input.types, conversion.source_ty.semantic_id()),
            Type::Array(element) | Type::BoundedArray { element, .. }
                if matches!(
                    resolve(self.state.input.types, *element),
                    Type::Bits(radix_types::BitsWidth::B8)
                )
        );
        let failure = if bounded_bytes_failure {
            Failure::Site {
                message: trap_text::BYTES_TO_BOUNDED_FAILED,
                variant: "Failed",
                from: "bytes",
                to: "bounded bytes",
            }
        } else {
            Failure::Site {
                message: trap_text::LIST_TO_BOUNDED_FAILED,
                variant: "Failed",
                from: label::LIST,
                to: label::LIST,
            }
        };
        let failed = if rep == Rep::PackedBytes {
            self.over_packed_capacity(value, capacity, failure)?
        } else {
            self.over_capacity(value, capacity, failure)?
        };
        Ok((copied, failed, out_rep))
    }

    pub(super) fn sequence_ranged_copy(
        &mut self,
        conversion: &MirConversion,
        value: super::Value,
        rep: Rep,
        min: u64,
        max: Option<u64>,
    ) -> Lowered<SequenceValue> {
        let target_rep = super::rep_of(self.state.input.types, conversion.target_ty)?;
        let (copied, out_rep) = self.sequence_copy_handle(value, rep, target_rep)?;
        let failed = if rep == Rep::PackedBytes {
            self.outside_ranged_packed_length(value, min, max)?
        } else {
            self.outside_ranged_length(value, min, max)?
        };
        Ok((copied, failed, out_rep))
    }
}
