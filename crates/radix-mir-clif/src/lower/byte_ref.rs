//! Lowering for borrowed, two-word byte-list carriers.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirConversion, MirOperand,
    MirPlace, Rep, SemanticMutability, Type, TypeId, TypeTable, abi,
    convert::{BytesTensor, Failure, Seq},
    resolve, sequence_conversion, trap_text, types,
};
use crate::lower::conversion_payload::label;

/// The referent is used only for byte-sequence conversion planning.
pub(super) fn referent(table: &TypeTable, id: TypeId) -> TypeId {
    match resolve(table, id) {
        Type::Ref(SemanticMutability::Immutable, inner)
            if super::is_immutable_byte_list_ref(table, id) =>
        {
            *inner
        }
        _ => id,
    }
}

impl FunctionLower<'_, '_> {
    /// Decode a borrowed carrier's visible bytes directly into a dense tensor.
    pub(super) fn bytes_ref_to_tensor_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        plan: BytesTensor,
        argument: &MirOperand,
        shape: Option<&MirOperand>,
    ) -> Lowered<()> {
        let BytesTensor::Dense { kind, wide } = plan else {
            return Err(Decline::new("byte-list carrier tensor kind"));
        };
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let (carrier_kind, handle) = self.byte_ref_operand(argument)?;
        let big = if wide {
            self.byte_order_flag(conversion, "tensor from bytes without a byte order")?
        } else {
            0
        };
        let extents = self.tensor_extents(conversion.target_ty, shape, "tensor from bytes")?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let flags = self.builder.ins().iconst(types::I32, big);
        let result = self
            .call_runtime(
                &abi::device::BYTE_LIST_TENSOR,
                &[carrier_kind, handle, extents, kind, flags],
            )?
            .ok_or_else(|| Decline::new("tensor from byte-list carrier result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, result, zero);
        let converted = self.finish_conversion(
            result,
            Some((
                failed,
                Failure::Site {
                    message: trap_text::BYTES_TENSOR_LENGTH_MISMATCH,
                    variant: "Failed",
                    from: "bytes",
                    to: "tensor",
                },
            )),
            recovery,
            Rep::Tensor,
            region,
        )?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tensor {
            return Err(Decline::new("result representation mismatch"));
        }
        self.builder.def_var(variable, converted);
        Ok(())
    }

    pub(super) fn byte_ref_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        if conversion.store.is_some() {
            return Err(Decline::new("byte-list carrier store conversion"));
        }
        let (variable, target_rep) = self.place_slot(destination)?;
        let table = self.state.input.types;
        let source = referent(table, conversion.source_ty.semantic_id());
        let target = conversion.target_ty.semantic_id();
        let is_u64 = super::bytes_u64_read(table, source, target);
        let plan = if is_u64 {
            Some(Seq::ReadScalar {
                bytes: 8,
                signed: false,
                float: false,
            })
        } else {
            sequence_conversion(table, source, target)
        };
        let (kind, handle) = self.byte_ref_operand(argument)?;
        if matches!(target_rep, Rep::PackedBytes | Rep::List)
            && let Some(Seq::Copy { capacity }) = plan
        {
            let start = self.builder.ins().iconst(types::I64, 0);
            let end = self.builder.ins().iconst(types::I64, i64::MAX);
            let slice_sym = if target_rep == Rep::PackedBytes {
                &abi::BYTE_LIST_SLICE_PACKED
            } else {
                &abi::BYTE_LIST_SLICE
            };
            let list = self
                .call_runtime(slice_sym, &[kind, handle, start, end])?
                .ok_or_else(|| Decline::new("byte-list carrier copy"))?;
            let list = if let Some(bound) = capacity {
                let limit =
                    i64::try_from(bound).map_err(|_| Decline::new("bounded byte list capacity"))?;
                let length = self
                    .call_runtime(&abi::BYTE_LIST_LEN, &[kind, handle])?
                    .ok_or_else(|| Decline::new("byte-list carrier length"))?;
                let failed = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThan, length, limit);
                let region = self.recovery_region(conversion);
                let recovery = match (&conversion.recovery, region) {
                    (Some(operand), None) => Some(self.scalar(operand)?),
                    _ => None,
                };
                self.finish_conversion(
                    list,
                    Some((
                        failed,
                        Failure::Site {
                            message: trap_text::LIST_TO_BOUNDED_FAILED,
                            variant: "Failed",
                            from: label::LIST,
                            to: label::LIST,
                        },
                    )),
                    recovery,
                    target_rep,
                    region,
                )?
            } else {
                list
            };
            self.builder.def_var(variable, list);
            return Ok(());
        }
        if let Some(Seq::DecodeVector {
            bytes,
            kind: elem_kind,
            bf16,
            lanes,
        }) = plan
        {
            let big =
                self.byte_order_flag(conversion, "vector byte decode without a byte order")?;
            let flags = big | (elem_kind << 1) | if bf16 { 8 } else { 0 };
            let to = self.builder.ins().iconst(types::I32, i64::from(bytes) * 8);
            let flags = self.builder.ins().iconst(types::I32, flags);
            let decoded = self
                .call_runtime(&abi::BYTE_LIST_REWIDTH, &[kind, handle, to, flags])?
                .ok_or_else(|| Decline::new("byte-list carrier vector decode result"))?;
            let length = self
                .call_runtime(&abi::BYTE_LIST_LEN, &[kind, handle])?
                .ok_or_else(|| Decline::new("byte-list carrier length"))?;
            let need_bytes = i64::from(lanes) * i64::from(bytes);
            let wrong = self
                .builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, length, need_bytes);
            let region = self.recovery_region(conversion);
            let recovery = match (&conversion.recovery, region) {
                (Some(operand), None) => Some(self.scalar(operand)?),
                _ => None,
            };
            let decoded = self.finish_conversion(
                decoded,
                Some((
                    wrong,
                    Failure::Site {
                        message: trap_text::BYTES_ENDIAN_WIDTH_MISMATCH,
                        variant: "Failed",
                        from: "bytes",
                        to: label::INT,
                    },
                )),
                recovery,
                Rep::List,
                region,
            )?;
            self.builder.def_var(variable, decoded);
            return Ok(());
        }
        let (bytes, signed, float, extra_flags) = match plan {
            Some(Seq::ReadScalar {
                bytes,
                signed,
                float,
            }) => (bytes, signed, float, 0),
            Some(Seq::ReadHalf { bf16 }) => (2, false, true, if bf16 { 8 } else { 0 }),
            Some(plan) => {
                // Non-endian sequence conversions (UTF-8 decode, inf bytes) consume a list handle.
                let start = self.builder.ins().iconst(types::I64, 0);
                let end = self.builder.ins().iconst(types::I64, i64::MAX);
                let list = self
                    .call_runtime(&abi::BYTE_LIST_SLICE_PACKED, &[kind, handle, start, end])?
                    .ok_or_else(|| Decline::new("byte-list carrier conversion copy"))?;
                let mut conversion = conversion.clone();
                conversion.source_ty = super::MirType::semantic(source);
                return self.sequence_convert(plan, &conversion, list, variable, Rep::PackedBytes);
            }
            None => return Err(Decline::new("byte-list carrier conversion")),
        };
        if is_u64
            && (!self.int_carriers.is_bit_pattern_active()
                || !self.int_carriers.is_wide_slot(Self::base_slot(destination)))
        {
            return Err(Decline::new("byte-list carrier u64 without exact flow"));
        }
        if is_u64 && conversion.recovery.is_some() {
            return Err(Decline::new("byte-list carrier u64 recovery"));
        }
        let flag = self.byte_order_flag(conversion, "byte read without a byte order")?
            | if signed { 2 } else { 0 }
            | if float { 4 } else { 0 }
            | extra_flags;
        let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
        let flags = self.builder.ins().iconst(types::I32, flag);
        let bits = self
            .call_runtime(&abi::BYTE_LIST_READ_SCALAR, &[kind, handle, width, flags])?
            .ok_or_else(|| Decline::new("byte-list carrier scalar read"))?;
        let length = self
            .call_runtime(&abi::BYTE_LIST_LEN, &[kind, handle])?
            .ok_or_else(|| Decline::new("byte-list carrier length"))?;
        let wrong = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, length, i64::from(bytes));
        let rep = if float { Rep::Float } else { Rep::Int };
        let value = if float {
            self.builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), bits)
        } else {
            bits
        };
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let value = self.finish_conversion(
            value,
            Some((
                wrong,
                Failure::Site {
                    message: trap_text::BYTES_ENDIAN_WIDTH_MISMATCH,
                    variant: "Failed",
                    from: "bytes",
                    to: label::INT,
                },
            )),
            recovery,
            rep,
            region,
        )?;
        let value = if is_u64 {
            self.builder.ins().uextend(types::I128, value)
        } else {
            value
        };
        self.builder.def_var(variable, value);
        Ok(())
    }
}
