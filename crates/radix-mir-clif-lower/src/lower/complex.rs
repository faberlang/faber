//! CLIF lowering for scalar `complex<T>` casts and `via le|be` byte codecs.

use crate::lower::conversion_payload::label;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{BlockArg, InstBuilder, Value, types};
use radix_mir_core::{MirConversion, MirOperand, MirPlace};
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

use super::convert::Failure;
use super::{Decline, FunctionLower, Lowered, resolve, trap_text};
use crate::abi;

#[derive(Clone, Copy)]
pub(super) enum ComplexPlan {
    ComplexToComplex(radix_types::FloatFormat),
    FloatToComplex(radix_types::FloatFormat),
    BytesToComplex(radix_types::FloatFormat),
    ComplexToBytes(radix_types::FloatFormat),
    BytesToComplexList(radix_types::FloatFormat),
    ComplexListToBytes(radix_types::FloatFormat),
}

pub(super) fn is_b8_buffer(types: &TypeTable, ty: TypeId) -> bool {
    match resolve(types, ty) {
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => {
            matches!(
                resolve(types, *elem),
                Type::Bits(radix_types::BitsWidth::B8)
            )
        }
        _ => false,
    }
}

fn list_complex_format(types: &TypeTable, ty: TypeId) -> Option<radix_types::FloatFormat> {
    let elem = match resolve(types, ty) {
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => *elem,
        _ => return None,
    };
    types.complex_float_format(elem)
}

/// The declared complex component format when its components are byte aligned — the
/// admission the scalar, list, and tensor byte codecs share (the ruled `complex_abi`
/// carrier widths: 8, 16, 32, or 64 component bits).
pub(super) fn byte_aligned_complex_format(
    types: &TypeTable,
    ty: TypeId,
) -> Option<radix_types::FloatFormat> {
    types
        .complex_float_format(ty)
        .filter(|format| matches!(format.total_bits(), 8 | 16 | 32 | 64))
}

pub(super) fn complex_tensor_bytes_pair(types: &TypeTable, source: TypeId, target: TypeId) -> bool {
    fn complex_tensor(types: &TypeTable, ty: TypeId) -> bool {
        match resolve(types, ty) {
            Type::Tensor(element, _) => types.complex_component(*element).is_some(),
            _ => false,
        }
    }
    (is_b8_buffer(types, source) && complex_tensor(types, target))
        || (complex_tensor(types, source) && is_b8_buffer(types, target))
}

pub(super) fn complex_conversion_plan(
    types: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<ComplexPlan> {
    let src_fmt = types.complex_float_format(source);
    let dst_fmt = types.complex_float_format(target);
    let src_list_fmt = list_complex_format(types, source);
    let dst_list_fmt = list_complex_format(types, target);

    if let Some(dst_fmt) = dst_fmt {
        if src_fmt.is_some() {
            return Some(ComplexPlan::ComplexToComplex(dst_fmt));
        }
        if is_b8_buffer(types, source) {
            return Some(ComplexPlan::BytesToComplex(dst_fmt));
        }
        if types.binary_float_format(source).is_some() {
            return Some(ComplexPlan::FloatToComplex(dst_fmt));
        }
    }
    if let Some(src_fmt) = src_fmt
        && is_b8_buffer(types, target)
    {
        return Some(ComplexPlan::ComplexToBytes(src_fmt));
    }
    if let Some(dst_fmt) = dst_list_fmt
        && is_b8_buffer(types, source)
    {
        return Some(ComplexPlan::BytesToComplexList(dst_fmt));
    }
    if let Some(src_fmt) = src_list_fmt
        && is_b8_buffer(types, target)
    {
        return Some(ComplexPlan::ComplexListToBytes(src_fmt));
    }
    None
}

pub(super) fn target_collection_bound_supported(table: &TypeTable, target: TypeId) -> bool {
    match resolve(table, target) {
        Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity } => {
            matches!(table.get_index(*capacity), IndexExpr::Literal(_))
        }
        _ => true,
    }
}

pub(crate) fn complex_conversion_supported(table: &TypeTable, conversion: &MirConversion) -> bool {
    let target = conversion.target_ty.semantic_id();
    conversion.store.is_none()
        && target_collection_bound_supported(table, target)
        && match complex_conversion_plan(table, conversion.source_ty.semantic_id(), target) {
            Some(ComplexPlan::ComplexToComplex(_) | ComplexPlan::FloatToComplex(_)) => true,
            Some(
                ComplexPlan::BytesToComplex(fmt)
                | ComplexPlan::ComplexToBytes(fmt)
                | ComplexPlan::BytesToComplexList(fmt)
                | ComplexPlan::ComplexListToBytes(fmt),
            ) => fmt.total_bits().is_multiple_of(8),
            None => false,
        }
}

impl FunctionLower<'_, '_> {
    /// Reattach a tensor cell's declared narrow component format to its bridge pair.
    pub(super) fn complex_tensor_read_format(
        &mut self,
        value: Value,
        element: TypeId,
    ) -> Lowered<Value> {
        let Some(format) = self.state.input.types.complex_float_format(element) else {
            return Ok(value);
        };
        if format == radix_types::FloatFormat::F64 {
            return Ok(value);
        }
        let re = self
            .call_runtime(&abi::COMPLEX_RE, &[value])?
            .ok_or_else(|| Decline::new("complex tensor read re"))?;
        let im = self
            .call_runtime(&abi::COMPLEX_IM, &[value])?
            .ok_or_else(|| Decline::new("complex tensor read im"))?;
        let fmt = self
            .builder
            .ins()
            .iconst(types::I32, Self::pack_float_format(format));
        self.call_runtime(&abi::COMPLEX_NEW, &[re, im, fmt])?
            .ok_or_else(|| Decline::new("complex tensor read pair"))
    }

    fn has_collection_bound(&self, target: TypeId) -> bool {
        matches!(
            resolve(self.state.input.types, target),
            Type::BoundedBytes { .. } | Type::BoundedArray { .. } | Type::RangedArray { .. }
        )
    }

    pub(super) fn complex_target_bound_failure(
        &mut self,
        list: Value,
        target: TypeId,
    ) -> Lowered<Option<(Value, Failure)>> {
        match resolve(self.state.input.types, target).clone() {
            Type::BoundedBytes { capacity } => {
                let IndexExpr::Literal(bound) = self.state.input.types.get_index(capacity) else {
                    return Err(Decline::new("non-literal complex bounded octeti capacity"));
                };
                self.over_packed_capacity(
                    list,
                    Some(*bound),
                    Failure::Site {
                        message: trap_text::BYTES_TO_BOUNDED_FAILED,
                        variant: "Failed",
                        from: "bytes",
                        to: "bounded bytes",
                    },
                )
            }
            Type::BoundedArray { element, capacity } => {
                let IndexExpr::Literal(bound) = self.state.input.types.get_index(capacity) else {
                    return Err(Decline::new("non-literal complex bounded array capacity"));
                };
                let failure = Failure::Site {
                    message: trap_text::LIST_TO_BOUNDED_FAILED,
                    variant: "Failed",
                    from: label::LIST,
                    to: label::LIST,
                };
                if matches!(
                    resolve(self.state.input.types, element),
                    Type::Bits(radix_types::BitsWidth::B8)
                ) {
                    self.over_packed_capacity(list, Some(*bound), failure)
                } else {
                    self.over_capacity(list, Some(*bound), failure)
                }
            }
            Type::RangedArray {
                element, min, max, ..
            } => {
                if matches!(
                    resolve(self.state.input.types, element),
                    Type::Bits(radix_types::BitsWidth::B8)
                ) {
                    self.outside_ranged_packed_length(list, min, max)
                } else {
                    self.outside_ranged_length(list, min, max)
                }
            }
            _ => Ok(None),
        }
    }

    pub(super) fn complex_convert(
        &mut self,
        plan: ComplexPlan,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = if region.is_some() {
            None
        } else {
            conversion
                .recovery
                .as_ref()
                .map(|operand| self.scalar(operand))
                .transpose()?
        };
        let (raw_value, _) = self.scalar_wide(argument)?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        let endian_i32 = |this: &mut Self| -> Lowered<Value> {
            let is_be = conversion
                .params
                .iter()
                .any(|sym| this.state.input.interner.resolve(*sym) == "be");
            Ok(this.builder.ins().iconst(types::I32, i64::from(is_be)))
        };

        match plan {
            ComplexPlan::ComplexToComplex(dst_fmt) => {
                let re = self
                    .call_runtime(&abi::COMPLEX_RE, &[raw_value])?
                    .ok_or_else(|| Decline::new("complex cast re"))?;
                let im = self
                    .call_runtime(&abi::COMPLEX_IM, &[raw_value])?
                    .ok_or_else(|| Decline::new("complex cast im"))?;
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(dst_fmt));
                let out = self
                    .call_runtime(&abi::COMPLEX_NEW, &[re, im, fmt])?
                    .ok_or_else(|| Decline::new("complex cast new"))?;
                self.builder.def_var(variable, out);
                Ok(())
            }
            ComplexPlan::FloatToComplex(dst_fmt) => {
                let re = self.float_operand(argument)?;
                let im = self.builder.ins().f64const(0.0);
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(dst_fmt));
                let out = self
                    .call_runtime(&abi::COMPLEX_NEW, &[re, im, fmt])?
                    .ok_or_else(|| Decline::new("float to complex new"))?;
                self.builder.def_var(variable, out);
                Ok(())
            }
            ComplexPlan::BytesToComplex(dst_fmt) => {
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(dst_fmt));
                let be = endian_i32(self)?;
                let out = self
                    .call_runtime(&abi::COMPLEX_FROM_PACKED_BYTES, &[raw_value, fmt, be])?
                    .ok_or_else(|| Decline::new("complex from bytes result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let converted = self.finish_conversion(
                    out,
                    Some((
                        failed,
                        Failure::Site {
                            message: trap_text::BYTES_ENDIAN_WIDTH_MISMATCH,
                            variant: "Failed",
                            from: "bytes",
                            to: label::INT,
                        },
                    )),
                    recovery,
                    slot_rep,
                    region,
                )?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
            ComplexPlan::ComplexToBytes(src_fmt) => {
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(src_fmt));
                let be = endian_i32(self)?;
                let list = self
                    .call_runtime(&abi::COMPLEX_TO_PACKED_BYTES, &[raw_value, fmt, be])?
                    .ok_or_else(|| Decline::new("complex to bytes result"))?;
                let bound_failed =
                    self.complex_target_bound_failure(list, conversion.target_ty.semantic_id())?;
                let converted =
                    self.finish_conversion(list, bound_failed, recovery, slot_rep, region)?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
            ComplexPlan::BytesToComplexList(dst_fmt) => {
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(dst_fmt));
                let be = endian_i32(self)?;
                let list = self
                    .call_runtime(&abi::COMPLEX_LIST_FROM_PACKED_BYTES, &[raw_value, fmt, be])?
                    .ok_or_else(|| Decline::new("complex list from bytes result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let target_ty = conversion.target_ty.semantic_id();
                if self.has_collection_bound(target_ty) {
                    let list_ty = self.builder.func.dfg.value_type(list);
                    let fail_block = self.builder.create_block();
                    let ok_block = self.builder.create_block();
                    let done_block = self.builder.create_block();
                    self.builder.append_block_param(done_block, list_ty);
                    self.builder
                        .ins()
                        .brif(failed, fail_block, &[], ok_block, &[]);

                    self.builder.switch_to_block(fail_block);
                    let one = self.builder.ins().iconst(types::I8, 1);
                    let fail_val = self.finish_conversion(
                        list,
                        Some((
                            one,
                            Failure::Site {
                                message: trap_text::BITS_LIST_LENGTH_MISMATCH,
                                variant: "Failed",
                                from: "bits list",
                                to: "bits list",
                            },
                        )),
                        recovery,
                        slot_rep,
                        region,
                    )?;
                    self.builder
                        .ins()
                        .jump(done_block, &[BlockArg::Value(fail_val)]);

                    self.builder.switch_to_block(ok_block);
                    let bound_failed = self.complex_target_bound_failure(list, target_ty)?;
                    let ok_val =
                        self.finish_conversion(list, bound_failed, recovery, slot_rep, region)?;
                    self.builder
                        .ins()
                        .jump(done_block, &[BlockArg::Value(ok_val)]);

                    self.builder.switch_to_block(done_block);
                    let converted = self.builder.block_params(done_block)[0];
                    self.builder.def_var(variable, converted);
                } else {
                    let converted = self.finish_conversion(
                        list,
                        Some((
                            failed,
                            Failure::Site {
                                message: trap_text::BITS_LIST_LENGTH_MISMATCH,
                                variant: "Failed",
                                from: "bits list",
                                to: "bits list",
                            },
                        )),
                        recovery,
                        slot_rep,
                        region,
                    )?;
                    self.builder.def_var(variable, converted);
                }
                Ok(())
            }
            ComplexPlan::ComplexListToBytes(src_fmt) => {
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(src_fmt));
                let be = endian_i32(self)?;
                let list = self
                    .call_runtime(&abi::COMPLEX_LIST_TO_PACKED_BYTES, &[raw_value, fmt, be])?
                    .ok_or_else(|| Decline::new("complex list to bytes result"))?;
                let bound_failed =
                    self.complex_target_bound_failure(list, conversion.target_ty.semantic_id())?;
                let converted =
                    self.finish_conversion(list, bound_failed, recovery, slot_rep, region)?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
        }
    }
}
