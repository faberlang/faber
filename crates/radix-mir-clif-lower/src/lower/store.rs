//! Conversion entry points and store policy: `convert`, explicit conversions, optional
//! boxing, and the integer and decimal store checks a destination applies.

use super::convert::Failure;
use super::{
    BitsWidth, Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MirConversion,
    MirOperand, MirPlace, MirType, NumericWidth, Primitive, Reduction, Rep, Slot, StorePolicy,
    TrapCode, Type, Value, Variable, abi, bytes_tensor_conversion, bytes_u64_read,
    bytes_view_tensor_conversion, dynamic_collection_conversion, flat_tensor_conversion,
    is_byte_list, numeric_conversion, rep_of, resolve, sequence_conversion,
    tensor_array_conversion, tensor_bytes_conversion, tensor_integer_store,
    tensor_word_list_conversion, trap_text, types, u64_to_trapping_int, words_tensor_conversion,
    wrapping_u64_to_u64,
};
use crate::lower::conversion_payload::label;

/// A conversion from an optional scalar whose present payload has an ordinary numeric carrier.
/// Open-data optionals keep their dynamic boxing semantics and are handled by `numeric_conversion`.
pub(crate) fn optional_numeric_conversion(
    table: &radix_types::TypeTable,
    source: radix_types::TypeId,
    target: radix_types::TypeId,
) -> Option<(radix_types::TypeId, super::convert::Plan)> {
    let Type::Option(inner) = resolve(table, source) else {
        return None;
    };
    if matches!(
        resolve(table, *inner),
        Type::Option(_) | Type::Primitive(Primitive::Json | Primitive::Value)
    ) {
        return None;
    }
    if matches!(
        (resolve(table, *inner), resolve(table, target)),
        (Type::SizedNumeric(Primitive::Int, width), Type::Primitive(Primitive::Value))
            if width.is_wide_int()
    ) {
        return None;
    }
    numeric_conversion(table, *inner, target).map(|plan| (*inner, plan))
}

/// Carrier range for a witness-ranged integer conversion source.
///
/// A witness-ranged cell already holds a validated value within its declared width, so
/// as a conversion source it shares that width's carrier bounds (`u64` sources only
/// pair with a `u64` target, which `wide_to_u64_convert` handles).
pub(super) fn witness_source_range(width: NumericWidth, target_is_u64: bool) -> Option<(i64, i64)> {
    if width == NumericWidth::U64 && !target_is_u64 {
        return None;
    }
    let (low, high) = width.integer_range()?;
    Some((
        i64::try_from(low).ok()?,
        i64::try_from(high).unwrap_or(i64::MAX),
    ))
}

/// Unbounded `numerus <-> fractus` tensor retags keep the shared handle contract.
fn unbounded_numeric_tensor_retag(
    table: &radix_types::TypeTable,
    source: radix_types::TypeId,
    target: radix_types::TypeId,
) -> bool {
    let (Type::Tensor(from, _), Type::Tensor(to, _)) =
        (resolve(table, source), resolve(table, target))
    else {
        return false;
    };
    matches!(
        resolve(table, *from),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
    ) && matches!(
        resolve(table, *to),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
    )
}

impl FunctionLower<'_, '_> {
    /// Dispatch materialization/explicit conversion/store policy; only drains may omit
    /// destinations.
    pub(super) fn convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        args: &[MirOperand],
    ) -> Lowered<()> {
        self.note_byte_list_valor(destination, conversion, args);
        // Unsupported complex tensor formats must not fall through to dense byte codecs.
        if super::complex::complex_tensor_bytes_pair(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) && tensor_bytes_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        )
        .is_none()
            && bytes_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
            .is_none()
        {
            return Err(crate::lower::decline_not_yet!(
                "complex_tensor_bytes",
                "complex tensor byte conversion"
            ));
        }
        // A second operand carries the run-time extents of a byte image read as a tensor.
        // A witness-ended store instead carries its inclusive lo/hi ends as two operands.
        let (argument, shape, witness_bounds) = match args {
            [argument] => (argument, None, None),
            [argument, shape] => (argument, Some(shape), None),
            [argument, lo, hi]
                if matches!(
                    resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                    Type::WitnessRangedInt { .. }
                ) =>
            {
                (argument, None, Some((lo, hi)))
            }
            _ => return Err(Decline::new("conversion arity")),
        };
        if conversion.flavor == radix_mir_core::MirConversionFlavor::Shaped {
            return self.shaped_convert(destination, conversion, argument);
        }
        if conversion.store.is_none() && shape.is_none() && witness_bounds.is_none() {
            match resolve(self.state.input.types, conversion.target_ty.semantic_id()).clone() {
                Type::Field {
                    domain,
                    element,
                    layout: radix_types::FieldLayout::Compact,
                } => {
                    return self.compact_field_view_convert(
                        destination,
                        argument,
                        &domain,
                        element,
                    );
                }
                Type::Field {
                    domain,
                    element,
                    layout: radix_types::FieldLayout::Masked,
                } => {
                    return self.masked_field_view_convert(destination, argument, &domain, element);
                }
                Type::Record(_)
                    if matches!(
                        resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                        Type::Field {
                            layout: radix_types::FieldLayout::Masked,
                            ..
                        }
                    ) =>
                {
                    return self.masked_field_to_record_convert(destination, argument);
                }
                _ => {}
            }
        }
        // A checked sized view (a `WINDOW` descriptor) is the same borrowed carrier as a
        // `ref list<b8, size N>` parameter: decode and copy-out read it through the window.
        if self
            .operand_rep(argument)
            .is_ok_and(|rep| matches!(rep, Rep::ByteRef | Rep::ByteView))
        {
            let destination = destination
                .ok_or_else(|| Decline::new("byte-list carrier conversion destination"))?;
            let source = super::byte_ref::referent(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
            );
            if conversion.store.is_none()
                && let Some(plan @ super::convert::BytesTensor::Dense { .. }) =
                    bytes_tensor_conversion(
                        self.state.input.types,
                        source,
                        conversion.target_ty.semantic_id(),
                    )
            {
                return self.bytes_ref_to_tensor_convert(
                    destination,
                    conversion,
                    plan,
                    argument,
                    shape,
                );
            }
            if shape.is_some() || witness_bounds.is_some() {
                return Err(Decline::new("byte-list carrier conversion shape"));
            }
            return self.byte_ref_convert(destination, conversion, argument);
        }
        if super::matrix::matrix_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            let destination =
                destination.ok_or_else(|| Decline::new("matrix conversion without destination"))?;
            return self.matrix_convert(destination, conversion, argument);
        }
        if conversion.store.is_none()
            && let Some(plan) = tensor_bytes_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.tensor_bytes_convert(destination, conversion, argument, plan);
        }
        if conversion.recovery.is_none()
            && shape.is_none()
            && let Some((op, kind)) = super::tensor_float_to_int_conversion(
                self.state.input.types,
                Some(self.state.input.interner),
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
                &conversion.params,
            )
        {
            let (handle, _) = self.scalar(argument)?;
            let kind = self.builder.ins().iconst(types::I64, kind);
            let checked = op == 104
                && conversion.store.is_none()
                && self.abi.error_exit().accepts_conversion_failure();
            let result = if checked {
                let result = self
                    .call_runtime(&abi::device::TENSOR_NARROW_CHECKED, &[handle, kind])?
                    .ok_or_else(|| Decline::new("tensor narrowing result"))?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let failed = self.builder.ins().icmp(IntCC::Equal, result, zero);
                self.finish_conversion(
                    result,
                    Some((failed, Failure::NarrowTensor)),
                    None,
                    Rep::Tensor,
                    None,
                )?
            } else {
                let operation = self.builder.ins().iconst(types::I64, op);
                self.call_runtime(&abi::device::TENSOR_MAP, &[handle, operation, kind])?
                    .ok_or_else(|| Decline::new("tensor narrowing result"))?
            };
            return self.finish_collection(destination, (Some(result), Rep::Tensor));
        }
        if conversion.store.is_none()
            && shape.is_none()
            && witness_bounds.is_none()
            && let Some(destination) = destination
            && self.try_wide_limbs_explicit_convert(destination, conversion, argument)?
        {
            return Ok(());
        }
        if conversion.store.is_none()
            && shape.is_none()
            && (super::tensor_identity_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            ) || (conversion.params.is_empty()
                && unbounded_numeric_tensor_retag(
                    self.state.input.types,
                    conversion.source_ty.semantic_id(),
                    conversion.target_ty.semantic_id(),
                )))
        {
            let (handle, rep) = self.scalar(argument)?;
            if rep != Rep::Tensor {
                return Err(Decline::new("tensor identity source"));
            }
            return self.finish_collection(destination, (Some(handle), rep));
        }
        if conversion.params.is_empty()
            && shape.is_none()
            && let Some(kind) = super::tensor_float_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (handle, _) = self.scalar(argument)?;
            let operation = self.builder.ins().iconst(types::I64, 102);
            let kind = self.builder.ins().iconst(types::I64, kind);
            let result = self.call_runtime(&abi::device::TENSOR_MAP, &[handle, operation, kind])?;
            return self.finish_collection(destination, (result, Rep::Tensor));
        }
        if conversion.store.is_none()
            && conversion.params.is_empty()
            && shape.is_none()
            && let Some(kind) = super::tensor_integer_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (handle, _) = self.scalar(argument)?;
            let kind = self.builder.ins().iconst(types::I64, kind);
            let region = self.recovery_region(conversion);
            let recovery = match (&conversion.recovery, region) {
                (Some(operand), None) => Some(self.scalar(operand)?),
                _ => None,
            };
            let result = self
                .call_runtime(&abi::device::TENSOR_NARROW_CHECKED, &[handle, kind])?
                .ok_or_else(|| Decline::new("tensor narrowing result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, result, zero);
            let result = self.finish_conversion(
                result,
                Some((failed, Failure::NarrowTensor)),
                recovery,
                Rep::Tensor,
                region,
            )?;
            return self.finish_collection(destination, (Some(result), Rep::Tensor));
        }
        if conversion.store.is_none()
            && shape.is_none()
            && super::numeric_tensor_retag(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (handle, rep) = self.scalar(argument)?;
            if rep != Rep::Tensor {
                return Err(Decline::new("tensor identity source"));
            }
            return self.finish_collection(destination, (Some(handle), rep));
        }
        if conversion.store.is_none()
            && let Some(plan) = bytes_view_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.bytes_view_to_tensor_convert(
                destination,
                conversion,
                plan,
                argument,
                shape,
            );
        }
        if conversion.store.is_none()
            && let Some(plan) = bytes_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.bytes_to_tensor_convert(destination, conversion, plan, argument, shape);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && tensor_word_list_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
            .is_some()
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.tensor_words_convert(destination, argument);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && let Some(plan) = words_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.words_to_tensor_convert(destination, conversion, plan, argument);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && let Some(element) = flat_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.flat_to_tensor_convert(destination, conversion, element, argument);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && let Some(element) = tensor_array_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.tensor_to_list(destination, argument, element);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && super::tensor_representation_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (handle, rep) = self.scalar(argument)?;
            if rep != Rep::Tensor {
                return Err(Decline::new("tensor representation source"));
            }
            return self.finish_collection(destination, (Some(handle), rep));
        }
        if shape.is_some() {
            return Err(Decline::new("conversion shape operand"));
        }
        if conversion.store.is_none() && self.state.is_sermo_handle(conversion.source_ty) {
            return self.sermo_convert(destination, conversion, argument);
        }
        let Some(destination) = destination else {
            return Err(Decline::new("conversion without destination"));
        };
        match &conversion.store {
            None if self.boxes_conversion(destination, conversion)? => {
                self.convert_into_optional(destination, conversion, argument)
            }
            None => self.explicit_convert(destination, conversion, argument),
            Some(site) => {
                self.store_convert(destination, conversion, argument, site, witness_bounds)
            }
        }
    }

    /// Record whether a `valor` conversion's destination now holds a static byte list.
    ///
    /// A boxed `lista<b8>` and a boxed `list<value>` of small integers carry the
    /// same tagged cells, so the sermo runtime cannot recover the source type from
    /// the payload. The conversion that produced the box remembers it for the
    /// set-opener call, including an identity `valor` conversion that carries the
    /// same box through.
    fn note_byte_list_valor(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        args: &[MirOperand],
    ) {
        let Some(destination) = destination.filter(|place| place.projections.is_empty()) else {
            return;
        };
        let types = self.state.input.types;
        if !matches!(
            resolve(types, conversion.target_ty.semantic_id()),
            Type::Primitive(Primitive::Value)
        ) {
            return;
        }
        let source = resolve(types, conversion.source_ty.semantic_id());
        let byte_list = is_byte_list(types, conversion.source_ty.semantic_id())
            || (matches!(source, Type::Primitive(Primitive::Value))
                && args
                    .first()
                    .is_some_and(|operand| self.is_byte_list_valor(operand)));
        let slot = Self::base_slot(destination);
        if byte_list {
            self.protocol.byte_list_valors.insert(slot);
        } else {
            self.protocol.byte_list_valors.remove(&slot);
        }
    }

    /// Whether `operand` names a slot known to hold a `valor` box of a static byte list.
    pub(super) fn is_byte_list_valor(&self, operand: &MirOperand) -> bool {
        let slot = match operand {
            MirOperand::Temp(id) => Slot::Temp(*id),
            MirOperand::Place(place) if place.projections.is_empty() => Self::base_slot(place),
            _ => return false,
        };
        self.protocol.byte_list_valors.contains(&slot)
    }

    /// Whether a conversion's destination is an optional slot while the conversion yields a plain
    /// value (`return raw ↦ int` in a function that returns `int ∪ none`): the value must be
    /// boxed to be stored there. A target that is itself optional or open data already is.
    pub(super) fn boxes_conversion(
        &self,
        destination: &MirPlace,
        conversion: &MirConversion,
    ) -> Lowered<bool> {
        let (_, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Opt {
            return Ok(false);
        }
        let target = rep_of(self.state.input.types, conversion.target_ty)?;
        Ok(!matches!(target, Rep::Opt | Rep::Unit))
    }

    /// Lower a conversion into a scratch variable of the target's own representation, then box
    /// the result into the optional destination.
    ///
    /// A conversion with a lazy recovery region stores the destination along its own path, so it
    /// declines; the eager default and the failure return both leave the success path straight.
    pub(super) fn convert_into_optional(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        if self.recovery_region(conversion).is_some() {
            return Err(crate::lower::decline_not_yet!(
                "conversion_with_a_lazy_recovery_into_an_optional",
                "conversion with a lazy recovery into an optional",
            ));
        }
        let target = rep_of(self.state.input.types, conversion.target_ty)?;
        let Some(cl) = target.cl_type() else {
            return Err(crate::lower::decline_not_yet!(
                "conversion_into_an_optional",
                "conversion into an optional"
            ));
        };
        let slot = Self::base_slot(destination);
        let scratch = self.builder.declare_var(cl);
        let previous = self
            .slots
            .override_binding(slot, scratch, target)
            .ok_or_else(|| Decline::new(format!("undeclared storage slot {slot:?}")))?;
        let lowered = self.explicit_convert(destination, conversion, argument);
        let stored = previous.var();
        self.slots.restore_binding(slot, previous);
        lowered?;
        let converted = self.builder.use_var(scratch);
        let boxed = self.wrap_some(converted, target)?;
        self.builder.def_var(stored, boxed);
        Ok(())
    }

    /// Box dynamic data, plan numeric/sequence conversions or render text; unsupported pairs
    /// decline.
    pub(super) fn explicit_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        if conversion.store.is_none()
            && let Some((inner, plan)) = super::optional_numeric_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (optional, rep) = self.scalar(argument)?;
            if rep != Rep::Opt {
                return Err(Decline::new("optional numeric conversion source"));
            }
            let value = self
                .call_runtime(&abi::OPT_BITS, &[optional])?
                .ok_or_else(|| Decline::new("optional numeric payload"))?;
            let mut unwrapped = conversion.clone();
            unwrapped.source_ty = MirType::semantic(inner);
            let (variable, _) = self.place_slot(destination)?;
            return self.numeric_convert(
                plan,
                &unwrapped,
                value,
                variable,
                self.int_carriers.is_wide_slot(Self::base_slot(destination)),
            );
        }
        if conversion.store.is_none()
            && conversion.params.is_empty()
            && let Some(
                plan @ (super::convert::WordsPlan::ListWordsToB32List(_)
                | super::convert::WordsPlan::B32ListToListWords(_)),
            ) = super::convert::words_conversion_plan(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            return self.words_convert(plan, destination, conversion, argument);
        }
        if let Some(plan) = sequence_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) && (!matches!(plan, super::convert::Seq::Pack { .. })
            || self.has_radix_hint(&conversion.params))
        {
            let (mut value, rep) = self.scalar_wide(argument)?;
            if matches!(plan, super::convert::Seq::WriteScalar { .. })
                && rep == Rep::Int
                && self.is_wide(value)
                && super::is_trapping_u64(resolve(
                    self.state.input.types,
                    conversion.source_ty.semantic_id(),
                ))
            {
                value = self.u64_pattern(value)?;
            }
            let (variable, _) = self.place_slot(destination)?;
            return self.sequence_convert(plan, conversion, value, variable, rep);
        }
        if matches!(
            resolve(self.state.input.types, conversion.source_ty.semantic_id()),
            Type::Bits(BitsWidth::B64)
        ) && super::is_trapping_u64(resolve(
            self.state.input.types,
            conversion.target_ty.semantic_id(),
        )) {
            // The pattern's upper half does not fit the `i64` carrier, so the value is
            // zero-extended into an exact slot, which only a plan-checked flow may own.
            if !self.int_carriers.is_bit_pattern_active()
                || !self.int_carriers.is_wide_slot(Self::base_slot(destination))
            {
                return Err(crate::lower::decline_not_yet!(
                    "b64_to_u64_conversion",
                    "b64 to u64 conversion"
                ));
            }
            let (pattern, _) = self.scalar(argument)?;
            let exact = self.builder.ins().uextend(types::I128, pattern);
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, exact);
            return Ok(());
        }
        if conversion.store.is_none()
            && wrapping_u64_to_u64(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            if !self.int_carriers.is_wide_slot(Self::base_slot(destination)) {
                return Err(crate::lower::decline_not_yet!(
                    "wrapping_u64_to_u64_without_exact_flow",
                    "wrapping u64 to u64 without exact flow"
                ));
            }
            let (value, rep) = self.scalar_wide(argument)?;
            if rep != Rep::Int || !self.is_wide(value) {
                return Err(Decline::new("wrapping u64 exact conversion carrier"));
            }
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, value);
            return Ok(());
        }
        if bytes_u64_read(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            return self.bytes_to_u64_convert(destination, conversion, argument);
        }
        if conversion.store.is_none()
            && let Some(plan) = super::convert::words_conversion_plan(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            return self.words_convert(plan, destination, conversion, argument);
        }
        if conversion.store.is_none()
            && let Some(plan) = super::convert::pages_conversion_plan(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            return self.pages_convert(plan, destination, conversion, argument);
        }
        if conversion.store.is_none()
            && let Some(plan) = super::complex::complex_conversion_plan(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            return self.complex_convert(plan, destination, conversion, argument);
        }
        // An exact `u64` converted to a trapping integer checks its range in full; every other
        // integer operand narrows to the `i64` carrier as it is read.
        let (value, rep) = self.scalar_wide(argument)?;
        if rep == Rep::Int
            && self.is_wide(value)
            && super::is_trapping_u64(resolve(
                self.state.input.types,
                conversion.target_ty.semantic_id(),
            ))
            && matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, _)
                    | Type::RangedInt { .. }
                    | Type::WitnessRangedInt { .. }
                    | Type::SaturatingWord(_)
            )
        {
            let (variable, _) = self.place_slot(destination)?;
            let wide = self.int_carriers.is_wide_slot(Self::base_slot(destination));
            return self.wide_to_u64_convert(conversion, value, variable, wide);
        }
        if rep == Rep::Int
            && self.is_wide(value)
            && let Some(to) = u64_to_trapping_int(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (variable, _) = self.place_slot(destination)?;
            return self.wide_u64_to_int_convert(conversion, value, to, variable);
        }
        // Preserve the entire unsigned carrier when boxing it as open data.
        // The generic integer conversion narrows to signed i64 before boxing.
        if rep == Rep::Int
            && super::u64_value_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let bits = self.u64_pattern(value)?;
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_U64);
            let boxed = self
                .call_runtime(&abi::DYN_BOX, &[tag, bits])?
                .ok_or_else(|| Decline::new("open data result"))?;
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
        // An optional JSON null marker must not escape into ordinary open data.
        // Both absence and a present null map to the ordinary value null here.
        if rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Value)
            )
            && self
                .state
                .input
                .types
                .nullable_inner(conversion.source_ty.semantic_id())
                .is_some_and(|inner| {
                    matches!(
                        resolve(self.state.input.types, inner),
                        Type::Primitive(Primitive::Json)
                    )
                })
        {
            let value = self.optional_json_payload(value)?;
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, value);
            return Ok(());
        }
        if rep == Rep::Opt
            && let Some(inner) = self
                .state
                .input
                .types
                .nullable_inner(conversion.source_ty.semantic_id())
            && let Some(plan) = numeric_conversion(
                self.state.input.types,
                inner,
                conversion.target_ty.semantic_id(),
            )
        {
            return self.optional_numeric_convert(destination, conversion, value, plan);
        }
        let value = if rep == Rep::Int && target_rep != Rep::Text {
            self.conversion_source_int(conversion, value)?
        } else {
            value
        };
        let (variable, slot_rep) = self.place_slot(destination)?;
        if rep == Rep::Set && slot_rep == Rep::List {
            let keys = self
                .call_runtime(&abi::MAP_KEYS, &[value])?
                .ok_or_else(|| Decline::new("set keys result"))?;
            self.builder.def_var(variable, keys);
            return Ok(());
        }
        // A struct read as `json` becomes an object of its fields, not a boxed record.
        if rep == Rep::Record
            && slot_rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::Struct(_)
            )
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Json)
            )
        {
            return self.struct_json_convert(conversion, value, variable);
        }
        // Decode an open-data document as a struct, or unwrap a value already carrying that
        // exact nominal record. Collection-only records keep their map/set field-tag decoder;
        // it also checks for an already-boxed record before treating its payload as a map.
        if rep == Rep::Opt
            && slot_rep == Rep::Record
            && matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::Primitive(Primitive::Json | Primitive::Value)
            )
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Struct(_)
            )
        {
            let target = resolve(self.state.input.types, conversion.target_ty.semantic_id());
            if matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::Primitive(Primitive::Value)
            ) && let Type::Struct(def) = target
                && self
                    .state
                    .input
                    .structs
                    .fields
                    .get(def)
                    .is_some_and(|fields| {
                        let has_wide = fields.values().any(|field_ty| {
                            rep_of(self.state.input.types, *field_ty)
                                .ok()
                                .and_then(super::wide_limbs::wide_rep_bits)
                                .is_some()
                        });
                        fields.values().all(|field_ty| {
                            matches!(
                                resolve(self.state.input.types, field_ty.semantic_id()),
                                Type::Array(_) | Type::Map(..) | Type::Set(_)
                            ) || (has_wide
                                && rep_of(self.state.input.types, *field_ty).ok().is_some_and(
                                    |rep| {
                                        matches!(rep, Rep::Int | Rep::Float | Rep::Bool)
                                            || super::wide_limbs::wide_rep_bits(rep).is_some()
                                    },
                                ))
                        })
                    })
            {
                return self.valor_struct_convert(conversion, value, variable);
            }
            return self.struct_json_decode(conversion, value, variable);
        }
        if rep == Rep::Tensor
            && slot_rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Value)
            )
        {
            return self.tensor_valor_convert(conversion, value, variable);
        }
        // The operand carrier, not its declared open-data type, selects the payload tag.
        if rep != Rep::Opt
            && slot_rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Json | Primitive::Value)
            )
        {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            let bits = self.element_bits_unpinned(value, rep)?;
            let boxed = self
                .call_runtime(&abi::DYN_BOX, &[tag, bits])?
                .ok_or_else(|| Decline::new("open data result"))?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        // The same box, read under the other open-data name: identity for a type onto itself,
        // and for a json document read as `value` (which accepts every document).
        let source = resolve(self.state.input.types, conversion.source_ty.semantic_id());
        let target = resolve(self.state.input.types, conversion.target_ty.semantic_id());
        // EDGE: a struct converted onto its own type keeps its record handle, as a plain copy does.
        if rep == Rep::Record
            && slot_rep == Rep::Record
            && source == target
            && matches!(target, Type::Struct(_))
        {
            self.builder.def_var(variable, value);
            return Ok(());
        }
        if rep == Rep::Opt
            && slot_rep == Rep::Opt
            && (source == target
                || matches!(
                    (source, target),
                    (
                        Type::Primitive(Primitive::Json),
                        Type::Primitive(Primitive::Value)
                    )
                ))
            && matches!(target, Type::Primitive(Primitive::Json | Primitive::Value))
        {
            self.builder.def_var(variable, value);
            return Ok(());
        }
        if rep == Rep::Opt
            && slot_rep == Rep::Record
            && matches!(source, Type::Primitive(Primitive::Value))
            && matches!(target, Type::Struct(_))
        {
            return self.valor_struct_convert(conversion, value, variable);
        }
        if rep == Rep::Opt
            && slot_rep == Rep::Map
            && (matches!(source, Type::Primitive(Primitive::Json | Primitive::Value))
                || self
                    .state
                    .input
                    .types
                    .nullable_inner(conversion.source_ty.semantic_id())
                    .is_some_and(|inner| {
                        matches!(
                            resolve(self.state.input.types, inner),
                            Type::Primitive(Primitive::Value)
                        )
                    }))
        {
            return self.open_map_convert(conversion, value, variable);
        }
        if rep == Rep::Opt
            && slot_rep == Rep::Opt
            && (matches!(source, Type::Primitive(Primitive::Value))
                || matches!(source, Type::Option(inner) if matches!(resolve(self.state.input.types, *inner), Type::Primitive(Primitive::Value))))
            && matches!(target, Type::Primitive(Primitive::Json))
        {
            return self.open_json_convert(conversion, value, variable);
        }
        if rep == Rep::Opt
            && matches!(slot_rep, Rep::List | Rep::PackedBytes)
            && (matches!(source, Type::Primitive(Primitive::Value))
                || self
                    .state
                    .input
                    .types
                    .nullable_inner(conversion.source_ty.semantic_id())
                    .is_some_and(|inner| {
                        matches!(
                            resolve(self.state.input.types, inner),
                            Type::Primitive(Primitive::Value)
                        )
                    }))
            && matches!(
                target,
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Primitive(Primitive::Bytes)
                    | Type::BoundedBytes { .. }
            )
        {
            return self.open_list_convert(conversion, value, variable);
        }
        let dynamic_integer_collection = match (&source, &target) {
            (Type::Array(from), Type::Array(to)) => {
                matches!(
                    resolve(self.state.input.types, *from),
                    Type::Primitive(Primitive::Value)
                ) && matches!(
                    resolve(self.state.input.types, *to),
                    Type::Primitive(Primitive::Int | Primitive::Signed)
                )
            }
            (Type::Map(from_key, from_value), Type::Map(to_key, to_value)) => {
                self.state.input.types.equals(*from_key, *to_key)
                    && matches!(
                        resolve(self.state.input.types, *from_value),
                        Type::Primitive(Primitive::Value)
                    )
                    && matches!(
                        resolve(self.state.input.types, *to_value),
                        Type::Primitive(Primitive::Int | Primitive::Signed)
                    )
            }
            _ => false,
        };
        if dynamic_integer_collection && conversion.recovery.is_some() {
            if self.recovery_region(conversion).is_some() {
                return Err(crate::lower::decline_not_yet!(
                    "lazy_dynamic_collection_fallback",
                    "lazy dynamic collection fallback"
                ));
            }
            let fallback = conversion
                .recovery
                .as_ref()
                .ok_or_else(|| Decline::new("dynamic collection fallback"))?;
            let (fallback, fallback_rep) = self.scalar(fallback)?;
            let (symbol, want) = match (&source, &target) {
                (Type::Array(_), Type::Array(_)) if fallback_rep == Rep::List => {
                    (&abi::DYN_LIST_INT_DEFAULT, Rep::List)
                }
                (Type::Map(..), Type::Map(..)) if fallback_rep == Rep::Map => {
                    (&abi::DYN_MAP_INT_DEFAULT, Rep::Map)
                }
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "dynamic_collection_fallback_representation",
                        "dynamic collection fallback representation",
                    ));
                }
            };
            let converted = self
                .call_runtime(symbol, &[value, fallback])?
                .ok_or_else(|| Decline::new("dynamic collection conversion result"))?;
            if slot_rep != want {
                return Err(Decline::new("dynamic collection result representation"));
            }
            self.builder.def_var(variable, converted);
            return Ok(());
        }
        if let Some(kind) = dynamic_collection_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            let kind = self.builder.ins().iconst(types::I32, kind);
            let region = self.recovery_region(conversion);
            let recovery = match (&conversion.recovery, region) {
                (Some(operand), None) => Some(self.scalar(operand)?),
                _ => None,
            };
            let (collection, failure, result_rep) = match (rep, slot_rep) {
                (Rep::List, Rep::List) => {
                    let list = self
                        .call_runtime(&abi::LIST_SCALAR_CONVERT, &[value, kind])?
                        .ok_or_else(|| Decline::new("typed list conversion result"))?;
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let failed = self.builder.ins().icmp(IntCC::Equal, list, zero);
                    (list, failed, Rep::List)
                }
                (Rep::Map, Rep::Map) => {
                    let map = self
                        .call_runtime(&abi::MAP_SCALAR_CONVERT, &[value, kind])?
                        .ok_or_else(|| Decline::new("typed map conversion result"))?;
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let failed = self.builder.ins().icmp(IntCC::Equal, map, zero);
                    (map, failed, Rep::Map)
                }
                _ => return Err(Decline::new("dynamic collection conversion representation")),
            };
            let conversion_failure = if result_rep == Rep::List {
                Failure::conversion("Failed", "valor", "lista")
            } else {
                Failure::conversion("Failed", "valor", "tabula")
            };
            let converted = self.finish_conversion(
                collection,
                Some((failure, conversion_failure)),
                recovery,
                result_rep,
                region,
            )?;
            self.builder.def_var(variable, converted);
            return Ok(());
        }
        if rep == Rep::Tensor
            && slot_rep == Rep::Tensor
            && super::tensor_identity_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            self.builder.def_var(variable, value);
            return Ok(());
        }
        if conversion.store.is_none()
            && conversion.params.is_empty()
            && let Some(
                plan @ (super::convert::WordsPlan::ListWordsToB32List(_)
                | super::convert::WordsPlan::B32ListToListWords(_)),
            ) = super::convert::words_conversion_plan(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            return self.words_convert(plan, destination, conversion, argument);
        }
        if let Some(plan) = sequence_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) && (!matches!(plan, super::convert::Seq::Pack { .. })
            || self.has_radix_hint(&conversion.params))
        {
            return self.sequence_convert(plan, conversion, value, variable, rep);
        }
        if let Some(plan) = numeric_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            return self.numeric_convert(
                plan,
                conversion,
                value,
                variable,
                self.int_carriers.is_wide_slot(Self::base_slot(destination)),
            );
        }
        if slot_rep != Rep::Text || rep == Rep::Unit {
            return Err(crate::lower::decline_not_yet!(
                "explicit_conversion",
                "explicit conversion"
            ));
        }
        self.refuse_nested_tuple_display(argument)?;
        let narrow = self.float_narrow(argument);
        let rendered = self.render_text_operand(value, rep, argument, narrow, false)?;
        self.builder.def_var(variable, rendered);
        Ok(())
    }

    /// Apply typed policies once, round float cells, retain matching carriers.
    pub(super) fn store_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
        site: &radix_hir::HirStoreSite,
        witness_bounds: Option<(&MirOperand, &MirOperand)>,
    ) -> Lowered<()> {
        if let Some(width) = tensor_integer_store(self.state.input.types, conversion) {
            let (handle, _) = self.scalar(argument)?;
            let Type::Tensor(element, _) =
                resolve(self.state.input.types, conversion.target_ty.semantic_id())
            else {
                return Err(Decline::new("integer tensor store target"));
            };
            // TARGET: the store check must observe the declared target width, not the collapsed
            // cell carrier (see `tensor_store_kind_code`).
            let kind = super::tensor_store_kind_code(self.state.input.types, *element).ok_or_else(
                || {
                    crate::lower::decline_not_yet!(
                        "integer_tensor_store_kind",
                        "integer tensor store kind"
                    )
                },
            )?;
            let slot = site
                .slot
                .map(|slot| self.state.input.interner.resolve(slot));
            let mut suffix = radix_mir_core::store_trap::store_trap_suffix(
                site,
                slot,
                &width.faber_marker(),
                false,
            );
            suffix.push_str(" (integer overflow)");
            let data = self.state.string_data(suffix.as_bytes())?;
            let global = self
                .state
                .module
                .declare_data_in_func(data, self.builder.func);
            let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
            let length = self
                .builder
                .ins()
                .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
            let kind = self.builder.ins().iconst(types::I64, kind);
            let stored =
                self.call_runtime(&abi::device::TENSOR_STORE, &[handle, kind, pointer, length])?;
            return self.define_result(destination, stored, Rep::Tensor);
        }
        let (value, rep) = self.scalar_wide(argument)?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if matches!(rep, Rep::WideInt(_)) || matches!(slot_rep, Rep::WideInt(_)) {
            if slot_rep == Rep::Inf {
                let big = self.inf_operand(value, rep)?;
                self.builder.def_var(variable, big);
                return Ok(());
            }
            return self.wide_limbs_implicit_store(
                site,
                conversion.target_ty,
                value,
                rep,
                variable,
                destination,
                witness_bounds,
            );
        }
        if rep == Rep::Inf && slot_rep == Rep::Int {
            return self.inf_int_store(site, conversion.target_ty, value, variable, destination);
        }
        if rep == Rep::Int && slot_rep == Rep::Inf {
            let big = self.inf_operand(value, rep)?;
            self.builder.def_var(variable, big);
            return Ok(());
        }
        if matches!(rep, Rep::Bits(_))
            && slot_rep == Rep::Int
            && let Some(plan) = numeric_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            return self.numeric_convert(
                plan,
                conversion,
                value,
                variable,
                self.int_carriers.is_wide_slot(Self::base_slot(destination)),
            );
        }
        if rep == Rep::Float
            && slot_rep == Rep::Int
            && let Some(plan) = numeric_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            // A destination-typed rounding conversion (`let i8 a ← ⌊x⌉`) rounds here and lets
            // `int_store` enforce the declared width and policy, so an out-of-range value traps
            // with the store's message rather than a conversion failure.
            let value = self.float_to_int_store(plan, conversion, value, site)?;
            let wide = self.int_carriers.is_wide_slot(Self::base_slot(destination));
            let bounds = match witness_bounds {
                Some((lo, hi)) => {
                    let (lo, _) = self.scalar_wide(lo)?;
                    let (hi, _) = self.scalar_wide(hi)?;
                    Some((lo, hi))
                }
                None => None,
            };
            let stored = self.int_store(site, conversion.target_ty, value, wide, bounds)?;
            self.builder.def_var(variable, stored);
            return Ok(());
        }
        let wide_slot = self.int_carriers.is_wide_slot(Self::base_slot(destination));
        let (value, rep) = if rep == Rep::Int && slot_rep == Rep::Dec {
            (self.decimal_operand(value, rep, true)?, Rep::Dec)
        } else {
            (value, rep)
        };
        if rep == Rep::Dec && slot_rep == Rep::Dec {
            let stored = self.decimal_store(site, conversion.target_ty, value)?;
            self.builder.def_var(variable, stored);
            return Ok(());
        }
        let stored = match (rep, slot_rep) {
            (Rep::Int, Rep::Int) => {
                let bounds = match witness_bounds {
                    Some((lo, hi)) => {
                        let (lo, _) = self.scalar_wide(lo)?;
                        let (hi, _) = self.scalar_wide(hi)?;
                        Some((lo, hi))
                    }
                    None => None,
                };
                self.int_store(site, conversion.target_ty, value, wide_slot, bounds)?
            }
            (Rep::Int, Rep::Float) => {
                let resolved_source =
                    resolve(self.state.input.types, conversion.source_ty.semantic_id());
                let unsigned = super::is_trapping_u64(resolved_source)
                    || matches!(
                        resolved_source,
                        Type::ModularWord(NumericWidth::U64)
                            | Type::SaturatingWord(NumericWidth::U64)
                            | Type::RangedInt {
                                width: NumericWidth::U64,
                                ..
                            }
                    );
                let float = if unsigned {
                    let integer = if self.is_wide(value) {
                        self.builder.ins().ireduce(types::I64, value)
                    } else {
                        value
                    };
                    self.builder.ins().fcvt_from_uint(types::F64, integer)
                } else {
                    let integer = if self.is_wide(value) {
                        self.narrow(value)?
                    } else {
                        value
                    };
                    self.builder.ins().fcvt_from_sint(types::F64, integer)
                };
                let stored = self.round_float_cell(float, conversion.target_ty)?;
                self.apply_float_store_policy(stored, stored, site, conversion.target_ty)?
            }
            (Rep::Bits(from), Rep::Int) => {
                let mask = self.builder.ins().iconst(types::I64, from.mask_i64());
                self.builder.ins().band(value, mask)
            }
            (Rep::Int, Rep::Bits(to)) => {
                let mask = self.builder.ins().iconst(types::I64, to.mask_i64());
                self.builder.ins().band(value, mask)
            }
            (Rep::Float, Rep::Float) => {
                // Typed stores enforce declared precision and any float store policy.
                let stored = self.round_float_cell(value, conversion.target_ty)?;
                self.apply_float_store_policy(value, stored, site, conversion.target_ty)?
            }
            (Rep::Bool, Rep::Bool)
            | (Rep::Text, Rep::Text)
            | (Rep::List, Rep::List)
            | (Rep::Record, Rep::Record)
            | (Rep::Opt, Rep::Opt)
            | (Rep::Map, Rep::Map)
            | (Rep::Set, Rep::Set)
            | (Rep::Func, Rep::Func)
            | (Rep::Tuple, Rep::Tuple)
            | (Rep::Tensor, Rep::Tensor) => value,
            (Rep::Bits(from), Rep::Bits(to)) if from == to => value,
            _ => return Err(Decline::new("conversion between representations")),
        };
        let stored = if rep == Rep::Int {
            self.fit_int(stored, wide_slot)?
        } else {
            stored
        };
        self.define_slot(variable, stored);
        Ok(())
    }

    /// Enforce unranged float conversion policy after target-width rounding.
    ///
    /// Ranged floats are handled separately by [`Self::finish_ranged_float_conversion`] so a
    /// failable source conversion (such as text parsing) keeps its conversion failure distinct
    /// from the exit-70 float-store trap when parsing succeeds with an out-of-range value.
    pub(super) fn apply_float_conversion_policy(
        &mut self,
        target: super::convert::Num,
        mut converted: Value,
        mut failed: Option<(Value, super::convert::Failure)>,
    ) -> Lowered<(Value, Option<(Value, super::convert::Failure)>)> {
        use super::convert::{Failure, Num};
        use radix_types::FloatPolicy;
        if let Num::PolicyFloat(policy, width) = target {
            // All explicit conversions land in the f64 carrier. Reapply the target precision
            // before enforcing its policy, including int/bool/runtime conversions that did not
            // perform their own narrow-width round trip.
            converted = match (policy, width) {
                (FloatPolicy::Saturating, NumericWidth::FloatBits(format)) => {
                    self.saturating_round_param_float(converted, format)?
                }
                _ => self.round_float_width(converted, width)?,
            };
            match policy {
                FloatPolicy::Trapping => {
                    let policy_failed = self.trapping_float_failure(converted);
                    failed = Some(match failed {
                        Some((prev_failed, message)) => {
                            (self.builder.ins().bor(prev_failed, policy_failed), message)
                        }
                        None => (
                            policy_failed,
                            Failure::Site {
                                message: trap_text::NUMERUS_OVERFLOW,
                                variant: "OutOfRange",
                                from: label::INT,
                                to: label::INT,
                            },
                        ),
                    });
                }
                FloatPolicy::Saturating => {
                    if let Some(format) = width.float_format() {
                        let display = format!("saturating<{}>", width.faber_spelling("float"));
                        let nan = self
                            .builder
                            .ins()
                            .fcmp(FloatCC::Unordered, converted, converted);
                        converted = self.clamp_ranged_float(
                            converted,
                            width,
                            format.min_finite().to_bits(),
                            format.max_finite().to_bits(),
                            true,
                        );
                        let range_failure = Failure::FloatStore {
                            value: converted,
                            suffix: format!(" does not fit in `{display}`"),
                            narrow: width == NumericWidth::F32,
                        };
                        failed = Some(match failed {
                            Some((prev_failed, message)) => {
                                (self.builder.ins().bor(prev_failed, nan), message)
                            }
                            None => (nan, range_failure),
                        });
                    }
                }
            }
        }
        Ok((converted, failed))
    }

    /// Finish an explicit conversion targeting a ranged float cell (`Num::RangedFloat`).
    ///
    /// When no recovery (`⊥`) is present and the source conversion itself can fail (for example
    /// text-to-float parsing), emits the source failure check first so parse failures retain their
    /// conversion diagnostic and valid parsed values fall through to the range/NaN check with its
    /// own exit-70 float-store trap naming the target range.
    pub(super) fn finish_ranged_float_conversion(
        &mut self,
        target: super::convert::Num,
        mut converted: Value,
        source_failed: Option<(Value, super::convert::Failure)>,
        recovery: Option<(Value, Rep)>,
        region: Option<cranelift_codegen::ir::Block>,
    ) -> Lowered<Value> {
        use super::convert::{Failure, Num};
        use radix_types::FloatPolicy;
        let Num::RangedFloat(policy, width, lo, hi, hi_inclusive) = target else {
            return Err(Decline::new("non-ranged float conversion target"));
        };
        let source_failed = if recovery.is_none() && region.is_none() {
            if let Some((src_flag, src_failure)) = source_failed {
                self.raise(src_flag, src_failure)?;
            }
            None
        } else {
            source_failed
        };
        converted = match (policy, width) {
            (FloatPolicy::Saturating, NumericWidth::FloatBits(format)) => {
                self.saturating_round_param_float(converted, format)?
            }
            _ => self.round_float_width(converted, width)?,
        };
        let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
        let range_failure = Failure::FloatStore {
            value: converted,
            suffix: format!(" does not fit in `{display}`"),
            narrow: width == NumericWidth::F32,
        };
        let policy_failed = match policy {
            FloatPolicy::Trapping => {
                self.ranged_float_out_of_range(converted, lo, hi, hi_inclusive)
            }
            FloatPolicy::Saturating => {
                let nan = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::Unordered, converted, converted);
                converted = self.clamp_ranged_float(converted, width, lo, hi, hi_inclusive);
                nan
            }
        };
        let combined = match source_failed {
            Some((src_flag, src_failure)) => {
                (self.builder.ins().bor(src_flag, policy_failed), src_failure)
            }
            None => (policy_failed, range_failure),
        };
        self.finish_conversion(converted, Some(combined), recovery, Rep::Float, region)
    }

    /// Check a width-rounded f64 carrier for NaN or either infinity.
    fn trapping_float_failure(&mut self, value: Value) -> Value {
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let magnitude = self.builder.ins().fabs(value);
        let limit = self.builder.ins().f64const(f64::INFINITY);
        let at_limit = self.builder.ins().fcmp(FloatCC::Equal, magnitude, limit);
        self.builder.ins().bor(nan, at_limit)
    }

    /// Enforce unranged finiteness or ranged float store policy on a width-rounded float value.
    fn apply_float_store_policy(
        &mut self,
        raw_value: Value,
        stored: Value,
        site: &radix_hir::HirStoreSite,
        target_ty: MirType,
    ) -> Lowered<Value> {
        if let Some((policy, width, lo, hi, hi_inclusive)) = self
            .state
            .input
            .types
            .ranged_float_parts(target_ty.semantic_id())
        {
            let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
            return match policy {
                radix_types::FloatPolicy::Trapping => {
                    let failed = self.ranged_float_out_of_range(stored, lo, hi, hi_inclusive);
                    self.trap_float_store_cond(failed, stored, site, &display)?;
                    Ok(stored)
                }
                radix_types::FloatPolicy::Saturating => {
                    let nan = self.builder.ins().fcmp(FloatCC::Unordered, stored, stored);
                    self.trap_float_store_cond(nan, stored, site, &display)?;
                    Ok(self.clamp_ranged_float(stored, width, lo, hi, hi_inclusive))
                }
            };
        }
        if let Type::PolicyFloat(policy, width) =
            resolve(self.state.input.types, target_ty.semantic_id())
        {
            match policy {
                radix_types::FloatPolicy::Trapping => {
                    self.trap_float_store_if(raw_value, stored, site, *width)?;
                }
                radix_types::FloatPolicy::Saturating => {
                    if let Some(format) = width.float_format() {
                        let display = format!("saturating<{}>", width.faber_spelling("float"));
                        let nan = self.builder.ins().fcmp(FloatCC::Unordered, stored, stored);
                        self.trap_float_store_cond(nan, stored, site, &display)?;
                        return Ok(self.clamp_ranged_float(
                            stored,
                            *width,
                            format.min_finite().to_bits(),
                            format.max_finite().to_bits(),
                            true,
                        ));
                    }
                }
            }
        }
        Ok(stored)
    }

    /// True when `value` is NaN or outside the ranged float interval.
    ///
    /// IEEE comparisons treat `-0.0 == 0.0`, so `-0.0` is inside `0.0…1.0` and outside `-1.0‥0.0`.
    /// Any NaN makes both ordered comparisons false, so negating their conjunction catches NaN too.
    pub(super) fn ranged_float_out_of_range(
        &mut self,
        value: Value,
        lo_bits: u64,
        hi_bits: u64,
        hi_inclusive: bool,
    ) -> Value {
        let lo = self.builder.ins().f64const(f64::from_bits(lo_bits));
        let hi = self.builder.ins().f64const(f64::from_bits(hi_bits));
        let above_lo = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, value, lo);
        let hi_cc = if hi_inclusive {
            FloatCC::LessThanOrEqual
        } else {
            FloatCC::LessThan
        };
        let below_hi = self.builder.ins().fcmp(hi_cc, value, hi);
        let in_range = self.builder.ins().band(above_lo, below_hi);
        let one = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().bxor(in_range, one)
    }

    /// Clamp a non-NaN float into `[lo, hi']`, preserving `-0.0` when it already lies in range.
    ///
    /// EDGE: explicit IEEE `<` / `>` comparisons with `select` are used instead of `fmax`/`fmin`
    /// because Cranelift's `fmax(-0.0, +0.0)` normalizes `-0.0` to `+0.0`.
    pub(super) fn clamp_ranged_float(
        &mut self,
        value: Value,
        width: NumericWidth,
        lo_bits: u64,
        hi_bits: u64,
        hi_inclusive: bool,
    ) -> Value {
        let lo = self.builder.ins().f64const(f64::from_bits(lo_bits));
        let hi_clamp =
            self.builder
                .ins()
                .f64const(ranged_float_clamp_upper(width, hi_bits, hi_inclusive));
        let below = self.builder.ins().fcmp(FloatCC::LessThan, value, lo);
        let raised = self.builder.ins().select(below, lo, value);
        let above = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThan, raised, hi_clamp);
        self.builder.ins().select(above, hi_clamp, raised)
    }

    /// Trap non-finite values at trapping-float stores after applying the cell's width.
    pub(super) fn trap_float_store_if(
        &mut self,
        value: Value,
        stored: Value,
        site: &radix_hir::HirStoreSite,
        width: NumericWidth,
    ) -> Lowered<()> {
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, stored, stored);
        let magnitude = self.builder.ins().fabs(stored);
        let limit = self.builder.ins().f64const(f64::INFINITY);
        let is_infinite = self.builder.ins().fcmp(FloatCC::Equal, magnitude, limit);
        let failed = self.builder.ins().bor(nan, is_infinite);
        self.trap_float_store_cond(failed, value, site, &width.faber_marker())
    }

    /// Jump to a cold block calling `TRAP_FLOAT_STORE` when `failed` is nonzero.
    fn trap_float_store_cond(
        &mut self,
        failed: Value,
        value: Value,
        site: &radix_hir::HirStoreSite,
        ty_name: &str,
    ) -> Lowered<()> {
        let slot = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let suffix =
            radix_mir_core::store_trap::store_trap_suffix(site, slot.as_deref(), ty_name, false);
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(failed, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        self.call_trap_float_store(value, &suffix)?;
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Emit a terminal `TRAP_FLOAT_STORE` call (exit 70) naming `value` and `suffix`.
    pub(super) fn call_trap_float_store(&mut self, value: Value, suffix: &str) -> Lowered<()> {
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let reference = self.runtime_ref(&abi::TRAP_FLOAT_STORE)?;
        self.builder
            .ins()
            .call(reference, &[self.abi.arena(), value, pointer, length]);
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }

    /// Narrow an inf into a trapping integer slot, retaining the exact store identity on failure.
    fn inf_int_store(
        &mut self,
        site: &radix_hir::HirStoreSite,
        target: MirType,
        value: Value,
        variable: Variable,
        destination: &MirPlace,
    ) -> Lowered<()> {
        let resolved = resolve(self.state.input.types, target.semantic_id());
        let width = if let Some(width) = super::trapping_int_width(resolved) {
            width
        } else {
            match resolved {
                // A trapping ranged cell keeps the store-identity trap (same
                // suffix shape as `int_store`), not the wrap/clamp word rows.
                Type::RangedInt {
                    policy: radix_types::IntPolicy::Trapping,
                    width,
                    lo,
                    hi,
                } => {
                    let exclusive_hi = hi.checked_add(1).ok_or_else(|| {
                        crate::lower::decline_not_yet!(
                            "ranged_integer_bound",
                            "ranged integer bound"
                        )
                    })?;
                    let name = format!("trapping<{}, {lo}‥{exclusive_hi}>", width.faber_marker());
                    let (converted, failed) = if *width == NumericWidth::U64 {
                        let low = u64::try_from(*lo).map_err(|_| {
                            crate::lower::decline_not_yet!(
                                "ranged_integer_lower_bound",
                                "ranged integer lower bound"
                            )
                        })?;
                        let high = u64::try_from(*hi).map_err(|_| {
                            crate::lower::decline_not_yet!(
                                "ranged_integer_upper_bound",
                                "ranged integer upper bound"
                            )
                        })?;
                        let converted = self
                            .call_runtime(&abi::INF_TO_U64, &[value])?
                            .ok_or_else(|| Decline::new("inf unsigned integer store result"))?;
                        let status = self.parse_status()?;
                        let zero = self.builder.ins().iconst(types::I32, 0);
                        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                        let low = self.builder.ins().iconst(types::I64, low as i64);
                        let high = self.builder.ins().iconst(types::I64, high as i64);
                        let below =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedLessThan, converted, low);
                        let above =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThan, converted, high);
                        let outside = self.builder.ins().bor(below, above);
                        (converted, self.builder.ins().bor(failed, outside))
                    } else {
                        let low = i64::try_from(*lo).map_err(|_| {
                            crate::lower::decline_not_yet!(
                                "ranged_integer_lower_bound",
                                "ranged integer lower bound"
                            )
                        })?;
                        let high = i64::try_from(*hi).map_err(|_| {
                            crate::lower::decline_not_yet!(
                                "ranged_integer_upper_bound",
                                "ranged integer upper bound"
                            )
                        })?;
                        let low = self.builder.ins().iconst(types::I64, low);
                        let high = self.builder.ins().iconst(types::I64, high);
                        let converted = self
                            .call_runtime(&abi::INF_TO_INT, &[value, low, high])?
                            .ok_or_else(|| Decline::new("inf integer store result"))?;
                        let status = self.parse_status()?;
                        let zero = self.builder.ins().iconst(types::I32, 0);
                        (
                            converted,
                            self.builder.ins().icmp(IntCC::NotEqual, status, zero),
                        )
                    };
                    let wide_value = if *width == NumericWidth::U64
                        && self.int_carriers.is_wide_slot(Self::base_slot(destination))
                    {
                        self.builder.ins().uextend(types::I128, converted)
                    } else {
                        converted
                    };
                    self.trap_inf_store_if(
                        failed,
                        value,
                        site,
                        *width,
                        Some((
                            &name,
                            *width == NumericWidth::U64
                                && self.int_carriers.is_wide_slot(Self::base_slot(destination)),
                        )),
                    )?;
                    self.builder.def_var(variable, wide_value);
                    return Ok(());
                }
                // Ruling 51: a word or non-trapping ranged slot takes the inf under the
                // destination's own policy — the Convert lowering's exact wrap or
                // clamp rows, neither of which fails, so no failure edge.
                Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. } => {
                    let wide = self.int_carriers.is_wide_slot(Self::base_slot(destination));
                    let converted = self.inf_word_store(target.semantic_id(), value, wide)?;
                    self.builder.def_var(variable, converted);
                    return Ok(());
                }
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "inf_store_into_a_non_trapping_integer_slot",
                        "inf store into a non-trapping integer slot",
                    ));
                }
            }
        };
        let (converted, status) = if width == NumericWidth::U64 {
            let converted = self
                .call_runtime(&abi::INF_TO_U64, &[value])?
                .ok_or_else(|| Decline::new("inf unsigned integer store result"))?;
            (converted, self.parse_status()?)
        } else {
            let Some((low, high)) = width.integer_range() else {
                return Err(crate::lower::decline_not_yet!(
                    "inf_store_into_an_unbounded_integer_slot",
                    "inf store into an unbounded integer slot"
                ));
            };
            let low = i64::try_from(low).map_err(|_| {
                crate::lower::decline_not_yet!("inf_store_range", "inf store range")
            })?;
            let high = i64::try_from(high).map_err(|_| {
                crate::lower::decline_not_yet!("inf_store_range", "inf store range")
            })?;
            let low = self.builder.ins().iconst(types::I64, low);
            let high = self.builder.ins().iconst(types::I64, high);
            let converted = self
                .call_runtime(&abi::INF_TO_INT, &[value, low, high])?
                .ok_or_else(|| Decline::new("inf integer store result"))?;
            (converted, self.parse_status()?)
        };
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
        self.trap_inf_store_if(failed, value, site, width, None)?;
        let converted = if width == NumericWidth::U64
            && self.int_carriers.is_wide_slot(Self::base_slot(destination))
        {
            self.builder.ins().uextend(types::I128, converted)
        } else {
            converted
        };
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Emit the contextual failure edge for an inf-to-bounded-integer implicit store.
    fn trap_inf_store_if(
        &mut self,
        flag: Value,
        value: Value,
        site: &radix_hir::HirStoreSite,
        width: NumericWidth,
        ranged_type: Option<(&str, bool)>,
    ) -> Lowered<()> {
        let slot = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let suffix = inf_store_trap_suffix(site, slot.as_deref(), width, ranged_type);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let unsigned = self
            .builder
            .ins()
            .iconst(types::I8, i64::from(width.is_unsigned_int()));
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let reference = self.runtime_ref(&abi::TRAP_STORE_INF)?;
        self.builder.ins().call(
            reference,
            &[self.abi.arena(), value, pointer, length, unsigned],
        );
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Round half-even to the target decimal format (`d64` or `decimal[W, S]`);
    /// null result triggers contextual overflow trap.
    pub(super) fn decimal_store(
        &mut self,
        site: &radix_hir::HirStoreSite,
        target_ty: MirType,
        value: Value,
    ) -> Lowered<Value> {
        let dec_width = match resolve(self.state.input.types, target_ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => *width,
            _ => NumericWidth::D64,
        };
        let stored = match dec_width {
            NumericWidth::DecimalBits(fmt) => {
                let bits = self.builder.ins().iconst(types::I32, i64::from(fmt.bits()));
                let scale = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(fmt.scale()));
                self.call_runtime(&abi::DEC_STORE_WS, &[value, bits, scale])?
                    .ok_or_else(|| Decline::new("decimal store result"))?
            }
            _ => self
                .call_runtime(&abi::DEC_STORE, &[value])?
                .ok_or_else(|| Decline::new("decimal store result"))?,
        };
        let slot = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let width_label = if dec_width == NumericWidth::D64 {
            NumericWidth::D64.rust_type().to_owned()
        } else {
            dec_width.faber_spelling("float").into_owned()
        };
        let suffix = radix_mir_core::store_trap::store_trap_suffix(
            site,
            slot.as_deref(),
            &width_label,
            false,
        );
        let zero = self.builder.ins().iconst(types::I64, 0);
        let outside = self.builder.ins().icmp(IntCC::Equal, stored, zero);
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(outside, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let reference = self.runtime_ref(&abi::DEC_TRAP_STORE)?;
        self.builder
            .ins()
            .call(reference, &[self.abi.arena(), value, pointer, length]);
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(stored)
    }

    /// Apply trap/clamp/wrap policy at the declared width, keeping exact wide saturation results
    /// when the destination has an `I128` slot. Bounds stay `i128` through wide comparisons so
    /// unsigned `u64` maximum is not truncated to `i64::MAX`.
    pub(super) fn int_store(
        &mut self,
        site: &radix_hir::HirStoreSite,
        target: MirType,
        value: Value,
        keep_wide: bool,
        witness_bounds: Option<(Value, Value)>,
    ) -> Lowered<Value> {
        let table = self.state.input.types;
        if let Type::WitnessRangedInt { policy, width, .. } = resolve(table, target.semantic_id()) {
            let Some((low, high)) = witness_bounds else {
                return Err(Decline::new("witness-ended store without bounds"));
            };
            return self.witness_int_store(site, *policy, *width, value, keep_wide, low, high);
        }
        let resolved = resolve(table, target.semantic_id());
        let (policy, width, ranged_bounds, ranged_type) =
            if let Some(width) = super::trapping_int_width(resolved) {
                (StorePolicy::Trapping, width, None, None)
            } else {
                match resolved {
                    Type::ModularWord(width) => (StorePolicy::Wrapping, *width, None, None),
                    Type::SaturatingWord(width) => (StorePolicy::Saturating, *width, None, None),
                    Type::RangedInt {
                        policy,
                        width,
                        lo,
                        hi,
                    } => {
                        let name = format!(
                            "{}<{}, {lo}‥{}>",
                            policy.word(),
                            width.rust_type(),
                            hi.checked_add(1)
                                .ok_or_else(|| crate::lower::decline_not_yet!(
                                    "ranged_integer_bound",
                                    "ranged integer bound"
                                ))?
                        );
                        let policy = match policy {
                            radix_types::IntPolicy::Trapping => StorePolicy::Trapping,
                            radix_types::IntPolicy::Wrapping => StorePolicy::Wrapping,
                            radix_types::IntPolicy::Saturating => StorePolicy::Saturating,
                        };
                        (policy, *width, Some((*lo, *hi)), Some(name))
                    }
                    _ => return Err(Decline::new("store into a non-integer slot")),
                }
            };
        let (low, high) = if let Some(bounds) = ranged_bounds {
            bounds
        } else {
            let Some(bounds) = width.integer_range() else {
                return Err(crate::lower::decline_not_yet!(
                    "store_into_an_unbounded_integer_slot",
                    "store into an unbounded integer slot"
                ));
            };
            bounds
        };
        // A ranged u64 may cross the signed carrier boundary. Do its policy in
        // the exact carrier, then retain the low 64-bit pattern in the slot.
        if width == NumericWidth::U64
            && ranged_bounds.is_some()
            && (high > i128::from(i64::MAX) || high - low + 1 > i128::from(i64::MAX))
        {
            let value = self.widen(value);
            let low_bound = self.wide_const(low);
            let high_bound = self.wide_const(high);
            let result = match policy {
                StorePolicy::Trapping => {
                    let below = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, value, low_bound);
                    let above =
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedGreaterThan, value, high_bound);
                    let outside = self.builder.ins().bor(below, above);
                    self.trap_store_if(outside, value, site, width, ranged_type.as_deref(), true)?;
                    value
                }
                StorePolicy::Saturating => self.clamp_signed(value, low_bound, high_bound),
                StorePolicy::Wrapping => self.wrap_ranged_int_wide(value, low, high)?,
            };
            return if keep_wide {
                Ok(result)
            } else {
                Ok(self.builder.ins().ireduce(types::I64, result))
            };
        }
        if ranged_bounds.is_some() {
            i64::try_from(low).map_err(|_| {
                crate::lower::decline_not_yet!(
                    "ranged_integer_lower_bound",
                    "ranged integer lower bound"
                )
            })?;
            i64::try_from(high).map_err(|_| {
                crate::lower::decline_not_yet!(
                    "ranged_integer_upper_bound",
                    "ranged integer upper bound"
                )
            })?;
        }
        let wide = self.is_wide(value);
        let high_bound = if wide && width == NumericWidth::U64 && ranged_bounds.is_none() {
            self.wide_const(i128::from(u64::MAX))
        } else {
            self.bound_const(high, wide)
        };
        match policy {
            StorePolicy::Trapping => {
                if ranged_bounds.is_none() && width == NumericWidth::I64 && !wide {
                    return Ok(value);
                }
                let below = {
                    let bound = self.bound_const(low, wide);
                    self.builder.ins().icmp(IntCC::SignedLessThan, value, bound)
                };
                let outside = if !wide && high > i128::from(i64::MAX) {
                    // Every signed i64 is below the unsigned u64 maximum.
                    below
                } else {
                    let above =
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedGreaterThan, value, high_bound);
                    self.builder.ins().bor(below, above)
                };
                self.trap_store_if(outside, value, site, width, ranged_type.as_deref(), true)?;
                if wide && width == NumericWidth::U64 && ranged_bounds.is_none() {
                    // The check above proved the value lies in `[0, 2^64)`. A wide destination
                    // keeps the exact carrier; a plain `u64` cell holds the low 64 bits as its
                    // pattern, exactly like `inf_int_store` lands an inf value in the same slot.
                    if keep_wide {
                        Ok(value)
                    } else {
                        Ok(self.builder.ins().ireduce(types::I64, value))
                    }
                } else if wide
                    && !self.int_carriers.is_huge_value(value)
                    && low >= i128::from(i64::MIN)
                    && high <= i128::from(i64::MAX)
                {
                    // The trapping range check above already proved `low <= value <= high`,
                    // which lies within `i64`, so a second sign-extension check is redundant.
                    Ok(self.builder.ins().ireduce(types::I64, value))
                } else {
                    self.narrow(value)
                }
            }
            StorePolicy::Saturating => {
                let low_bound = self.bound_const(low, wide);
                let clamped = self.clamp_signed(value, low_bound, high_bound);
                if keep_wide && wide {
                    Ok(clamped)
                } else {
                    self.narrow(clamped)
                }
            }
            StorePolicy::Wrapping => {
                if let Some((low, high)) = ranged_bounds {
                    let low = i64::try_from(low).map_err(|_| {
                        crate::lower::decline_not_yet!(
                            "ranged_integer_lower_bound",
                            "ranged integer lower bound"
                        )
                    })?;
                    let high = i64::try_from(high).map_err(|_| {
                        crate::lower::decline_not_yet!(
                            "ranged_integer_upper_bound",
                            "ranged integer upper bound"
                        )
                    })?;
                    return self.wrap_ranged_int(value, low, high);
                }
                let value = if wide {
                    self.builder.ins().ireduce(types::I64, value)
                } else {
                    value
                };
                match width {
                    NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 => {
                        let mask = self.builder.ins().iconst(
                            types::I64,
                            i64::try_from(high).map_err(|_| {
                                crate::lower::decline_not_yet!("store_range", "store range")
                            })?,
                        );
                        Ok(self.builder.ins().band(value, mask))
                    }
                    NumericWidth::I8 => Ok(self.reduce_word(value, Reduction::Sign(8))),
                    NumericWidth::I16 => Ok(self.reduce_word(value, Reduction::Sign(16))),
                    NumericWidth::I32 => Ok(self.reduce_word(value, Reduction::Sign(32))),
                    NumericWidth::I64 | NumericWidth::U64 => Ok(value),
                    width => {
                        let Some((bits, signed)) = radix_mir_core::non_native_int_width(width)
                        else {
                            return Err(crate::lower::decline_not_yet!(
                                "wrapping_store_at_this_width",
                                "wrapping store at this width"
                            ));
                        };
                        let reduction = if signed {
                            Reduction::Sign(u32::from(bits))
                        } else {
                            Reduction::Mask(((1_u64 << bits) - 1) as i64)
                        };
                        Ok(self.reduce_word(value, reduction))
                    }
                }
            }
        }
    }

    /// Apply a witness-ended range to a store from its run-time inclusive ends, intersected
    /// with the finite width bounds in exact `I128` arithmetic before any policy branch runs.
    ///
    /// Keeping the intersection, comparisons, clamp, and wrapping modulus in `I128` avoids
    /// `i64` span overflow near `i64::MAX` (e.g. `0 … i64.MAX`), preserves `u64::MAX` width
    /// bounds without truncation, and avoids trapping wide intermediates before clamping or
    /// wrapping. An empty intersection traps under every policy before a modulus or clamp runs.
    #[allow(clippy::too_many_arguments)] // WHY: site, policy, width, carrier and both range ends stay explicit
    fn witness_int_store(
        &mut self,
        site: &radix_hir::HirStoreSite,
        policy: radix_types::IntPolicy,
        width: NumericWidth,
        value: Value,
        keep_wide: bool,
        low: Value,
        high: Value,
    ) -> Lowered<Value> {
        let value_wide = self.widen(value);
        let low_wide = self.widen(low);
        let high_wide = self.widen(high);
        let (low_wide, high_wide) = if let Some((width_lo, width_hi)) = width.integer_range() {
            let width_lo = self.wide_const(width_lo);
            let width_hi = self.wide_const(width_hi);
            (
                self.wide_pick(IntCC::SignedLessThan, low_wide, width_lo),
                self.wide_pick(IntCC::SignedGreaterThan, high_wide, width_hi),
            )
        } else {
            (low_wide, high_wide)
        };
        let empty = self
            .builder
            .ins()
            .icmp(IntCC::SignedLessThan, high_wide, low_wide);
        let name = format!("{}<{}, witness range>", policy.word(), width.rust_type());
        let result = match policy {
            radix_types::IntPolicy::Trapping => {
                let below = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedLessThan, value_wide, low_wide);
                let above =
                    self.builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThan, value_wide, high_wide);
                let outside = self.builder.ins().bor(below, above);
                let outside = self.builder.ins().bor(empty, outside);
                self.trap_store_if(outside, value_wide, site, width, Some(&name), true)?;
                value_wide
            }
            radix_types::IntPolicy::Saturating => {
                self.trap_store_if(empty, value_wide, site, width, Some(&name), false)?;
                self.clamp_signed(value_wide, low_wide, high_wide)
            }
            radix_types::IntPolicy::Wrapping => {
                self.trap_store_if(empty, value_wide, site, width, Some(&name), false)?;
                let one = self.wide_const(1);
                let distance = self.builder.ins().isub(high_wide, low_wide);
                let span = self.builder.ins().iadd(distance, one);
                let value_mod =
                    self.wide_arithmetic(radix_mir_core::MirBinOp::Mod, value_wide, span)?;
                let low_mod =
                    self.wide_arithmetic(radix_mir_core::MirBinOp::Mod, low_wide, span)?;
                let difference = self.builder.ins().isub(value_mod, low_mod);
                let remainder =
                    self.wide_arithmetic(radix_mir_core::MirBinOp::Mod, difference, span)?;
                let zero = self.wide_const(0);
                let negative = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedLessThan, remainder, zero);
                let adjustment = self.builder.ins().select(negative, span, zero);
                let remainder = self.builder.ins().iadd(remainder, adjustment);
                self.builder.ins().iadd(remainder, low_wide)
            }
        };
        if keep_wide {
            Ok(result)
        } else {
            Ok(self.builder.ins().ireduce(types::I64, result))
        }
    }

    /// Use an exact bound in the compared value's integer width. A narrow comparison only sees
    /// bounds that fit `i64`; wide comparisons preserve the full `i128` constant.
    pub(super) fn bound_const(&mut self, bound: i128, wide: bool) -> Value {
        if wide {
            self.wide_const(bound)
        } else {
            let bound = match i64::try_from(bound) {
                Ok(bound) => bound,
                Err(_) if bound.is_negative() => i64::MIN,
                Err(_) => i64::MAX,
            };
            self.builder.ins().iconst(types::I64, bound)
        }
    }

    /// Emit contextual store traps with narrow/split-wide value and signedness.
    #[allow(clippy::too_many_arguments)] // The failure kind distinguishes overflow from an empty range.
    pub(super) fn trap_store_if(
        &mut self,
        flag: Value,
        value: Value,
        site: &radix_hir::HirStoreSite,
        width: NumericWidth,
        ranged_type: Option<&str>,
        overflow: bool,
    ) -> Lowered<()> {
        let slot = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let fallback_width = width.faber_marker();
        let mut suffix = radix_mir_core::store_trap::store_trap_suffix(
            site,
            slot.as_deref(),
            ranged_type.unwrap_or(&fallback_width),
            false,
        );
        if overflow {
            suffix.push_str(" (integer overflow)");
        }
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let unsigned = self
            .builder
            .ins()
            .iconst(types::I8, i64::from(width.is_unsigned_int()));
        if self.is_wide(value) {
            let (low, high) = self.split_wide(value);
            let reference = self.runtime_ref(&abi::TRAP_STORE_WIDE)?;
            self.builder.ins().call(
                reference,
                &[self.abi.arena(), low, high, pointer, length, unsigned],
            );
        } else {
            let reference = self.runtime_ref(&abi::TRAP_STORE)?;
            self.builder.ins().call(
                reference,
                &[self.abi.arena(), value, pointer, length, unsigned],
            );
        }
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(())
    }
}

fn inf_store_trap_suffix(
    site: &radix_hir::HirStoreSite,
    slot: Option<&str>,
    width: NumericWidth,
    ranged_type: Option<(&str, bool)>,
) -> String {
    let fallback = width.faber_marker();
    let (name, overflow) = ranged_type.unwrap_or((&fallback, true));
    let mut suffix = radix_mir_core::store_trap::store_trap_suffix(site, slot, name, false);
    if overflow {
        suffix.push_str(" (integer overflow)");
    }
    suffix
}

#[cfg(test)]
#[path = "store_inf_test.rs"]
mod store_inf_test;

/// Inclusive upper clamp bound for a saturating ranged float at `width`.
///
/// For `…` (`hi_inclusive = true`), returns `hi` directly. For `‥`, returns the largest
/// representable float strictly below `hi` at `width` (so `‥∞` maps to `f32::MAX` or `f64::MAX`,
/// and `‥0.0` maps to `-MIN_POSITIVE_SUBNORMAL` at `width`).
pub(super) fn ranged_float_clamp_upper(
    width: NumericWidth,
    hi_bits: u64,
    hi_inclusive: bool,
) -> f64 {
    let hi = f64::from_bits(hi_bits);
    if hi_inclusive {
        return hi;
    }
    if let Some(format) = width.float_format() {
        return format.next_below(hi).unwrap_or(format.min_finite());
    }
    hi.next_down()
}
