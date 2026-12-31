//! Runtime conversion intrinsic validation for MIR.
//!
//! Validates `MirIntrinsic::Convert` arity forms (scalar, byte-to-tensor with runtime
//! shape operand, and witness-ranged integer bounds), source/target/recovery assignability,
//! struct default operands, and the list-to-tensor direct-route requirement.

use super::super::{FunctionScope, Validator};
use crate::list_tensor_conversion::validate_list_to_tensor_source;
use crate::{MirConstant, MirConversion, MirConversionFlavor, MirOperand, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

impl Validator<'_, '_> {
    /// Validate a `MirIntrinsic::Convert` runtime call and its auxiliary operands.
    pub(super) fn validate_convert_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        conversion: &MirConversion,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // A byte string read as a tensor with run-time extents carries the target's
        // shape as a second operand. A witness-ended store carries its inclusive lo/hi
        // ends instead, both scalar integers.
        if let [_, lo, hi] = call.args.as_slice()
            && matches!(
                self.type_kind(conversion.target_ty),
                Type::WitnessRangedInt { .. }
            )
        {
            self.validate_conversion_witness_bounds(scope, [lo, hi], span);
        } else if let [_, shape] = call.args.as_slice() {
            self.validate_conversion_shape_operand(scope, conversion, shape, span);
        } else {
            self.require_arg_count(call.args.len(), 1, span, "conversion runtime call");
        }
        self.validate_mir_type(conversion.source_ty, span);
        self.validate_mir_type(conversion.target_ty, span);
        self.require_assignable(
            conversion.target_ty,
            call.return_ty,
            span,
            "conversion return type mismatch",
        );
        if let Some(source_ty) = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_assignable(
                source_ty,
                conversion.source_ty,
                span,
                "conversion source type mismatch",
            );
            self.validate_runtime_conversion_route(
                source_ty,
                conversion.target_ty,
                conversion.recovery.is_some(),
                span,
            );
        }
        // Recovery/default operands live in conversion metadata, outside call.args,
        // so the enclosing call's operand loop cannot validate them. Their landing
        // types come from the conversion target and context field schemas.
        // MIR integer constants carry plain `number` / `number<u64>` types rather
        // than the destination's width. Recheck literal fit before treating this
        // loss of target typing as a recovery-value mismatch.
        let landing = if conversion.flavor == MirConversionFlavor::Shaped {
            self.validate_shaped_cast(conversion, call, span)
                .unwrap_or(conversion.target_ty)
        } else {
            conversion.target_ty
        };
        if let Some(recovery) = &conversion.recovery
            && let Some(recovery_ty) = self.validate_operand(scope, recovery, span)
        {
            self.require_assignable_or_fitting_constant(
                recovery,
                recovery_ty,
                landing,
                span,
                "conversion recovery type mismatch",
            );
        }
        self.validate_conversion_struct_defaults(scope, conversion, span);
    }

    fn validate_conversion_witness_bounds(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        bounds: [&MirOperand; 2],
        span: Span,
    ) {
        for bound in bounds {
            if self
                .validate_operand(scope, bound, span)
                .is_some_and(|ty| !self.is_numeric_integral_type(ty))
            {
                self.error(span, "conversion witness bound is not an integer");
            }
        }
    }

    /// Check an explicit shape operand on a byte-sequence-to-tensor conversion.
    ///
    /// A second operand is allowed only for `bytes`, bounded `bytes`, or an array of `b8`
    /// converted to a tensor. The operand must be an integer index vector; its extent count
    /// and values are not evaluated here. Runtime extents cannot be recovered from type IDs
    /// alone, which is why this conversion can carry an extra value operand.
    fn validate_conversion_shape_operand(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        conversion: &MirConversion,
        shape: &MirOperand,
        span: Span,
    ) {
        let octeti_source = match self.type_kind(conversion.source_ty) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            Type::Array(element) => {
                matches!(
                    self.context.types.get(*element),
                    Type::Bits(radix_types::BitsWidth::B8)
                )
            }
            _ => false,
        };
        let tensor_target = matches!(self.type_kind(conversion.target_ty), Type::Tensor(_, _));
        if !(octeti_source && tensor_target) {
            self.error(
                span,
                "conversion shape operand is only valid for octeti to tensor",
            );
        }
        if let Some(shape_ty) = self.validate_operand(scope, shape, span)
            && !radix_types::numeric_width::is_integer_index_vector(
                self.context.types.as_table(),
                shape_ty.semantic_id(),
            )
        {
            self.error(span, "conversion shape operand is not an integer list");
        }
    }

    /// Check each supplied struct conversion default against context field metadata.
    ///
    /// Definitions and field symbols must use the context's identity namespaces. Missing metadata
    /// and unknown fields append errors while other entries are still visited. A literal `Nil`
    /// is accepted without assignability checking for a field listed in `optional_struct_fields`;
    /// `nullable_struct_fields` alone does not grant that exemption. All other resolvable values
    /// must be assignable to the declared field type.
    ///
    /// Empty default lists require no work. This checks supplied entries only, not completeness,
    /// uniqueness, or whether the listed struct is reachable through the conversion target.
    pub(crate) fn validate_conversion_struct_defaults(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        conversion: &MirConversion,
        span: Span,
    ) {
        for defaults in &conversion.struct_defaults {
            let Some(fields) = self.context.struct_fields.get(&defaults.def_id).cloned() else {
                self.error(
                    span,
                    "conversion struct defaults are missing field metadata",
                );
                continue;
            };
            for field in &defaults.fields {
                let Some(expected_ty) = fields.get(&field.name).copied() else {
                    self.error(span, "conversion struct default references unknown field");
                    continue;
                };
                if matches!(field.value, MirOperand::Constant(MirConstant::Nil))
                    && self
                        .context
                        .optional_struct_fields
                        .get(&defaults.def_id)
                        .is_some_and(|optional| optional.contains(&field.name))
                {
                    continue;
                }
                if let Some(value_ty) = self.validate_operand(scope, &field.value, span) {
                    self.require_assignable(
                        value_ty,
                        expected_ty,
                        span,
                        "conversion struct default type mismatch",
                    );
                }
            }
        }
    }

    /// Reject an eligible, recovery-free list-to-tensor conversion on the generic runtime route.
    ///
    /// Eligibility comes from `validate_list_to_tensor_source`, using the actual source operand
    /// type and declared target type in the context's arena. Eligible calls must use the
    /// `TensorFromFlat` collection route rather than generic `Convert`. `recovered` means a
    /// recovery operand is present, not that recovery has executed. Such calls are exempt here:
    /// generic conversion may need to carry a fallback value that a direct collection call cannot.
    /// Ineligible pairs are left to the other conversion checks, not rejected by this helper.
    fn validate_shaped_cast(
        &mut self,
        conversion: &MirConversion,
        call: &MirRuntimeCall,
        span: Span,
    ) -> Option<MirType> {
        if call.args.len() != 1
            || conversion.store.is_some()
            || conversion.recovery_block.is_some()
            || !conversion.struct_defaults.is_empty()
        {
            self.error(span, "invalid shaped conversion operands or metadata");
        }
        let (source, from, target, to) = match (
            self.type_kind(conversion.source_ty),
            self.type_kind(conversion.target_ty),
        ) {
            (Type::Tensor(src, from), Type::Tensor(dst, to))
            | (Type::Vector(src, from), Type::Vector(dst, to))
            | (Type::Matrix(src, from), Type::Matrix(dst, to)) => (*src, *from, *dst, *to),
            _ => {
                self.error(span, "shaped conversion changes aggregate family");
                return None;
            }
        };
        let types = self.context.types.as_table();
        if !radix_types::shaped_conversion::same_shape(types, from, to) {
            self.error(span, "shaped conversion changes shape");
        }
        let complex_pair =
            types.complex_component(source).is_some() && types.complex_component(target).is_some();
        if !complex_pair
            && ![source, target].into_iter().all(|id| {
                matches!(
                    types.get(types.peel_access_marker(id).1),
                    Type::Primitive(
                        Primitive::Int
                            | Primitive::Float
                            | Primitive::Decimal
                            | Primitive::Signed
                            | Primitive::Unsigned
                    ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                        | Type::ModularWord(_)
                        | Type::SaturatingWord(_)
                        | Type::PolicyFloat(..)
                        | Type::RangedFloat { .. }
                        | Type::RangedInt { .. }
                        | Type::WitnessRangedInt { .. }
                        | Type::Param(_)
                )
            })
        {
            self.error(span, "shaped conversion requires numeric elements");
        }
        Some(MirType::semantic(target))
    }

    pub(crate) fn validate_runtime_conversion_route(
        &mut self,
        source_ty: MirType,
        target_ty: MirType,
        recovered: bool,
        span: Span,
    ) {
        let source = source_ty.semantic_id();
        let target = target_ty.semantic_id();
        if !recovered
            && validate_list_to_tensor_source(source, target, self.context.types.as_table()).is_ok()
        {
            self.error(
                span,
                "eligible lista-to-tensor conversio must lower to tensor_from_flat, not runtime convert",
            );
        }
    }
}
