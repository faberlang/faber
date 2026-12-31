//! Narrow raw-bit conversions into integer magnitudes.

use super::{
    BitsWidth, Failure, FunctionLower, InstBuilder, IntCC, IntKind, Lowered, MirConversion,
    NumericWidth, Primitive, Type, Value, resolve, signed_width, types,
};

impl FunctionLower<'_, '_> {
    pub(super) fn convert_bits_numeric(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        to: IntKind,
        width: BitsWidth,
        wide: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let bare = matches!(
            resolve(self.state.input.types, conversion.target_ty.semantic_id()),
            Type::Primitive(Primitive::Int | Primitive::Signed)
        );
        let pattern = self.mask_pattern(value, width);
        if bare {
            let failure = if width.bits() == 64 {
                let failed = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedLessThan, pattern, 0);
                Some((failed, Failure::integer_out_of_range()))
            } else {
                None
            };
            return Ok((pattern, failure));
        }
        if to.width == NumericWidth::U64 {
            return Ok((
                if wide {
                    self.builder.ins().uextend(types::I128, pattern)
                } else {
                    pattern
                },
                None,
            ));
        }
        Ok((
            self.extend_pattern(pattern, width, signed_width(to.width)),
            None,
        ))
    }
}
