//! Literals: numeric widths and signedness, byte lists, and byte literals.

use super::{
    FunctionBuilder, HirLiteral, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirConstant, MirError,
    MirOperand, MirType, MirValueKind, NumericWidth, Primitive, Span, Symbol, Type, TypeId, inf_literal_constant,
};

impl FunctionBuilder<'_> {
    /// Use analyzed types to retain width/policy carriers; some context-free test paths use legacy
    /// constants.
    pub(super) fn lower_literal(&mut self, literal: &HirLiteral, ty: Option<TypeId>, span: Span) -> Option<MirOperand> {
        match literal {
            HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
                if let Some(width) = self.decimal_literal_width(ty) {
                    let Some(carrier) =
                        radix_codegen_shared::decimal::decimal_text_to_carrier(&value.to_string(), width)
                    else {
                        self.errors.push(MirError::unsupported(
                            span,
                            "decimal literal carrier is outside the declared width",
                        ));
                        return None;
                    };
                    return Some(MirOperand::Constant(decimal_constant(carrier, width)));
                }
                // Bare integer constants lose raw-bit width and display identity. Use a typed temp
                // with zero-extended `UInt` so `bN` (and generic `bits B`) parameters validate.
                if let Some(bits_ty) = ty.filter(|ty| {
                    matches!(
                        self.normalized_type(*ty),
                        Type::Bits(_)
                    ) || matches!(
                        self.normalized_type(*ty),
                        Type::Param(sym) if self.signature.numeric_params.get(sym) == Some(&radix_syntax::NumericParamKind::Bits)
                    )
                }) {
                    return Some(self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(*value))),
                        MirType::semantic(bits_ty),
                        span,
                    ));
                }
                if let Some(wide_ty) = ty.filter(|_| self.literal_ty_is_wide_int(ty)) {
                    let constant = MirConstant::UInt(*value);
                    return Some(self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(constant)),
                        MirType::semantic(wide_ty),
                        span,
                    ));
                }
                // Keep literal carriers consistent with conversion/arithmetic results for equality,
                // keys, and switches.
                if self.literal_ty_is_unsigned(ty) {
                    return Some(MirOperand::Constant(MirConstant::UInt(*value)));
                }
                if let Ok(value) = i64::try_from(*value) {
                    return Some(MirOperand::Constant(MirConstant::Int(value)));
                }
                // An `inf` or `unsigned U` parameter holds the upper half of u64 exactly as `UInt`.
                if self.literal_ty_is_unbounded(ty) || ty.is_some_and(|ty| {
                    matches!(
                        self.normalized_type(ty),
                        Type::Param(sym)
                            if self.signature.numeric_params.get(sym) == Some(&radix_syntax::NumericParamKind::Unsigned)
                    )
                }) {
                    return Some(MirOperand::Constant(MirConstant::UInt(*value)));
                }
                // Upper-half u64 magnitude may not be sign-encoded into `Int(i64)`; semantic
                // analysis already rejected it for signed targets, so reaching here is a contract
                // violation.
                self.errors.push(MirError::unsupported(
                    span,
                    "unsigned integer literal above i64::MAX requires an unsigned target",
                ));
                None
            }
            // A large literal keeps its exact magnitude and any analyzed wide type.
            HirLiteral::BigInt(digits) => {
                let operand = MirOperand::Constant(inf_literal_constant(digits));
                if let Some(wide_ty) = ty.filter(|_| self.literal_ty_is_wide_int(ty)) {
                    Some(self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(wide_ty), span))
                } else {
                    Some(operand)
                }
            }
            // A decimal-typed text literal lowers to its exact scaled carrier through the shared
            // text→carrier conversion; the f64 field never intermediates.
            HirLiteral::FloatText { value, text, .. } if let Some(width) = self.decimal_literal_width(ty) => {
                let Some(interner) = self.context.interner else {
                    // Without the interner the digit text is unreadable; keep the historical float
                    // constant instead of guessing.
                    return Some(MirOperand::Constant(MirConstant::Float(*value)));
                };
                if let Some(carrier) =
                    radix_codegen_shared::decimal::decimal_text_to_carrier(interner.resolve(*text), width)
                {
                    Some(MirOperand::Constant(decimal_constant(carrier, width)))
                } else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "decimal literal carrier is outside the declared width",
                    ));
                    None
                }
            }
            HirLiteral::Infinity => {
                let operand = MirOperand::Constant(MirConstant::Float(f64::INFINITY));
                match self.sized_fractus_literal_ty(ty) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), ty, span)),
                    None => Some(operand),
                }
            }
            HirLiteral::NaN => {
                let operand = MirOperand::Constant(MirConstant::Float(f64::NAN));
                match self.sized_fractus_literal_ty(ty) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), ty, span)),
                    None => Some(operand),
                }
            }
            // Non-decimal text literals keep the historical float constant.
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                let operand = MirOperand::Constant(MirConstant::Float(*value));
                match self.sized_fractus_literal_ty(ty) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), ty, span)),
                    None => Some(operand),
                }
            }
            HirLiteral::String(value) => {
                let operand = MirOperand::Constant(MirConstant::String(*value));
                // A bare string constant cannot satisfy a bounded string slot; a
                // typed temp preserves the analyzed literal type.
                match ty.filter(|ty| matches!(self.normalized_type(*ty), Type::BoundedString { .. })) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(ty), span)),
                    None => Some(operand),
                }
            }
            HirLiteral::Ascii(value) => {
                let operand = MirOperand::Constant(MirConstant::Ascii(*value));
                // A bare ASCII constant cannot satisfy bounded ASCII or a scalar letter slot; a
                // typed temp preserves the analyzed literal type.
                match ty.filter(|ty| {
                    matches!(
                        self.normalized_type(*ty),
                        Type::BoundedAscii { .. } | Type::Primitive(Primitive::Char)
                    )
                }) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(ty), span)),
                    None => Some(operand),
                }
            }
            HirLiteral::Bool(value) => Some(MirOperand::Constant(MirConstant::Bool(*value))),
            HirLiteral::Nil => Some(MirOperand::Constant(MirConstant::Nil)),
            HirLiteral::Bytes(sym) => self.lower_octeti_literal(*sym, ty, span),
            HirLiteral::Regex(pattern, flags) => {
                Some(MirOperand::Constant(MirConstant::Regex { pattern: *pattern, flags: *flags }))
            }
            HirLiteral::JsonValue(value) => self.lower_json_value_literal(value, ty, span),
        }
    }

    /// Find a sized/policy float through aliases; `None` keeps the primitive literal carrier.
    pub(super) fn sized_fractus_literal_ty(&self, ty: Option<TypeId>) -> Option<MirType> {
        let mut ty = ty?;
        // A literal stored in an optional is still evaluated at the payload width before boxing.
        if let Some(inner) = self.types.nullable_inner(ty) {
            ty = inner;
        }
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::SizedNumeric(Primitive::Float, _) | Type::PolicyFloat(_, _) | Type::RangedFloat { .. } => {
                    return Some(MirType::semantic(ty));
                }
                _ => return None,
            }
        }
    }

    /// The decimal width of a literal's target type, if any.
    ///
    /// Decimal widths use `Numerus` scaled-integer carriers, not `Fractus` float carriers.
    pub(super) fn decimal_literal_width(&self, ty: Option<TypeId>) -> Option<NumericWidth> {
        let mut ty = ty?;
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Decimal) => return Some(NumericWidth::D64),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => return Some(*width),
                _ => return None,
            }
        }
    }
}

pub(super) fn decimal_constant(carrier: i64, width: NumericWidth) -> MirConstant {
    match width {
        NumericWidth::DecimalBits(fmt) => MirConstant::Decimal { carrier, bits: fmt.bits(), scale: fmt.scale() },
        _ => MirConstant::Int(carrier),
    }
}

impl FunctionBuilder<'_> {
    /// Use `UInt` for unsigned 64-bit targets and raw bits; narrower integers fit `Int`. Missing
    /// types return false. Width-consistent carriers keep equality and collection keys coherent.
    pub(super) fn literal_ty_is_unsigned(&self, ty: Option<TypeId>) -> bool {
        let Some(mut ty) = ty else { return false };
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
                | Type::ModularWord(NumericWidth::U64)
                | Type::SaturatingWord(NumericWidth::U64)
                | Type::RangedInt { width: NumericWidth::U64, .. }
                | Type::WitnessRangedInt { width: NumericWidth::U64, .. }
                // A raw-bits cell always holds the zero-extended unsigned pattern.
                | Type::Bits(_) => return true,
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w)
                | Type::RangedInt { width: w, .. }
                | Type::WitnessRangedInt { width: w, .. }
                    if w.is_unsigned_int() && w.is_wide_int() =>
                {
                    return true;
                }
                _ => return false,
            }
        }
    }

    /// Whether a literal's type is a wide fixed-width integer (`> 64` bits).
    pub(super) fn literal_ty_is_wide_int(&self, ty: Option<TypeId>) -> bool {
        let Some(mut ty) = ty else { return false };
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w)
                | Type::RangedInt { width: w, .. }
                | Type::WitnessRangedInt { width: w, .. } => return w.is_wide_int(),
                _ => return false,
            }
        }
    }

    /// Whether a literal's type is the unbounded `inf` (an `inf` slot holds any integer literal
    /// exactly).
    pub(super) fn literal_ty_is_unbounded(&self, ty: Option<TypeId>) -> bool {
        ty.is_some_and(|ty| radix_types::numeric_width::is_unbounded_integer_type(self.types, ty))
    }

    /// Decode byte text through the context interner and build typed byte-list storage when
    /// applicable. Missing type is an error; without an interner the isolated-builder fallback is
    /// an empty byte constant.
    pub(super) fn lower_octeti_literal(&mut self, sym: Symbol, ty: Option<TypeId>, span: Span) -> Option<MirOperand> {
        if ty.is_none() {
            self.errors
                .push(MirError::missing_type(span, "list<b8> literal"));
            return None;
        }
        let Some(interner) = self.context.interner else {
            return Some(MirOperand::Constant(MirConstant::Bytes(Vec::new())));
        };
        let raw = interner.resolve(sym);
        let Ok(bytes) = radix_lexer::byte_literal::decode_hex_bytes(raw) else {
            self.errors.push(MirError::unsupported(
                span,
                "list<b8> literal failed decode before MIR lowering",
            ));
            return None;
        };
        // A byte literal is a `lista<b8>`, so it lowers to a list of byte patterns typed by the
        // cell; the opaque `Octeti` constant remains only for a legacy primitive-typed slot.
        if let Some(list_ty) = ty.filter(|ty| self.is_bits_byte_list(*ty)) {
            let items = bytes
                .into_iter()
                .map(|byte| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::UInt(u64::from(byte)))))
                .collect();
            return Some(self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(items),
                MirType::semantic(list_ty),
                span,
            ));
        }
        Some(MirOperand::Constant(MirConstant::Bytes(bytes)))
    }

    /// Whether `ty` is `lista<b8>` (aliases looked through).
    pub(super) fn is_bits_byte_list(&self, mut ty: TypeId) -> bool {
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        let Type::Array(mut element) = *self.types.get(ty) else {
            return false;
        };
        while let Type::Alias(_, inner) = self.types.get(element) {
            element = *inner;
        }
        matches!(self.types.get(element), Type::Bits(radix_types::BitsWidth::B8))
    }
}

#[cfg(test)]
#[path = "literal_test.rs"]
mod literal_test;
