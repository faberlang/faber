//! Scalar & nested-element value equality lowering for aggregate `≅` / `≈` (#5694).

use super::super::*;

impl FunctionBuilder<'_> {
    /// Lower one element's value equality (`≅`) or fuzzy equality (`≈`).
    ///
    /// Matches scalar `operator.rs`: decimal scale joins (`d64` + `int`), text widening
    /// to `string`, and nested list recursion happen here before emitting `MirBinOp::Eq`
    /// (which implements mathematical-value equality across numeric representations in MIR
    /// backends) or `MirCollectionOp::Approximate` for fuzzy comparisons.
    pub(super) fn lower_scalar_value_eq(
        &mut self,
        is_fuzzy: bool,
        (l_val, l_ty): (MirOperand, TypeId),
        (r_val, r_ty): (MirOperand, TypeId),
        bool_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if is_fuzzy {
            let (l_val, r_val) = self.join_decimal_operands_by_type(l_val, l_ty, r_val, r_ty, span)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Approximate),
                vec![
                    l_val,
                    r_val,
                    MirOperand::Constant(MirConstant::Float(1e-9)),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    MirOperand::Constant(MirConstant::Bool(false)),
                ],
                bool_ty,
                span,
            ));
        }
        if self.is_cord_text_type(l_ty) && self.is_cord_text_type(r_ty) {
            let str_ty = MirType::semantic(self.types.primitive(Primitive::String));
            let l_widen = self.widen_text_by_type(l_val, l_ty, str_ty, span);
            let r_widen = self.widen_text_by_type(r_val, r_ty, str_ty, span);
            return Some(self.binary_temp(MirBinOp::Eq, l_widen, r_widen, bool_ty, span));
        }
        if let (
            Type::Array(l_inner) | Type::BoundedArray { element: l_inner, .. },
            Type::Array(r_inner) | Type::BoundedArray { element: r_inner, .. },
        ) = (self.normalized_type(l_ty).clone(), self.normalized_type(r_ty).clone())
        {
            return self.lower_list_items_eq(false, (l_val, l_inner), (r_val, r_inner), bool_ty, span);
        }
        let (l_val, r_val) = self.join_decimal_operands_by_type(l_val, l_ty, r_val, r_ty, span)?;
        Some(self.binary_temp(MirBinOp::Eq, l_val, r_val, bool_ty, span))
    }

    fn join_decimal_operands_by_type(
        &mut self,
        l_val: MirOperand,
        l_ty: TypeId,
        r_val: MirOperand,
        r_ty: TypeId,
        span: Span,
    ) -> Option<(MirOperand, MirOperand)> {
        let is_d64 =
            |ty: TypeId| matches!(self.normalized_type(ty), Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
        let is_int = |ty: TypeId| {
            !is_d64(ty)
                && matches!(
                    self.normalized_type(ty),
                    Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
                )
        };
        let (l_dec, r_dec) = (is_d64(l_ty), is_d64(r_ty));
        let (l_out, r_out) = if (l_dec && is_int(r_ty)) || (r_dec && is_int(l_ty)) {
            let d64_id = self
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::D64)?;
            let d64_mir = MirType::semantic(d64_id);
            let l_j = if l_dec {
                l_val
            } else {
                self.convert_scalar_to(l_val, l_ty, d64_mir, span)
            };
            let r_j = if r_dec {
                r_val
            } else {
                self.convert_scalar_to(r_val, r_ty, d64_mir, span)
            };
            (l_j, r_j)
        } else {
            (l_val, r_val)
        };
        Some((
            self.materialize_projected_operand(l_out, l_ty, span),
            self.materialize_projected_operand(r_out, r_ty, span),
        ))
    }

    fn materialize_projected_operand(&mut self, operand: MirOperand, ty: TypeId, span: Span) -> MirOperand {
        let needs_temp = match &operand {
            MirOperand::Constant(_) => true,
            MirOperand::Place(place) => !place.projections.is_empty(),
            _ => false,
        };
        if needs_temp {
            self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(ty), span)
        } else {
            operand
        }
    }

    fn widen_text_by_type(&mut self, operand: MirOperand, from: TypeId, string_ty: MirType, span: Span) -> MirOperand {
        match self.normalized_type(from) {
            Type::Primitive(Primitive::Ascii) => self.assign_temp(MirValueKind::Operand(operand), string_ty, span),
            Type::BoundedString { .. } | Type::BoundedAscii { .. } => {
                self.convert_scalar_to(operand, from, string_ty, span)
            }
            _ => operand,
        }
    }

    fn convert_scalar_to(&mut self, val: MirOperand, from: TypeId, to: MirType, span: Span) -> MirOperand {
        let conv = MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(from),
            target_ty: to,
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        };
        self.runtime_call_value(MirIntrinsic::Convert(conv), vec![val], to, span)
    }
}
