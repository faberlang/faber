//! Join operands: list, queue, stack and decimal `+` operands and their targets.

use super::{
    FunctionBuilder, HirExpression, HirExpressionLoweringVisitor, MirConstant, MirConversion, MirConversionFlavor,
    MirIntrinsic, MirOperand, MirType, MirValueKind, NumericWidth, Primitive, Type, TypeId,
};

impl FunctionBuilder<'_> {
    /// Route matching tensor/vector/matrix operand families to shaped arithmetic rather than scalar
    /// MIR.
    pub(super) fn is_addita_plus_operands(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        let (Some(lhs_ty), Some(rhs_ty)) = (lhs.ty, rhs.ty) else {
            return false;
        };
        matches!(
            (
                self.normalized_type(self.types.peel_access_marker(lhs_ty).1),
                self.normalized_type(self.types.peel_access_marker(rhs_ty).1)
            ),
            (Type::Tensor(_, _), Type::Tensor(_, _))
                | (Type::Vector(_, _), Type::Vector(_, _))
                | (Type::Matrix(_, _), Type::Matrix(_, _))
        )
    }

    /// Join decimal comparisons before producing boolean results: result typing alone cannot convey
    /// operand scales. Preserve typed decimal operands on cross-family paths that do not use a
    /// join.
    pub(super) fn lower_decimal_join_operands(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<(MirOperand, MirOperand)> {
        let Some((lhs_ty, rhs_ty, target_ty)) = self.decimal_join_target(lhs, rhs) else {
            let (l, r) = (self.lower_expr_value(lhs)?, self.lower_expr_value(rhs)?);
            // A decimal beside a float compares by exact value; the runner reads the decimal's
            // scale from the operand's static type, so a constant operand is materialized into a
            // typed temp.
            let l = self.typed_decimal_operand(lhs, l)?;
            let r = self.typed_decimal_operand(rhs, r)?;
            return Some((l, r));
        };
        let (lhs_expr, rhs_expr) = (lhs, rhs);
        let lhs = self.lower_join_operand(lhs_expr, lhs_ty, target_ty)?;
        let rhs = self.lower_join_operand(rhs_expr, rhs_ty, target_ty)?;
        // An operand already at the join type is read as it is; type it too.
        let lhs = self.typed_decimal_operand(lhs_expr, lhs)?;
        let rhs = self.typed_decimal_operand(rhs_expr, rhs)?;
        Some((lhs, rhs))
    }

    /// Materialize untyped decimal constants/projected places so consumers can recover their static
    /// scale.
    pub(super) fn typed_decimal_operand(&mut self, expr: &HirExpression, operand: MirOperand) -> Option<MirOperand> {
        // A projected place (`xs[0]`, `p.x`, `t[0]`) carries no type of its own either, so it is
        // read into a typed temp like a constant.
        let untyped = match &operand {
            MirOperand::Constant(_) => true,
            MirOperand::Place(place) => !place.projections.is_empty(),
            _ => false,
        };
        if !untyped {
            return Some(operand);
        }
        let ty = self.expr_ty(expr)?;
        let decimal = matches!(
            self.normalized_type(self.types.peel_access_marker(ty.semantic_id()).1),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        );
        // Decimal-typed integer literals still lower as unscaled integer constants. Convert
        // those by value; decimal FloatText constants already contain a scaled carrier.
        Some(
            if decimal
                && matches!(expr.kind, radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_)))
                && matches!(operand, MirOperand::Constant(MirConstant::Int(_)))
            {
                let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                self.convert_operand_to(operand, int_ty, ty.semantic_id(), expr.span)
            } else if decimal {
                self.assign_temp(MirValueKind::Operand(operand), ty, expr.span)
            } else {
                operand
            },
        )
    }

    /// Choose a decimal join only for compatible peers; floats and nonconstant integers retain
    /// cross-family comparison.
    pub(super) fn decimal_join_target(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<(MirType, MirType, TypeId)> {
        let lhs_ty = self.expr_ty(lhs)?;
        let rhs_ty = self.expr_ty(rhs)?;
        let lhs_semantic = self.types.peel_access_marker(lhs_ty.semantic_id()).1;
        let rhs_semantic = self.types.peel_access_marker(rhs_ty.semantic_id()).1;
        let lhs_width = match self.normalized_type(lhs_semantic) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
            _ => None,
        };
        let rhs_width = match self.normalized_type(rhs_semantic) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
            _ => None,
        };
        if lhs_width.is_none() && rhs_width.is_none() {
            return None;
        }
        // Keep nonconstant integer/decimal comparison exact; forcing a large integer into d64 could
        // trap.
        let plain_integer = |expr: &HirExpression, semantic: TypeId| {
            let ty = self.normalized_type(semantic);
            // `inf` beside a decimal is an exact cross-family comparison like any plain integer —
            // constant or not (joining it at `d64` would trap for a large value).
            if matches!(ty, Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()) {
                return true;
            }
            radix_semantic::passes::const_int_value(expr).is_none()
                && match ty {
                    Type::Primitive(Primitive::Int) => true,
                    Type::SizedNumeric(Primitive::Int, width) => width.integer_range().is_some(),
                    _ => false,
                }
        };
        if (lhs_width.is_some() && rhs_width.is_none() && plain_integer(rhs, rhs_semantic))
            || (rhs_width.is_some() && lhs_width.is_none() && plain_integer(lhs, lhs_semantic))
        {
            return None;
        }
        if matches!(
            self.normalized_type(lhs_semantic),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        ) || matches!(
            self.normalized_type(rhs_semantic),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        ) {
            return None;
        }
        // Reuse the analyzed d64 join: builders cannot intern types. Fall back to an operand type
        // for direct-HIR tests.
        let d64 = (0..self.types.type_count()).find_map(|index| {
            let index = u32::try_from(index).ok()?;
            let ty = TypeId(index);
            matches!(self.normalized_type(ty), Type::SizedNumeric(Primitive::Int, NumericWidth::D64)).then_some(ty)
        });
        let target = d64.unwrap_or(match (lhs_width, rhs_width) {
            (Some(NumericWidth::D64), _) | (None, None) => lhs_semantic,
            (_, Some(NumericWidth::D64)) => rhs_semantic,
            (Some(_), _) => lhs_semantic,
            (_, Some(_)) => rhs_semantic,
        });
        Some((lhs_ty, rhs_ty, target))
    }

    /// Evaluate once and convert only when source and join types differ.
    pub(super) fn lower_join_operand(
        &mut self,
        expr: &HirExpression,
        source_ty: MirType,
        target_ty: TypeId,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(expr)?;
        if self.types.equals(source_ty.semantic_id(), target_ty) {
            return Some(value);
        }
        Some(self.convert_operand_to(value, source_ty, target_ty, expr.span))
    }

    /// Emit the runtime conversion that lifts an already-lowered value to `target_ty`.
    pub(super) fn convert_operand_to(
        &mut self,
        value: MirOperand,
        source_ty: MirType,
        target_ty: TypeId,
        span: radix_lexer::Span,
    ) -> MirOperand {
        // WHY: an integer constant's MIR carrier is plain `number` / `number<u64>`, not its
        // possibly narrower HIR contextual width, and the validator checks the operand against
        // the declared source. Declare the carrier the call actually receives.
        let source_ty = match &value {
            MirOperand::Constant(MirConstant::Int(_)) => MirType::semantic(self.types.primitive(Primitive::Int)),
            MirOperand::Constant(MirConstant::UInt(_)) => self
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                .map_or_else(|| MirType::semantic(self.types.primitive(Primitive::Int)), MirType::semantic),
            _ => source_ty,
        };
        let target_ty = MirType::semantic(target_ty);
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![value],
            target_ty,
            span,
        )
    }

    /// Recognize list/queue/stack arithmetic when either operand belongs to that family, looking
    /// through aliases.
    pub(super) fn is_lista_or_queue_stack_arithmetic_operand(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
            matches!(
                self.normalized_type(ty),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. }
            )
        })
    }
}
