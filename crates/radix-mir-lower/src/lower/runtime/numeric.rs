//! Numeric receiver methods: atomics, operator methods, and `potentia` with its
//! integer, decimal and loop forms.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Whether an integer type's values can be negative.
///
/// Bare `numerus` is the signed 64-bit carrier; sized widths decide by their
/// own signedness. Non-integer families return false.
fn integer_type_can_be_negative(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Numerus) => true,
        Type::SizedNumeric(Primitive::Numerus, width) => {
            matches!(
                width,
                NumericWidth::I8 | NumericWidth::I16 | NumericWidth::I32 | NumericWidth::I64
            )
        }
        _ => false,
    }
}

/// Whether an integer type is one of the unsigned widths.
///
/// Bare `numerus` is signed, so it is not unsigned here.
fn integer_type_is_unsigned(ty: &Type) -> bool {
    matches!(
        ty,
        Type::SizedNumeric(
            Primitive::Numerus,
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64
        )
    )
}

impl FunctionBuilder<'_> {
    /// Look through receiver access markers and emit a registry-selected atomic intrinsic.
    ///
    /// A non-atomic receiver or unmatched row returns `None`, as does failed argument lowering.
    pub(super) fn lower_atomic_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let payload_ty = self.method_receiver_payload_id(receiver.ty?);
        if !matches!(self.normalized_type(payload_ty), Type::Atomic(_)) {
            return None;
        }
        let entry =
            radix_intrinsics::lookup_method_for_type(self.normalized_type(payload_ty), method_name, args.len())?;
        let op = radix_intrinsics::mir_atomic_op(entry)?;
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(self.lower_expr_value(receiver)?);
        lowered_args.extend(self.lower_hir_call_args(args)?);
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Atomic(op), lowered_args, ty, expr.span))
    }

    /// Recognize the numeric `potentia` row, which needs an expansion rather than a late method
    /// call.
    ///
    /// Other numeric method twins normally arrive as operator HIR; no matching numeric row is a
    /// no-op.
    pub(super) fn lower_numeric_operator_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if method_name != "potentia" {
            return None;
        }
        let receiver_ty = receiver.ty?;
        let normalized = self.normalized_type(receiver_ty);
        let entry = radix_intrinsics::lookup_method_for_type(normalized, method_name, args.len())?;
        if !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric) {
            return None;
        }
        self.lower_potentia(receiver, receiver_ty, args, expr)
    }

    /// Dispatch integer and float exponentiation; other receiver families return `None`.
    pub(super) fn lower_potentia(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        match self.normalized_type(receiver_ty) {
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
                self.lower_integer_potentia(receiver, receiver_ty, args, expr)
            }
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
                self.lower_fractus_potentia(receiver, args, expr)
            }
            _ => None,
        }
    }

    /// Emit repeated squaring with a nonnegative exponent and a typed accumulator initialized to
    /// one.
    ///
    /// Operands evaluate once. Mutable locals carry loop state across blocks; skipping the last
    /// unneeded square avoids spurious overflow. Decimal counts convert once to plain integers so
    /// halving uses integer two rather than a scaled decimal carrier. Negative exponents panic.
    pub(super) fn lower_integer_potentia(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let [arg] = args else {
            return None;
        };
        let decimal = self.is_decimal_receiver(receiver_ty);
        let numerus_ty = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let base = self.lower_expr_value(receiver)?;
        let argument = self.lower_expr_value(&arg.expr)?;
        let argument_ty = self.expr_ty(&arg.expr)?;
        let destination = self.push_temp(ty, expr.span);
        let accumulator = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: accumulator, name: None, ty, mutable: true, span: expr.span });
        let base_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: base_local, name: None, ty, mutable: true, span: expr.span });
        // Decimal division by raw Int(2) would divide by 2e-8, growing rather than halving counts.
        let (exponent_ty, exponent) = if decimal {
            // Convert a typed decimal source, not the untyped MIR literal's integer interpretation.
            let argument_temp = self.assign_new_temp(MirValueKind::Operand(argument), argument_ty, expr.span);
            let converted = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: argument_ty,
                    target_ty: numerus_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Temp(argument_temp)],
                numerus_ty,
                expr.span,
            );
            (numerus_ty, converted)
        } else {
            (argument_ty, argument)
        };
        let exponent_local = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: exponent_local,
            name: None,
            ty: exponent_ty,
            mutable: true,
            span: expr.span,
        });
        let accumulator_place = MirPlace::local(accumulator);
        let base_place = MirPlace::local(base_local);
        let exponent_place = MirPlace::local(exponent_local);
        // The raw decimal carrier Int(1) is not mathematical one.
        let accumulator_start = if decimal {
            self.lower_decimal_one(ty, numerus_ty, expr.span)
        } else {
            MirOperand::Constant(MirConstant::Int(1))
        };
        let (base_start, exponent_start) =
            self.integer_potentia_starts(base, exponent, receiver_ty, ty, &arg.expr, expr.span);
        self.assign(accumulator_place.clone(), accumulator_start, ty, expr.span);
        self.assign(base_place.clone(), base_start, ty, expr.span);
        self.assign(exponent_place.clone(), exponent_start, exponent_ty, expr.span);

        let done =
            self.emit_potentia_loop(&accumulator_place, &base_place, &exponent_place, exponent_ty, ty, expr.span);
        self.switch_to(done);
        self.assign(MirPlace::temp(destination), MirOperand::Place(accumulator_place), ty, expr.span);
        Some(MirOperand::Temp(destination))
    }

    /// Prepare the base and exponent stored before the integer power loop.
    ///
    /// A range-typed even power has an unsigned result type, but its base may
    /// be signed. Squaring that base into the unsigned carrier is exact (the
    /// square of the base is never larger than the power it starts), and every
    /// later loop value is nonnegative. The base therefore never has to be
    /// stored as a negative value in an unsigned slot, which would trap before
    /// the power could run. Halving the exponent keeps `n` and `n/2` equivalent
    /// for the peeled square.
    fn integer_potentia_starts(
        &mut self,
        base: MirOperand,
        exponent: MirOperand,
        receiver_ty: TypeId,
        result_ty: MirType,
        exponent_expr: &HirExpression,
        span: Span,
    ) -> (MirOperand, MirOperand) {
        let Some(half_value) = self.integer_power_peeled_half(receiver_ty, result_ty, exponent_expr) else {
            return (base, exponent);
        };
        let half = MirOperand::Constant(MirConstant::Int(half_value));
        if half_value == 0 {
            return (MirOperand::Constant(MirConstant::Int(1)), half);
        }
        let squared = self.binary_temp(MirBinOp::Mul, base.clone(), base, result_ty, span);
        (squared, half)
    }

    /// The halved exponent of an integer power that must start from its squared base.
    ///
    /// This is the case where the refined result type is unsigned and the
    /// receiver can be negative. A constant nonnegative even exponent is the
    /// only shape the range analysis types that way; a variable exponent keeps
    /// the signed 64-bit cap. A zero exponent needs no base, so it returns 0
    /// without a square.
    fn integer_power_peeled_half(
        &self,
        receiver_ty: TypeId,
        result_ty: MirType,
        exponent_expr: &HirExpression,
    ) -> Option<i64> {
        if !integer_type_can_be_negative(self.normalized_type(receiver_ty))
            || !integer_type_is_unsigned(self.normalized_type(result_ty.semantic_id()))
        {
            return None;
        }
        let exponent = radix_semantic::passes::const_int_value(exponent_expr)?;
        if exponent < 0 || exponent % 2 != 0 {
            return None;
        }
        i64::try_from(exponent / 2).ok()
    }

    /// Whether exponentiation uses a width-scaled decimal carrier after alias normalization.
    pub(super) fn is_decimal_receiver(&self, receiver_ty: TypeId) -> bool {
        matches!(
            self.normalized_type(receiver_ty),
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal()
        )
    }

    /// Convert plain integer one into the decimal accumulator type.
    ///
    /// A bare `Int(1)` stored directly would mean the raw scaled carrier, not decimal one.
    pub(super) fn lower_decimal_one(&mut self, target_ty: MirType, numerus_ty: MirType, span: Span) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: numerus_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Constant(MirConstant::Int(1))],
            target_ty,
            span,
        )
    }

    /// Update initialized accumulator/base/exponent places by repeated squaring and return the exit
    /// block.
    ///
    /// Reject negative counts before iteration. The caller switches to the returned block; all loop
    /// state is addressable storage, and the base is squared only when another iteration remains.
    pub(super) fn emit_potentia_loop(
        &mut self,
        accumulator_place: &MirPlace,
        base_place: &MirPlace,
        exponent_place: &MirPlace,
        exponent_ty: MirType,
        ty: MirType,
        span: Span,
    ) -> MirBlockId {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let loop_check = self.fresh_block(span);
        let body = self.fresh_block(span);
        let multiply = self.fresh_block(span);
        let shift = self.fresh_block(span);
        let square = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.trap_negative_potentia_exponent(exponent_place, loop_check, span);

        self.switch_to(loop_check);
        let has_exponent = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_exponent, then_block: body, else_block: done },
            span,
        );

        self.switch_to(body);
        let odd_part = self.binary_temp(
            MirBinOp::Mod,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            exponent_ty,
            span,
        );
        let is_odd = self.binary_temp(
            MirBinOp::NotEq,
            odd_part,
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_odd, then_block: multiply, else_block: shift },
            span,
        );

        self.switch_to(multiply);
        let product = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(accumulator_place.clone()),
            MirOperand::Place(base_place.clone()),
            ty,
            span,
        );
        self.assign(accumulator_place.clone(), product, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(shift), span);

        self.switch_to(shift);
        let half = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            exponent_ty,
            span,
        );
        self.assign(exponent_place.clone(), half, exponent_ty, span);
        let has_more = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(exponent_place.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_more, then_block: square, else_block: loop_check },
            span,
        );

        self.switch_to(square);
        let squared = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(base_place.clone()),
            MirOperand::Place(base_place.clone()),
            ty,
            span,
        );
        self.assign(base_place.clone(), squared, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(loop_check), span);
        done
    }

    /// Branch nonnegative exponents to `proceed`; negative counts panic rather than take an error
    /// channel.
    pub(super) fn trap_negative_potentia_exponent(&mut self, exponent: &MirPlace, proceed: MirBlockId, span: Span) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(exponent.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        let trap = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: negative, then_block: trap, else_block: proceed },
            span,
        );
        self.switch_to(trap);
        let message = MirOperand::Constant(MirConstant::String(self.context.diagnostic_potentia_negative_exponent));
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }
}

#[cfg(test)]
#[path = "numeric_test.rs"]
mod numeric_test;
