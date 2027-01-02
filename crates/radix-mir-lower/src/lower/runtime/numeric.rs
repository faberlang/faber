//! Numeric receiver methods: atomics, operator methods, and `potentia` with its
//! integer, decimal and loop forms.

#[allow(clippy::wildcard_imports)]
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::lower) enum ScalarArithOp {
    Div,
    Mod,
    Pow,
    DirectPow,
    Shl,
    Shr,
}

#[derive(Clone, Copy)]
enum IntFamily {
    Signed { bits: u8, min: i64, max: i64 },
    Unsigned { bits: u8, max: u64 },
}

impl IntFamily {
    fn from_type(ty: &Type) -> Option<Self> {
        match ty {
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                Some(Self::Signed { bits: 64, min: i64::MIN, max: i64::MAX })
            }
            Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. }
                if !width.is_wide_int() && !width.is_unbounded() =>
            {
                if *width == NumericWidth::U64 {
                    Some(Self::Unsigned { bits: 64, max: u64::MAX })
                } else {
                    Some(Self::Signed { bits: 64, min: i64::MIN, max: i64::MAX })
                }
            }
            // Exact narrow integers and saturating words compute in the 64-bit
            // exact carrier; the store checks or saturates the destination slot.
            // Wide integers (`> 64` bits) return `None` so they bypass 64-bit guards.
            Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
                | NumericWidth::I16
                | NumericWidth::I32
                | NumericWidth::I64
                | NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32,
            )
            | Type::SaturatingWord(
                NumericWidth::I8
                | NumericWidth::I16
                | NumericWidth::I32
                | NumericWidth::I64
                | NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32,
            ) => Some(Self::Signed { bits: 64, min: i64::MIN, max: i64::MAX }),
            Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(b) | NumericWidth::UnsignedBits(b))
            | Type::SaturatingWord(NumericWidth::SignedBits(b) | NumericWidth::UnsignedBits(b))
                if *b <= 64 =>
            {
                Some(Self::Signed { bits: 64, min: i64::MIN, max: i64::MAX })
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::U64) | Type::SaturatingWord(NumericWidth::U64) => {
                Some(Self::Unsigned { bits: 64, max: u64::MAX })
            }
            Type::SizedNumeric(Primitive::Int, _) | Type::SaturatingWord(_) => None,
            _ => None,
        }
    }

    fn max_constant(self) -> MirOperand {
        match self {
            Self::Signed { max, .. } => MirOperand::Constant(MirConstant::Int(max)),
            Self::Unsigned { max, .. } => {
                if let Ok(signed) = i64::try_from(max) {
                    MirOperand::Constant(MirConstant::Int(signed))
                } else {
                    MirOperand::Constant(MirConstant::UInt(max))
                }
            }
        }
    }
}

/// Whether an integer type's values can be negative.
///
/// Bare `numerus` is the signed 64-bit carrier; sized widths decide by their
/// own signedness. Non-integer families return false.
fn integer_type_can_be_negative(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => true,
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width.is_signed_int() || width.is_unbounded(),
        _ => false,
    }
}

/// Whether an integer type is one of the unsigned widths.
///
/// Bare `numerus` is signed, so it is not unsigned here.
fn integer_type_is_unsigned(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width.is_unsigned_int(),
        _ => false,
    }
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

    /// Lower `complex<T>` methods (`conj`, `abs`, `norm`, `exp`, `ln`, `sqrt`, `sin`, `cos`) to `MirIntrinsic::Complex`.
    pub(super) fn lower_complex_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let payload_ty = self.method_receiver_payload_id(receiver.ty?);
        if !matches!(self.normalized_type(payload_ty), Type::Complex(_)) {
            return None;
        }
        let entry =
            radix_intrinsics::lookup_method_for_type(self.normalized_type(payload_ty), method_name, args.len())?;
        let op = radix_intrinsics::mir_complex_op(entry)?;
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(self.lower_expr_value(receiver)?);
        lowered_args.extend(self.lower_hir_call_args(args)?);
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Complex(op), lowered_args, ty, expr.span))
    }

    /// Recognize the 9 failable numeric scalar arithmetic methods (`divisa`/`divida`,
    /// `modulata`/`modula`, `potentia`, `sinistrata`/`sinistra`, `dextrata`/`dextra`)
    /// and lower them through failable helpers so error cases route to the error channel.
    pub(super) fn lower_numeric_operator_method(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (op, in_place, direct_trap) = match method_name {
            "divisa" => (ScalarArithOp::Div, false, false),
            "divida" => (ScalarArithOp::Div, true, false),
            "modulata" => (ScalarArithOp::Mod, false, false),
            "modula" => (ScalarArithOp::Mod, true, false),
            "power" => (ScalarArithOp::Pow, false, false),
            radix_semantic_core::passes::shared::GLYPH_POWER_MARKER => (ScalarArithOp::DirectPow, false, true),
            "sinistrata" => (ScalarArithOp::Shl, false, false),
            "sinistra" => (ScalarArithOp::Shl, true, false),
            "dextrata" => (ScalarArithOp::Shr, false, false),
            "dextra" => (ScalarArithOp::Shr, true, false),
            _ => return None,
        };
        let receiver_ty = receiver.ty?;
        let payload_ty = self.method_receiver_payload_id(receiver_ty);
        let normalized = self.normalized_type(payload_ty);
        let lookup_name = if direct_trap { "power" } else { method_name };
        let entry = radix_intrinsics::lookup_method_for_type(normalized, lookup_name, args.len())?;
        if !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric) {
            return None;
        }
        if matches!(op, ScalarArithOp::Pow | ScalarArithOp::DirectPow) {
            return self.lower_potentia(receiver, payload_ty, args, expr, direct_trap);
        }
        let [arg] = args else {
            return None;
        };
        if self.device.role.is_some() {
            return None;
        }
        let place_ty = MirType::semantic(payload_ty);
        let op_ty = if in_place {
            match self.normalized_type(payload_ty) {
                Type::ModularWord(_)
                | Type::SaturatingWord(NumericWidth::U64)
                | Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => place_ty,
                Type::SizedNumeric(Primitive::Int, w)
                | Type::SaturatingWord(w)
                | Type::RangedInt { width: w, .. }
                | Type::WitnessRangedInt { width: w, .. }
                    if w.is_wide_int() || w.is_unbounded() =>
                {
                    place_ty
                }
                _ => MirType::semantic(self.types.primitive(Primitive::Int)),
            }
        } else {
            self.expr_ty(expr)?
        };
        let arg_ty = self.expr_ty(&arg.expr)?;
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        if in_place {
            let place = self.lower_projectable_place(receiver)?;
            let lhs = MirOperand::Place(place.clone());
            let rhs = self.lower_call_arg_value(&arg.expr)?;
            let helper = self.push_scalar_arith_helper(op, place_ty, arg_ty, op_ty, textus, expr.span);
            let value =
                self.lower_failable_call(MirCallee::Function(helper), vec![lhs, rhs], op_ty, textus, None, expr.span)?;
            let stored = if self.is_integer_store_slot(place_ty) {
                let site = self.assignment_store_site(receiver, &place);
                self.integer_store_convert(value, op_ty, place_ty, site, expr.span)
            } else {
                value
            };
            self.assign(place, stored, place_ty, expr.span);
            Some(MirOperand::Constant(MirConstant::Unit))
        } else {
            let lhs = self.lower_call_arg_value(receiver)?;
            let rhs = self.lower_call_arg_value(&arg.expr)?;
            let helper =
                self.push_scalar_arith_helper(op, MirType::semantic(payload_ty), arg_ty, op_ty, textus, expr.span);
            self.lower_failable_call(MirCallee::Function(helper), vec![lhs, rhs], op_ty, textus, None, expr.span)
        }
    }

    /// Dispatch integer and float exponentiation; other receiver families return `None`.
    pub(super) fn lower_potentia(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        args: &[HirCallArg],
        expr: &HirExpression,
        direct_trap: bool,
    ) -> Option<MirOperand> {
        match self.normalized_type(receiver_ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. } => {
                if self.device.role.is_some() {
                    return self.lower_integer_potentia(receiver, receiver_ty, args, expr, direct_trap);
                }
                let ty = self.expr_ty(expr)?;
                let [arg] = args else {
                    return None;
                };
                let decimal = self.is_decimal_receiver(receiver_ty);
                let numerus_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                let base = self.lower_call_arg_value(receiver)?;
                let argument = self.lower_call_arg_value(&arg.expr)?;
                let argument_ty = self.expr_ty(&arg.expr)?;
                let (exponent_ty, exponent) = if decimal {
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
                let (base_start, exponent_start, helper_receiver_ty, helper_arg_ty) =
                    if let Some(half_value) = self.integer_power_peeled_half(receiver_ty, ty, &arg.expr) {
                        let half = MirOperand::Constant(MirConstant::Int(half_value));
                        if half_value == 0 {
                            (MirOperand::Constant(MirConstant::Int(1)), half, numerus_ty, numerus_ty)
                        } else {
                            let squared = self.binary_temp(MirBinOp::Mul, base.clone(), base, ty, expr.span);
                            (squared, half, ty, numerus_ty)
                        }
                    } else {
                        (base, exponent, MirType::semantic(receiver_ty), exponent_ty)
                    };
                let base_arg = MirOperand::Temp(self.assign_new_temp(
                    MirValueKind::Operand(base_start),
                    helper_receiver_ty,
                    expr.span,
                ));
                let exponent_arg = MirOperand::Temp(self.assign_new_temp(
                    MirValueKind::Operand(exponent_start),
                    helper_arg_ty,
                    expr.span,
                ));
                let textus = MirType::semantic(self.types.primitive(Primitive::String));
                let helper_op = if direct_trap {
                    ScalarArithOp::DirectPow
                } else {
                    ScalarArithOp::Pow
                };
                let helper = self.push_scalar_arith_helper(
                    helper_op,
                    helper_receiver_ty,
                    helper_arg_ty,
                    ty,
                    textus,
                    expr.span,
                );
                if direct_trap {
                    self.emit_call(
                        MirCallee::Function(helper),
                        vec![base_arg, exponent_arg],
                        ty,
                        expr.span,
                    )
                } else {
                    self.lower_failable_call(
                        MirCallee::Function(helper),
                        vec![base_arg, exponent_arg],
                        ty,
                        textus,
                        None,
                        expr.span,
                    )
                }
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            // A policy float cell reads as an ordinary float of its width; the
            // power loop computes at the result carrier like any other math.
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. } => self.lower_fractus_potentia(receiver, args, expr),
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
        direct_trap: bool,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let [arg] = args else {
            return None;
        };
        let decimal = self.is_decimal_receiver(receiver_ty);
        let numerus_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let base = self.lower_expr_value(receiver)?;
        let argument = self.lower_expr_value(&arg.expr)?;
        let argument_ty = self.expr_ty(&arg.expr)?;
        let destination = self.push_temp(ty, expr.span);
        let accumulator = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: accumulator, name: None, ty, mutable: true, span: expr.span });
        let base_local = self.next_local_id();
        self.storage
            .locals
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
        self.storage.locals.push(MirLocalDecl {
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

        let done = self.emit_potentia_loop(
            &accumulator_place,
            &base_place,
            &exponent_place,
            exponent_ty,
            ty,
            direct_trap,
            expr.span,
        );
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
        let exponent = radix_semantic_core::passes::const_int_value(exponent_expr)?;
        if exponent < 0 || exponent % 2 != 0 {
            return None;
        }
        i64::try_from(exponent / 2).ok()
    }

    /// Whether exponentiation uses a width-scaled decimal carrier after alias normalization.
    pub(super) fn is_decimal_receiver(&self, receiver_ty: TypeId) -> bool {
        matches!(
            self.normalized_type(receiver_ty),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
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
        direct_trap: bool,
        span: Span,
    ) -> MirBlockId {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let loop_check = self.fresh_block(span);
        let body = self.fresh_block(span);
        let multiply = self.fresh_block(span);
        let shift = self.fresh_block(span);
        let square = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.trap_negative_potentia_exponent(exponent_place, loop_check, direct_trap, span);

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
        let acc_val = MirOperand::Place(accumulator_place.clone());
        let base_val = MirOperand::Place(base_place.clone());
        let product = self.checked_potentia_mul(acc_val, base_val, ty, direct_trap, span);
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
        let base_sq = MirOperand::Place(base_place.clone());
        let squared = self.checked_potentia_mul(base_sq.clone(), base_sq, ty, direct_trap, span);
        self.assign(base_place.clone(), squared, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(loop_check), span);
        done
    }

    /// Terminate the current block with `ReturnError` on failable paths, or fatal `Panic` on
    /// infallible/direct-trap paths.
    fn terminate_potentia_failure(&mut self, message: MirOperand, direct_trap: bool, span: Span) {
        if !direct_trap && self.signature.error_ty.is_some() {
            self.terminate_current(MirTerminatorKind::ReturnError(message), span);
            return;
        }
        let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    /// Branch nonnegative exponents to `proceed`; negative counts return on the error channel when
    /// `!direct_trap` and `self.signature.error_ty` is set, or panic otherwise.
    pub(super) fn trap_negative_potentia_exponent(
        &mut self,
        exponent: &MirPlace,
        proceed: MirBlockId,
        direct_trap: bool,
        span: Span,
    ) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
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
        let message = MirOperand::Constant(MirConstant::String(self.context.diagnostics.potentia_negative_exponent));
        self.terminate_potentia_failure(message, direct_trap, span);
    }

    /// Multiply `a * b` inside `emit_potentia_loop`, checking overflow for bounded integer
    /// families when failable or on host/direct-trap paths.
    fn checked_potentia_mul(
        &mut self,
        a: MirOperand,
        b: MirOperand,
        ty: MirType,
        direct_trap: bool,
        span: Span,
    ) -> MirOperand {
        let check_overflow = self.signature.error_ty.is_some() || direct_trap;
        let int_family = check_overflow
            .then(|| IntFamily::from_type(self.normalized_type(ty.semantic_id())))
            .flatten();
        let wide = match self.normalized_type(ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_wide_int() && check_overflow =>
            {
                Some(*width)
            }
            _ => None,
        };
        if int_family.is_none() && wide.is_none() {
            return self.binary_temp(MirBinOp::Mul, a, b, ty, span);
        }
        let (signed, min_op, max_op) = if let Some(width) = wide {
            let signed = width.is_signed_int();
            let bits = match width.int_bit_width() {
                Some(bits) => bits,
                None => {
                    self.errors
                        .push(MirError::unsupported(span, "wide integer power requires a bounded width"));
                    return MirOperand::Constant(MirConstant::Int(0));
                }
            };
            // Build the bounds without representing a wide literal in MIR, and
            // without ever producing an out-of-range positive signed value.
            let one = MirOperand::Constant(MirConstant::Int(1));
            let shift = i64::from(bits - if signed { 2 } else { 1 });
            // The shift must start with a wide operand; two bare constants would
            // otherwise perform a narrow shift before reaching the wide result.
            let wide_one = MirOperand::Temp(self.assign_new_temp(MirValueKind::Operand(one.clone()), ty, span));
            let top =
                self.binary_temp(MirBinOp::Shl, wide_one, MirOperand::Constant(MirConstant::Int(shift)), ty, span);
            let below = self.binary_temp(MirBinOp::Sub, top, one.clone(), ty, span);
            let twice = self.binary_temp(MirBinOp::Mul, below, MirOperand::Constant(MirConstant::Int(2)), ty, span);
            let max = self.binary_temp(MirBinOp::Add, twice, one.clone(), ty, span);
            let min = if signed {
                let neg = MirOperand::Temp(self.assign_new_temp(
                    MirValueKind::Unary { op: MirUnOp::Neg, operand: max.clone() },
                    ty,
                    span,
                ));
                self.binary_temp(MirBinOp::Sub, neg, one, ty, span)
            } else {
                MirOperand::Constant(MirConstant::Int(0))
            };
            (signed, min, max)
        } else if let Some(family) = int_family {
            let min = match family {
                IntFamily::Signed { min, .. } => min,
                _ => 0,
            };
            (
                matches!(family, IntFamily::Signed { .. }),
                MirOperand::Constant(MirConstant::Int(min)),
                family.max_constant(),
            )
        } else {
            return self.binary_temp(MirBinOp::Mul, a, b, ty, span);
        };
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let overflow_msg = MirOperand::Constant(MirConstant::String(self.context.diagnostics.numerus_overflow));
        let ok_block = self.fresh_block(span);
        let err_block = self.fresh_block(span);
        let a_zero = self.binary_temp(
            MirBinOp::Eq,
            a.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        let b_zero = self.binary_temp(
            MirBinOp::Eq,
            b.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        let any_zero = self.binary_temp(MirBinOp::Or, a_zero, b_zero, bool_ty, span);
        let check_nonzero = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: any_zero, then_block: ok_block, else_block: check_nonzero },
            span,
        );

        self.switch_to(check_nonzero);
        let limit_ty = if wide.is_some() {
            ty
        } else if signed {
            MirType::semantic(self.types.primitive(Primitive::Int))
        } else {
            MirType::semantic(self.types.primitive(Primitive::Unsigned))
        };
        match signed {
            false => {
                let limit = self.binary_temp(MirBinOp::Div, max_op, b.clone(), limit_ty, span);
                let too_big = self.binary_temp(MirBinOp::Gt, a.clone(), limit, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: too_big, then_block: err_block, else_block: ok_block },
                    span,
                );
            }
            true => {
                let zero = MirOperand::Constant(MirConstant::Int(0));
                let one = MirOperand::Constant(MirConstant::Int(1));

                // Guard `min` operands before negating or dividing.
                let a_is_min = self.binary_temp(MirBinOp::Eq, a.clone(), min_op.clone(), bool_ty, span);
                let b_is_one = self.binary_temp(MirBinOp::Eq, b.clone(), one.clone(), bool_ty, span);
                let a_min_ok = self.binary_temp(
                    MirBinOp::NotEq,
                    b_is_one,
                    MirOperand::Constant(MirConstant::Bool(true)),
                    bool_ty,
                    span,
                );
                let a_min_fail = self.binary_temp(MirBinOp::And, a_is_min, a_min_ok, bool_ty, span);

                let b_is_min = self.binary_temp(MirBinOp::Eq, b.clone(), min_op.clone(), bool_ty, span);
                let a_is_one = self.binary_temp(MirBinOp::Eq, a.clone(), one, bool_ty, span);
                let b_min_ok = self.binary_temp(
                    MirBinOp::NotEq,
                    a_is_one,
                    MirOperand::Constant(MirConstant::Bool(true)),
                    bool_ty,
                    span,
                );
                let b_min_fail = self.binary_temp(MirBinOp::And, b_is_min, b_min_ok, bool_ty, span);

                let min_fail = self.binary_temp(MirBinOp::Or, a_min_fail, b_min_fail, bool_ty, span);
                let sign_check = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: min_fail, then_block: err_block, else_block: sign_check },
                    span,
                );

                self.switch_to(sign_check);
                let a_pos = self.binary_temp(MirBinOp::Gt, a.clone(), zero.clone(), bool_ty, span);
                let pos_a_block = self.fresh_block(span);
                let neg_a_block = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: a_pos, then_block: pos_a_block, else_block: neg_a_block },
                    span,
                );

                // a > 0
                self.switch_to(pos_a_block);
                let b_pos = self.binary_temp(MirBinOp::Gt, b.clone(), zero.clone(), bool_ty, span);
                let pp = self.fresh_block(span);
                let pn = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: b_pos, then_block: pp, else_block: pn },
                    span,
                );
                self.switch_to(pp);
                let lim_pp = self.binary_temp(MirBinOp::Div, max_op.clone(), b.clone(), limit_ty, span);
                let over_pp = self.binary_temp(MirBinOp::Gt, a.clone(), lim_pp, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: over_pp, then_block: err_block, else_block: ok_block },
                    span,
                );
                self.switch_to(pn);
                let lim_pn = self.binary_temp(MirBinOp::Div, min_op.clone(), a.clone(), limit_ty, span);
                let rem_pn = self.binary_temp(MirBinOp::Mod, min_op.clone(), a.clone(), limit_ty, span);
                let rem_zero_pn = self.binary_temp(MirBinOp::Eq, rem_pn, zero.clone(), bool_ty, span);
                let exact_over_pn = self.binary_temp(MirBinOp::Lt, b.clone(), lim_pn.clone(), bool_ty, span);
                let inexact_over_pn = self.binary_temp(MirBinOp::LtEq, b.clone(), lim_pn, bool_ty, span);
                let pn_exact = self.binary_temp(MirBinOp::And, rem_zero_pn.clone(), exact_over_pn, bool_ty, span);
                let not_rem_zero_pn = self.binary_temp(
                    MirBinOp::NotEq,
                    rem_zero_pn,
                    MirOperand::Constant(MirConstant::Bool(true)),
                    bool_ty,
                    span,
                );
                let pn_inexact = self.binary_temp(MirBinOp::And, not_rem_zero_pn, inexact_over_pn, bool_ty, span);
                let over_pn = self.binary_temp(MirBinOp::Or, pn_exact, pn_inexact, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: over_pn, then_block: err_block, else_block: ok_block },
                    span,
                );

                // a < 0
                self.switch_to(neg_a_block);
                let b_pos2 = self.binary_temp(MirBinOp::Gt, b.clone(), zero.clone(), bool_ty, span);
                let np = self.fresh_block(span);
                let nn = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: b_pos2, then_block: np, else_block: nn },
                    span,
                );
                self.switch_to(np);
                let lim_np = self.binary_temp(MirBinOp::Div, min_op.clone(), b.clone(), limit_ty, span);
                let rem_np = self.binary_temp(MirBinOp::Mod, min_op, b.clone(), limit_ty, span);
                let rem_zero_np = self.binary_temp(MirBinOp::Eq, rem_np, zero, bool_ty, span);
                let exact_over_np = self.binary_temp(MirBinOp::Lt, a.clone(), lim_np.clone(), bool_ty, span);
                let inexact_over_np = self.binary_temp(MirBinOp::LtEq, a.clone(), lim_np, bool_ty, span);
                let np_exact = self.binary_temp(MirBinOp::And, rem_zero_np.clone(), exact_over_np, bool_ty, span);
                let not_rem_zero_np = self.binary_temp(
                    MirBinOp::NotEq,
                    rem_zero_np,
                    MirOperand::Constant(MirConstant::Bool(true)),
                    bool_ty,
                    span,
                );
                let np_inexact = self.binary_temp(MirBinOp::And, not_rem_zero_np, inexact_over_np, bool_ty, span);
                let over_np = self.binary_temp(MirBinOp::Or, np_exact, np_inexact, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: over_np, then_block: err_block, else_block: ok_block },
                    span,
                );
                self.switch_to(nn);
                let neg_a = MirOperand::Temp(self.assign_new_temp(
                    MirValueKind::Unary { op: MirUnOp::Neg, operand: a.clone() },
                    limit_ty,
                    span,
                ));
                let neg_b = MirOperand::Temp(self.assign_new_temp(
                    MirValueKind::Unary { op: MirUnOp::Neg, operand: b.clone() },
                    limit_ty,
                    span,
                ));
                let lim_nn = self.binary_temp(MirBinOp::Div, max_op, neg_b, limit_ty, span);
                let over_nn = self.binary_temp(MirBinOp::Gt, neg_a, lim_nn, bool_ty, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: over_nn, then_block: err_block, else_block: ok_block },
                    span,
                );
            }
        }

        self.switch_to(err_block);
        self.terminate_potentia_failure(overflow_msg, direct_trap, span);

        self.switch_to(ok_block);
        self.binary_temp(MirBinOp::Mul, a, b, ty, span)
    }

    /// Cache a scalar arithmetic helper for `divisa`/`divida`, `modulata`/`modula`,
    /// `potentia` (failable `Pow` or trapping `DirectPow`), `sinistrata`/`sinistra`,
    /// or `dextrata`/`dextra`.
    pub(super) fn push_scalar_arith_helper(
        &mut self,
        op: ScalarArithOp,
        receiver_ty: MirType,
        arg_ty: MirType,
        return_ty: MirType,
        error_ty: MirType,
        span: Span,
    ) -> MirFunctionId {
        let key = super::SyntheticHelperKey::ScalarArith { op, receiver_ty, arg_ty, return_ty, error_ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let helper_error_ty = (op != ScalarArithOp::DirectPow).then_some(error_ty);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            helper_error_ty,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let lhs_local = nested.next_local_id();
        nested.storage.params.push(MirParam {
            local: lhs_local,
            name: None,
            ty: receiver_ty,
            mode: MirParamMode::Owned,
            span,
        });
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: lhs_local, name: None, ty: receiver_ty, mutable: false, span });
        let rhs_local = nested.next_local_id();
        nested.storage.params.push(MirParam {
            local: rhs_local,
            name: None,
            ty: arg_ty,
            mode: MirParamMode::Owned,
            span,
        });
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: rhs_local, name: None, ty: arg_ty, mutable: false, span });
        let lhs = MirOperand::Place(MirPlace::local(lhs_local));
        let rhs = MirOperand::Place(MirPlace::local(rhs_local));

        let entry = nested.fresh_block(span);
        nested.switch_to(entry);

        match op {
            ScalarArithOp::Div | ScalarArithOp::Mod => {
                nested.emit_checked_scalar_div_mod(
                    op == ScalarArithOp::Mod,
                    lhs,
                    rhs,
                    receiver_ty,
                    arg_ty,
                    return_ty,
                    span,
                );
            }
            ScalarArithOp::Shl | ScalarArithOp::Shr => {
                nested.emit_checked_scalar_shift(op == ScalarArithOp::Shr, lhs, rhs, receiver_ty, return_ty, span);
            }
            ScalarArithOp::Pow | ScalarArithOp::DirectPow => {
                let acc_local = nested.next_local_id();
                nested.storage.locals.push(MirLocalDecl {
                    id: acc_local,
                    name: None,
                    ty: return_ty,
                    mutable: true,
                    span,
                });
                let base_local = nested.next_local_id();
                nested.storage.locals.push(MirLocalDecl {
                    id: base_local,
                    name: None,
                    ty: return_ty,
                    mutable: true,
                    span,
                });
                let exp_local = nested.next_local_id();
                nested
                    .storage
                    .locals
                    .push(MirLocalDecl { id: exp_local, name: None, ty: arg_ty, mutable: true, span });
                let acc_place = MirPlace::local(acc_local);
                let base_place = MirPlace::local(base_local);
                let exp_place = MirPlace::local(exp_local);
                let decimal = nested.is_decimal_receiver(receiver_ty.semantic_id());
                let numerus_ty = MirType::semantic(nested.types.primitive(Primitive::Int));
                let acc_start = if decimal {
                    nested.lower_decimal_one(return_ty, numerus_ty, span)
                } else {
                    MirOperand::Constant(MirConstant::Int(1))
                };
                nested.assign(acc_place.clone(), acc_start, return_ty, span);
                nested.assign(base_place.clone(), lhs, return_ty, span);
                nested.assign(exp_place.clone(), rhs, arg_ty, span);
                let done = nested.emit_potentia_loop(
                    &acc_place,
                    &base_place,
                    &exp_place,
                    arg_ty,
                    return_ty,
                    op == ScalarArithOp::DirectPow,
                    span,
                );
                nested.switch_to(done);
                nested.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Place(acc_place))), span);
            }
        }

        let id = if let Some(error_ty) = helper_error_ty {
            Self::finish_synthetic_function(
                &mut self.errors,
                &mut self.synthetics.functions,
                id,
                nested,
                return_ty,
                error_ty,
                span,
            )
        } else {
            let blocks = nested.finish_blocks();
            self.errors.extend(nested.errors);
            self.synthetics.functions.push(MirFunction {
                id,
                source: None,
                name: None,
                params: nested.storage.params,
                locals: nested.storage.locals,
                temps: nested.temps,
                blocks,
                return_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            });
            id
        };
        self.synthetics.helpers.insert(key, id);
        id
    }

    fn emit_checked_scalar_div_mod(
        &mut self,
        is_mod: bool,
        lhs: MirOperand,
        rhs: MirOperand,
        receiver_ty: MirType,
        arg_ty: MirType,
        return_ty: MirType,
        span: Span,
    ) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let normalized = self.normalized_type(receiver_ty.semantic_id()).clone();
        let mir_op = if is_mod { MirBinOp::Mod } else { MirBinOp::Div };
        let (zero_const, div_err_sym) = match &normalized {
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. } => (
                MirOperand::Constant(MirConstant::Float(0.0)),
                self.context.diagnostics.numerus_division_failed,
            ),
            Type::ModularWord(_) => (
                MirOperand::Constant(MirConstant::Int(0)),
                self.context.diagnostics.modulus_division_failed,
            ),
            _ => (
                MirOperand::Constant(MirConstant::Int(0)),
                self.context.diagnostics.numerus_division_failed,
            ),
        };
        let div_zero = self.binary_temp(MirBinOp::Eq, rhs.clone(), zero_const, bool_ty, span);
        let err_zero = self.fresh_block(span);
        let after_zero = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: div_zero, then_block: err_zero, else_block: after_zero },
            span,
        );
        self.switch_to(err_zero);
        self.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(div_err_sym))),
            span,
        );

        self.switch_to(after_zero);
        // Both machine division and remainder can trap on MIN / -1. The
        // mathematical remainder is zero; division reports overflow.
        if (!is_mod || integer_type_can_be_negative(self.normalized_type(arg_ty.semantic_id())))
            && let Some(IntFamily::Signed { min, .. }) = IntFamily::from_type(&normalized)
        {
            let is_min = self.binary_temp(
                MirBinOp::Eq,
                lhs.clone(),
                MirOperand::Constant(MirConstant::Int(min)),
                bool_ty,
                span,
            );
            let is_neg_one = self.binary_temp(
                MirBinOp::Eq,
                rhs.clone(),
                MirOperand::Constant(MirConstant::Int(-1)),
                bool_ty,
                span,
            );
            let min_neg_one = self.binary_temp(MirBinOp::And, is_min, is_neg_one, bool_ty, span);
            let min_neg_one_block = self.fresh_block(span);
            let do_op = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: min_neg_one, then_block: min_neg_one_block, else_block: do_op },
                span,
            );
            self.switch_to(min_neg_one_block);
            let exceptional = if is_mod {
                MirTerminatorKind::Return(Some(self.binary_temp(
                    MirBinOp::Sub,
                    lhs.clone(),
                    lhs.clone(),
                    return_ty,
                    span,
                )))
            } else {
                MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                    self.context.diagnostics.numerus_overflow,
                )))
            };
            self.terminate_current(exceptional, span);
            self.switch_to(do_op);
        }
        let result = self.binary_temp(mir_op, lhs, rhs, return_ty, span);
        self.terminate_current(MirTerminatorKind::Return(Some(result)), span);
    }

    fn emit_checked_scalar_shift(
        &mut self,
        is_shr: bool,
        lhs: MirOperand,
        rhs: MirOperand,
        receiver_ty: MirType,
        return_ty: MirType,
        span: Span,
    ) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let normalized = self.normalized_type(receiver_ty.semantic_id()).clone();
        let mir_op = if is_shr { MirBinOp::Shr } else { MirBinOp::Shl };

        let negative = self.binary_temp(
            MirBinOp::Lt,
            rhs.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        let err_neg = self.fresh_block(span);
        let non_neg = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: negative, then_block: err_neg, else_block: non_neg },
            span,
        );
        self.switch_to(err_neg);
        self.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                self.context.diagnostics.negative_shift_count,
            ))),
            span,
        );

        self.switch_to(non_neg);
        if is_shr || matches!(normalized, Type::ModularWord(_)) {
            let result = self.binary_temp(mir_op, lhs, rhs, return_ty, span);
            self.terminate_current(MirTerminatorKind::Return(Some(result)), span);
            return;
        }

        let Some(family) = IntFamily::from_type(&normalized) else {
            let result = self.binary_temp(mir_op, lhs, rhs, return_ty, span);
            self.terminate_current(MirTerminatorKind::Return(Some(result)), span);
            return;
        };

        let do_op = self.fresh_block(span);
        let check_limit = self.fresh_block(span);
        // `0 << count` is `0` for any nonnegative count; bypass the overflow
        // guard and let `MirBinOp::Shl` produce the typed zero directly.
        let lhs_zero = self.binary_temp(
            MirBinOp::Eq,
            lhs.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: lhs_zero, then_block: do_op, else_block: check_limit },
            span,
        );

        self.switch_to(check_limit);
        let limit = match family {
            IntFamily::Signed { bits, .. } => i64::from(bits),
            IntFamily::Unsigned { bits, .. } => i64::from(bits),
        };
        let too_far = self.binary_temp(
            MirBinOp::GtEq,
            rhs.clone(),
            MirOperand::Constant(MirConstant::Int(limit)),
            bool_ty,
            span,
        );
        let err_over = self.fresh_block(span);
        let check_range = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: too_far, then_block: err_over, else_block: check_range },
            span,
        );

        self.switch_to(check_range);
        let hi = self.binary_temp(MirBinOp::Shr, family.max_constant(), rhs.clone(), return_ty, span);
        let above_hi = self.binary_temp(MirBinOp::Gt, lhs.clone(), hi, bool_ty, span);
        if let IntFamily::Signed { min, .. } = family {
            let lo = self.binary_temp(
                MirBinOp::Shr,
                MirOperand::Constant(MirConstant::Int(min)),
                rhs.clone(),
                return_ty,
                span,
            );
            let below_lo = self.binary_temp(MirBinOp::Lt, lhs.clone(), lo, bool_ty, span);
            let out_of_range = self.binary_temp(MirBinOp::Or, above_hi, below_lo, bool_ty, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: out_of_range, then_block: err_over, else_block: do_op },
                span,
            );
        } else {
            self.terminate_current(
                MirTerminatorKind::Branch { condition: above_hi, then_block: err_over, else_block: do_op },
                span,
            );
        }

        self.switch_to(err_over);
        self.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                self.context.diagnostics.numerus_overflow,
            ))),
            span,
        );
        self.switch_to(do_op);
        let result = self.binary_temp(MirBinOp::Shl, lhs, rhs, return_ty, span);
        self.terminate_current(MirTerminatorKind::Return(Some(result)), span);
    }
}

#[cfg(test)]
#[path = "numeric_test.rs"]
mod numeric_test;
