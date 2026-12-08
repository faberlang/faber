//! Conversions, casts, type checks, tensor shape checks and sizes, and `assert`.

use super::{
    ASSERTION_FAILED, MirConversion, MirConversionFlavor, MirOperand, MirShapeCheck, MirShapeExpr,
    MirTypeCheckOp, Primitive, Runner, RunnerError, Span, Type, Value, integer_tag_matches,
    recoverable_shape_expression_value,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Validate an optional runtime shape before reading the source. Nil recovery precedes implicit
    /// stores and cast/proven/runtime dispatch; `conversio.rs` owns runtime conversion. Even an
    /// unused shape operand must validate, so recovery cannot suppress its failure.
    ///
    /// # Errors
    ///
    /// Rejects arity/carrier/shape mismatches and propagates store/conversion/recovery failures.
    /// `RUNNER_RECOVERY_FRAME_RETURNED` signals that recovery left the frame.
    pub(crate) fn eval_convert(
        &mut self,
        conversion: &MirConversion,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let previous = self
            .frames
            .last_mut()
            .map(|frame| std::mem::replace(&mut frame.recovery_block, conversion.recovery_block));
        let result = self.eval_convert_inner(conversion, args, span);
        if let (Some(previous), Some(frame)) = (previous, self.frames.last_mut()) {
            frame.recovery_block = previous;
        }
        result
    }

    fn eval_convert_inner(
        &mut self,
        conversion: &MirConversion,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        // A witness-ended store carries its inclusive lo/hi ends as two further operands; do not
        // mistake them for the runtime tensor shape carried by a two-operand conversion.
        let witness_bounds = match (
            self.types
                .witness_ranged_parts(conversion.target_ty.semantic_id())
                .is_some(),
            args,
        ) {
            (true, [_, low, high]) => Some((low, high)),
            _ => None,
        };
        let (source, shape) = match args {
            [source] => (source, None),
            // A second operand supplies runtime tensor extents.
            [source, shape] => (source, Some(self.conversion_shape_arg(shape, span)?)),
            [source, _, _] if witness_bounds.is_some() => (source, None),
            _ => return Err(RunnerError::internal(span, "conversion runtime arity")),
        };
        let value = self.eval_operand(source, span)?;
        if matches!(value, Value::Nil)
            && let Some(recovery) = &conversion.recovery
        {
            return self.eval_recovery(recovery, span);
        }
        if let Some((low, high)) = witness_bounds {
            let low = self.eval_operand(low, span)?;
            let high = self.eval_operand(high, span)?;
            let Some(site) = &conversion.store else {
                return Err(RunnerError::not_yet(
                    span,
                    "witness-ended ranged integer conversion without a store",
                ));
            };
            if let Some(stored) = self.eval_witness_implicit_store(
                site,
                conversion.target_ty.semantic_id(),
                &value,
                &low,
                &high,
                span,
            ) {
                return stored;
            }
        }
        if let Some(site) = &conversion.store
            && let Some(stored) =
                self.eval_implicit_store(site, conversion.target_ty.semantic_id(), &value, span)
        {
            return stored;
        }
        match conversion.flavor {
            MirConversionFlavor::Cast => self.eval_cast(value, &conversion.target_ty, span),
            MirConversionFlavor::Runtime => match shape {
                Some(shape) => self.eval_runtime_convert_shaped(conversion, value, shape, span),
                None => self.eval_runtime_convert(conversion, value, span),
            },
            MirConversionFlavor::Shaped => {
                self.eval_shaped_element_conversion(conversion, value, span)
            }
            MirConversionFlavor::Proven => {
                self.eval_proven_narrow(value, &conversion.target_ty, span)
            }
        }
    }

    /// Choose a proven integer's carrier. Rejects unsupported pairs/shared-range overflow, but does
    /// not recheck narrower target widths.
    pub(super) fn eval_proven_narrow(
        &self,
        value: Value,
        target_ty: &radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let target = self.types.get(target_ty.semantic_id());
        match (value, target) {
            (Value::Int(v), Type::Primitive(Primitive::Int)) => Ok(Value::Int(v)),
            (Value::Int(v), Type::SizedNumeric(Primitive::Int, width)) => {
                crate::exact_int::exact_carrier(i128::from(v), *width).ok_or_else(|| {
                    RunnerError::internal(span, "proven narrowing does not fit its target")
                })
            }
            (other, target) => Err(RunnerError::internal(
                span,
                format!("unsupported proven narrowing from {other:?} to {target:?}"),
            )),
        }
    }

    /// Cast Int to Float, a nonnegative Int to the unsigned carrier, or Bool to Int; unsupported
    /// pairs fail. A negative Int is out of range for the unsigned carrier, matching the codegen
    /// conversion trap.
    pub(super) fn eval_cast(
        &self,
        value: Value,
        target_ty: &radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let target = self.types.get(target_ty.semantic_id());
        match (value, target) {
            (
                Value::Int(v),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _),
            ) => Ok(Value::Float(v as f64)),
            (
                Value::Bool(v),
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _),
            ) => Ok(Value::Int(i64::from(v))),
            (Value::Int(v), Type::Primitive(Primitive::Unsigned)) => {
                u64::try_from(v).map(Value::UInt).map_err(|_| {
                    let numerus = Primitive::Int.canonical_name();
                    RunnerError::conversion(
                        span,
                        radix_runtime_contract::trap::text::conversion_out_of_range(
                            numerus, numerus,
                        ),
                    )
                })
            }
            (other, target) => Err(RunnerError::internal(
                span,
                format!("unsupported cast from {other:?} to {target:?}"),
            )),
        }
    }

    /// Compute host `powf` from Int/UInt/Float operands; reject other carriers.
    pub(super) fn eval_float_pow(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [base, exponent] = args else {
            return Err(RunnerError::internal(span, "pow arity"));
        };
        let base = self.eval_operand(base, span)?;
        let exponent = self.eval_operand(exponent, span)?;
        let as_float = |value: Value| match value {
            Value::Float(v) => Ok(v),
            Value::Int(v) => Ok(v as f64),
            Value::UInt(v) => Ok(v as f64),
            other => Err(RunnerError::internal(
                span,
                format!("pow requires float operands, got {other:?}"),
            )),
        };
        Ok(Value::Float(as_float(base)?.powf(as_float(exponent)?)))
    }

    /// Match enum parents through metadata or compare struct/variant IDs; no primitive tags are
    /// tested.
    pub(super) fn nominal_type_check_matches(&self, value: &Value, target: &Type) -> bool {
        match (value, target) {
            (Value::EnumVariant(def, _), Type::Enum(target)) => self
                .context
                .variant_parents
                .get(def)
                .is_some_and(|parent| parent == target),
            // Variant member types use Struct with the variant definition ID, distinct from real
            // structs.
            (Value::Struct(def, _) | Value::EnumVariant(def, _), Type::Struct(target)) => {
                def == target
            }
            _ => false,
        }
    }

    /// Test carrier families and nominal identities, recursively accepting any matching union
    /// member. Collection element parameters, capacities, and float widths are not inspected.
    pub(super) fn type_check_matches(&self, value: &Value, target: &Type) -> bool {
        if let Type::Union(members) = target {
            return members
                .iter()
                .any(|member| self.type_check_matches(value, self.types.get(*member)));
        }
        let nominal_match = self.nominal_type_check_matches(value, target);
        nominal_match
            || integer_tag_matches(value, target)
            || matches!(
                (value, target),
                (Value::Nil, Type::Primitive(Primitive::None))
                    | (Value::Bool(_), Type::Primitive(Primitive::Bool))
                    | (
                        Value::Float(_),
                        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
                    )
                    | (
                        Value::Str(_),
                        Type::Primitive(Primitive::String | Primitive::Ascii)
                            | Type::BoundedString { .. }
                            | Type::BoundedAscii { .. }
                    )
                    | (
                        Value::Ascii(_),
                        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
                    )
                    | (Value::Char(_), Type::Primitive(Primitive::Char))
                    | (
                        Value::Bytes(_),
                        Type::Primitive(Primitive::Bytes)
                            | Type::Array(_)
                            | Type::BoundedBytes { .. }
                    )
                    | (
                        Value::Array(_) | Value::ComplexList(_),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                    )
                    | (Value::Map(_), Type::Map(_, _))
                    | (Value::Ledger(_), Type::Ledger(_, _))
                    | (Value::Set(_), Type::Set(_))
                    | (
                        Value::Instant(_),
                        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
                    )
                    | (Value::Regex(_), Type::Primitive(Primitive::Regex))
                    | (Value::Match(_), Type::Primitive(Primitive::Match))
                    | (Value::Unit, Type::Primitive(Primitive::Void))
                    | (_, Type::Primitive(Primitive::Value | Primitive::Unknown))
            )
    }

    /// Apply a positive/negated carrier tag test using the semantic target.
    pub(super) fn eval_type_check(
        &mut self,
        op: &MirTypeCheckOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [operand] = args else {
            return Err(RunnerError::internal(span, "type_check runtime arity"));
        };
        let value = self.eval_operand(operand, span)?;
        let target = self.types.get(op.ty.semantic_id());
        let matches = self.type_check_matches(&value, target);
        Ok(Value::Bool(if op.positive { matches } else { !matches }))
    }

    /// Evaluate arguments once, check size witnesses, then extent equality relations. Witness
    /// failures use `size_lift_negative`; relations retain shape-specific issues.
    pub(super) fn eval_tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let arguments = args
            .iter()
            .map(|argument| self.eval_operand(argument, span))
            .collect::<Result<Vec<_>, _>>()?;
        for binding in &check.size_bindings {
            if radix_mir_values::shape_expr_uses_nil_carrier(&binding.witness, &arguments) {
                continue;
            }
            // A bad size witness fails the size lift, not a shape equality relation.
            recoverable_shape_expression_value(&binding.witness, &arguments, span).map_err(
                |error| RunnerError::internal_with_issue(span, error.message, "size_lift_negative"),
            )?;
        }
        for relation in &check.relations {
            if radix_mir_values::shape_expr_uses_nil_carrier(&relation.left, &arguments)
                || radix_mir_values::shape_expr_uses_nil_carrier(&relation.right, &arguments)
            {
                continue;
            }
            let left = recoverable_shape_expression_value(&relation.left, &arguments, span)?;
            let right = recoverable_shape_expression_value(&relation.right, &arguments, span)?;
            if left != right {
                return Err(RunnerError::internal_with_issue(
                    span,
                    format!("tensor runtime shape mismatch: {left} != {right}"),
                    "runner_tensor_shape_mismatch",
                ));
            }
        }
        Ok(Value::Unit)
    }

    /// Return a checked u64 extent as an exact integer for `numerus` calls or as Float otherwise.
    pub(super) fn eval_tensor_shape_size(
        &mut self,
        expression: &MirShapeExpr,
        args: &[MirOperand],
        return_ty: radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let arguments = args
            .iter()
            .map(|argument| self.eval_operand(argument, span))
            .collect::<Result<Vec<_>, _>>()?;
        let extent = recoverable_shape_expression_value(expression, &arguments, span)?;
        if matches!(
            self.types.get(return_ty.semantic_id()),
            Type::Primitive(Primitive::Int)
        ) {
            return Ok(match i64::try_from(extent) {
                Ok(signed) => Value::Int(signed),
                Err(_) => Value::UInt(extent),
            });
        }
        Ok(Value::Float(extent as f64))
    }

    /// Abort on false, rendering the optional message only then; true returns `Unit`.
    pub(super) fn eval_assert(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(cond) = args.first() else {
            return Err(RunnerError::internal(span, "assert runtime arity"));
        };
        if !self.eval_operand(cond, span)?.as_bool(span)? {
            let message = if let Some(arg) = args.get(1) {
                let value = self.eval_operand(arg, span)?;
                self.prepare_tensor_escape(value, span)?.display(
                    self.interner,
                    self.field_order(),
                    span,
                )?
            } else {
                ASSERTION_FAILED.to_owned()
            };
            self.host.abort(&message);
        }
        Ok(Value::Unit)
    }
}
