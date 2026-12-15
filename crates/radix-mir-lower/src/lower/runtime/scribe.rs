//! Diagnostics and text intrinsics: `mori`, line reads, `scribe` rendering,
//! `adfirma`, and `format`.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Evaluate a panic payload, emit `Abort`, and terminate this path as `Unreachable`.
    ///
    /// An explicit `mori` is an abort, not a language trap: the host prints its abort line.
    /// Returns `None` even on successful lowering because no value reaches a continuation; child
    /// failure also returns `None`. Emitting this intrinsic does not panic the compiler.
    pub(in crate::lower) fn lower_mori(&mut self, value: &HirExpression, span: Span) -> Option<MirOperand> {
        let value = self.lower_expr_value(value)?;
        let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: radix_mir::MirRuntimeCall {
                    intrinsic: radix_mir::MirIntrinsic::Abort,
                    args: vec![value],
                    return_ty: numquam,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        None
    }

    /// Emit the whole-input stdin read with the analyzed result type.
    ///
    /// Dispatch supplies the read form. Missing type returns `None`; execution and read failures
    /// belong to the consumer, not lowering.
    pub(in crate::lower) fn lower_read_all(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::ReadAll, Vec::new(), ty, expr.span))
    }

    /// Render one operand through shared format/convert operations or an option-presence branch.
    ///
    /// Unsupported types record an error and return empty text solely to continue construction.
    pub(super) fn render_scribe_value_text(
        &mut self,
        value: MirOperand,
        ty: MirType,
        text_ty: MirType,
        span: Span,
    ) -> MirOperand {
        if ty == text_ty {
            return value;
        }
        match self.normalized_type(ty.semantic_id()) {
            Type::Primitive(Primitive::String) => value,
            Type::Primitive(
                Primitive::Bool
                | Primitive::Float
                | Primitive::Instant
                | Primitive::Bytes
                | Primitive::Value
                | Primitive::Unsigned,
            )
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Map(_, _)
            | Type::Set(_) => self.runtime_call_value(
                MirIntrinsic::FormatString { template: self.context.diagnostics.format_template },
                vec![value],
                text_ty,
                span,
            ),
            Type::Primitive(Primitive::Int | Primitive::Signed) => self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: ty,
                    target_ty: text_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![value],
                text_ty,
                span,
            ),
            Type::Option(inner) => {
                let inner_ty = MirType::semantic(*inner);
                self.lower_option_scribe_text(value, inner_ty, text_ty, span)
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "scribe argument type outside the grouped display set"));
                MirOperand::Constant(MirConstant::String(self.context.empty_textus))
            }
        }
    }

    /// Render a present option payload recursively or use the interned `nihil` text when absent.
    ///
    /// A presence branch dominates the assumed unwrap; both arms write a single text temp for the
    /// join.
    pub(super) fn lower_option_scribe_text(
        &mut self,
        option: MirOperand,
        inner_ty: MirType,
        text_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let present = self.assign_temp(MirValueKind::Option(MirOptionOp::IsNotNil(option.clone())), bivalens, span);
        let result = self.push_temp(text_ty, span);
        let some_id = self.fresh_block(span);
        let nil_id = self.fresh_block(span);
        let join_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: present, then_block: some_id, else_block: nil_id },
            span,
        );

        self.switch_to(some_id);
        {
            let payload = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: option, mode: MirOptionUnwrapMode::Assume }),
                inner_ty,
                span,
            );
            let rendered = self.render_scribe_value_text(payload, inner_ty, text_ty, span);
            let value = self.new_value(MirValueKind::Operand(rendered), text_ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), span);
        }

        self.switch_to(nil_id);
        {
            let nihil = MirOperand::Constant(MirConstant::String(self.context.diagnostics.nihil));
            let value = self.new_value(MirValueKind::Operand(nihil), text_ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(result), value },
                span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join_id), span);
        }

        self.switch_to(join_id);
        MirOperand::Temp(result)
    }

    /// Emit a target-neutral assertion, evaluating condition before optional message.
    ///
    /// Analysis supplies Boolean condition and valid result/message types; validation rechecks
    /// compatibility. Absent message omits its operand; child/type failure returns `None`.
    pub(in crate::lower) fn lower_adfirma(
        &mut self,
        cond: &HirExpression,
        message: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut args = vec![self.lower_expr_value(cond)?];
        if let Some(message) = message {
            args.push(self.lower_expr_value(message)?);
        }
        let return_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Assert, args, return_ty, expr.span))
    }

    /// Emit one value-format intrinsic with an analyzed, interned format specification.
    ///
    /// The caller supplies a spec already checked against the value type; runtime consumers
    /// interpret it during execution. Child failure or missing expression type returns `None`.
    pub(in crate::lower) fn lower_format(
        &mut self,
        value: &HirExpression,
        spec: Symbol,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(value)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::FormatValue { spec }, vec![value], ty, expr.span))
    }
}
