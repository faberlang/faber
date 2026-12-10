//! Conversation intrinsics: open, opener assignment, operations, and status variants.

use super::{
    FxHashMap, GeneratorCursor, MirOperand, MirSermoOp, MirType, Rc, RefCell, Runner, RunnerError,
    SermoView, Span, Type, Value,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Render the route after tensor escape preparation, then open it through the conversation
    /// router.
    pub(super) fn eval_sermo_open(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [route] = args else {
            return Err(RunnerError::internal(span, "sermo_open runtime arity"));
        };
        let route = self.eval_operand(route, span)?;
        let route = self.prepare_tensor_escape(route, span)?;
        let route = route.display(self.interner, self.field_order(), span)?;
        self.sermo_open(route, span)
    }

    /// Set a conversation opener, rejecting mismatched receivers and propagating router failures.
    pub(super) fn eval_sermo_set_opener(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [sermo, opener] = args else {
            return Err(RunnerError::internal(
                span,
                "sermo_set_opener runtime arity",
            ));
        };
        let Value::Conversation(sermo) = self.eval_operand(sermo, span)? else {
            return Err(RunnerError::internal(
                span,
                "sermo_set_opener requires sermo handle",
            ));
        };
        let opener = self.eval_operand(opener, span)?;
        self.sermo_set_opener(&sermo, opener, span)?;
        Ok(Value::Unit)
    }

    /// Dispatch conversation operations to `sermo.rs`. Resource errors record state and return
    /// `Int(-1)` for paired accessors; cursor drains stay lazy, and finish maps to the status enum.
    pub(super) fn eval_sermo_op(
        &mut self,
        op: &MirSermoOp,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let MirSermoOp::DrainCursor = op {
            let [cursor] = args else {
                return Err(RunnerError::internal(span, "sermo cursor drain arity"));
            };
            return match self.eval_operand(cursor, span)? {
                Value::Array(frames) => {
                    let frames = frames.borrow().clone();
                    Ok(Value::Array(Rc::new(RefCell::new(frames))))
                }
                // Keep the cursor lazy so producers run as the consumer requests frames.
                Value::Cursor(cursor) => Ok(Value::Cursor(cursor)),
                _ => Err(RunnerError::internal(
                    span,
                    "sermo cursor drain requires cursor carrier",
                )),
            };
        }
        let Some(receiver) = args.first() else {
            return Err(RunnerError::internal(
                span,
                "sermo operation requires receiver",
            ));
        };
        let Value::Conversation(sermo) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(
                span,
                "sermo operation receiver mismatch",
            ));
        };
        match op {
            MirSermoOp::ReleaseStorage => {
                // Storage release is intercepted by `eval_statement`; aliases in other slots stay
                // live.
                Ok(Value::Unit)
            }
            MirSermoOp::ResourceId => {
                let [_, expected] = args else {
                    return Err(RunnerError::internal(
                        span,
                        "sermo resource id runtime arity",
                    ));
                };
                let Value::Str(expected) = self.eval_operand(expected, span)? else {
                    return Err(RunnerError::internal(
                        span,
                        "sermo resource id kind is not text",
                    ));
                };
                match Self::sermo_resource_id(&sermo, &expected, span) {
                    Ok(id) => Ok(Value::Int(id)),
                    Err(error) => {
                        Self::sermo_set_resource_error(&sermo, error.message);
                        Ok(Value::Int(-1))
                    }
                }
            }
            MirSermoOp::ResourceIdFailed => Ok(Value::Bool(Self::sermo_resource_failed(&sermo))),
            MirSermoOp::ResourceIdError => {
                Ok(Value::Str(Self::sermo_take_resource_error(&sermo).into()))
            }
            MirSermoOp::SendView => Ok(Value::Conversation(Rc::new(RefCell::new(
                sermo.borrow().with_view(SermoView::Outbound),
            )))),
            MirSermoOp::ReceiveView => Ok(Value::Conversation(Rc::new(RefCell::new(
                sermo.borrow().with_view(SermoView::Inbound),
            )))),
            MirSermoOp::Send => {
                let [_, item] = args else {
                    return Err(RunnerError::internal(span, "channel send runtime arity"));
                };
                let item = self.eval_operand(item, span)?;
                let item = self.prepare_tensor_escape(item, span)?;
                self.sermo_send(&sermo, item, span)
            }
            MirSermoOp::Flush => Self::sermo_flush(&sermo, span),
            MirSermoOp::Finish => {
                let terminal = self.sermo_finish(&sermo, span)?;
                let Type::Enum(status) = self.types.get(return_ty.semantic_id()) else {
                    return Err(RunnerError::internal(
                        span,
                        "sermo finish status type mismatch",
                    ));
                };
                let variant = self.status_variant(*status, &terminal, span)?;
                Ok(Value::EnumVariant(
                    variant,
                    Rc::new(RefCell::new(FxHashMap::default())),
                ))
            }
            MirSermoOp::Close => Ok(Value::Bool(self.sermo_close(&sermo))),
            MirSermoOp::CloseFailed => Ok(Value::Bool(Self::sermo_close_failed(&sermo))),
            MirSermoOp::CloseError => Ok(Value::Str(Self::sermo_take_close_error(&sermo).into())),
            MirSermoOp::Receive { frame, .. } => self.sermo_receive(*frame, &sermo, span),
            MirSermoOp::Cursor { frame, .. } => {
                Ok(Value::Cursor(GeneratorCursor::sermo(sermo, *frame)))
            }
            MirSermoOp::DrainCursor => {
                Err(RunnerError::internal(span, "nested cursor drain dispatch"))
            }
        }
    }

    /// Map done, error, or cancel to positions 4, 5, or 6 of the builtin status enum.
    pub(super) fn status_variant(
        &self,
        status: radix_hir::DefId,
        terminal: &crate::sermo::SermoTerminal,
        span: Span,
    ) -> Result<radix_hir::DefId, RunnerError> {
        let position = match terminal {
            crate::sermo::SermoTerminal::Done => 4,
            crate::sermo::SermoTerminal::Error(_) => 5,
            crate::sermo::SermoTerminal::Cancel => 6,
        };
        self.status_variant_at(status, position, span)
    }

    /// Read a declaration-ordered context enum variant (`request` is position zero).
    ///
    /// # Errors
    ///
    /// Returns an internal error if the enum definition or position is absent.
    pub(crate) fn status_variant_at(
        &self,
        status: radix_hir::DefId,
        position: usize,
        span: Span,
    ) -> Result<radix_hir::DefId, RunnerError> {
        self.context
            .enum_variants
            .get(&status)
            .and_then(|variants| variants.get(position))
            .copied()
            .ok_or_else(|| RunnerError::internal(span, "status enum variants missing"))
    }
}
