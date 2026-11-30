//! Place projection: option chains, fields, variant fields, and closure captures.

use super::{
    CallOutcome, DefId, MirOperand, MirOptionChainLink, Runner, RunnerError, Span, Symbol, Value,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Short-circuit nil before projection/index/call; reject uncaught alternate returns.
    pub(super) fn eval_option_chain(
        &mut self,
        base: &MirOperand,
        link: &MirOptionChainLink,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let current = self.eval_operand(base, span)?;
        if matches!(current, Value::Nil) {
            return Ok(Value::Nil);
        }
        match link {
            MirOptionChainLink::Field(field) => self.project_field(current, *field, span),
            MirOptionChainLink::VariantField { variant, field } => {
                self.project_variant_field(current, *variant, *field, span)
            }
            MirOptionChainLink::Index(index) => {
                let index = self.eval_operand(index, span)?;
                Self::optional_collection_index(current, &index, span)
            }
            MirOptionChainLink::Call { callee, args } => {
                match self.invoke_call(callee, args, span)? {
                    CallOutcome::Ok(value) => Ok(value),
                    CallOutcome::Err(_) => Err(RunnerError::internal(
                        span,
                        "uncaught alternate return from option chain call",
                    )),
                }
            }
        }
    }
    /// Read one projection, retaining normal shallow sharing. Checked/proven indices use distinct
    /// helpers; aggregate projections require matching carriers.
    ///
    /// # Errors
    ///
    /// Propagates operand/bounds failures; rejects mismatched carriers or missing fields/metadata.
    /// Only declared-optional struct/variant fields default to `Nil`.
    ///
    /// # Panics
    ///
    /// A proven list index must be in bounds; a false upstream proof panics on direct indexing.
    pub(crate) fn project(
        &mut self,
        value: Value,
        projection: &radix_mir::MirProjection,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match projection {
            radix_mir::MirProjection::Field(field) => self.project_field(value, *field, span),
            radix_mir::MirProjection::VariantField { variant, field } => {
                self.project_variant_field(value, *variant, *field, span)
            }
            radix_mir::MirProjection::Index(index) => {
                let index = self.eval_operand(index, span)?;
                Self::collection_index(value, &index, span)
            }
            radix_mir::MirProjection::ProvenIndex(index) => {
                let index = self.eval_operand(index, span)?;
                Self::collection_index_proven(value, &index, span)
            }
            radix_mir::MirProjection::VectorLane(lane) => match value {
                Value::Vector(lanes) => lanes
                    .borrow()
                    .get(usize::from(*lane))
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, "vector lane out of bounds")),
                _ => Err(RunnerError::internal(span, "vector lane projection base")),
            },
            radix_mir::MirProjection::MatrixCell { row, column } => match value {
                Value::Matrix(matrix) => matrix
                    .borrow()
                    .cell(*row, *column)
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, "matrix cell out of bounds")),
                _ => Err(RunnerError::internal(span, "matrix cell projection base")),
            },
            radix_mir::MirProjection::ComplexPart(part) => match value {
                Value::Complex(re, im) => match part {
                    radix_mir::MirComplexPart::Real => Ok(Value::Float(re)),
                    radix_mir::MirComplexPart::Imag => Ok(Value::Float(im)),
                },
                _ => Err(RunnerError::internal(span, "complex part projection base")),
            },
            radix_mir::MirProjection::ClosureCapture {
                environment,
                source,
            } => self.project_closure_capture(value, *environment, *source, span),
            radix_mir::MirProjection::SharedCell => match value {
                Value::SharedCell(cell) => Ok(cell.borrow().clone()),
                _ => Err(RunnerError::internal(
                    span,
                    "shared cell projection base is not a cell",
                )),
            },
        }
    }

    /// Check environment ID, resolve capture source to symbol, then read the field; missing facts
    /// fail.
    pub(super) fn project_closure_capture(
        &self,
        value: Value,
        environment_id: radix_mir::MirClosureEnvironmentId,
        source: radix_hir::DefId,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Value::ClosureEnvironment(value_environment, cell) = value else {
            return Err(RunnerError::internal(
                span,
                "closure capture projection base is not an environment",
            ));
        };
        if value_environment != environment_id {
            return Err(RunnerError::internal(
                span,
                "closure capture environment mismatch",
            ));
        }
        let Some(environment) = self.context.closure_environments.get(&environment_id) else {
            return Err(RunnerError::internal(
                span,
                "closure capture metadata is missing",
            ));
        };
        let Some(capture) = environment
            .captures
            .iter()
            .find(|capture| capture.source == source)
        else {
            return Err(RunnerError::internal(
                span,
                "closure capture source is missing",
            ));
        };
        let capture_value = cell
            .borrow()
            .get(&capture.name)
            .cloned()
            .ok_or_else(|| RunnerError::internal(span, "closure capture value is missing"))?;
        Ok(capture_value)
    }

    /// Read aggregate fields; only absent optional struct fields default to `Nil`.
    pub(super) fn project_field(
        &self,
        value: Value,
        field: Symbol,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::Struct(def_id, cell) => {
                if let Some(value) = cell.borrow().get(&field).cloned() {
                    return Ok(value);
                }
                if self
                    .context
                    .optional_struct_fields
                    .get(&def_id)
                    .is_some_and(|fields| fields.contains(&field))
                {
                    return Ok(Value::Nil);
                }
                Err(RunnerError::internal(
                    span,
                    format!("missing struct field sym#{}", field.0),
                ))
            }
            Value::Record(cell, _) => cell.borrow().get(&field).cloned().ok_or_else(|| {
                RunnerError::internal(span, format!("missing record field sym#{}", field.0))
            }),
            Value::Tuple(items) => {
                let idx = field.0 as usize;
                items
                    .get(idx)
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, "tuple field out of bounds"))
            }
            Value::Str(text) => {
                if self.interner.resolve(field) == radix_mir::HANDLER_MESSAGE_FIELD {
                    return Ok(Value::Str(text));
                }
                Err(RunnerError::internal(
                    span,
                    "field projection on non-aggregate",
                ))
            }
            Value::EnumVariant(id, cell) => {
                if self.interner.resolve(field) == radix_mir::HANDLER_MESSAGE_FIELD
                    && let Some(sentence) =
                        self.fault_carrier_text(&Value::EnumVariant(id, cell.clone()))
                {
                    return Ok(Value::Str(sentence.into()));
                }
                cell.borrow().get(&field).cloned().ok_or_else(|| {
                    RunnerError::internal(span, format!("missing enum field sym#{}", field.0))
                })
            }
            _ => Err(RunnerError::internal(
                span,
                "field projection on non-aggregate",
            )),
        }
    }

    /// The bare sentence a built-in fault carrier renders through `.nuntius`.
    ///
    /// `None` means the value is not a built-in fault variant, so the ordinary
    /// enum-field read applies.
    fn fault_carrier_text(&self, value: &Value) -> Option<String> {
        crate::fault_carrier_text(self.context, self.interner, value)
    }

    /// Clone a requested variant field, retaining sharing. Absent declared-optional fields yield
    /// `Nil`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched variants/carriers or missing non-optional fields.
    pub(crate) fn project_variant_field(
        &self,
        value: Value,
        variant: DefId,
        field: Symbol,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::EnumVariant(id, cell) if id == variant => {
                if let Some(value) = cell.borrow().get(&field).cloned() {
                    return Ok(value);
                }
                if self
                    .context
                    .optional_struct_fields
                    .get(&variant)
                    .is_some_and(|fields| fields.contains(&field))
                {
                    return Ok(Value::Nil);
                }
                Err(RunnerError::internal(span, "variant field out of bounds"))
            }
            _ => Err(RunnerError::internal(
                span,
                "variant field projection mismatch",
            )),
        }
    }
}
