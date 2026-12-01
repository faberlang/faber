//! Aggregate construction: records, variants, option values, and their field lists.

use super::{
    FxHashMap, LedgerValue, MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind,
    MirOptionOp, MirOptionUnwrapMode, Rc, RefCell, Runner, RunnerError, Span, Symbol, TensorValue,
    Type, UNWRAP_OF_NIHIL, Value, interval_bounds_reversed, interval_step, interval_value,
    literal_sparse_shape, sparse_zero_value, tensor_element_count, tensor_value_typed,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Build an aggregate for the statement executor's store. Fresh outer cells retain operand
    /// sharing; records preserve written display order and ledgers preserve insertion order.
    ///
    /// # Errors
    ///
    /// Rejects field/type/extent mismatches. Nonliteral vector/matrix extents are unsupported.
    /// Dense tensors accept only empty construction; sparse empties allocate dense zero backing.
    pub(crate) fn eval_construct(
        &mut self,
        aggregate: &MirAggregate,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match aggregate.kind {
            MirAggregateKind::Tuple => {
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                Ok(Value::Tuple(items))
            }
            MirAggregateKind::Complex => {
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                let [re_val, im_val] = items.as_slice() else {
                    return Err(RunnerError::internal(
                        span,
                        "complex construct requires exactly two components",
                    ));
                };
                let (Value::Float(re), Value::Float(im)) = (re_val, im_val) else {
                    return Err(RunnerError::internal(
                        span,
                        "complex construct components must be floats",
                    ));
                };
                let format = self
                    .types
                    .complex_float_format(aggregate.ty.semantic_id())
                    .unwrap_or(radix_types::FloatFormat::F64);
                let (re, im) = radix_types::complex_math::round_pair(*re, *im, format);
                Ok(Value::Complex(re, im))
            }
            MirAggregateKind::Array => {
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                let items = self.apply_element_display_width(items, aggregate.ty.semantic_id());
                let mut list_ty = aggregate.ty.semantic_id();
                let mut seen = handroll::FxHashSet::default();
                while let Type::Alias(_, inner) = self.types.get(list_ty) {
                    if !seen.insert(list_ty) {
                        return Err(RunnerError::internal(
                            span,
                            "cyclic complex list type alias",
                        ));
                    }
                    list_ty = *inner;
                }
                if let Type::Array(element)
                | Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. } = self.types.get(list_ty)
                {
                    if let Some(format) =
                        self.types.complex_float_format(*element).filter(|format| {
                            radix_mir_values::complex_abi::ComplexAbiLayout::new(*format).is_some()
                        })
                    {
                        let cell =
                            radix_mir_values::dense::ComplexListCell::from_values(format, items)
                                .ok_or_else(|| {
                                    RunnerError::internal(span, "complex list construction failed")
                                })?;
                        return Ok(Value::ComplexList(Rc::new(RefCell::new(cell))));
                    }
                }
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            MirAggregateKind::Record => {
                let map = self.eval_named_fields(
                    &aggregate.fields,
                    span,
                    "record construct requires named fields",
                )?;
                // The field vector preserves written display order; the hash map cannot.
                let written: Rc<[Symbol]> = match &aggregate.fields {
                    MirAggregateFields::Named(fields) => {
                        fields.iter().map(|field| field.name).collect()
                    }
                    _ => Rc::from([]),
                };
                Ok(Value::Record(Rc::new(RefCell::new(map)), written))
            }
            MirAggregateKind::Map => {
                let MirAggregateFields::Keyed(entries) = &aggregate.fields else {
                    return Err(RunnerError::internal(
                        span,
                        "map construct requires keyed fields",
                    ));
                };
                // Ledger literals share the map aggregate kind; duplicate keys retain their first
                // position.
                if matches!(
                    self.types.get(aggregate.ty.semantic_id()),
                    Type::Ledger(_, _)
                ) {
                    let mut ledger = LedgerValue::new();
                    for entry in entries {
                        let key = self.eval_operand(&entry.key, span)?.to_key(span)?;
                        let value = self
                            .eval_operand(&entry.value, span)?
                            .copied_register_class();
                        ledger.insert(key, value);
                    }
                    return Ok(Value::Ledger(Rc::new(RefCell::new(ledger))));
                }
                let mut map = FxHashMap::default();
                for entry in entries {
                    let key = self.eval_operand(&entry.key, span)?.to_key(span)?;
                    let value = self
                        .eval_operand(&entry.value, span)?
                        .copied_register_class();
                    map.insert(key, value);
                }
                Ok(Value::Map(Rc::new(RefCell::new(map))))
            }
            MirAggregateKind::Set => {
                let mut set = handroll::FxHashSet::default();
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                for item in items {
                    set.insert(item.to_key(span)?);
                }
                Ok(Value::Set(Rc::new(RefCell::new(set))))
            }
            MirAggregateKind::Tensor => {
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return Err(RunnerError::internal(
                        span,
                        "tensor construct requires ordered fields",
                    ));
                };
                if !items.is_empty() {
                    return Err(RunnerError::internal(
                        span,
                        "tensor construct supports only vacua",
                    ));
                }
                Ok(Value::Tensor(Rc::new(RefCell::new(TensorValue::empty()))))
            }
            MirAggregateKind::SparseTensor => {
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return Err(RunnerError::internal(
                        span,
                        "sparse tensor construct requires ordered fields",
                    ));
                };
                if !items.is_empty() {
                    return Err(RunnerError::internal(
                        span,
                        "sparse tensor construct supports only vacua",
                    ));
                }
                let Type::Sparse(element, shape) = self.types.get(aggregate.ty.semantic_id())
                else {
                    return Err(RunnerError::internal(
                        span,
                        "sparse tensor construct type mismatch",
                    ));
                };
                let shape = literal_sparse_shape(self.types, *shape, span)?;
                let zero = sparse_zero_value(self.types, *element, span)?;
                let count = tensor_element_count(&shape, span)?;
                tensor_value_typed(
                    self.types,
                    zero.repeated_stores(count),
                    Some(*element),
                    shape,
                    span,
                )
            }
            MirAggregateKind::Interval { inclusive } => {
                let mut bounds = self.eval_ordered_fields(&aggregate.fields, span)?;
                let step = if bounds.len() == 3 {
                    bounds.pop()
                } else {
                    None
                };
                let [start, end] = bounds.try_into().map_err(|_| {
                    RunnerError::internal(span, "interval construct requires two bounds")
                })?;
                // Only an explicit positive step permits descending bounds.
                let stepped = step.is_some();
                let step = interval_step(step.as_ref(), span)?;
                if !stepped && interval_bounds_reversed(&start, &end) {
                    return Err(RunnerError::internal(
                        span,
                        radix_runtime_contract::trap::text::INTERVAL_BOUNDS_MONOTONIC,
                    ));
                }
                let mut interval = interval_value(start, end, inclusive);
                if stepped && let Value::Tuple(parts) = &mut interval {
                    parts.push(Value::Int(step));
                }
                Ok(interval)
            }
            MirAggregateKind::Vector => {
                let Type::Vector(_, width) = self.types.get(aggregate.ty.semantic_id()) else {
                    return Err(RunnerError::internal(
                        span,
                        "vector construct type mismatch",
                    ));
                };
                let Some(width) = radix_mir::vector_width::literal_vector_width(*width, self.types)
                else {
                    return Err(RunnerError::not_yet(
                        span,
                        "vector construct non-literal width",
                    ));
                };
                let values = self.eval_ordered_fields(&aggregate.fields, span)?;
                if values.len() != usize::from(width) {
                    return Err(RunnerError::internal(
                        span,
                        format!(
                            "vector construct expected {width} lanes, got {}",
                            values.len()
                        ),
                    ));
                }
                let values = self.apply_element_display_width(values, aggregate.ty.semantic_id());
                Ok(Value::Vector(Rc::new(RefCell::new(values))))
            }
            MirAggregateKind::Matrix => {
                let Type::Matrix(_, shape) = self.types.get(aggregate.ty.semantic_id()) else {
                    return Err(RunnerError::internal(
                        span,
                        "matrix construct type mismatch",
                    ));
                };
                let Some((rows, columns)) =
                    radix_mir::matrix_shape::literal_matrix_shape(*shape, self.types)
                else {
                    return Err(RunnerError::not_yet(
                        span,
                        "matrix construct non-literal shape",
                    ));
                };
                let values = self.eval_ordered_fields(&aggregate.fields, span)?;
                let expected = usize::from(rows) * usize::from(columns);
                if values.len() != expected {
                    return Err(RunnerError::internal(
                        span,
                        format!(
                            "matrix construct expected {expected} cells, got {}",
                            values.len()
                        ),
                    ));
                }
                let values = self.apply_element_display_width(values, aggregate.ty.semantic_id());
                Ok(Value::Matrix(Rc::new(RefCell::new(
                    crate::value::MatrixValue {
                        rows,
                        columns,
                        data: values,
                    },
                ))))
            }
            MirAggregateKind::SharedCell => {
                let mut items = self.eval_ordered_fields(&aggregate.fields, span)?;
                let (Some(content), true) = (items.pop(), items.is_empty()) else {
                    return Err(RunnerError::internal(
                        span,
                        "shared cell construct requires exactly one item",
                    ));
                };
                Ok(Value::SharedCell(Rc::new(RefCell::new(content))))
            }
            MirAggregateKind::ClosureEnvironment(environment_id) => {
                let map = self.eval_named_fields(
                    &aggregate.fields,
                    span,
                    "closure environment construct requires named fields",
                )?;
                Ok(Value::ClosureEnvironment(
                    environment_id,
                    Rc::new(RefCell::new(map)),
                ))
            }
            MirAggregateKind::Struct(def_id) => {
                let map = self.eval_named_fields(
                    &aggregate.fields,
                    span,
                    "struct construct requires named fields",
                )?;
                Ok(Value::Struct(def_id, Rc::new(RefCell::new(map))))
            }
            MirAggregateKind::EnumVariant(def_id) => {
                let items = self.eval_variant_fields(&aggregate.fields, span)?;
                Ok(Value::EnumVariant(def_id, Rc::new(RefCell::new(items))))
            }
            MirAggregateKind::Words => Err(RunnerError::internal(
                span,
                "words aggregate construction is not supported in MIR interpreter",
            )),
            MirAggregateKind::Pages => Err(RunnerError::internal(
                span,
                "pages aggregate construction is not supported in MIR interpreter",
            )),
        }
    }
    /// Use `Nil` for absence and unwrapped payloads for presence. Coalescing/chains short-circuit.
    ///
    /// # Errors
    ///
    /// Propagates operand/projection/call errors. Assumed nil unwrap and uncaught alternate returns
    /// are internal errors.
    ///
    /// # Panics
    ///
    /// Asserted nil unwrap calls `Host::abort`, which may panic or exit.
    pub(crate) fn eval_option_value(
        &mut self,
        op: &MirOptionOp,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match op {
            MirOptionOp::None => Ok(Value::Nil),
            MirOptionOp::Some(operand) => self.eval_operand(operand, span),
            MirOptionOp::IsNil(operand) => {
                let value = self.eval_operand(operand, span)?;
                Ok(Value::Bool(matches!(value, Value::Nil)))
            }
            MirOptionOp::IsNotNil(operand) => {
                let value = self.eval_operand(operand, span)?;
                Ok(Value::Bool(!matches!(value, Value::Nil)))
            }
            MirOptionOp::Unwrap { value, mode } => {
                let value = self.eval_operand(value, span)?;
                match value {
                    Value::Nil => match mode {
                        MirOptionUnwrapMode::Assert => {
                            let line = radix_runtime_contract::trap::trap_line(UNWRAP_OF_NIHIL);
                            self.host
                                .scribe(radix_mir::MirDiagnosticKind::Warn, &line)?;
                            self.host.exit(radix_runtime_contract::trap::exit_status(
                                radix_runtime_contract::trap::TrapKind::ProgramLogic,
                            ))
                        }
                        MirOptionUnwrapMode::Assume => {
                            Err(RunnerError::internal(span, "unwrap assume on nihil"))
                        }
                    },
                    other => Ok(other),
                }
            }
            MirOptionOp::Coalesce { value, fallback } => {
                let value = self.eval_operand(value, span)?;
                if matches!(value, Value::Nil) {
                    self.eval_operand(fallback, span)
                } else {
                    Ok(value)
                }
            }
            MirOptionOp::Chain { base, link } => self.eval_option_chain(base, link, span),
        }
    }

    /// Evaluate in order; array spreads copy current cells.
    pub(super) fn eval_ordered_fields(
        &mut self,
        fields: &MirAggregateFields,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let MirAggregateFields::Ordered(items) = fields else {
            return Err(RunnerError::internal(
                span,
                "expected ordered aggregate fields",
            ));
        };
        let mut out = Vec::new();
        for item in items {
            match item {
                MirAggregateItem::Operand(operand) => {
                    out.push(self.eval_operand(operand, span)?.copied_register_class());
                }
                MirAggregateItem::Spread(operand) => {
                    let spread = self.eval_operand(operand, span)?;
                    match spread {
                        Value::Array(cell) => out.extend(
                            cell.borrow()
                                .iter()
                                .map(|item| item.clone().copied_register_class()),
                        ),
                        Value::ComplexList(_) => {
                            return Err(RunnerError::internal_with_issue(
                                span,
                                "packed complex list spread is not implemented",
                                "runner_complex_list_spread_unsupported",
                            ));
                        }
                        _ => {
                            return Err(RunnerError::internal(span, "spread operand is not array"));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Evaluate named fields in vector order; duplicates overwrite.
    pub(super) fn eval_named_fields(
        &mut self,
        fields: &MirAggregateFields,
        span: Span,
        mismatch: &'static str,
    ) -> Result<FxHashMap<Symbol, Value>, RunnerError> {
        let MirAggregateFields::Named(fields) = fields else {
            return Err(RunnerError::internal(span, mismatch));
        };
        let mut map = FxHashMap::default();
        for field in fields {
            map.insert(
                field.name,
                self.eval_operand(&field.value, span)?
                    .copied_register_class(),
            );
        }
        Ok(map)
    }

    /// Key positional payloads by numeric symbols. Named fields turn only the variant-projection
    /// mismatch issue into `Nil`; other failures propagate. Keyed payloads are rejected.
    pub(super) fn eval_variant_fields(
        &mut self,
        fields: &MirAggregateFields,
        span: Span,
    ) -> Result<FxHashMap<Symbol, Value>, RunnerError> {
        match fields {
            MirAggregateFields::Ordered(_) => {
                let mut out = FxHashMap::default();
                for (idx, value) in self
                    .eval_ordered_fields(fields, span)?
                    .into_iter()
                    .enumerate()
                {
                    out.insert(Symbol(idx as u32), value);
                }
                Ok(out)
            }
            MirAggregateFields::Named(items) => {
                let mut out = FxHashMap::default();
                for item in items {
                    let value = match self.eval_operand(&item.value, span) {
                        Ok(value) => value.copied_register_class(),
                        Err(err) if err.issue == "runner_variant_field_projection_mismatch" => {
                            Value::Nil
                        }
                        Err(err) => return Err(err),
                    };
                    out.insert(item.name, value);
                }
                Ok(out)
            }
            MirAggregateFields::Keyed(_) => Err(RunnerError::internal(
                span,
                "variant construct requires payload fields",
            )),
        }
    }
}

#[cfg(test)]
#[path = "construct_test.rs"]
mod construct_test;
