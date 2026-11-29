//! Interval operations: intersection, union, length, membership, clamp, and
//! materialization.

use super::{
    MirOperand, MirType, Runner, RunnerError, Span, Type, Value, array_value,
    interval_intersection, interval_member_count, interval_members, interval_numeric_ordering,
    interval_on_step, interval_parts, interval_step, interval_union_value, tensor_value_typed,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Return intersected interval bounds or `Nil` for empty; steps are discarded.
    pub(super) fn interval_intersect(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "interval intersect arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        interval_intersection(&left, &right, span).map(|value| value.unwrap_or(Value::Nil))
    }

    /// Return merged interval bounds or `Nil` for a gap; steps are discarded.
    pub(super) fn interval_union(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "interval union arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        interval_union_value(&left, &right, span).map(|value| value.unwrap_or(Value::Nil))
    }

    /// Count signed-integer members with positive step, saturating at `i64::MAX`.
    pub(super) fn interval_length(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [interval] = args else {
            return Err(RunnerError::internal(span, "interval length arity"));
        };
        let interval = self.eval_operand(interval, span)?;
        let (start, end, inclusive, step) = interval_parts(&interval, span)?;
        // This path accepts only signed carriers, not UInt or arbitrary-precision bounds.
        let (Value::Int(start), Value::Int(end)) = (start, end) else {
            return Err(RunnerError::internal(
                span,
                "interval length requires numerus bounds",
            ));
        };
        let step = interval_step(step.as_ref(), span)?;
        Ok(Value::Int(interval_member_count(
            start, end, inclusive, step,
        )))
    }

    /// Test directed bounds then stride; unordered comparisons do not match.
    pub(super) fn interval_contains(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [interval, value] = args else {
            return Err(RunnerError::internal(span, "interval contains arity"));
        };
        let interval = self.eval_operand(interval, span)?;
        let value = self.eval_operand(value, span)?;
        let (start, end, inclusive, step) = interval_parts(&interval, span)?;
        let step = interval_step(step.as_ref(), span)?;
        let ascending =
            interval_numeric_ordering(&start, &end, span)?.is_some_and(std::cmp::Ordering::is_le);
        let item_from_start = interval_numeric_ordering(&value, &start, span)?;
        let item_from_end = interval_numeric_ordering(&value, &end, span)?;
        let on_window = if ascending {
            item_from_start.is_some_and(std::cmp::Ordering::is_ge)
                && if inclusive {
                    item_from_end.is_some_and(std::cmp::Ordering::is_le)
                } else {
                    item_from_end.is_some_and(std::cmp::Ordering::is_lt)
                }
        } else {
            item_from_start.is_some_and(std::cmp::Ordering::is_le)
                && if inclusive {
                    item_from_end.is_some_and(std::cmp::Ordering::is_ge)
                } else {
                    item_from_end.is_some_and(std::cmp::Ordering::is_gt)
                }
        };
        if !on_window {
            return Ok(Value::Bool(false));
        }
        Ok(Value::Bool(interval_on_step(
            &start, &value, step, ascending, span,
        )?))
    }

    /// Intersect intervals, or clamp Int/inclusive Float inputs; ignore steps. Empty integer
    /// windows return the input; empty intersections fail. Float NaN/reversed bounds can panic.
    pub(super) fn interval_clamp(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [source, target] = args else {
            return Err(RunnerError::internal(span, "interval clamp arity"));
        };
        let source = self.eval_operand(source, span)?;
        let target = self.eval_operand(target, span)?;
        if matches!(source, Value::Tuple(_)) {
            let (a_start, a_end, a_inc, _a_step) = interval_parts(&source, span)?;
            let (b_start, b_end, b_inc, b_step) = interval_parts(&target, span)?;
            if let (
                Value::Int(a_start),
                Value::Int(a_end),
                Value::Int(b_start),
                Value::Int(b_end),
            ) = (a_start, a_end, b_start, b_end)
            {
                let a_empty = !a_inc && a_start == a_end;
                let b_empty = !b_inc && b_start == b_end;
                if a_empty || b_empty {
                    return Err(RunnerError::internal(
                        span,
                        radix_runtime_contract::trap::text::INTERVAL_CLAMP_EMPTY,
                    ));
                }
                let a_asc = a_start <= a_end;
                let (a_raw_lo, a_raw_hi) = if a_asc {
                    (a_start, a_end)
                } else {
                    (a_end, a_start)
                };
                let a_lo = if !a_inc && !a_asc {
                    a_raw_lo.saturating_add(1)
                } else {
                    a_raw_lo
                };
                let a_hi = if !a_inc && a_asc {
                    a_raw_hi.saturating_sub(1)
                } else {
                    a_raw_hi
                };

                let b_asc = b_start <= b_end;
                let (b_raw_lo, b_raw_hi) = if b_asc {
                    (b_start, b_end)
                } else {
                    (b_end, b_start)
                };
                let b_lo = if !b_inc && !b_asc {
                    b_raw_lo.saturating_add(1)
                } else {
                    b_raw_lo
                };
                let b_hi = if !b_inc && b_asc {
                    b_raw_hi.saturating_sub(1)
                } else {
                    b_raw_hi
                };

                let lo = a_lo.max(b_lo);
                let hi = a_hi.min(b_hi);
                if lo > hi {
                    return Err(RunnerError::internal(
                        span,
                        radix_runtime_contract::trap::text::INTERVAL_CLAMP_EMPTY,
                    ));
                }
                let (start, end, inc) = if a_asc {
                    if !b_inc && hi < i64::MAX {
                        (lo, hi + 1, false)
                    } else {
                        (lo, hi, true)
                    }
                } else if !b_inc && lo > i64::MIN {
                    (hi, lo - 1, false)
                } else {
                    (hi, lo, true)
                };
                let mut parts = vec![Value::Int(start), Value::Int(end), Value::Bool(inc)];
                if let Some(step) = b_step {
                    parts.push(step);
                }
                return Ok(Value::Tuple(parts));
            }
            return interval_intersection(&source, &target, span)?.ok_or_else(|| {
                RunnerError::internal(
                    span,
                    radix_runtime_contract::trap::text::INTERVAL_CLAMP_EMPTY,
                )
            });
        }
        let (start, end, inclusive, _step) = interval_parts(&target, span)?;
        match (source, start, end) {
            (Value::Int(value), Value::Int(start), Value::Int(end)) => {
                if !inclusive && start == end {
                    return Ok(Value::Int(value));
                }
                let ascending = start <= end;
                let (lo, hi) = if ascending {
                    (start, end)
                } else {
                    (end, start)
                };
                let lo_valid = if !inclusive && !ascending {
                    lo.saturating_add(1)
                } else {
                    lo
                };
                let hi_valid = if !inclusive && ascending {
                    hi.saturating_sub(1)
                } else {
                    hi
                };
                Ok(Value::Int(value.clamp(lo_valid, hi_valid)))
            }
            (Value::Float(value), Value::Float(start), Value::Float(end)) if inclusive => {
                Ok(Value::Float(value.clamp(start, end)))
            }
            _ => Err(RunnerError::internal(
                span,
                "unsupported interval clamp bound type",
            )),
        }
    }

    /// Materialize signed bounds into an array or typed rank-one tensor; other result types fail.
    pub(super) fn interval_materialize(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [interval] = args else {
            return Err(RunnerError::internal(span, "interval materialize arity"));
        };
        let interval = self.eval_operand(interval, span)?;
        let (Value::Int(start), Value::Int(end), inclusive, step) =
            interval_parts(&interval, span)?
        else {
            return Err(RunnerError::internal(
                span,
                "interval materialize requires numerus bounds",
            ));
        };
        let step = interval_step(step.as_ref(), span)?;
        let values = interval_members(start, end, inclusive, step, span)?;
        match self.types.get(return_ty.semantic_id()) {
            Type::Array(_) => Ok(array_value(values)),
            Type::Tensor(element, _) => {
                let element = *element;
                let len = i64::try_from(values.len()).map_err(|_| {
                    RunnerError::internal(span, "interval materialization length overflow")
                })?;
                tensor_value_typed(self.types, values, Some(element), vec![len], span)
            }
            _ => Err(RunnerError::internal(
                span,
                "interval materialize result type mismatch",
            )),
        }
    }
}
