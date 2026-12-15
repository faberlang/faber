//! Cooperative and serial `Fold` and `Scan` evaluation, including blocked and
//! two-level carry propagation.

use super::lane::{Lane, int_of, mismatch};
use super::ops::{arith, exact_sum, in_envelope, overflow};
use super::unsupported::not_yet;
use super::{OracleError, Stop};
use crate::memory::Value;
use radix_kir::fold::{self, Fold, FoldOp, FoldOrder, SlotOrder};
use radix_kir::ir::{ArithOp, StorePolicy};
use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
use radix_kir::semantics;
use radix_kir::types::{AccessWidth, ScalarType};

impl Lane<'_> {
    /// A cooperative scan describes one shared domain and one output mapping,
    /// not an implicit selection of the first physical lane's private values.
    pub(super) fn scan_snapshot(&mut self, scan: &Scan) -> Result<Vec<Value>, Stop> {
        let count = self.size(&scan.domain.count)?;
        let mut values = Vec::new();
        for i in 0..count {
            self.tick()?;
            self.vars
                .insert(scan.domain.index, Value::Int(i128::from(i)));
            values.push(self.eval(&scan.domain.elem)?);
            values.push(self.eval(scan.output.index())?);
        }
        Ok(values)
    }

    pub(super) fn scan(&mut self, scan: &Scan) -> Result<(), Stop> {
        let (block, group, carry_order) = self.scan_order_params(&scan.order)?;
        let elements = self.collect_scan_elements(scan)?;
        let Some(first) = elements.first() else {
            return Ok(());
        };
        let identity = scan_identity(scan.op, first)?;
        if identity.is_none() && scan.total == ScanTotal::Exclusive {
            return Err(Stop::Error(not_yet("exclusive extremum scan")));
        }
        let join = |acc: Option<Value>, next: Value| scan_join(scan.op, acc, next);
        let (totals, prefixes) =
            scan_block_prefixes(&elements, block, scan.total, identity.as_ref(), &join)?;
        let exact_reference = self.reference
            && matches!(identity, Some(Value::F64(_)))
            && matches!(scan.op, ScanOp::Sum | ScanOp::Product);
        let group_count = group.map_or(0, |group| totals.len().div_ceil(group));
        let mut group_totals = vec![None; group_count];
        let mut group_carries = vec![CachedCarry::Pending; group_count];
        let mut block_carries: Vec<Option<Value>> = Vec::new();
        for (i, prefix) in prefixes.into_iter().enumerate() {
            let value = if exact_reference {
                scan_reference_value(scan, &elements, i)?
            } else {
                let before = i / block;
                if block_carries.len() == before {
                    let carry = scan_carry(
                        before,
                        &mut ScanCarryState {
                            totals: &totals,
                            group,
                            order: carry_order,
                            identity: identity.as_ref(),
                            join: &join,
                            group_totals: &mut group_totals,
                            group_carries: &mut group_carries,
                        },
                    )?;
                    block_carries.push(carry);
                }
                let carry = block_carries
                    .get(before)
                    .cloned()
                    .ok_or_else(|| mismatch("scan block carry"))?;
                join(carry, prefix)?
            };
            // The value is stored as it is, never rounded through a constant's
            // declared width, and no variable id stands in for it.
            self.vars.insert(scan.domain.index, Value::Int(i as i128));
            let at = self.eval(scan.output.index())?;
            let at = int_of(&at, "a scan output index")?;
            self.store_value(&scan.output, at, value, AccessWidth::W1, StorePolicy::Plain)?;
        }
        Ok(())
    }

    fn scan_order_params(
        &self,
        order: &ScanOrder,
    ) -> Result<(usize, Option<usize>, SlotOrder), Stop> {
        let (block, group, carry_order) = match order {
            ScanOrder::Blocked { block, carry_order } => (block, None, *carry_order),
            ScanOrder::TwoLevel {
                block,
                group,
                carry_order,
            } => (block, Some(group), *carry_order),
        };
        let block = usize::try_from(self.size(block)?).map_err(|_| overflow("scan block"))?;
        if block == 0 {
            return Err(Stop::Error(OracleError::ZeroStep));
        }
        let group = group
            .map(|group| usize::try_from(self.size(group)?).map_err(|_| overflow("scan group")))
            .transpose()?;
        if group == Some(0) {
            return Err(Stop::Error(OracleError::ZeroStep));
        }
        Ok((block, group, carry_order))
    }

    fn collect_scan_elements(&mut self, scan: &Scan) -> Result<Vec<Value>, Stop> {
        let count = self.size(&scan.domain.count)?;
        let mut elements = Vec::new();
        for i in 0..count {
            self.tick()?;
            self.vars
                .insert(scan.domain.index, Value::Int(i128::from(i)));
            elements.push(self.eval(&scan.domain.elem)?);
        }
        Ok(elements)
    }

    /// A fold in reference mode: the elements are `f64`, a `Sum` is exact (the
    /// correctly rounded `f64` of the exact sum, whatever the order), a
    /// `Product` multiplies ascending in `f64`, and the ordered operations use
    /// the combine law, which has no order to get wrong.
    fn reference_fold(fold: &Fold, elements: &[Value]) -> Result<Value, Stop> {
        let values = collect_f64s(elements)
            .ok_or_else(|| fold_reason("a reference fold over elements that are not floats"))?;
        match fold.op {
            FoldOp::Sum => Ok(Value::F64(exact_sum(&values))),
            FoldOp::Product => Ok(Value::F64(values.iter().product())),
            FoldOp::Max | FoldOp::Min => {
                let ordered = fold::defined_ordered(fold.op, &values, 1).map_err(fold_error)?;
                if ordered.seen {
                    Ok(Value::F64(ordered.value))
                } else {
                    Err(fold_reason("an extremum of no elements"))
                }
            }
            _ => Err(fold_reason("an operation or type with no reference")),
        }
    }

    /// The elements of a fold's domain, in index order, as this lane sees
    /// them.
    pub(super) fn fold_elements(&mut self, fold: &Fold) -> Result<Vec<Value>, Stop> {
        let count = self.size(&fold.domain.count)?;
        let mut elements = Vec::new();
        for index in 0..count {
            self.vars
                .insert(fold.domain.index, Value::Int(i128::from(index)));
            elements.push(self.eval(&fold.domain.elem)?);
        }
        Ok(elements)
    }

    pub(super) fn fold(&mut self, fold: &Fold) -> Result<(), Stop> {
        let count = self.size(&fold.domain.count)?;
        let mut elements = Vec::new();
        for index in 0..count {
            self.tick()?;
            self.vars
                .insert(fold.domain.index, Value::Int(i128::from(index)));
            elements.push(self.eval(&fold.domain.elem)?);
        }
        self.finish_fold(fold, &elements)
    }

    pub(super) fn finish_fold(&mut self, fold: &Fold, elements: &[Value]) -> Result<(), Stop> {
        if self.reference && fold.ty.is_float() {
            let result = Self::reference_fold(fold, elements)?;
            self.vars.insert(fold.result, result);
            return Ok(());
        }
        // Target order is represented by one ascending partial.
        let partials = match &fold.order {
            FoldOrder::Defined { partials, .. } => *partials,
            FoldOrder::Target => 1,
        };
        let result = eval_fold_result(fold, elements, partials)?;
        self.vars.insert(fold.result, result);
        Ok(())
    }
}

fn eval_fold_result(fold: &Fold, elements: &[Value], partials: u32) -> Result<Value, Stop> {
    if fold.ty == ScalarType::Bool && matches!(fold.op, FoldOp::All | FoldOp::Any) {
        let mut result = fold.op == FoldOp::All;
        for element in elements {
            let Value::Bool(value) = element else {
                return Err(fold_reason("a boolean fold over non-boolean elements"));
            };
            if fold.op == FoldOp::All {
                result &= value;
            } else {
                result |= value;
            }
        }
        return Ok(Value::Bool(result));
    }
    if matches!(fold.op, FoldOp::ArgMax | FoldOp::ArgMin) {
        return eval_arg_extremum(fold.op, elements, partials);
    }
    if !matches!(
        fold.op,
        FoldOp::Sum | FoldOp::Product | FoldOp::Max | FoldOp::Min
    ) {
        return Err(fold_reason("an operation or type with no reference"));
    }
    match fold.ty {
        ScalarType::F32 => fold_float_f32(fold.op, elements, partials),
        ScalarType::F64 => fold_float_f64(fold.op, elements, partials),
        ty if semantics::integer_range(ty).is_some() => fold_integer(fold.op, elements),
        _ => Err(fold_reason("an operation or type with no reference")),
    }
}

fn fold_float_f32(op: FoldOp, elements: &[Value], partials: u32) -> Result<Value, Stop> {
    let values: Vec<f32> = elements
        .iter()
        .map(Value::as_f32)
        .collect::<Option<_>>()
        .ok_or_else(|| fold_reason("an f32 fold over non-f32 elements"))?;
    match op {
        FoldOp::Sum | FoldOp::Product => Ok(Value::F32(
            fold::defined_fold(op, &values, partials).map_err(fold_error)?,
        )),
        _ => {
            let ordered = fold::defined_ordered(op, &values, partials).map_err(fold_error)?;
            if !ordered.seen {
                return Err(fold_reason("an extremum of no elements"));
            }
            Ok(Value::F32(ordered.value))
        }
    }
}

fn fold_float_f64(op: FoldOp, elements: &[Value], partials: u32) -> Result<Value, Stop> {
    let values =
        collect_f64s(elements).ok_or_else(|| fold_reason("an f64 fold over non-f64 elements"))?;
    match op {
        FoldOp::Sum | FoldOp::Product => Ok(Value::F64(
            fold::defined_fold(op, &values, partials).map_err(fold_error)?,
        )),
        _ => {
            let ordered = fold::defined_ordered(op, &values, partials).map_err(fold_error)?;
            if !ordered.seen {
                return Err(fold_reason("an extremum of no elements"));
            }
            Ok(Value::F64(ordered.value))
        }
    }
}

fn fold_integer(op: FoldOp, elements: &[Value]) -> Result<Value, Stop> {
    // An integer fold is exact and its value does not depend on the
    // order the elements meet in (a sum and a product are associative,
    // an extremum of integers is a total order), so one ascending
    // accumulator is the reference: the partials and the tree of the
    // defined order change no bit of it. Every step is integer
    // arithmetic like any other (ruling 17): a running sum or product
    // that leaves the envelope is a fault of the lane. A device that
    // folds in another order may leave the envelope at a different
    // step; a fold that never leaves it gives every device these bits.
    let values: Vec<i128> = elements
        .iter()
        .map(Value::as_int)
        .collect::<Option<_>>()
        .ok_or_else(|| fold_reason("an integer fold over non-integer elements"))?;
    match op {
        FoldOp::Sum => {
            let mut acc = 0i128;
            for v in values {
                acc = in_envelope(acc + v)?;
            }
            Ok(Value::Int(acc))
        }
        FoldOp::Product => {
            let mut acc = 1i128;
            for v in values {
                // A product past `i128` is far past the envelope.
                acc = in_envelope(acc.checked_mul(v).unwrap_or(i128::MAX))?;
            }
            Ok(Value::Int(acc))
        }
        FoldOp::Max => values
            .into_iter()
            .max()
            .map(Value::Int)
            .ok_or_else(|| fold_reason("an extremum of no elements")),
        FoldOp::Min => values
            .into_iter()
            .min()
            .map(Value::Int)
            .ok_or_else(|| fold_reason("an extremum of no elements")),
        _ => Err(fold_reason("an operation or type with no reference")),
    }
}

fn eval_arg_extremum(op: FoldOp, elements: &[Value], partials: u32) -> Result<Value, Stop> {
    if !elements.is_empty()
        && let Some(ints) = elements
            .iter()
            .map(Value::as_int)
            .collect::<Option<Vec<_>>>()
    {
        return fold_arg_extremum_int(op, &ints);
    }
    let coordinate = if let Some(values) = elements
        .iter()
        .map(Value::as_f32)
        .collect::<Option<Vec<_>>>()
    {
        fold::defined_ordered(op, &values, partials)
            .map_err(fold_error)?
            .coordinates
    } else {
        let values = collect_f64s(elements).ok_or_else(|| {
            fold_reason("an arg-extremum over elements that are not all floats of one type")
        })?;
        fold::defined_ordered(op, &values, partials)
            .map_err(fold_error)?
            .coordinates
    };
    let first = coordinate
        .first()
        .copied()
        .ok_or_else(|| fold_reason("an arg-extremum of no elements"))?;
    Ok(Value::Int(i128::from(first)))
}

fn fold_arg_extremum_int(op: FoldOp, ints: &[i128]) -> Result<Value, Stop> {
    // Integers are totally ordered: the first index of the extremum
    // wins a tie, whatever the partial structure.
    let mut best = 0;
    let mut best_val = ints[0];
    for (index, &x) in ints.iter().enumerate().skip(1) {
        let better = if op == FoldOp::ArgMax {
            x > best_val
        } else {
            x < best_val
        };
        if better {
            best = index;
            best_val = x;
        }
    }
    Ok(Value::Int(
        i128::try_from(best).map_err(|_| overflow("arg index"))?,
    ))
}

fn collect_f64s(elements: &[Value]) -> Option<Vec<f64>> {
    elements
        .iter()
        .map(|v| {
            if let Value::F64(x) = v {
                Some(*x)
            } else {
                None
            }
        })
        .collect()
}

fn fold_reason(reason: &str) -> Stop {
    Stop::Error(OracleError::Fold {
        reason: reason.to_owned(),
    })
}

fn fold_error(error: fold::FoldError) -> Stop {
    Stop::Error(OracleError::Fold {
        reason: error.to_string(),
    })
}

fn scan_identity(op: ScanOp, first: &Value) -> Result<Option<Value>, Stop> {
    // A sum or product starts every block and carry from its identity. An
    // extremum has none: a block starts from its first element, and the
    // carry of the first block is nothing. The extremum is the one the
    // reductions use (a number beats a NaN, and the earlier of two equal
    // values stays), so it is associative and the blocked order is the
    // sequential one.
    match (op, first) {
        (ScanOp::Sum | ScanOp::Product, Value::F32(_)) => {
            Ok(Some(Value::F32(if op == ScanOp::Sum { 0.0 } else { 1.0 })))
        }
        (ScanOp::Sum | ScanOp::Product, Value::F64(_)) => {
            Ok(Some(Value::F64(if op == ScanOp::Sum { 0.0 } else { 1.0 })))
        }
        (ScanOp::Sum | ScanOp::Product, Value::Int(_)) => {
            Ok(Some(Value::Int(i128::from(op != ScanOp::Sum))))
        }
        (ScanOp::Max | ScanOp::Min, Value::F32(_) | Value::F64(_) | Value::Int(_)) => Ok(None),
        _ => Err(mismatch("scan elements")),
    }
}

fn scan_join(op: ScanOp, acc: Option<Value>, next: Value) -> Result<Value, Stop> {
    let Some(acc) = acc else {
        return Ok(next);
    };
    match op {
        ScanOp::Sum => arith(ArithOp::Add, acc, next),
        ScanOp::Product => arith(ArithOp::Mul, acc, next),
        ScanOp::Max | ScanOp::Min => {
            if scan_extremum_takes(op == ScanOp::Max, &acc, &next)? {
                Ok(next)
            } else {
                Ok(acc)
            }
        }
    }
}

fn scan_extremum_takes(greater: bool, acc: &Value, next: &Value) -> Result<bool, Stop> {
    match (acc, next) {
        (Value::F32(a), Value::F32(b)) => Ok(float_extremum_takes(greater, *a, *b)),
        (Value::F64(a), Value::F64(b)) => Ok(float64_extremum_takes(greater, *a, *b)),
        (Value::Int(a), Value::Int(b)) => Ok(if greater { b > a } else { b < a }),
        _ => Err(mismatch("extremum scan elements")),
    }
}

fn float_extremum_takes(greater: bool, acc: f32, next: f32) -> bool {
    !next.is_nan() && (acc.is_nan() || if greater { next > acc } else { next < acc })
}

fn float64_extremum_takes(greater: bool, acc: f64, next: f64) -> bool {
    !next.is_nan() && (acc.is_nan() || if greater { next > acc } else { next < acc })
}

fn scan_block_prefixes<F>(
    elements: &[Value],
    block: usize,
    total: ScanTotal,
    identity: Option<&Value>,
    join: &F,
) -> Result<(Vec<Value>, Vec<Value>), Stop>
where
    F: Fn(Option<Value>, Value) -> Result<Value, Stop>,
{
    let mut totals = Vec::new();
    let mut prefixes = Vec::new();
    for chunk in elements.chunks(block) {
        let mut acc = identity.cloned();
        for elem in chunk {
            if total == ScanTotal::Exclusive {
                prefixes.push(acc.clone().ok_or_else(|| mismatch("scan prefix"))?);
            }
            acc = Some(join(acc, elem.clone())?);
            if total == ScanTotal::Inclusive {
                prefixes.push(acc.clone().ok_or_else(|| mismatch("scan prefix"))?);
            }
        }
        totals.push(acc.ok_or_else(|| mismatch("scan block"))?);
    }
    Ok((totals, prefixes))
}

fn scan_reference_value(scan: &Scan, elements: &[Value], index: usize) -> Result<Value, Stop> {
    let end = index + usize::from(scan.total == ScanTotal::Inclusive);
    let vals = elements[..end]
        .iter()
        .map(|v| match v {
            Value::F64(x) => Ok(*x),
            _ => Err(mismatch("reference scan element")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Value::F64(if scan.op == ScanOp::Sum {
        exact_sum(&vals)
    } else {
        vals.iter().product()
    }))
}

/// The carry of the `totals` in `order`, starting from `identity` (nothing for
/// an extremum, whose identity is `None`): left to right, or the halving tree
/// over the next power of two with missing slots holding the identity.
fn ordered_carry<F>(
    totals: &[Value],
    order: SlotOrder,
    identity: Option<&Value>,
    join: &F,
) -> Result<Option<Value>, Stop>
where
    F: Fn(Option<Value>, Value) -> Result<Value, Stop>,
{
    match order {
        SlotOrder::Ascending => totals.iter().try_fold(identity.cloned(), |acc, next| {
            join(acc, next.clone()).map(Some)
        }),
        SlotOrder::Halving => {
            let len = totals.len().max(1).next_power_of_two();
            let mut slots: Vec<Option<Value>> = totals.iter().cloned().map(Some).collect();
            slots.resize(len, identity.cloned());
            let mut step = len / 2;
            while step > 0 {
                for j in 0..step {
                    let high = slots[j + step].clone();
                    slots[j] = match (slots[j].take(), high) {
                        (a, Some(b)) => Some(join(a, b)?),
                        (a, None) => a,
                    };
                }
                step /= 2;
            }
            Ok(slots.remove(0))
        }
    }
}

/// Memoization slot for a two-level scan group carry.
#[derive(Clone)]
enum CachedCarry {
    Pending,
    Resolved(Option<Value>),
}

/// The carry of block `before`, caching the two-level group folds as the
/// output reaches each group. Deferring a carry until its first output keeps
/// oracle errors and partial writes in scan order.
struct ScanCarryState<'a, F> {
    totals: &'a [Value],
    group: Option<usize>,
    order: SlotOrder,
    identity: Option<&'a Value>,
    join: &'a F,
    group_totals: &'a mut [Option<Value>],
    group_carries: &'a mut [CachedCarry],
}

fn scan_carry<F>(before: usize, state: &mut ScanCarryState<'_, F>) -> Result<Option<Value>, Stop>
where
    F: Fn(Option<Value>, Value) -> Result<Value, Stop>,
{
    let Some(group) = state.group else {
        return ordered_carry(
            &state.totals[..before],
            state.order,
            state.identity,
            state.join,
        );
    };
    let at = before / group;
    if matches!(state.group_carries[at], CachedCarry::Pending) {
        populate_group_carry(at, group, state)?;
    }
    let CachedCarry::Resolved(group_carry) = state.group_carries[at].clone() else {
        return Err(mismatch("scan group carry"));
    };
    let in_group_carry = ordered_carry(
        &state.totals[at * group..before],
        state.order,
        state.identity,
        state.join,
    )?;
    // The left side is the accumulator: `group carry op in-group carry`. A
    // missing side (the first group, or the first block of a group) is nothing.
    match (group_carry, in_group_carry) {
        (Some(group_carry), Some(in_group_carry)) => {
            (state.join)(Some(group_carry), in_group_carry).map(Some)
        }
        (Some(group_carry), None) => Ok(Some(group_carry)),
        (None, in_group_carry) => Ok(in_group_carry),
    }
}

fn populate_group_carry<F>(
    at: usize,
    group: usize,
    state: &mut ScanCarryState<'_, F>,
) -> Result<(), Stop>
where
    F: Fn(Option<Value>, Value) -> Result<Value, Stop>,
{
    for (index, cached) in state.group_totals[..at].iter_mut().enumerate() {
        if cached.is_none() {
            let start = index * group;
            let end = ((index + 1) * group).min(state.totals.len());
            *cached = Some(
                ordered_carry(
                    &state.totals[start..end],
                    state.order,
                    state.identity,
                    state.join,
                )?
                .ok_or_else(|| mismatch("scan group"))?,
            );
        }
    }
    let previous_groups: Vec<Value> = state.group_totals[..at]
        .iter()
        .map(|total| total.clone().ok_or_else(|| mismatch("scan group")))
        .collect::<Result<_, _>>()?;
    state.group_carries[at] = CachedCarry::Resolved(ordered_carry(
        &previous_groups,
        state.order,
        state.identity,
        state.join,
    )?);
    Ok(())
}

#[cfg(test)]
#[path = "collective_test.rs"]
mod tests;
