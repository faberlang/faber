//! Portable reference for the internal routed expert contraction.

/// Invalid runtime geometry, including empty or overflowing extents.
pub const ERR_ROUTED_SHAPE: &str = "routed contraction shape mismatch";
/// An expert id is negative or outside the expert bank.
pub const ERR_ROUTED_ID: &str = "routed contraction expert id out of bounds";
/// A runtime buffer does not cover its declared shape.
pub const ERR_ROUTED_BUFFER: &str = "routed contraction buffer out of bounds";

/// Validated dimensions in expert, token, slot, output, input order.
#[derive(Clone, Copy, Debug)]
pub struct RoutedPlan {
    /// Expert count.
    pub experts: usize,
    /// Token count.
    pub tokens: usize,
    /// Slots per token.
    pub slots: usize,
    /// Output width.
    pub outputs: usize,
    /// Input width.
    pub inputs: usize,
}

impl RoutedPlan {
    /// Check the runtime shapes and all products used for indexing.
    ///
    /// # Errors
    /// Returns an error for incompatible, empty, or overflowing shapes.
    pub fn validate(
        bank: &[i64],
        ids: &[i64],
        gates: &[i64],
        x: &[i64],
    ) -> Result<Self, &'static str> {
        let ([e, o, i], [t, k], [gt, gk], [xt, xi]) = (bank, ids, gates, x) else {
            return Err(ERR_ROUTED_SHAPE);
        };
        if t != gt || k != gk || t != xt || i != xi {
            return Err(ERR_ROUTED_SHAPE);
        }
        let cv = |n: i64| {
            usize::try_from(n)
                .ok()
                .filter(|n| *n > 0)
                .ok_or(ERR_ROUTED_SHAPE)
        };
        let plan = Self {
            experts: cv(*e)?,
            tokens: cv(*t)?,
            slots: cv(*k)?,
            outputs: cv(*o)?,
            inputs: cv(*i)?,
        };
        plan.experts
            .checked_mul(plan.outputs)
            .and_then(|v| v.checked_mul(plan.inputs))
            .ok_or(ERR_ROUTED_SHAPE)?;
        plan.tokens
            .checked_mul(plan.slots)
            .ok_or(ERR_ROUTED_SHAPE)?;
        plan.tokens
            .checked_mul(plan.inputs)
            .ok_or(ERR_ROUTED_SHAPE)?;
        plan.tokens
            .checked_mul(plan.outputs)
            .ok_or(ERR_ROUTED_SHAPE)?;
        Ok(plan)
    }
}

/// Evaluate every slot in order, checking ids before reading any gate.
///
/// # Errors
/// Returns a bounds error for an invalid id or missing buffer element.
pub fn execute_routed_contraction_into(
    plan: &RoutedPlan,
    out: &mut [f64],
    bank: impl FnMut(usize) -> Option<f64>,
    ids: impl FnMut(usize) -> Option<i64>,
    gates: impl FnMut(usize) -> Option<f64>,
    x: impl FnMut(usize) -> Option<f64>,
) -> Result<(), &'static str> {
    execute(plan, out, bank, ids, gates, x)
}

/// Evaluate a routed contraction with f32 arithmetic at every operation.
///
/// # Errors
/// Returns a bounds error for an invalid id or missing buffer element.
pub fn execute_routed_contraction_f32_into(
    plan: &RoutedPlan,
    out: &mut [f32],
    bank: impl FnMut(usize) -> Option<f32>,
    ids: impl FnMut(usize) -> Option<i64>,
    gates: impl FnMut(usize) -> Option<f32>,
    x: impl FnMut(usize) -> Option<f32>,
) -> Result<(), &'static str> {
    execute(plan, out, bank, ids, gates, x)
}

fn execute<F>(
    plan: &RoutedPlan,
    out: &mut [F],
    mut bank: impl FnMut(usize) -> Option<F>,
    mut ids: impl FnMut(usize) -> Option<i64>,
    mut gates: impl FnMut(usize) -> Option<F>,
    mut x: impl FnMut(usize) -> Option<F>,
) -> Result<(), &'static str>
where
    F: Copy + Default + std::ops::AddAssign + std::ops::Mul<Output = F>,
{
    let valid = [
        plan.experts,
        plan.tokens,
        plan.slots,
        plan.outputs,
        plan.inputs,
    ]
    .iter()
    .all(|v| *v > 0)
        && plan
            .experts
            .checked_mul(plan.outputs)
            .and_then(|v| v.checked_mul(plan.inputs))
            .is_some()
        && plan.tokens.checked_mul(plan.inputs).is_some()
        && plan.tokens.checked_mul(plan.slots).is_some()
        && plan.tokens.checked_mul(plan.outputs).is_some();
    if !valid {
        return Err(ERR_ROUTED_SHAPE);
    }
    if out.len() != plan.tokens * plan.outputs {
        return Err(ERR_ROUTED_BUFFER);
    }
    let mut expert_ids = Vec::with_capacity(plan.tokens * plan.slots);
    for slot in 0..plan.tokens * plan.slots {
        let id = usize::try_from(ids(slot).ok_or(ERR_ROUTED_BUFFER)?).map_err(|_| ERR_ROUTED_ID)?;
        if id >= plan.experts {
            return Err(ERR_ROUTED_ID);
        }
        expert_ids.push(id);
    }
    for t in 0..plan.tokens {
        for o in 0..plan.outputs {
            let mut sum = F::default();
            for k in 0..plan.slots {
                let slot = t * plan.slots + k;
                let mut dot = F::default();
                for i in 0..plan.inputs {
                    dot += bank((expert_ids[slot] * plan.outputs + o) * plan.inputs + i)
                        .ok_or(ERR_ROUTED_BUFFER)?
                        * x(t * plan.inputs + i).ok_or(ERR_ROUTED_BUFFER)?;
                }
                sum += gates(slot).ok_or(ERR_ROUTED_BUFFER)? * dot;
            }
            out[t * plan.outputs + o] = sum;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "routed_contraction_test.rs"]
mod tests;
