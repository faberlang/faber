//! Sequential scheduling primitive for synchronous host lane launches.
//!
//! Argument evaluation and alias management belong to the caller. This primitive only
//! schedules the already-evaluated signed extent and stops at the first body failure.

use radix_lexer::Span;
use radix_mir::{MirCallee, MirHostLaneCaptureMode, MirHostLaneLaunch, MirOperand, MirRuntimeCall};

use super::{Runner, RunnerError, Value};
use crate::exact_int::int_value;

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Launch `launch.body` once per lane over `0..max(extent, 0)` in ascending lane order.
    ///
    /// The extent operand and every capture operand are evaluated exactly once, in operand
    /// order, before the first lane runs; later lanes reuse those values. An unprojected
    /// `MutRef` capture aliases the caller's storage for the whole launch, so the body's
    /// writes are visible to subsequent lanes and after the launch; `Owned` captures keep
    /// their snapshot from before the first lane. A `Ref`/`MutRef` capture whose operand
    /// place carries projections is refused because capture addresses must stay fixed for
    /// the lifetime of a launch. A body alternate exit stops the remaining lanes and
    /// surfaces as an internal runner error.
    ///
    /// `call.args` is passed to the body call unchanged so operand positions align with the
    /// values: index 0 is the extent operand bound to the lane parameter, index `i + 1` is
    /// capture `i`'s operand bound to capture `i`.
    ///
    /// # Errors
    ///
    /// Propagates operand evaluation failures and internal arity/type contract violations;
    /// maps a body alternate exit to [`RunnerError::internal`].
    pub(crate) fn eval_host_lane_launch(
        &mut self,
        launch: &MirHostLaneLaunch,
        call: &MirRuntimeCall,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [extent_operand, capture_operands @ ..] = call.args.as_slice() else {
            return Err(RunnerError::internal(
                span,
                "host lane launch arity requires an extent",
            ));
        };
        if capture_operands.len() != launch.captures.len() {
            return Err(RunnerError::internal(
                span,
                "host lane launch capture arity mismatch",
            ));
        }
        // Read the extent once; validation pins the operand to the semantic i64 type.
        let extent_value = self.eval_operand(extent_operand, span)?;
        let extent =
            i64::try_from(int_value(&extent_value).ok_or_else(|| {
                RunnerError::internal(span, "host lane extent is not an integer")
            })?)
            .map_err(|_| RunnerError::internal(span, "host lane extent is not a signed i64"))?;
        // Captures are evaluated once, in operand order, before the first lane.
        let mut captures = Vec::with_capacity(capture_operands.len());
        for (capture, operand) in launch.captures.iter().zip(capture_operands) {
            if matches!(
                capture,
                MirHostLaneCaptureMode::Ref | MirHostLaneCaptureMode::MutRef
            ) && let MirOperand::Place(place) = operand
                && !place.projections.is_empty()
            {
                return Err(RunnerError::unsupported(
                    span,
                    "projected host lane reference capture",
                ));
            }
            captures.push(self.eval_operand(operand, span)?);
        }
        for_each_host_lane(extent, |lane| {
            let mut values = Vec::with_capacity(1 + captures.len());
            values.push(Value::Int(lane));
            values.extend(captures.iter().cloned());
            match self.invoke_call_with_values(
                &MirCallee::Function(launch.body),
                call.args.as_slice(),
                Some(values),
                span,
            )? {
                super::CallOutcome::Ok(_) => Ok(()),
                super::CallOutcome::Err(value) => Err(RunnerError::internal(
                    span,
                    format!("host lane body exited through alternate error: {value:?}"),
                )),
            }
        })?;
        Ok(Value::Unit)
    }
}

pub(crate) fn for_each_host_lane<E>(
    extent: i64,
    mut body: impl FnMut(i64) -> Result<(), E>,
) -> Result<(), E> {
    for lane in 0..extent {
        body(lane)?;
    }
    Ok(())
}
