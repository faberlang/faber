//! The launch-bound partial count of a whole-tensor tree reduction.
//!
//! A size-generic kernel keeps the runtime-shaped marker in its reduction plan;
//! the marker is not a count. The dispatcher asks this module for the partial
//! count the bound source needs before it allocates the fresh output. A source
//! shape that is missing or empty is a recoverable `E_INVALID_ARGS` launch
//! error, not an allocation of zero partials. This module reads the unit's
//! resource order and the call's bound shapes; it performs no I/O and launches
//! nothing.

use radix::module::lexer::Span;
use radix_kir_lower::device_program::KernelUnit;
use radix_kir_lower::kernel_plan::ReductionPlan;
use radix_mir::abi::MirKernelResourceAccess;

use super::{E_INVALID_ARGS, missing_fact};

/// The partials one launch-bound tree reduction writes: one per workgroup the
/// bound source needs.
pub(super) fn launch_bound_partials(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
    span: Span,
    workgroup_x: u32,
) -> Result<Vec<u64>, super::RunnerError> {
    let source = unit
        .resources
        .iter()
        .position(|resource| resource.access == MirKernelResourceAccess::Read)
        .and_then(|slot| shapes.get(slot));
    let count = source
        .and_then(|shape| {
            shape
                .iter()
                .try_fold(1_u64, |acc, extent| acc.checked_mul(*extent))
        })
        .ok_or_else(|| {
            missing_fact(
                span,
                E_INVALID_ARGS,
                format!(
                    "kernel `{}`: reduction source shape is not bound before its partials",
                    unit.entry
                ),
            )
        })?;
    if count == 0 {
        return Err(missing_fact(
            span,
            E_INVALID_ARGS,
            format!(
                "kernel `{}`: reduction over an empty run-time source",
                unit.entry
            ),
        ));
    }
    Ok(vec![ReductionPlan::partials_for_length(count, workgroup_x)])
}
