//! Single-lane kernels: a kernel with no `thread lane` loop is one sequential
//! body, run once.
//!
//! The planner calls such a kernel as a whole (`CollectionKernelPlan::SingleLane`:
//! void, one `mut` tensor, no recipe). Its emitted body is the whole function,
//! so the body lowering of [`super::body`] is the same one a lane kernel uses;
//! only the launch differs. The program is a one-lane program: one workgroup of
//! one thread, whatever the call's shapes. The body is sequential, so every read
//! sees the writes before it (no snapshot): a printer for a one-lane launch reads
//! a write target as it stands (see the Cranelift printer's `sequential` stage).
//!
//! The stage is [`KernelDomain::Cooperative`](radix_kir::program::KernelDomain):
//! the one lane stores wherever the body says, with no stripe law to prove.
//!
//! A value-returning kernel's output buffer is the one buffer with no source
//! parameter: the one-lane launch binds it as the return target, and `redde v`
//! stores `v` into its one cell and ends the lane. A multi-cell or vector
//! output, or any other source-less buffer, is refused by name. A lane kernel
//! (`thread lane`) still refuses a returned value by name: lanes publish
//! through their stores, and only the one-lane launch has a return target.

use super::{LaneKernel, LoweredLaneKernel, lower_shaped_with_advisories};
use crate::LowerError;
use radix_kir::{Determinism, KernelTier, Launch, Program, Size, Target};

/// The launch a kernel's lowering states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    /// One lane per element of the domain tensor.
    Grid,
    /// One lane, one workgroup.
    Single,
    /// One workgroup per outer lane: `GroupId.x` is the lane, buffer effects
    /// belong to thread 0, and every thread evaluates the faults.
    Cooperative {
        /// The threads in the workgroup (a power of two).
        width: u32,
    },
}

/// The one-lane launch.
pub(super) fn launch() -> Launch {
    Launch::linear(Size::lit(1), Size::lit(1))
}

/// Lower a single-lane kernel to a KIR program for `target`. The kernel's
/// `domain` and `rank` are not read: the launch does not depend on a domain.
///
/// # Errors
///
/// [`LowerError::Unsupported`] naming the first form the lowering does not
/// take; [`LowerError::Signature`] when the resource ABI cannot be projected.
pub fn lower_single_lane_kernel(
    kernel: &LaneKernel<'_>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_single_lane_kernel_with_prelaunch(kernel, None, target, tier, determinism)
}

/// As [`lower_single_lane_kernel`], additionally seeding KIR range facts from the
/// kernel's extracted host prelaunch check.
pub fn lower_single_lane_kernel_with_prelaunch(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_single_lane_kernel_with_prelaunch_and_buffer_alignment(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        1,
    )
}

/// As [`lower_single_lane_kernel_with_prelaunch`], with a caller-proven minimum
/// buffer binding alignment. Every bound address must satisfy it.
///
/// # Errors
/// Returns a lowering error as in [`lower_single_lane_kernel_with_prelaunch`].
pub fn lower_single_lane_kernel_with_prelaunch_and_buffer_alignment(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<Program, LowerError> {
    lower_single_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        buffer_alignment,
    )
    .map(|lowered| lowered.program)
}

/// As [`lower_single_lane_kernel_with_prelaunch_and_buffer_alignment`], returning
/// post-simplify lowering advisories alongside the KIR program.
///
/// # Errors
/// Returns a lowering error as in [`lower_single_lane_kernel_with_prelaunch`].
pub fn lower_single_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<LoweredLaneKernel, LowerError> {
    lower_shaped_with_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        Shape::Single,
        false,
        None,
        None,
        &[],
        buffer_alignment,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The launch is one lane, whatever a call's shapes: no extent in it.
    #[test]
    fn the_launch_is_one_thread_in_one_group() {
        let (workgroup, grid) = launch()
            .eval(&radix_kir::NamedExtents::new())
            .expect("a literal launch");
        assert_eq!((workgroup, grid), ([1, 1, 1], [1, 1, 1]));
    }
}
