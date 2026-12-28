//! Post-simplify KIR lane lowering advisories (`I0011`, `I0012`) and
//! advisory-returning lane lowering entrypoints.

use super::body::Bindings;
use super::types::not_yet;
use super::vectorize::{DeclinedVectorization, VectorizeDeclineReason};
use super::{
    LaneKernel, lower_lane_head_kernel, lower_shaped, lower_shaped_with_advisories,
    recoverable_writing_gpu, refuse_recoverable_cooperative_gpu, refuse_recoverable_spanned_gpu,
    refuse_unsafe_speculative_prefix, single,
};
use crate::{LowerError, RefusalClass};
use radix_kir::{Determinism, KernelTier, Program, Target, TargetKind};
use radix_mir::MirFunction;

/// Kind of runtime fault check that survived simplification inside a kernel loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoopFaultKind {
    /// Runtime bounds check (`FAULT_FATAL_BOUNDS`).
    Bounds,
    /// Runtime arithmetic overflow/domain check (`FAULT_FATAL_ARITHMETIC`).
    Arithmetic,
}

impl LoopFaultKind {
    /// Machine-readable diagnostic argument slug.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bounds => "bounds",
            Self::Arithmetic => "arithmetic",
        }
    }
}

/// Diagnostic advisories discovered on a lowered KIR lane kernel body.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LaneAdvisory {
    /// A runtime fault check survived simplification and unrolling inside a loop.
    SurvivingLoopFault {
        /// Fault class (`bounds` or `arithmetic`).
        kind: LoopFaultKind,
    },
    /// A counted-loop unit-stride walk over a vectorizable scalar buffer stayed scalar.
    DeclinedVectorization {
        /// Source buffer parameter name (or KIR buffer parameter fallback).
        buffer: String,
        /// Specific reason vector load widening was declined.
        reason: VectorizeDeclineReason,
    },
}

/// Lowered lane-kernel KIR program plus post-simplify diagnostic advisories.
#[derive(Debug, Clone)]
pub struct LoweredLaneKernel {
    /// Lowered KIR program.
    pub program: Program,
    /// Advisories collected from the final simplified KIR body.
    pub advisories: Vec<LaneAdvisory>,
}

/// As [`super::lower_lane_kernel_with_prelaunch_and_buffer_alignment`], returning
/// post-simplify lowering advisories alongside the KIR program.
///
/// # Errors
/// Returns a lowering error as in [`super::lower_lane_kernel`].
pub fn lower_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<LoweredLaneKernel, LowerError> {
    let shape = match kernel.nested_workgroup {
        None => single::Shape::Grid,
        Some(width) if width.is_power_of_two() => single::Shape::Cooperative { width },
        Some(_) => {
            return Err(LowerError::Unsupported {
                form: "a nested workgroup width that is not a power of two".into(),
                class: RefusalClass::Internal,
            });
        }
    };
    let transactional = matches!(shape, single::Shape::Grid)
        && recoverable_writing_gpu(kernel, target)
        && !kernel.recoverable.is_empty();
    let lowered = lower_shaped_with_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        shape,
        transactional,
        None,
        None,
        &[],
        buffer_alignment,
    )?;
    // A speculative fault record is only authoritative if writes cannot
    // influence any lane's reads. Aliases between different parameters are
    // checked by the dispatcher once the buffers are bound.
    refuse_unsafe_speculative_prefix(&lowered.program, transactional)?;
    Ok(lowered)
}

/// As [`super::lower_lane_head_kernel`], returning post-simplify lowering advisories
/// alongside the KIR program.
///
/// # Errors
/// Refuses empty axis metadata, cooperative bodies, or an unsupported resource/body form.
pub fn lower_lane_head_kernel_with_advisories(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
    axes: &[crate::kernel_plan::LaneGridAxis],
) -> Result<LoweredLaneKernel, LowerError> {
    if axes.is_empty() || kernel.nested_workgroup.is_some() {
        return Err(not_yet(
            "a whole-head lane launch without explicit axes or with a cooperative reduction",
        ));
    }
    lower_shaped_with_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        single::Shape::Grid,
        false,
        None,
        None,
        axes,
        buffer_alignment,
    )
}

/// As [`super::lower_spanned_lane_head_kernel`], returning post-simplify lowering
/// advisories alongside the KIR program.
///
/// # Errors
/// Refuses invalid heads, recoverable writing GPU stages without global
/// publication, and programs unsupported by the target.
pub fn lower_spanned_lane_head_kernel_with_advisories(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
    axes: &[crate::kernel_plan::LaneGridAxis],
) -> Result<LoweredLaneKernel, LowerError> {
    refuse_recoverable_spanned_gpu(kernel, target)?;
    let unspanned = lower_lane_head_kernel(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        buffer_alignment,
        axes,
    )?;
    if let Err(errors) = radix_kir::validate(&unspanned, target) {
        return Err(LowerError::Unsupported {
            form: format!("unspanned lane launch is not valid for target: {errors:?}"),
            class: RefusalClass::Internal,
        });
    }
    lower_shaped_with_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        single::Shape::Grid,
        true,
        None,
        None,
        axes,
        buffer_alignment,
    )
}

/// As [`super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment`],
/// returning post-simplify lowering advisories alongside the KIR program.
///
/// # Errors
/// Refuses invalid prefixes, unsupported targets and lane sites.
pub fn lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
    group_axes: u8,
) -> Result<LoweredLaneKernel, LowerError> {
    refuse_recoverable_cooperative_gpu(kernel, target)?;
    if group_axes == 0 || group_axes > kernel.rank {
        return Err(LowerError::Unsupported {
            form: "an invalid thread group axis count".into(),
            class: RefusalClass::Internal,
        });
    }
    if group_axes != kernel.rank
        && !matches!(
            target.kind,
            TargetKind::Cranelift | TargetKind::Metal | TargetKind::Nvptx
        )
    {
        return Err(LowerError::Unsupported {
            form: "a prefix thread group on a GPU".into(),
            class: RefusalClass::NotYet,
        });
    }
    if kernel.nested_workgroup.is_some() {
        return Err(LowerError::Unsupported {
            form: "a thread group region containing a nested lane reduction".into(),
            class: RefusalClass::NotYet,
        });
    }
    // One workgroup per group coordinate, the grid reduce width: the body is
    // uniform over the workgroup and stores are guarded to thread 0.
    lower_shaped_with_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        single::Shape::Cooperative {
            width: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
        },
        false,
        None,
        Some(group_axes),
        &[],
        buffer_alignment,
    )
}

/// As [`super::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment`],
/// returning post-simplify lowering advisories alongside the KIR program.
///
/// # Errors
/// Returns the same lowering errors as [`super::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment`].
pub fn lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<LoweredLaneKernel, LowerError> {
    refuse_recoverable_spanned_gpu(kernel, target)?;
    if kernel.nested_workgroup.is_some() {
        // Nested workgroups stay fail-closed until their cooperative body is
        // emitted (see `nested`), so spanning one is a designed gap too.
        return Err(LowerError::Unsupported {
            form: "a spanned nested-workgroup lane launch".into(),
            class: RefusalClass::NotYet,
        });
    }
    let unspanned = lower_shaped(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        single::Shape::Grid,
        false,
        None,
        None,
        &[],
        buffer_alignment,
    )?;
    if let Err(errors) = radix_kir::validate(&unspanned, target) {
        // The unspanned lowering emitted a program its own target rejects: an
        // internal consistency error, refused fail-closed.
        return Err(LowerError::Unsupported {
            form: format!("unspanned lane launch is not valid for target: {errors:?}"),
            class: RefusalClass::Internal,
        });
    }
    lower_shaped_with_advisories(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        single::Shape::Grid,
        true,
        None,
        None,
        &[],
        buffer_alignment,
    )
}

pub(super) fn collect_lane_advisories(
    body: &radix_kir::Block,
    declined_vectorizations: &[DeclinedVectorization],
    kernel: &LaneKernel<'_>,
    bindings: &Bindings,
) -> Vec<LaneAdvisory> {
    let mut advisories = Vec::new();
    let mut has_bounds_fault = false;
    let mut has_arithmetic_fault = false;
    scan_loop_faults(
        body,
        false,
        &mut has_bounds_fault,
        &mut has_arithmetic_fault,
    );
    if has_bounds_fault {
        advisories.push(LaneAdvisory::SurvivingLoopFault {
            kind: LoopFaultKind::Bounds,
        });
    }
    if has_arithmetic_fault {
        advisories.push(LaneAdvisory::SurvivingLoopFault {
            kind: LoopFaultKind::Arithmetic,
        });
    }
    for item in declined_vectorizations {
        let advisory = LaneAdvisory::DeclinedVectorization {
            buffer: source_buffer_name(&item.buffer, kernel, bindings),
            reason: item.reason,
        };
        if !advisories.contains(&advisory) {
            advisories.push(advisory);
        }
    }
    advisories
}

fn scan_loop_faults(
    block: &radix_kir::Block,
    in_loop: bool,
    has_bounds_fault: &mut bool,
    has_arithmetic_fault: &mut bool,
) {
    for stmt in block {
        match stmt {
            radix_kir::Stmt::Fault(record) if in_loop => {
                if record.code == radix_kir::FAULT_FATAL_BOUNDS {
                    *has_bounds_fault = true;
                } else if record.code == radix_kir::FAULT_FATAL_ARITHMETIC {
                    *has_arithmetic_fault = true;
                }
            }
            radix_kir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                scan_loop_faults(then_block, in_loop, has_bounds_fault, has_arithmetic_fault);
                scan_loop_faults(else_block, in_loop, has_bounds_fault, has_arithmetic_fault);
            }
            radix_kir::Stmt::Loop { body } | radix_kir::Stmt::For { body, .. } => {
                scan_loop_faults(body, true, has_bounds_fault, has_arithmetic_fault);
            }
            _ => {}
        }
    }
}

fn source_buffer_name(kir_name: &str, kernel: &LaneKernel<'_>, bindings: &Bindings) -> String {
    let Some(interner) = kernel.context.interner.as_interner() else {
        return kir_name.to_owned();
    };
    for ((local, field), buffer) in &bindings.buffers.map {
        if buffer.name == kir_name
            && let Some(sym) = kernel
                .function
                .locals
                .get(local.0 as usize)
                .and_then(|local_info| local_info.name)
        {
            let base = interner.resolve(sym);
            return match field {
                Some(field_sym) => format!("{base}.{}", interner.resolve(*field_sym)),
                None => base.to_owned(),
            };
        }
    }
    kir_name.to_owned()
}
