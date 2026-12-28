//! User lane-kernel lowering, MIR to KIR (design unit 9b).
//!
//! A lane kernel is a user `@ kernel` function whose body is a lane region
//! over a tensor's index space (`for … thread lane`): one invocation per
//! element of the domain tensor, the body is the kernel function as one lane
//! runs it. [`lower_lane_kernel`] translates that body from MIR into KIR
//! statements ([`body`]), projects the kernel's resources into KIR parameters
//! in MIR's binding order, and states the one-dimensional launch over the
//! domain's element count. One lowering serves every printer. A GPU target has
//! no buffer lengths to check against, so the body writes its own bounds
//! checks there (the buffers' element counts); the Cranelift printer checks
//! every access itself.
//!
//! # What it takes
//!
//! Scalar lane kernels over dense tensors: `bool`, integer (any fixed width
//! and the modular and saturating words), `f32` and `f64` slots; tensor cells
//! of those types and `bf16`; structured control flow, loops, early returns;
//! the arithmetic, comparison, conversion and math forms of
//! [`body`]; record locals and temporaries of scalar fields (class values
//! built in the lane), held one KIR variable per field (a vector field is one
//! per lane): construction, field reads and writes, nested records and
//! whole-record copies; register vectors
//! of one to four lanes (a vector slot is one scalar slot per lane) and tensors
//! of two-, three- and four-lane vectors (a vector cell is `width` consecutive
//! scalar cells; three four-byte lanes occupy a packed 12-byte cell), read and written whole or by a literal or run-time
//! lane. A run-time lane outside the vector's width is the fatal bounds status,
//! never the next row's lane; `d64` locals, parameters and cells (an `i64`
//! mantissa at scale 8) whose temporaries are wide decimals that only a store
//! rounds, half-even, with a result outside the cell a fatal arithmetic fault.
//! Numeric store policies are the cell's: a plain integer cell
//! traps, a wrapping cell reduces, a saturating cell clamps. A zero divisor and
//! a domain error of `sqrt`, `ln` and `exp` are fatal arithmetic faults
//! ([`radix_kir::FAULT_FATAL_ARITHMETIC`]); an index outside its buffer is the
//! printer's fatal bounds status.
//!
//! # Vector loads
//!
//! A serial loop that reads a tensor along its last axis in unit stride, with
//! every read proven in range by the checker, reads four elements per load:
//! see `vectorize`. It is written once here, for every printer.
//!
//! # Packed-integer tensor reads
//!
//! A read-only `tensor<uK|iK>` parameter (`u1`–`u63`, `i2`–`i63` excluding
//! the native widths) is the prior work layout's bit-packed storage: one `u32`
//! word buffer, rows padded to whole words. Every read decodes in ordinary
//! integer KIR — shift, mask, sign-extend — from one place, so no text
//! printer changes with it: see `body::packed`. Elements wider than 32 bits
//! are admitted only on a target that carries 64-bit kernel values; the
//! 32-bit-only WGSL row refuses them by name.
//!
//! A record (genus) parameter's nested class fields flatten into its packed
//! parameter: one KIR record field per scalar or vector leaf, named by the
//! dot-joined field path and read at the leaf's absolute byte offset.
//!
//! # What it refuses, by name
//!
//! A `mut tensor<uK|iK>` parameter (bit-packed storage is read-only here;
//! the semantic `kernel_legality` gate refuses it first), a bit-packed
//! tensor captured by a term helper, a lane-local bit-packed tensor, a
//! bit-packed element of a tensor-expression kernel, tensors of records, a
//! record parameter with an array or decimal
//! field, a structural record field of a record
//! parameter, records with a field that is not a
//! scalar or a vector of a literal width, a copy out of a `mut` record, `absolute` of a `d64`,
//! `f16` and `bf16` slots, `inf`, by-value vector parameters, tensors of vectors whose width is
//! unsupported or whose width-three lane is not four bytes, vectors computed by an operator rather than lane by
//! lane (MIR expands those before it reaches here), tensors as values, nullable
//! values, closures, calls, aggregate construction other than a record,
//! constant throw and panic sites (the fault record), grouped and grid
//! reductions, scans, collective operations, half-even float to integer
//! conversion, float remainder, grouped nested reductions, nested reductions
//! with inline term bodies, or d64 sums and products,
//! and every runtime call the body does not name above. A nested reduction is cooperative: one
//! workgroup per outer coordinate, and one fold per site over the whole
//! source in the plan's defined order ([`nested`]); CPU lowering runs it
//! serially. Stores are guarded to thread 0 because workgroup lanes compute
//! the same outer result. A nested plan with no reduction site is refused.
//! The old emitter keeps unsupported kernels.
//!
//! # Parameters
//!
//! Every MIR resource is projected with [`crate::signature::project`]: a tensor
//! becomes buffer `b<binding>`, a scalar parameter the scalar `b<binding>`,
//! and a tensor axis extent the [`radix_kir::Param::Extent`] of buffer
//! `b<tensor binding>`. A record parameter is one scalar `b<binding>` of the
//! record's packed layout (a KIR record type), which the dispatcher binds from
//! the packed bytes as one argument and the body reads by field. The lane builtin is the grid position:
//! `group * group_size + thread` on X, zero on Y and Z. A LaneGrid plan's
//! optional `nested_workgroup` and the program's `functions` travel with
//! [`LaneKernel`]. A nested plan launches one workgroup per outer lane, with
//! `GroupId.x` as the lane, and emits one fold per nested site over the whole
//! source: workgroup scope and the plan's defined order on a GPU, a serial
//! fold of the same order on Cranelift. A site's term is its source element
//! or a function term over row-major coordinates, captures and the element.
//! Pure terms lower inline; terms with statements or faults run before the fold
//! into per-outer-coordinate scratch, with faults reported by the stage.
//! Signed-zero ties of an ordered fold follow source order, because the defined order's
//! partials meet elements in source order and combine first to last. Buffer
//! effects are guarded to thread 0 because every workgroup lane computes
//! the same outer-coordinate result. Grouped reductions, nonempty inline MIR
//! term bodies and plans without a nested site remain refused.
//!
//! # The lane domain
//!
//! A lane kernel's stores are disjoint lane stripes when the validator can
//! prove it ([`radix_kir::program::KernelDomain::Lane`]); a body that stores
//! at an index the proof does not cover (the row of a nested loop) is
//! cooperative: the MIR planner's own lane-write proof, not the KIR validator's
//! stripe law, says it is disjoint.

use crate::{LowerError, RefusalClass};
use radix_kir::build::ProgramBuilder;
use radix_kir::param::{Access, Param};
use radix_kir::program::{KernelDomain, OwnedWrite, SpanReason, StageSpan, WriteTarget};
use radix_kir::types::{ElemType, Type as KirType};
use radix_kir::{
    Determinism, Feature, Kernel, KernelTier, Launch, Program, Size, Target, TargetKind,
};
use radix_mir::{
    MirFunction, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirValidationContext,
};
use radix_types::Type;
use std::collections::HashMap;

mod assumptions;
mod body;
mod exact_f32;
mod extents;
mod nested;
mod proven_index;
mod simplify;
mod single;
mod tensor;
mod types;
mod vectorize;

pub(crate) use extents::{tensor_field_rank, tensor_rank, tensor_static_extents};
pub(crate) use proven_index::{
    replace_expr_children, term_int_range, term_value_expr, term_value_over, term_word_result,
};
pub use single::{
    lower_single_lane_kernel, lower_single_lane_kernel_with_prelaunch,
    lower_single_lane_kernel_with_prelaunch_and_buffer_alignment,
};
pub use tensor::{
    LoweredTensorKernel, lower_spanned_tensor_kernel_with_provenance, lower_tensor_kernel,
    lower_tensor_kernel_with_prelaunch, lower_tensor_kernel_with_provenance,
};

pub(crate) use body::RecordParam;
pub(crate) use body::ReducedRead;
pub use types::ReduceValue;
pub(crate) use types::is_d64;

impl ReduceValue {
    /// The value kind of a term of type `term_ty`.
    #[must_use]
    pub fn of(types: &radix_types::TypeTable, term_ty: radix_mir::MirType) -> Self {
        if is_d64(types, term_ty) {
            Self::D64
        } else {
            Self::Number
        }
    }
}
use body::{
    Bindings, Buffer, IndexBounds, LaunchMode, LoweredBody, RecordField, RecordFieldKind,
    ScalarParam, Term, TermArg, TermLowering, packed_tensor, record_tensor,
};
use types::{
    Carrier, Cell, carrier, cell, impossible, internal, non_native_width, not_yet, tensor_element,
    vector_cell, vector_shape,
};

/// The default invocations of one workgroup on the CPU, AMDGCN, WGSL, and as
/// the fallback when a GPU target's workgroup budget does not permit
/// [`GPU_LANE_WORKGROUP`]. A lane kernel has no cooperation inside a workgroup,
/// so the size only shapes the launch; the CPU device chunks the
/// one-dimensional grid and a GPU fills its subgroups.
pub const LANE_WORKGROUP: u64 = 64;

/// The raised 1D lane workgroup width for NVPTX and Metal when the target's
/// workgroup budget permits it (4 warps/SIMDgroups of 32 lanes, matching
/// native GEMV and RMSNorm).
pub const GPU_LANE_WORKGROUP: u64 = 128;

/// The 1D lane workgroup width selected for `target`.
///
/// NVPTX and Metal launch [`GPU_LANE_WORKGROUP`] (128) threads when
/// `target.max_workgroup >= GPU_LANE_WORKGROUP`. Ordinary 1D lane kernels
/// allocate no shared memory and KIR has no register-budget model, so
/// `target.max_workgroup` is the deterministic budget check and narrower
/// targets fall back to [`LANE_WORKGROUP`] (64). Cranelift, AMDGCN, and WGSL
/// keep [`LANE_WORKGROUP`].
#[must_use]
pub fn lane_workgroup_for_target(target: &Target) -> u64 {
    match target.kind {
        TargetKind::Nvptx | TargetKind::Metal
            if u64::from(target.max_workgroup) >= GPU_LANE_WORKGROUP =>
        {
            GPU_LANE_WORKGROUP
        }
        _ => LANE_WORKGROUP,
    }
}

/// Whether `width` is a valid 1D lane workgroup width accepted by
/// target-agnostic plan validators.
#[must_use]
pub const fn is_valid_lane_workgroup(width: u64) -> bool {
    width == LANE_WORKGROUP || width == GPU_LANE_WORKGROUP
}

/// The name of the KIR parameter that binds MIR binding `binding`.
#[must_use]
pub fn param_name(binding: u32) -> String {
    format!("b{binding}")
}

/// Whether a unit body is straight-line: one block, the only form the
/// tensor-expression route lowers.
#[must_use]
pub fn is_straight_line_tensor_body(function: &MirFunction) -> bool {
    function.blocks.len() == 1
}

/// Whether a signature has exactly one output storage buffer of one scalar cell
/// and no additional outputs: the returned value a one-lane launch stores.
#[must_use]
pub fn is_single_scalar_output(signature: &MirKernelSignature) -> bool {
    signature.output.kind == MirKernelResourceKind::StorageBuffer
        && signature.output.role == radix_mir::MirKernelResourceRole::Output
        && signature.output.access != radix_mir::MirKernelResourceAccess::Read
        && signature.output.element_count == 1
        && signature.extra_outputs.is_empty()
        && signature.accumulation_buffers.is_empty()
}

/// A cooperative GPU stage needs a publication protocol before recoverable writes can run.
pub const RECOVERABLE_COOPERATIVE_RECIPE: &str =
    "a recoverable writing cooperative GPU stage without prefix publication";

/// Partitioned recovery requires a global snapshot and prefix replay.
pub const RECOVERABLE_SPANNED_RECIPE: &str =
    "a recoverable writing spanned GPU stage without global prefix publication";

/// Refuse partitioned GPU launches until recovery can coordinate all partitions.
///
/// # Errors
/// Returns a named refusal for recoverable writing GPU stages.
pub fn refuse_recoverable_spanned_gpu(
    kernel: &LaneKernel<'_>,
    target: &Target,
) -> Result<(), LowerError> {
    if recoverable_writing_gpu(kernel, target) {
        return Err(LowerError::NotYet {
            recipe: RECOVERABLE_SPANNED_RECIPE,
        });
    }
    Ok(())
}

/// Independent GPU lanes need prefix publication before recoverable writes can run.
pub const RECOVERABLE_LANE_RECIPE: &str =
    "a recoverable writing GPU lane stage without prefix publication";

/// Refuse speculative recoverable writing GPU lane launches.
///
/// # Errors
/// Returns a named refusal until prefix publication is available.
pub fn refuse_recoverable_lane_gpu(
    kernel: &LaneKernel<'_>,
    target: &Target,
) -> Result<(), LowerError> {
    if recoverable_writing_gpu(kernel, target) {
        return Err(LowerError::NotYet {
            recipe: RECOVERABLE_LANE_RECIPE,
        });
    }
    Ok(())
}

/// One user lane kernel and everything its lowering reads.
pub struct LaneKernel<'a> {
    /// The kernel's name; the program and its stage carry it.
    pub name: &'a str,
    /// The emitted body.
    pub function: &'a MirFunction,
    /// The kernel's resource ABI.
    pub signature: &'a MirKernelSignature,
    /// The types, layouts and interner of the function's program.
    pub context: &'a MirValidationContext<'a>,
    /// The domain tensor resource ordinal, or `None` for a source-free whole-head domain.
    /// A source-free launch must supply its factors through the lane-head API.
    pub domain: Option<usize>,
    /// The domain tensor's rank (the plan's `rank`).
    pub rank: u8,
    /// The plan's cooperative lane width for an inner reduction, when present.
    /// A power of two lowers as [`single::Shape::Cooperative`]: one workgroup
    /// per outer coordinate, and one fold per nested reduction site over the
    /// whole source (`nested`). Grouping and nonempty inline MIR term bodies
    /// remain unsupported; statement-bearing function helpers are staged.
    pub nested_workgroup: Option<u32>,
    /// Linked program functions used for lane calls and nested reduction terms.
    pub functions: &'a [MirFunction],
    /// The recoverable constant-text sites of the kernel's fault record:
    /// `(slot, text)` in reflection order. A throw reports the first slot whose
    /// text equals the thrown text.
    pub recoverable: &'a [(u32, String)],
    /// The fault-record slot of each checked run-time site, in
    /// [`radix_mir::checked_sites`] order.
    pub checked_slots: &'a [u32],
}

/// Refuse cooperative GPU work that can fault after writing external storage.
///
/// A thread-level prefix guard may strand peers at a workgroup barrier. Until a
/// collective publication protocol exists, an older emitter must not run it either.
///
/// # Errors
/// Returns a named refusal for recoverable writing GPU stages.
pub fn refuse_recoverable_cooperative_gpu(
    kernel: &LaneKernel<'_>,
    target: &Target,
) -> Result<(), LowerError> {
    if recoverable_writing_gpu(kernel, target) {
        return Err(LowerError::NotYet {
            recipe: RECOVERABLE_COOPERATIVE_RECIPE,
        });
    }
    Ok(())
}

fn recoverable_writing_gpu(kernel: &LaneKernel<'_>, target: &Target) -> bool {
    matches!(
        target.kind,
        TargetKind::Metal | TargetKind::Nvptx | TargetKind::Amdgcn(_)
    ) && (!kernel.recoverable.is_empty()
        // Reflection can be empty when the fault-record allocation disagrees
        // with the body. Never let that mismatch authorize speculative stores.
        || kernel.function.blocks.iter().any(|block| {
            matches!(block.terminator.kind, radix_mir::MirTerminatorKind::ReturnError(_))
        }))
        && kernel.signature.resources().any(|resource| {
            resource.kind == MirKernelResourceKind::StorageBuffer
                && resource.access != radix_mir::MirKernelResourceAccess::Read
        })
}

/// Lower a lane kernel to a KIR program for `target`.
///
/// # Errors
///
/// [`LowerError::Unsupported`] naming the first form the lowering does not
/// take; [`LowerError::Signature`] when the resource ABI cannot be projected.
pub fn lower_lane_kernel(
    kernel: &LaneKernel<'_>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_lane_kernel_with_prelaunch(kernel, None, target, tier, determinism)
}

/// As [`lower_lane_kernel`], additionally seeding KIR range facts from the
/// kernel's extracted host prelaunch check.
pub fn lower_lane_kernel_with_prelaunch(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_lane_kernel_with_prelaunch_and_buffer_alignment(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        1,
    )
}

/// Lower with a caller-proven minimum byte alignment for every buffer binding.
/// The caller must ensure every bound address satisfies this alignment.
///
/// # Errors
/// Returns a lowering error as in [`lower_lane_kernel`].
pub fn lower_lane_kernel_with_prelaunch_and_buffer_alignment(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<Program, LowerError> {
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
    let program = lower_shaped(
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
    refuse_unsafe_speculative_prefix(&program, transactional)?;
    Ok(program)
}

fn refuse_unsafe_speculative_prefix(
    program: &Program,
    transactional: bool,
) -> Result<(), LowerError> {
    if transactional
        && (!matches!(program.stages[0].span, StageSpan::SplitLanes { .. })
            || program.stages[0]
                .kernel()
                .is_none_or(|body| body.prevents_speculative_prefix()))
    {
        return Err(LowerError::NotYet {
            recipe: RECOVERABLE_LANE_RECIPE,
        });
    }
    Ok(())
}

/// Lower a flat lane launch over an explicit whole-head product.
///
/// # Errors
/// Refuses empty axis metadata, cooperative bodies, or an unsupported resource/body form.
pub fn lower_lane_head_kernel(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
    axes: &[crate::kernel_plan::LaneGridAxis],
) -> Result<Program, LowerError> {
    if axes.is_empty() || kernel.nested_workgroup.is_some() {
        return Err(not_yet(
            "a whole-head lane launch without explicit axes or with a cooperative reduction",
        ));
    }
    lower_shaped(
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

/// Lower a whole-head grid with a partition lane window.
///
/// # Errors
/// Refuses invalid heads, recoverable writing GPU stages without global
/// publication, and programs unsupported by the target.
pub fn lower_spanned_lane_head_kernel(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
    axes: &[crate::kernel_plan::LaneGridAxis],
) -> Result<Program, LowerError> {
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
    lower_shaped(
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

/// Lower an authored `thread group` kernel: one workgroup per outer coordinate of
/// the domain tensor, at the grid reduce workgroup width, instead of one lane per
/// element. The body is workgroup-uniform and buffer stores are guarded to thread 0,
/// so the region must carry no lane site; a nested lane reduction is refused by name.
///
/// # Errors
///
/// [`LowerError::Unsupported`] naming the first form the lowering does not
/// take; [`LowerError::Signature`] when the resource ABI cannot be projected.
pub fn lower_group_lane_kernel(
    kernel: &LaneKernel<'_>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_group_lane_kernel_with_prelaunch(kernel, None, target, tier, determinism)
}

/// As [`lower_group_lane_kernel`], additionally seeding KIR range facts from
/// the kernel's extracted host prelaunch check.
pub fn lower_group_lane_kernel_with_prelaunch(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_group_lane_kernel_with_prelaunch_and_buffer_alignment(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        1,
    )
}

/// As [`lower_group_lane_kernel_with_prelaunch`], with a caller-proven minimum
/// buffer binding alignment. Every bound address must satisfy it.
///
/// # Errors
/// Returns a lowering error as in [`lower_group_lane_kernel_with_prelaunch`].
pub fn lower_group_lane_kernel_with_prelaunch_and_buffer_alignment(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<Program, LowerError> {
    lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        buffer_alignment,
        kernel.rank,
    )
}

/// Lower a group body over a nonempty prefix of the source axes. A strict-prefix
/// body is available on Cranelift (which runs its workgroup serially), Metal and
/// CUDA/PTX (which launch one workgroup per outer coordinate).
///
/// # Errors
/// Refuses invalid prefixes, unsupported targets and lane sites.
pub fn lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
    group_axes: u8,
) -> Result<Program, LowerError> {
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
    lower_shaped(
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

/// One workgroup per outer coordinate; Cranelift executes its workgroup serially.
fn cooperative_launch(target: &Target, width: u32, total: Size) -> Launch {
    let threads = if target.kind == TargetKind::Cranelift {
        1
    } else {
        u64::from(width)
    };
    Launch::linear(Size::lit(threads), total)
}

/// The name of the `Range` parameter of a lane kernel lowered for a spanned
/// launch: the window of lanes the launch runs (see [`lower_spanned_lane_kernel`]).
pub const LANE_WINDOW: &str = "lanes";

/// Lower a lane kernel to a KIR program for `target`, for a launch that spans
/// the partitions of a logical device.
///
/// The program takes the partition's lane window as the [`LANE_WINDOW`] `Range`
/// parameter: two `u32` words `[first, end)` (unsplit, `[0, u32::MAX)`). Each
/// invocation's lane is `first` plus its own grid position, and an invocation
/// whose lane is at or past `end` does nothing. When every store of the body is
/// a proven disjoint stripe of the lane ([`radix_kir::lane_stripes`]) the stage
/// states [`radix_kir::StageSpan::SplitLanes`] over the domain's lanes, each
/// owned write the stripe's bytes per lane, and the dispatcher splits the lanes
/// over the partitions. Otherwise (a store the proof does not cover) the stage
/// states that it runs on the first partition.
///
/// The unspanned program is lowered and validated first. A lane window adds
/// `u32` range facts that can eliminate otherwise-required binary64 conversions
/// or wide-integer-carrier requirements; it must not make a target accept a
/// kernel its ordinary launch refuses. This conservative admission check costs a
/// second lowering and validation per call.
///
/// # Errors
///
/// As [`lower_lane_kernel`], plus [`LowerError::Unsupported`] when the unspanned
/// program fails target validation (even if the windowed form would validate),
/// or [`LowerError::NotYet`] for recoverable writing GPU stages until their
/// partitions can publish a global prefix.
pub fn lower_spanned_lane_kernel(
    kernel: &LaneKernel<'_>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_spanned_lane_kernel_with_prelaunch(kernel, None, target, tier, determinism)
}

/// As [`lower_spanned_lane_kernel`], additionally seeding KIR range facts from the
/// kernel's extracted host prelaunch check.
pub fn lower_spanned_lane_kernel_with_prelaunch(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment(
        kernel,
        prelaunch,
        target,
        tier,
        determinism,
        1,
    )
}

/// As [`lower_spanned_lane_kernel_with_prelaunch`], with a caller-proven minimum
/// buffer binding alignment. Every bound address must satisfy it.
///
/// # Errors
/// Returns a lowering error as in [`lower_spanned_lane_kernel_with_prelaunch`].
pub fn lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    buffer_alignment: u32,
) -> Result<Program, LowerError> {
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
    lower_shaped(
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

/// Lower a reduction-tail body as one cooperative lane.
pub(crate) fn single_lane_stage(
    kernel: &LaneKernel<'_>,
    reduced: ReducedRead,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<(Kernel, Launch), LowerError> {
    let program = lower_shaped(
        kernel,
        None,
        target,
        tier,
        determinism,
        single::Shape::Single,
        false,
        Some(reduced),
        None,
        &[],
        1,
    )?;
    let stage = program
        .stages
        .first()
        .ok_or_else(|| internal("a single-lane lowering produced no stage"))?;
    let Some(kernel) = stage.kernel() else {
        return Err(internal("a routine stage cannot lower to a lane kernel"));
    };
    Ok((kernel.clone(), stage.launch.clone()))
}

/// Lower a kernel body to a program whose launch is `shape`: the lane grid over
/// the domain tensor, or the one lane of a single-lane kernel.
#[allow(
    clippy::too_many_arguments,
    reason = "shape, prelaunch, window and reduction options"
)]
fn lower_shaped(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&MirFunction>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    shape: single::Shape,
    windowed: bool,
    reduced_read: Option<ReducedRead>,
    group_axes: Option<u8>,
    head_axes: &[crate::kernel_plan::LaneGridAxis],
    buffer_alignment: u32,
) -> Result<Program, LowerError> {
    let group = group_axes.is_some();
    if matches!(shape, single::Shape::Cooperative { .. }) {
        refuse_recoverable_cooperative_gpu(kernel, target)?;
    }
    if matches!(shape, single::Shape::Grid) && !group && !windowed {
        refuse_recoverable_lane_gpu(kernel, target)?;
    }
    let types = kernel.context.types.as_table();
    if matches!(shape, single::Shape::Cooperative { .. }) {
        nested::preflight(kernel, group_axes)?;
    }
    let (mut bindings, mut params) = project(kernel, matches!(shape, single::Shape::Single))?;
    // Only the caller can establish a binding guarantee; byte-aligned callers
    // continue to make no stronger claim. Normalize arbitrary divisibility facts.
    let base_align = if buffer_alignment == 0 {
        1
    } else {
        1 << buffer_alignment.trailing_zeros().min(4)
    };
    for buffer in bindings.buffers.map.values_mut() {
        if let Some(record) = &mut buffer.record {
            record.base_align = base_align;
            if let Some(Param::Buffer { align, .. }) = params
                .iter_mut()
                .find(|param| matches!(param, Param::Buffer { name, .. } if name == &buffer.name))
            {
                *align = radix_kir::AlignFact::Bytes(base_align);
            }
        } else if base_align > 1
            && let Some(Param::Buffer {
                elem: radix_kir::types::ElemType::Value(radix_kir::Type::Scalar(scalar)),
                align,
                ..
            }) = params
                .iter_mut()
                .find(|param| matches!(param, Param::Buffer { name, .. } if name == &buffer.name))
        {
            let elem_bytes = scalar.size_bytes();
            if base_align > elem_bytes && base_align.is_multiple_of(elem_bytes) {
                *align = radix_kir::AlignFact::Bytes(base_align);
            }
        }
    }
    // A packed element wider than 32 bits assembles in 64-bit words, so it is
    // admitted only on a target whose kernel values carry 64-bit integers
    // (CPU/CLIF, Metal, CUDA/PTX and AMDGCN); a 32-bit-only target (WGSL)
    // refuses it by name, while every width up to 32 lowers the same way.
    for buffer in bindings.buffers.map.values() {
        if let Some(record) = &buffer.record {
            if !target.supports(Feature::Packed) {
                return Err(impossible(format!(
                    "a record-element tensor on target {} without packed byte loads",
                    target.id
                )));
            }
            if record.needs_float_from_bits() && !target.supports(Feature::FloatFromBits) {
                return Err(impossible(format!(
                    "a record-element tensor with 16-bit float fields on target {} without float-from-bits",
                    target.id
                )));
            }
            if record.needs_int64() && !target.supports(Feature::Int64) {
                return Err(impossible(format!(
                    "a record-element tensor with 64-bit integer fields on target {} without int64",
                    target.id
                )));
            }
        }
        if let Some(packed) = &buffer.packed
            && packed.bits > 32
            && !target.supports(Feature::Int64)
        {
            let marker = format!("{}{}", if packed.signed { 'i' } else { 'u' }, packed.bits);
            return Err(LowerError::Unsupported {
                form: format!(
                    "a bit-packed {marker} tensor element on the 32-bit-only target {}",
                    target.id
                ),
                class: RefusalClass::Impossible,
            });
        }
    }
    if !target.supports(Feature::Int64) {
        reject_unsupported_word_bit_body(kernel, target)?;
        if !params_mention_int64(&params) {
            reject_unsupported_int64_body(kernel, &bindings.params.lanes, target)?;
        }
    }
    bindings.launch.reduced_read = reduced_read;
    bindings.policy.float64 = target.supports(Feature::Float64);
    bindings.policy.shaped_compare = matches!(
        target.kind,
        TargetKind::Cranelift | TargetKind::Metal | TargetKind::Nvptx
    );
    // A kernel rounds at its declared width on every device (operator ruling
    // 2026-11-21), so an `f32` `exp` or `ln` takes the target's own `f32` form
    // whichever target prints it. `float64` keeps its single meaning.
    bindings.policy.narrow_f32_transcendentals = true;
    if let single::Shape::Cooperative { width } = shape {
        bindings.launch.mode = LaunchMode::Cooperative { width };
    }
    // Every axis of a run-time shaped domain, and on a GPU of every tensor. A
    // cooperative body folds its nested sources' extents, so on Cranelift too
    // every buffer's axes are bound.
    extents::bind_missing(
        kernel,
        &mut bindings,
        &mut params,
        !head_axes.is_empty()
            || target.kind != TargetKind::Cranelift
            || !tier.allows_unchecked_indexing()
            || matches!(shape, single::Shape::Cooperative { .. }),
        matches!(
            shape,
            single::Shape::Grid | single::Shape::Cooperative { .. }
        ),
        group_axes.is_some_and(|axes| axes < kernel.rank),
    )?;
    if target.kind != TargetKind::Cranelift || !tier.allows_unchecked_indexing() {
        let counts = element_counts(kernel, &bindings)?;
        bindings.policy.bounds =
            if tier.allows_unchecked_indexing() && target.kind != TargetKind::Cranelift {
                IndexBounds::Unchecked
            } else {
                IndexBounds::Checked(counts)
            };
    }
    let (launch, lanes) = match shape {
        single::Shape::Grid => {
            let total = if head_axes.is_empty() {
                domain_total(kernel, &bindings, kernel.rank)?
            } else {
                lane_head_size(kernel, &bindings, head_axes)?
            };
            let width = Size::lit(lane_workgroup_for_target(target));
            (
                Launch::linear(width.clone(), total.clone().div_ceil(width)),
                Some(total),
            )
        }
        single::Shape::Cooperative { width } => {
            // One workgroup per outer coordinate, so the group count is the outer-extent
            // product: the lane total for a nested plan, the group coordinate count for a
            // group region. The CPU
            // device has one thread per group: `GroupId.x` alone is the coordinate and
            // thread 0 is every thread.
            let total = if let Some(axes) = group_axes {
                domain_total(kernel, &bindings, axes)?
            } else {
                domain_total(kernel, &bindings, kernel.rank)?
            };
            bindings.launch.outer_count = Some(total.clone());
            (
                cooperative_launch(target, width, total.clone()),
                Some(total),
            )
        }
        single::Shape::Single => (single::launch(), None),
    };
    // A spanned grid binds the lane window and origins for the buffers a
    // partition addresses locally: every buffer it writes without reading and
    // every read-only buffer (a stated read window decides whether that read is
    // a local halo or a named gather). A read-write buffer stays whole.
    if windowed && matches!(shape, single::Shape::Grid) {
        bindings.launch.mode = LaunchMode::Windowed {
            window: LANE_WINDOW.to_owned(),
        };
        let buffers: Vec<String> = params
            .iter()
            .filter_map(|param| match param {
                Param::Buffer { name, access, .. }
                    if bindings.launch.write_only.contains(name)
                        || *access == radix_kir::Access::Read =>
                {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        let mut slots = vec![radix_kir::param::ConstantSlot::Window(
            LANE_WINDOW.to_owned(),
        )];
        for buffer in buffers {
            bindings.launch.slab_origins.insert(buffer.clone());
            slots.push(radix_kir::param::ConstantSlot::SlabOrigin { buffer });
        }
        params.push(Param::Constants {
            name: LANE_WINDOW.to_owned(),
            slots,
        });
    }
    let interner = kernel.context.interner.as_interner();
    let assumptions = assumptions::extract_kernel_assumptions(kernel, &bindings, prelaunch);
    let LoweredBody {
        block: body,
        private_arrays: private,
        scratch,
        mut facts,
        proven,
    } = body::lower_body(
        kernel,
        types,
        interner,
        &bindings,
        target.kind == TargetKind::Cranelift,
        group_axes.is_some_and(|axes| axes < kernel.rank),
        group_axes.filter(|_| group_axes.is_some_and(|axes| axes < kernel.rank)),
    )?;
    let body = proven_index::resolve_proven_indexes_with_assumptions(
        body,
        proven.placeholders,
        &params,
        Some(&launch),
        &assumptions,
    );
    let body = if matches!(shape, single::Shape::Cooperative { .. }) {
        nested::guard_nested(body, group)?
    } else {
        body
    };
    let body = proven_index::wrap_proven_index_definitions_with_assumptions(
        body,
        &proven.vars,
        &facts.temp_results,
        &params,
        Some(&launch),
        &assumptions,
    );
    // The launch's own facts simplify coordinates, redundant checks and dead
    // temporaries before a printer sees them (see `simplify`).
    let body = simplify::simplify_with_rounded_reads_and_assumptions(
        body,
        &params,
        Some(&launch),
        &facts.rounded_shadows,
        &assumptions,
    );
    let body = simplify::promote_single_assign_temps(body, &facts.temp_results);
    let mut body = proven_index::wrap_proven_index_definitions_with_assumptions(
        body,
        &proven.vars,
        &facts.temp_results,
        &params,
        Some(&launch),
        &assumptions,
    );
    let build = |domain: KernelDomain, body: radix_kir::Block, span: Option<StageSpan>| {
        let stage = Kernel {
            signature: params.clone(),
            domain,
            name: kernel.name.to_owned(),
            params: params.clone(),
            shared: Vec::new(),
            private: private.clone(),
            body,
            assumptions: assumptions.clone(),
        };
        let mut builder = ProgramBuilder::new(kernel.name, target, tier);
        builder.determinism(determinism);
        for spec in &scratch {
            builder.scratch(&spec.name, spec.elem.clone(), spec.len.clone(), spec.init);
        }
        builder.stage(stage, launch.clone());
        if let Some(span) = span {
            builder.span(span);
        }
        builder.build()
    };
    let zero_slab_origins = if let (Some(total_lanes), true) = (lanes.as_ref(), windowed) {
        let storage: Vec<&MirKernelResource> = kernel
            .signature
            .resources_by_binding()
            .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
            .collect();
        let private_read_buffers: std::collections::HashSet<String> = kernel
            .domain
            .and_then(|domain| storage.get(domain))
            .and_then(|resource| resource.source_local)
            .and_then(|domain| {
                radix_mir::abi::lane_read_maps(
                    kernel.function,
                    kernel.context,
                    kernel.signature,
                    domain,
                )
            })
            .map(|maps| {
                maps.into_iter()
                    .filter_map(|map| {
                        let resource = storage
                            .iter()
                            .find(|resource| resource.binding == map.binding)?;
                        let local = resource.source_local?;
                        bindings
                            .buffers
                            .map
                            .get(&(local, resource.source_field()))
                            .map(|b| b.name.clone())
                    })
                    .collect()
            })
            .unwrap_or_default();
        let probe = build(
            KernelDomain::Lane,
            body.clone(),
            Some(StageSpan::SplitLanes {
                range: LANE_WINDOW.to_owned(),
                lanes: total_lanes.clone(),
                owned: Vec::new(),
                reads: Vec::new(),
            }),
        );
        let reads = radix_kir::lane_read_windows(&probe.stages[0]);
        params
            .iter()
            .filter_map(|param| match param {
                Param::Buffer {
                    name,
                    access: radix_kir::Access::Read,
                    ..
                } if bindings.launch.slab_origins.contains(name)
                    && !private_read_buffers.contains(name) =>
                {
                    match reads.iter().find(
                        |r| matches!(&r.target, WriteTarget::Buffer(target) if target == name),
                    ) {
                        None => Some(name.clone()),
                        Some(window)
                            if window.relative.is_none()
                                && window
                                    .absolute
                                    .as_ref()
                                    .is_some_and(|(off, _)| off.literal() == Ok(Some(0))) =>
                        {
                            Some(name.clone())
                        }
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    // A proven unit-stride walk is read through vector loads on every target
    // whose printer takes them (see `vectorize`).
    let body = if target.kind == TargetKind::Wgsl {
        simplify::narrow_wgsl_place_indices(&mut body);
        body
    } else {
        facts.refresh_reads(&body, &params, &launch, &assumptions, &bindings);
        vectorize::vectorize_with_zero_slab_origins(body, &facts.reads, &params, &zero_slab_origins)
    };
    // The unroller's copies keep the address computations of the scalar loads
    // they replaced with lane extracts, and nothing reads them again; drop
    // the orphans before a printer sees them (see `after_unroll`).
    let mut body = simplify::after_unroll(body);
    // A target without binary64 reads an integer into an `f32` in one rounding
    // where that is the same value (see `exact_f32`).
    if !bindings.policy.float64 {
        exact_f32::exact_int_to_f32_with_assumptions(&mut body, &params, &assumptions);
    }
    // The one lane of a single-lane kernel owns every cell it stores, and a
    // spanned launch runs it whole on every partition.
    if matches!(shape, single::Shape::Single) {
        return Ok(build(
            KernelDomain::Cooperative,
            body,
            Some(StageSpan::Replicate),
        ));
    }
    if matches!(shape, single::Shape::Cooperative { .. }) {
        let domain = if target.kind == TargetKind::Nvptx {
            KernelDomain::CooperativeOuter
        } else {
            KernelDomain::Cooperative
        };
        let program = build(domain, body, None);
        if let Err(errors) = radix_kir::validate(&program, target)
            && let Some(refusal) = nested::barrier_uniformity_refusal(&errors)
        {
            return Err(refusal);
        }
        return Ok(program);
    }
    if let (Some(lanes), true) = (lanes, windowed) {
        let dense = || dense_lane_writes(kernel, &bindings);
        return Ok(spanned_grid(&build, body, lanes, target, &dense));
    }
    let program = build(KernelDomain::Lane, body.clone(), None);
    // A body the stripe proof does not cover is cooperative, whatever else the
    // target refuses it for: the refusal then names only that other reason
    // rather than an ownership failure the cooperative form does not have.
    let unproven = radix_kir::validate(&program, target).is_err_and(|errors| {
        errors
            .iter()
            .any(|error| matches!(error, radix_kir::ValidationError::StoreOwnership { .. }))
    });
    if unproven {
        Ok(build(KernelDomain::Cooperative, body, None))
    } else {
        Ok(program)
    }
}

/// The program of a lane grid lowered for a spanned launch: its stores decide
/// whether its lanes split over the partitions.
///
/// Each store the validator proves a disjoint stripe of the lane states a split
/// whose owned writes are those stripes. A body the proof does not cover (the
/// cells of a multi-axis domain, written by their coordinates) splits when the
/// MIR lane-write proof says every lane writes its own cell of each written
/// tensor ([`dense_lane_writes`]): the stage is then cooperative, and the
/// ownership is the lowering's statement. Any other body runs on the first
/// partition.
type LaneOwnership = (
    KernelDomain,
    Option<Vec<(WriteTarget, u64)>>,
    Vec<radix_kir::program::ReadWindow>,
);

fn spanned_grid(
    build: &dyn Fn(KernelDomain, radix_kir::Block, Option<StageSpan>) -> Program,
    body: radix_kir::Block,
    lanes: Size,
    target: &Target,
    dense: &dyn Fn() -> Option<Vec<(String, u64)>>,
) -> Program {
    let first = StageSpan::First {
        reason: SpanReason::WritesNotLaneLocal,
    };
    let split = |owned: Vec<OwnedWrite>, reads: Vec<radix_kir::program::ReadWindow>| {
        StageSpan::SplitLanes {
            range: LANE_WINDOW.to_owned(),
            lanes: lanes.clone(),
            owned,
            reads,
        }
    };
    let probe = build(
        KernelDomain::Lane,
        body.clone(),
        Some(split(Vec::new(), Vec::new())),
    );
    let reads = radix_kir::lane_read_windows(&probe.stages[0]);
    let elem_bytes = |target: &WriteTarget| -> Option<u64> {
        match target {
            WriteTarget::Buffer(name) => probe.stages[0].params().iter().find_map(|p| match p {
                Param::Buffer {
                    name: n,
                    elem: ElemType::Value(ty),
                    ..
                } if n == name => Some(u64::from(ty.size_bytes())),
                _ => None,
            }),
            WriteTarget::Scratch(_) => None,
        }
    };
    // What each lane owns of each written buffer, in bytes, the domain the
    // proof makes the stage, and the read windows it may state. A lane stripe
    // states the windows its lane-relative loads derive; a cooperative split
    // owns the cells its lanes write by the MIR proof, and states the windows
    // its coordinate loads derive ([`radix_kir::grid_read_windows`]). A buffer
    // with no proven window is read whole, which the audit reports.
    let (domain, per_lane, reads): LaneOwnership = match radix_kir::lane_stripes(&probe.stages[0]) {
        Ok(stripes) => (
            KernelDomain::Lane,
            stripes
                .into_iter()
                .map(|(target, stride)| {
                    Some((target.clone(), stride.checked_mul(elem_bytes(&target)?)?))
                })
                .collect(),
            reads,
        ),
        Err(_) => {
            let per_lane = dense().map(|list| {
                list.into_iter()
                    .map(|(name, bytes)| (WriteTarget::Buffer(name), bytes))
                    .collect()
            });
            // The grid proof reads the cooperative stage: its lane is the
            // grid position plus the window, as for a stripe.
            let reads = per_lane.as_ref().map(|_| {
                let probe = build(
                    KernelDomain::Cooperative,
                    body.clone(),
                    Some(split(Vec::new(), Vec::new())),
                );
                radix_kir::lane_read_windows(&probe.stages[0])
            });
            (
                KernelDomain::Cooperative,
                per_lane,
                reads.unwrap_or_default(),
            )
        }
    };
    let Some(per_lane) = per_lane else {
        return build(domain, body, Some(first));
    };
    let owned: Vec<OwnedWrite> = per_lane
        .into_iter()
        .map(|(target, bytes)| OwnedWrite {
            target,
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(bytes),
            total_bytes: lanes.clone().times(Size::lit(bytes)),
        })
        .collect();
    let stated = reads.clone();
    let candidate = build(domain, body.clone(), Some(split(owned.clone(), reads)));
    if radix_kir::validate(&candidate, target).is_ok() {
        return candidate;
    }
    // A split whose windows validation refuses keeps its proven writes and
    // reads whole buffers; only a split the validator refuses outright runs
    // on the first partition.
    if !stated.is_empty() {
        let whole = build(domain, body.clone(), Some(split(owned, Vec::new())));
        if radix_kir::validate(&whole, target).is_ok() {
            return whole;
        }
    }
    build(domain, body, Some(first))
}

/// The bytes each lane writes of each tensor a lane grid writes, by buffer, when
/// the MIR lane-write proof says lane `l` writes exactly cell `l` of every one
/// (the domain's own coordinates, no fixed prefix) and each written tensor has
/// the domain's own shape by its type (the same size parameters or literals on
/// every axis), so the cell is the same cell at every call. `None` when any
/// write is not that.
fn dense_lane_writes(kernel: &LaneKernel<'_>, bindings: &Bindings) -> Option<Vec<(String, u64)>> {
    let types = kernel.context.types.as_table();
    let storage: Vec<&MirKernelResource> = kernel
        .signature
        .resources_by_binding()
        .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
        .collect();
    let domain = storage.get(kernel.domain?)?.source_local?;
    let maps =
        radix_mir::abi::lane_write_maps(kernel.function, kernel.context, kernel.signature, domain)?;
    if maps.is_empty() || maps.iter().any(|map| !map.prefix.is_empty()) {
        return None;
    }
    let ty_of = |local: radix_mir::MirLocalId, field: Option<radix_lexer::Symbol>| {
        radix_mir::class_param::resource_tensor_type(
            Some(local),
            field,
            kernel.function,
            kernel.context,
        )
    };
    let domain_field = storage.get(kernel.domain?)?.source_field();
    let domain_ty = ty_of(domain, domain_field)?;
    let mut out = Vec::new();
    for resource in storage
        .iter()
        .filter(|resource| resource.access != MirKernelResourceAccess::Read)
    {
        let local = resource.source_local?;
        let field = resource.source_field();
        if !maps.iter().any(|map| map.binding == resource.binding)
            || !same_axes(types, domain_ty, ty_of(local, field)?)
        {
            return None;
        }
        let buffer = bindings.buffers.map.get(&(local, field))?;
        let bytes = u64::from(buffer.cell.scalar.size_bytes())
            .checked_mul(u64::from(buffer.lanes.unwrap_or(1)))?;
        out.push((buffer.name.clone(), bytes));
    }
    (!out.is_empty()).then_some(out)
}

/// Whether tensor types `a` and `b` have the same literal, size-parameter or
/// parameter-axis extent on every axis: the same shape at every call.
fn same_axes(types: &radix_types::TypeTable, a: radix_mir::MirType, b: radix_mir::MirType) -> bool {
    let axes = |ty: radix_mir::MirType| -> Option<Vec<radix_types::IndexExpr>> {
        let Type::Tensor(_, shape) = types.get(types::resolve(types, ty)) else {
            return None;
        };
        let dims: Vec<radix_types::IndexId> = match types.get_index(*shape) {
            radix_types::IndexExpr::Tuple(dims) => dims.clone(),
            _ => vec![*shape],
        };
        dims.into_iter()
            .map(|dim| match types.get_index(dim) {
                axis @ (radix_types::IndexExpr::Literal(_)
                | radix_types::IndexExpr::Param(_)
                | radix_types::IndexExpr::Runtime(_)) => Some(axis.clone()),
                _ => None,
            })
            .collect()
    };
    match (axes(a), axes(b)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Project the kernel's resources, in binding order, into KIR parameters and
/// the names the body reads them by. `single` is whether the launch is the
/// one lane of a single-lane kernel, the one launch whose body may store a
/// returned value.
fn project(kernel: &LaneKernel<'_>, single: bool) -> Result<(Bindings, Vec<Param>), LowerError> {
    let types = kernel.context.types.as_table();
    let function = kernel.function;
    let mut bindings = Bindings::for_lane();
    for input in &kernel.signature.builtin_inputs {
        bindings.params.lanes.insert(input.local, input.builtin);
    }
    let params = crate::signature::project_some(kernel.signature, |resource| {
        project_resource(kernel, resource, &mut bindings, single)
    })?;
    for param in &function.params {
        let known = bindings
            .buffers
            .map
            .keys()
            .any(|(local, _)| *local == param.local)
            || bindings.params.scalars.contains_key(&param.local)
            || bindings.params.vectors.contains_key(&param.local)
            || bindings.params.records.contains_key(&param.local)
            || bindings.params.lanes.contains_key(&param.local)
            || radix_mir::class_param::struct_def_of_type(param.ty, kernel.context).is_some();
        if !known {
            return Err(internal(format!(
                "a kernel parameter with no resource (type {:?})",
                types.get(param.ty.semantic_id())
            )));
        }
    }
    Ok((bindings, params))
}

fn project_resource(
    kernel: &LaneKernel<'_>,
    resource: &MirKernelResource,
    bindings: &mut Bindings,
    single: bool,
) -> Result<Vec<Param>, LowerError> {
    let types = kernel.context.types.as_table();
    match resource.kind {
        // The element count only fed the old emitter's own bounds checks; a KIR
        // printer checks against the buffer it binds.
        MirKernelResourceKind::TensorElementCount { .. } => Ok(Vec::new()),
        // A count-one kernel's whole-dispatch guard: the launch is the
        // domain's own extents, so no count is read.
        MirKernelResourceKind::RuntimeExtent => Ok(Vec::new()),
        // The fault record is the host's: a recoverable site is reported as the
        // fault's code (the slot), never through a KIR parameter.
        MirKernelResourceKind::FaultRecord { .. } => Ok(Vec::new()),
        // A whole-grid reduction's partials scratch is the fold's own: the fold
        // allocates it and the tail stage reads the reduced cell from it, so the
        // signature's scratch resource adds no lane parameter.
        MirKernelResourceKind::PartialsScratch { .. } => Ok(Vec::new()),
        MirKernelResourceKind::StorageBuffer if resource.source_local.is_none() => {
            // A value-returning kernel's output buffer has no source parameter
            // (it is the return's own binding). Only the one-lane launch stores
            // a returned value, into its one cell; every other launch keeps the
            // refusal, and so does a multi-cell or vector output.
            if !single || resource.role != MirKernelResourceRole::Output {
                return Err(internal("a storage buffer with no source parameter"));
            }
            if resource.element_count != 1 || vector_shape(types, resource.element_ty).is_some() {
                return Err(impossible(
                    "a returned output buffer that is not one scalar cell",
                ));
            }
            if bindings.return_target.is_some() {
                return Err(impossible(
                    "a kernel with more than one returned output buffer",
                ));
            }
            let name = param_name(resource.binding);
            let cell = cell(types, resource.element_ty)?;
            // A write-declared output the body also reads is read-write, as for
            // a parameter buffer.
            let access = match resource.access {
                MirKernelResourceAccess::Read => Access::Read,
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite => {
                    Access::ReadWrite
                }
            };
            bindings.return_target = Some(Buffer {
                name: name.clone(),
                cell,
                lanes: None,
                packed: None,
                record: None,
            });
            Ok(vec![Param::buffer(
                &name,
                ElemType::Value(KirType::Scalar(cell.scalar)),
                access,
            )])
        }
        MirKernelResourceKind::StorageBuffer => {
            let local = resource
                .source_local
                .ok_or_else(|| internal("a storage buffer with no source parameter"))?;
            let source_field = resource.source_field();
            let ty = radix_mir::class_param::resource_tensor_type(
                Some(local),
                source_field,
                kernel.function,
                kernel.context,
            )
            .ok_or_else(|| internal("a resource whose source is not a parameter"))?;
            let name = param_name(resource.binding);
            // A read-only bit-packed `tensor<uK|iK>` parameter is the layout's
            // `u32` word buffer, decoded per read (see `body::packed`). It is
            // admitted here for every element width a 64-bit-capable target
            // carries; the wider-than-32-bit elements need such a target, a
            // check `lower_shaped` states once the projection is complete.
            if let Some(packed) = packed_tensor(kernel.context, ty)? {
                if resource.access != MirKernelResourceAccess::Read {
                    return Err(impossible(
                        "a mut bit-packed tensor<uK|iK> parameter (packed storage is read-only)",
                    ));
                }
                bindings.buffers.map.insert(
                    (local, source_field),
                    Buffer {
                        name: name.clone(),
                        // The word buffer's cell: every read decodes through
                        // it, and a store into it is refused by name.
                        cell: Cell {
                            scalar: radix_kir::ScalarType::U32,
                            policy: radix_kir::ir::StorePolicy::Plain,
                            carrier: packed.carrier,
                            range: None,
                        },
                        lanes: None,
                        packed: Some(packed),
                        record: None,
                    },
                );
                return Ok(vec![Param::buffer(
                    &name,
                    ElemType::Value(KirType::Scalar(radix_kir::ScalarType::U32)),
                    Access::Read,
                )]);
            }
            if let Some(element) = tensor_element(kernel.context, ty) {
                if let Some(record) = record_tensor(kernel.context, element)? {
                    if resource.access != MirKernelResourceAccess::Read {
                        return Err(impossible(
                            "a mut record-element tensor parameter (record storage is read-only here)",
                        ));
                    }
                    bindings.buffers.map.insert(
                        (local, source_field),
                        Buffer {
                            name: name.clone(),
                            cell: Cell {
                                scalar: radix_kir::ScalarType::U8,
                                policy: radix_kir::ir::StorePolicy::Plain,
                                carrier: Carrier::Int,
                                range: None,
                            },
                            lanes: None,
                            packed: None,
                            record: Some(record),
                        },
                    );
                    return Ok(vec![Param::buffer(
                        &name,
                        ElemType::Packed(radix_kir::types::Packed { bits: 8, block: 1 }),
                        Access::Read,
                    )]);
                }
                // A vector element is `width` consecutive cells of its lane
                // type: the buffer is the lane buffer.
                let (cell, lanes) = match vector_shape(types, element) {
                    Some(shape) => (vector_cell(types, shape)?, Some(shape.width)),
                    None => (cell(types, element)?, None),
                };
                // A write-declared buffer the body also loads from is read-write.
                let access = match resource.access {
                    MirKernelResourceAccess::Read => Access::Read,
                    MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite => {
                        Access::ReadWrite
                    }
                };
                if resource.access == MirKernelResourceAccess::Write {
                    bindings.launch.write_only.insert(name.clone());
                }
                bindings.buffers.map.insert(
                    (local, source_field),
                    Buffer {
                        name: name.clone(),
                        cell,
                        lanes,
                        packed: None,
                        record: None,
                    },
                );
                Ok(vec![Param::buffer(
                    &name,
                    ElemType::Value(KirType::Scalar(cell.scalar)),
                    access,
                )])
            } else {
                if let Some(shape) = vector_shape(types, ty) {
                    if resource.access != MirKernelResourceAccess::Read {
                        return Err(not_yet("a writable by-value vector parameter"));
                    }
                    let cell = vector_cell(types, shape)?;
                    let lanes = (0..shape.width)
                        .map(|lane| {
                            (
                                radix_kir::Expr::Load {
                                    from: radix_kir::Place::Buffer {
                                        param: name.clone(),
                                        index: Box::new(radix_kir::Expr::u32(u32::from(lane))),
                                    },
                                    width: radix_kir::types::AccessWidth::W1,
                                    align: radix_kir::param::AlignFact::Element,
                                },
                                cell.scalar,
                            )
                        })
                        .collect();
                    bindings.params.vectors.insert(local, lanes);
                    return Ok(vec![Param::buffer(
                        &name,
                        ElemType::Value(KirType::Scalar(cell.scalar)),
                        Access::Read,
                    )]);
                }
                let carrier = carrier(types, ty)?;
                let cell = cell(types, ty)?;
                bindings.params.scalars.insert(
                    local,
                    ScalarParam {
                        name: name.clone(),
                        carrier,
                        scalar: cell.scalar,
                    },
                );
                Ok(vec![Param::Scalar {
                    name,
                    ty: KirType::Scalar(cell.scalar),
                }])
            }
        }
        MirKernelResourceKind::TensorAxisExtent {
            tensor_binding,
            axis,
        } => {
            // target: KIR tensor axes are a u8
            let axis = u8::try_from(axis).map_err(|_| impossible("a tensor axis above 255"))?;
            let buffer = param_name(tensor_binding);
            bindings.buffers.extents.insert((buffer.clone(), axis));
            Ok(vec![Param::extent(&buffer, axis)])
        }
        // A record parameter is passed as one packed scalar, read by field.
        MirKernelResourceKind::StructParam { .. } => project_record(kernel, resource, bindings),
        other => Err(not_yet(format!("the resource kind {}", other.spelling()))),
    }
}

/// A record (genus) parameter as one scalar parameter of the record's packed
/// layout: one argument on every target, however many fields it has. The body
/// reads a field with [`radix_kir::Expr::FieldOf`].
fn project_record(
    kernel: &LaneKernel<'_>,
    resource: &MirKernelResource,
    bindings: &mut Bindings,
) -> Result<Vec<Param>, LowerError> {
    let local = resource
        .source_local
        .ok_or_else(|| internal("a record parameter with no source parameter"))?;
    let (param, record) = record_param(kernel.context, resource)?;
    bindings.params.records.insert(local, record);
    Ok(vec![param])
}

/// The KIR parameter of the record (genus) parameter `resource` and what the
/// body reads it by. A field is a scalar of the packed layout; a vector, array
/// or decimal field is refused by name. A nested nominal class field is
/// flattened into the packed parameter: the KIR record the parameter binds
/// carries one field per scalar or vector leaf, named by its dot-joined field
/// path and placed at the leaf's absolute offset from the resolver's layout,
/// so every target reads a leaf with one `Expr::FieldOf` at its byte offset.
/// The nested KIR record translation in `crate::records` is walked in
/// lockstep with the resolved layout to name the leaves.
///
/// # Errors
/// [`LowerError::Unsupported`] for a record the lowering does not take.
pub(crate) fn record_param(
    context: &MirValidationContext<'_>,
    resource: &MirKernelResource,
) -> Result<(Param, RecordParam), LowerError> {
    let name = param_name(resource.binding);
    let uniform_fields = resource.uniform_fields();
    let record = crate::records::record_for_genus_fields(
        &name,
        resource.element_ty,
        uniform_fields,
        context,
    )?;
    if radix_mir::class_param::applied_class_of_type(resource.element_ty, context).is_none() {
        return Err(internal("a record parameter that is not a record"));
    }
    let layout = match uniform_fields {
        Some(selected) => {
            radix_mir::resolve_struct_uniform_layout(resource.element_ty, context, selected)
        }
        None => radix_mir::resolve_struct_layout(resource.element_ty, context),
    }
    .map_err(|refusal| not_yet(format!("a record parameter: {refusal}")))?;
    let mut leaves = Vec::with_capacity(layout.fields.len());
    let mut flat = Vec::with_capacity(layout.fields.len());
    record_param_leaves(
        context,
        resource.element_ty,
        &layout,
        &record,
        0,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut leaves,
        &mut flat,
    )?;
    let flat_record = radix_kir::Record {
        name: name.clone(),
        size: layout.size,
        align: layout.align,
        fields: flat,
    };
    if !flat_record.is_consistent() {
        return Err(internal(
            "a record parameter whose flattened layout is not a consistent KIR record",
        ));
    }
    let param = Param::Scalar {
        name: name.clone(),
        ty: KirType::Record(flat_record),
    };
    Ok((
        param,
        RecordParam {
            name,
            fields: leaves,
        },
    ))
}

/// Flatten one level of a resolved record layout and its nested KIR record
/// into packed-parameter leaves. A scalar or vector field becomes one leaf
/// whose KIR field name is the dot-joined field path and whose offset is
/// `base` (the field's absolute offset in the packed bytes) plus the field's
/// own offset; a nested nominal class field recurses through its resolved
/// child layout with the nested record's absolute offset as the next base,
/// while a structural record field (no class identity to walk by symbol) is
/// refused by name.
fn record_param_leaves(
    context: &MirValidationContext<'_>,
    record_ty: radix_mir::MirType,
    layout: &radix_mir::MirStructLayout,
    kir: &radix_kir::Record,
    base: u32,
    path: &mut Vec<radix_lexer::Symbol>,
    names: &mut Vec<String>,
    leaves: &mut Vec<RecordField>,
    flat: &mut Vec<radix_kir::types::Field>,
) -> Result<(), LowerError> {
    let types = context.types.as_table();
    let applied = radix_mir::class_param::applied_class_of_type(record_ty, context)
        .ok_or_else(|| internal("a record parameter that is not a record"))?;
    for (field, kir_field) in layout.fields.iter().zip(&kir.fields) {
        let ty = radix_mir::class_param::applied_class_field_type(applied, field.name, context)
            .ok_or_else(|| internal("a record field the record does not declare"))?;
        path.push(field.name);
        names.push(kir_field.name.clone());
        match &kir_field.ty {
            KirType::Scalar(kir_scalar) => {
                let carrier = carrier(types, ty)?;
                let cell = cell(types, ty)?;
                if cell.scalar != *kir_scalar {
                    return Err(internal(
                        "a record field whose cell is not the scalar of its packed bytes",
                    ));
                }
                flat.push(radix_kir::types::Field {
                    name: names.join("."),
                    offset: base + field.offset,
                    ty: kir_field.ty.clone(),
                });
                leaves.push(RecordField {
                    path: path.clone(),
                    ty,
                    field: names.join("."),
                    kind: RecordFieldKind::Scalar {
                        carrier,
                        scalar: *kir_scalar,
                    },
                });
            }
            KirType::Vector {
                elem: kir_elem,
                width: kir_width,
            } => {
                let Some(shape) = vector_shape(types, ty) else {
                    return Err(internal(
                        "a record field whose MIR type is not a register vector",
                    ));
                };
                if u32::from(shape.width) != kir_width.lanes() {
                    return Err(internal(
                        "a record vector field whose MIR and KIR lane counts differ",
                    ));
                }
                let elem_carrier = carrier(types, shape.element)?;
                let elem_cell = cell(types, shape.element)?;
                if elem_cell.scalar != *kir_elem {
                    return Err(internal(
                        "a record vector field whose lane cell is not the scalar of its packed bytes",
                    ));
                }
                flat.push(radix_kir::types::Field {
                    name: names.join("."),
                    offset: base + field.offset,
                    ty: kir_field.ty.clone(),
                });
                leaves.push(RecordField {
                    path: path.clone(),
                    ty,
                    field: names.join("."),
                    kind: RecordFieldKind::Vector {
                        width: shape.width,
                        elem_ty: shape.element,
                        elem_carrier,
                        elem_scalar: *kir_elem,
                    },
                });
            }
            KirType::Record(nested) => {
                field
                    .nested_def
                    .ok_or_else(|| not_yet("a structural record field of a record parameter"))?;
                let nested_layout = field
                    .nested_layout
                    .as_deref()
                    .ok_or_else(|| internal("a nested record field with no resolved layout"))?;
                record_param_leaves(
                    context,
                    ty,
                    nested_layout,
                    nested,
                    base + field.offset,
                    path,
                    names,
                    leaves,
                    flat,
                )?;
            }
            _ => {
                return Err(not_yet("a nested aggregate field of a record parameter"));
            }
        }
        path.pop();
        names.pop();
    }
    Ok(())
}

/// Whether a KIR parameter list already declares a 64-bit integer buffer or
/// scalar type, which `radix_kir::capability` refuses directly via
/// [`Feature::Int64`].
pub(super) fn params_mention_int64(params: &[Param]) -> bool {
    fn type_has_int64(ty: &radix_kir::Type) -> bool {
        match ty {
            radix_kir::Type::Scalar(scalar) => matches!(
                scalar,
                radix_kir::ScalarType::I64
                    | radix_kir::ScalarType::U64
                    | radix_kir::ScalarType::B64
            ),
            radix_kir::Type::Vector { elem, .. } => matches!(
                elem,
                radix_kir::ScalarType::I64
                    | radix_kir::ScalarType::U64
                    | radix_kir::ScalarType::B64
            ),
            radix_kir::Type::Record(record) => {
                record.fields.iter().any(|field| type_has_int64(&field.ty))
            }
            radix_kir::Type::Decimal128 => false,
        }
    }
    params.iter().any(|param| match param {
        Param::Buffer {
            elem: ElemType::Value(ty),
            ..
        }
        | Param::Scalar { ty, .. } => type_has_int64(ty),
        _ => false,
    })
}

fn explicit_int64_type(
    types: &radix_types::TypeTable,
    ty: radix_types::TypeId,
    allow_carried_i64: bool,
) -> Option<&'static str> {
    use radix_types::{NumericWidth, Primitive, Type};
    let id = types::resolve_id(types, ty);
    match types.get(id) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64) if !allow_carried_i64 => Some("i64"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => Some("u64"),
        Type::ModularWord(NumericWidth::I64) => Some("wrapping<i64>"),
        Type::ModularWord(NumericWidth::U64) => Some("wrapping<u64>"),
        Type::SaturatingWord(NumericWidth::I64) => Some("saturating<i64>"),
        Type::SaturatingWord(NumericWidth::U64) => Some("saturating<u64>"),
        Type::RangedInt {
            width: NumericWidth::I64,
            lo,
            hi,
            ..
        } if *lo < i128::from(i32::MIN) || *hi > i128::from(u32::MAX) => Some("i64"),
        Type::RangedInt {
            width: NumericWidth::U64,
            hi,
            ..
        } if *hi > i128::from(u32::MAX) => Some("u64"),
        Type::SizedNumeric(Primitive::Int, width)
            if radix_mir::non_native_int_width(*width).is_some_and(|(bits, _)| bits > 32) =>
        {
            Some("int64")
        }
        Type::Bits(width) if width.bits() > 32 => Some("b64"),
        Type::Vector(elem, _) | Type::Tensor(elem, _) => {
            explicit_int64_type(types, *elem, allow_carried_i64)
        }
        _ => None,
    }
}

/// Refuse any single-word bit operation wider than 32 bits on targets without
/// [`Feature::Int64`] with an error naming the method, target, and width.
fn reject_unsupported_word_bit_body(
    kernel: &LaneKernel<'_>,
    target: &Target,
) -> Result<(), LowerError> {
    let types = kernel.context.types.as_table();
    let mut visited = std::collections::HashSet::new();
    let mut queue = vec![kernel.function];
    while let Some(function) = queue.pop() {
        if !visited.insert(function.id) {
            continue;
        }
        for block in &function.blocks {
            for stmt in &block.statements {
                match &stmt.kind {
                    radix_mir::MirStatementKind::RuntimeCall { call, .. } => {
                        if let radix_mir::MirIntrinsic::WordBit(op) = &call.intrinsic
                            && let Some((width, _)) =
                                body::word_bit::word_bit_shape(types, call.return_ty)
                            && width > 32
                        {
                            return Err(LowerError::WordBitTargetUnsupported {
                                method: op.name(),
                                target: target.id.to_string(),
                                width,
                            });
                        }
                    }
                    radix_mir::MirStatementKind::Call {
                        callee: radix_mir::MirCallee::Function(id),
                        ..
                    } => {
                        if let Some(callee) = kernel.functions.iter().find(|f| f.id == *id) {
                            queue.push(callee);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// Refuse explicit 64-bit integer locals, policy words, and conversions inside
/// a 32-bit-parameter kernel on a target without [`Feature::Int64`].
///
/// Lane lowering widens narrow integers onto its internal `i64` carrier, and
/// `carriers::carry_flagged_intermediates` may tag narrow-integer intermediates
/// as `i64` temps; this gate checks only explicit 64-bit user locals, policy/
/// unsigned 64-bit temps, and explicit 64-bit conversion targets so valid
/// 32-bit lane kernels and index arithmetic stay admitted.
pub(super) fn reject_unsupported_int64_body(
    kernel: &LaneKernel<'_>,
    lane_locals: &HashMap<radix_mir::MirLocalId, radix_mir::MirKernelBuiltin>,
    target: &Target,
) -> Result<(), LowerError> {
    let types = kernel.context.types.as_table();
    let mut visited = std::collections::HashSet::new();
    let mut queue = vec![kernel.function];
    while let Some(function) = queue.pop() {
        if !visited.insert(function.id) {
            continue;
        }
        let is_entry = function.id == kernel.function.id;
        if !is_entry {
            for param in &function.params {
                if let Some(name) = explicit_int64_type(types, param.ty.semantic_id(), false) {
                    return Err(impossible(format!(
                        "64-bit integer type `{name}` on target {} without int64",
                        target.id
                    )));
                }
            }
            if let Some(name) = explicit_int64_type(types, function.return_ty.semantic_id(), false)
            {
                return Err(impossible(format!(
                    "64-bit integer type `{name}` on target {} without int64",
                    target.id
                )));
            }
        }
        for local in &function.locals {
            if is_entry && lane_locals.contains_key(&local.id) {
                continue;
            }
            if let Some(name) = explicit_int64_type(types, local.ty.semantic_id(), false) {
                return Err(impossible(format!(
                    "64-bit integer type `{name}` on target {} without int64",
                    target.id
                )));
            }
        }
        for temp in &function.temps {
            if let Some(name) = explicit_int64_type(types, temp.ty.semantic_id(), true) {
                return Err(impossible(format!(
                    "64-bit integer type `{name}` on target {} without int64",
                    target.id
                )));
            }
        }
        for block in &function.blocks {
            for stmt in &block.statements {
                match &stmt.kind {
                    radix_mir::MirStatementKind::RuntimeCall { call, .. } => {
                        if let radix_mir::MirIntrinsic::Convert(conv) = &call.intrinsic
                            && let Some(name) =
                                explicit_int64_type(types, conv.target_ty.semantic_id(), false)
                        {
                            return Err(impossible(format!(
                                "64-bit integer type `{name}` on target {} without int64",
                                target.id
                            )));
                        }
                    }
                    radix_mir::MirStatementKind::Call {
                        callee: radix_mir::MirCallee::Function(id),
                        ..
                    } => {
                        if let Some(callee) = kernel.functions.iter().find(|f| f.id == *id) {
                            queue.push(callee);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// The element count of every tensor parameter, as an `i64` expression: the
/// declared literal, or the product of the buffer's extents when its shape is
/// a run-time one. A GPU kernel checks unproven indices against it.
fn element_counts(
    kernel: &LaneKernel<'_>,
    bindings: &Bindings,
) -> Result<HashMap<String, radix_kir::Expr>, LowerError> {
    let mut counts = HashMap::new();
    for resource in kernel
        .signature
        .resources_by_binding()
        .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
    {
        let name = param_name(resource.binding);
        if !bindings
            .buffers
            .map
            .values()
            .any(|buffer| buffer.name == name)
        {
            continue;
        }
        let count = if resource.element_count != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
            let value = i64::try_from(resource.element_count)
                // target: element counts are an i64 in KIR
                .map_err(|_| impossible("an element count above 2^63 - 1"))?;
            radix_kir::Expr::Const(radix_kir::ir::Constant::Int {
                ty: radix_kir::ScalarType::I64,
                value: i128::from(value),
            })
        } else {
            let mut axes: Vec<u8> = bindings
                .buffers
                .extents
                .iter()
                .filter(|(buffer, _)| *buffer == name)
                .map(|(_, axis)| *axis)
                .collect();
            axes.sort_unstable();
            if axes.is_empty()
                || axes
                    .iter()
                    .enumerate()
                    .any(|(i, axis)| usize::from(*axis) != i)
            {
                return Err(internal(
                    "a run-time shaped tensor whose extents are not all bound",
                ));
            }
            axes.into_iter()
                .map(|axis| radix_kir::Expr::Convert {
                    to: radix_kir::ScalarType::I64,
                    value: Box::new(radix_kir::Expr::ExtentOf {
                        buffer: name.clone(),
                        axis,
                    }),
                    policy: radix_kir::ir::StorePolicy::Plain,
                    rounding: radix_kir::ir::Rounding::NearestEven,
                })
                .reduce(radix_kir::build::expr::mul)
                .ok_or_else(|| internal("a tensor of rank zero"))?
        };
        counts.insert(name, count);
    }
    Ok(counts)
}

fn lane_head_size(
    kernel: &LaneKernel<'_>,
    bindings: &Bindings,
    axes: &[crate::kernel_plan::LaneGridAxis],
) -> Result<Size, LowerError> {
    use crate::kernel_plan::LaneGridAxis;
    let resources: Vec<_> = kernel
        .signature
        .resources_by_binding()
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
        .collect();
    let total = axes.iter().try_fold(Size::lit(1), |total, axis| {
        let extent = match *axis {
            LaneGridAxis::Literal(n) => Size::lit(u64::from(n)),
            LaneGridAxis::Tensor {
                resource,
                axis,
                inclusive,
            } => {
                let binding = resources
                    .get(resource)
                    .ok_or_else(|| internal("missing lane-head resource"))?
                    .binding;
                let buffer = param_name(binding);
                if !bindings.buffers.extents.contains(&(buffer.clone(), axis)) {
                    return Err(internal("unbound lane-head tensor extent"));
                }
                let extent = Size::extent(&buffer, axis);
                if inclusive {
                    extent.plus(Size::lit(1))
                } else {
                    extent
                }
            }
        };
        Ok(total.times(extent))
    })?;
    if axes
        .iter()
        .any(|axis| matches!(axis, LaneGridAxis::Literal(0)))
    {
        return Ok(Size::lit(0));
    }
    match total.literal() {
        Ok(Some(count)) if count > u64::from(u32::MAX) => {
            Err(not_yet("a lane head exceeding the u32 invocation domain"))
        }
        Err(_) => Err(not_yet("an overflowing lane head")),
        _ => Ok(total),
    }
}

/// The product of the domain tensor's first `axes` extents: the outer coordinates a
/// cooperative group launch assigns one workgroup each. `axes == rank` is the element
/// count itself.
fn domain_total(
    kernel: &LaneKernel<'_>,
    bindings: &Bindings,
    axes: u8,
) -> Result<Size, LowerError> {
    let storage: Vec<&MirKernelResource> = kernel
        .signature
        .resources_by_binding()
        .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
        .collect();
    let domain = storage
        .get(
            kernel
                .domain
                .ok_or_else(|| not_yet("a source-free lane without explicit head axes"))?,
        )
        .ok_or_else(|| internal("a domain resource the signature lacks"))?;
    let buffer = param_name(domain.binding);
    let axes: Vec<u8> = (0..axes).collect();
    let all_bound = !axes.is_empty()
        && axes
            .iter()
            .all(|axis| bindings.buffers.extents.contains(&(buffer.clone(), *axis)));
    if all_bound {
        axes.iter()
            .map(|axis| Size::extent(&buffer, *axis))
            .reduce(Size::times)
            .ok_or_else(|| internal("a domain of rank zero"))
    } else if axes.len() == usize::from(kernel.rank)
        && domain.element_count != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    {
        Ok(Size::lit(domain.element_count))
    } else {
        Err(internal("a run-time shaped domain with unbound extents"))
    }
}

/// How a parameter of a term helper is given to [`lower_term`].
pub(crate) enum TermParam {
    /// A scalar value of KIR type `scalar`.
    Scalar {
        expr: radix_kir::Expr,
        /// The expression's type; `None` when it is already the scalar type
        /// the parameter is held in (see [`LoweredTerm::params`]).
        scalar: Option<radix_kir::ScalarType>,
    },
    /// A tensor the stage binds under `name`, holding `count` cells (an `i64`
    /// expression the body checks an unproven index against).
    Tensor {
        name: String,
        count: radix_kir::Expr,
        /// The axes whose run-time extents the stage binds, which an index
        /// into the tensor reads.
        axes: Vec<u8>,
    },
    /// A class parameter, with an optional packed record and tensor fields flattened into buffers.
    TensorFields(
        Option<RecordParam>,
        Vec<(
            radix_lexer::Symbol,
            String,
            radix_mir::MirType,
            radix_kir::Expr,
            Vec<u8>,
        )>,
    ),
    /// A record the stage binds as one packed parameter, read by field.
    Record(RecordParam),
    /// A vector, given lane by lane: each lane's expression and its type.
    Vector(Vec<(radix_kir::Expr, radix_kir::ScalarType)>),
}

/// The lane count and the cell type of a lane when `ty` is a register vector
/// of a literal width, as a vector source tensor holds it: `width` consecutive
/// cells per element.
///
/// # Errors
/// [`LowerError::Unsupported`] for a lane type with no cell.
pub(crate) fn vector_lanes(
    context: &MirValidationContext<'_>,
    ty: radix_mir::MirType,
) -> Result<Option<(u8, radix_kir::ScalarType)>, LowerError> {
    let types = context.types.as_table();
    match vector_shape(types, ty) {
        Some(shape) => Ok(Some((shape.width, cell(types, shape.element)?.scalar))),
        None => Ok(None),
    }
}

/// How the cells of a kernel's output take an integer that does not fit them:
/// a sized integer traps, a modular word wraps, a saturating word clamps, and a
/// cell that is not a sized integer (an `int`, a float) stores plainly.
///
/// The output is the tensor parameter `local`, or, with no parameter, what the
/// kernel returns: a grouped reduction's tensor of buckets, or one scalar.
///
/// # Errors
/// [`LowerError::Unsupported`] for a parameter that is not a tensor, a vector
/// tensor, and a cell type with no storage.
pub(crate) fn tensor_cell_policy(
    function: &MirFunction,
    context: &MirValidationContext<'_>,
    local: Option<radix_mir::MirLocalId>,
) -> Result<radix_kir::ir::StorePolicy, LowerError> {
    let types = context.types.as_table();
    let element = match local {
        Some(local) => {
            let param = function
                .params
                .iter()
                .find(|param| param.local == local)
                .ok_or_else(|| internal("a resource whose source is not a parameter"))?;
            tensor_element(context, param.ty)
                .ok_or_else(|| internal("a tensor resource whose parameter is not a tensor"))?
        }
        // A returned optional scalar grid reduction carries its payload in the output cell; the
        // source extent determines presence and the empty-source dispatcher returns `none`.
        // EDGE: the payload is the result layout's value type, so a payload the ABI refuses is
        // refused here under its own issue instead of being guessed from the return type.
        None => {
            let returned = radix_mir::MirKernelResultLayout::for_grid_reduce(function, context)
                .map_err(|refusal| not_yet(refusal.issue))?
                .map_or(function.return_ty, |layout| layout.value_ty);
            tensor_element(context, returned).unwrap_or(returned)
        }
    };
    if vector_shape(types, element).is_some() {
        return Err(not_yet("the cell policy of a vector tensor"));
    }
    Ok(cell(types, element)?.policy)
}

/// What a kernel parameter a term captures is, and its cell type.
pub(crate) enum CapturedKind {
    Tensor(radix_kir::ScalarType),
    Scalar(radix_kir::ScalarType),
}

/// The kind of the kernel parameter of type `ty`: a tensor of cells of a
/// scalar type, or a scalar of one.
///
/// # Errors
/// [`LowerError::Unsupported`] for a vector tensor and for a type with no cell.
pub(crate) fn captured_kind(
    context: &MirValidationContext<'_>,
    ty: radix_mir::MirType,
) -> Result<CapturedKind, LowerError> {
    let types = context.types.as_table();
    match tensor_element(context, ty) {
        Some(element) => {
            if vector_shape(types, element).is_some() {
                return Err(not_yet("a vector tensor captured by a term"));
            }
            if non_native_width(types, element).is_some() {
                return Err(not_yet(
                    "a bit-packed tensor<uK|iK> captured by a term helper",
                ));
            }
            Ok(CapturedKind::Tensor(cell(types, element)?.scalar))
        }
        None => Ok(CapturedKind::Scalar(cell(types, ty)?.scalar)),
    }
}

/// A term helper lowered inline: statements to run first (variable
/// declarations among them) and the expression holding its value.
pub(crate) struct LoweredTerm {
    pub block: radix_kir::Block,
    pub value: radix_kir::Expr,
    pub scalar: radix_kir::ScalarType,
    /// The scalar type each parameter is held in: the type an expression given
    /// as `scalar: None` must have. None for a record, read by field.
    pub params: Vec<Option<radix_kir::ScalarType>>,
    /// How many variables the block declares past the `first_var` it was
    /// given.
    pub vars: u32,
}

/// Lower the helper `function` (a reduction or scan term, or a group key) as
/// statements over `args`, one per parameter. Calls to other functions of
/// `functions` are inlined. The helper may branch and return a value; it may
/// not loop. A term may not fault (a zero divisor or an index the checker did
/// not prove has no fault record in the stage a term runs in) unless the stage
/// has the fault record, which `faults_ok` states. Variables are numbered from
/// `first_var`.
///
/// # Errors
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
/// Options for [`lower_term_with_config`].
pub(super) struct TermConfig {
    pub(super) float64: bool,
    pub(super) faults_ok: bool,
    pub(super) first_var: u32,
}

/// Lower a reduction or scan term helper to a KIR block and result expression.
///
/// `first_var` is the starting variable id for the lowered block.
///
/// # Errors
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
pub(crate) fn lower_term(
    function: &MirFunction,
    functions: &[MirFunction],
    signature: &MirKernelSignature,
    context: &MirValidationContext<'_>,
    args: Vec<TermParam>,
    faults_ok: bool,
    first_var: u32,
) -> Result<LoweredTerm, LowerError> {
    lower_term_with_config(
        function,
        functions,
        signature,
        context,
        args,
        TermConfig {
            float64: true,
            faults_ok,
            first_var,
        },
    )
}

/// Lower a term helper with an explicit target-policy `float64` flag.
pub(super) fn lower_term_with_config(
    function: &MirFunction,
    functions: &[MirFunction],
    signature: &MirKernelSignature,
    context: &MirValidationContext<'_>,
    args: Vec<TermParam>,
    config: TermConfig,
) -> Result<LoweredTerm, LowerError> {
    let types = context.types.as_table();
    let interner = context.interner.as_interner();
    let kernel = LaneKernel {
        name: "term",
        function,
        signature,
        context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    if args.len() != function.params.len() {
        return Err(internal("a term helper called with another argument count"));
    }
    let mut counts = HashMap::new();
    let mut lowered = Vec::with_capacity(args.len());
    for (arg, param) in args.into_iter().zip(&function.params) {
        lowered.push(match arg {
            TermParam::Scalar { expr, scalar } => TermArg::Scalar { expr, scalar },
            TermParam::Record(record) => TermArg::Record(record),
            TermParam::Vector(lanes) => TermArg::Vector(lanes),
            TermParam::TensorFields(record, fields) => {
                let mut buffers = Vec::with_capacity(fields.len());
                for (field, name, ty, count, axes) in fields {
                    let element = tensor_element(context, ty)
                        .ok_or_else(|| internal("a field resource that is not a tensor"))?;
                    if vector_shape(types, element).is_some()
                        || non_native_width(types, element).is_some()
                        || record_tensor(context, element)?.is_some()
                    {
                        return Err(not_yet("a non-scalar tensor field captured by a term"));
                    }
                    counts.insert(name.clone(), count);
                    buffers.push((
                        field,
                        Buffer {
                            name,
                            cell: cell(types, element)?,
                            lanes: None,
                            packed: None,
                            record: None,
                        },
                        axes,
                    ));
                }
                TermArg::TensorFields(record, buffers)
            }
            TermParam::Tensor { name, count, axes } => {
                let element = tensor_element(context, param.ty)
                    .ok_or_else(|| internal("a tensor argument for a parameter that is not one"))?;
                if vector_shape(types, element).is_some() {
                    return Err(not_yet("a vector tensor captured by a term"));
                }
                if non_native_width(types, element).is_some() {
                    return Err(not_yet(
                        "a bit-packed tensor<uK|iK> captured by a term helper",
                    ));
                }
                if record_tensor(context, element)?.is_some() {
                    return Err(not_yet("a record-element tensor captured by a term helper"));
                }
                counts.insert(name.clone(), count);
                TermArg::Buffer(
                    Buffer {
                        name,
                        cell: cell(types, element)?,
                        lanes: None,
                        packed: None,
                        record: None,
                    },
                    axes,
                )
            }
        });
    }
    // Every unproven index is a fault. A stage with no fault record refuses
    // it: the empty count table makes the body refuse an index the checker did
    // not prove. A stage with one checks it against the tensor's count.
    let term: Term = body::lower_term(TermLowering {
        kernel: &kernel,
        functions,
        types,
        interner,
        args: lowered,
        counts: Some(counts),
        float64: config.float64,
        faults_ok: config.faults_ok,
        first_var: config.first_var,
    })?;
    Ok(LoweredTerm {
        block: term.block,
        value: term.value,
        scalar: term.scalar,
        params: term.params,
        vars: term.vars,
    })
}

#[cfg(test)]
#[path = "lane/proven_index_test.rs"]
mod proven_index_tests;

#[cfg(test)]
#[path = "lane/term_test.rs"]
mod term_tests;

#[cfg(test)]
#[path = "lane/types_test.rs"]
mod types_tests;

#[cfg(test)]
#[path = "lane/record_param_test.rs"]
mod record_param_tests;

#[cfg(test)]
#[path = "lane/return_target_test.rs"]
mod return_target_tests;

#[cfg(test)]
#[path = "lane/targeted_control_test.rs"]
mod targeted_control_tests;
