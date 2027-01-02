//! Runtime kernel dispatch and tensor residency over one device session.
//!
//! Implements the runner's [`KernelDispatcher`] after MIR lowering and device-image construction.
//! The package run route in `package::mir` supplies the backend artifact, ordered `KernelUnit`s,
//! and reflected argument/fault layouts from `device::image`. This module owns session compilation,
//! argument encoding, buffer transfers, scratch, and receipts;
//! it does not analyze HIR, lower MIR, select a backend, or interpret an unsupported function.
//! `span_plan` owns placement/span decisions; `partition_dispatch` projects typed access facts
//! into the session's private-partition contract; `fault` owns fault records and decoding.
//!
//! All function IDs, resource buffer IDs, element types, record layouts, and reflection tables
//! must describe the same lowered program and artifact. Install metadata before dispatch: setters
//! replace tables without validating their coherence. Units sharing a function retain their input
//! order, which is execution order. The type table resolves element encodings once at construction;
//! struct row layouts and the interner for by-value struct fields arrive separately.
//!
//! Calls receive evaluated [`Value`] arguments and return no value, a scalar, a resident tensor,
//! or a tuple. Tensor buffers are shared by backing storage, not by view identity. Only contiguous,
//! in-bounds writable views with aligned byte offsets bind; read-only strided views materialize
//! into contiguous copies. Written ranges must not overlap another bound tensor range on the
//! same backing. Uploads preserve the whole backing, while host observations
//! download physical element ranges. Device writes invalidate host residency; outputs remain on
//! the device until the host reads them, so a kernel write never waits.
//!
//! Success can mean work was queued, not completed. Reads and flushes deliver
//! queued faults: fatal faults fail the delivery point, and the first recoverable fault waits
//! for the runner's trait-level retrieval. Host-read transfer/delivery errors are retained for
//! the next flush. Missing or unsupported runtime facts return [`RunnerError`] with the device
//! issue code; there is no fallback to ordinary MIR interpretation here. A failed call does not
//! roll back prior effects. Recoverable GPU lane writes publish only the ascending
//! lane prefix through the faulting lane, including its stores before the throw.
//!
//! Effects include session compilation, allocation, transfers, launches, synchronization, and one
//! stderr note per entry confined to one partition of a spanned device. This layer performs no
//! direct file I/O or process invocation. `finish` flushes and tears down the session; `Drop`
//! attempts teardown without reporting errors. The runner and residency markers share one
//! single-threaded [`ResidencyHook`]; a weak self-reference lets outputs retain it without a cycle.

use crate::device::element::{
    ElementKind, UnsupportedElement, backing_is_typed_for, dense_kind_of, dense_lane_kind_of,
    encode_backing, encode_scalar, encode_scalar_into, pack_genus,
};
use crate::device::image::empty_reduction::{EmptyFallback, EmptyReduction};
use crate::device::image::{GenusArg, ResourceSource};
/// Fault kinds, reflected site descriptions, and decoded deliveries owned by the sibling
/// `fault` module. These are the metadata and result types used by `set_fault_sites` and the
/// dispatcher's inherent `deliver_faults`, not a second fault-record format.
pub use fault::{Delivered, FaultKind, FaultSite};
use fault::{FaultChannel, Reservation};
pub use radix_device_core::error::DeviceRefusalClass;
use radix_lexer::Span;
use radix_types::TypeTable;
// `E_DEVICE_INTERNAL` and `E_DEVICE_UNSUPPORTED_NOT_YET` are read by the
// in-crate dispatcher test module, not by the shipping build.
#[allow(unused_imports)]
use radix_device_core::error::{
    E_DEVICE_INTERNAL, E_DEVICE_INVALID_HANDLE, E_DEVICE_UNSUPPORTED, E_DEVICE_UNSUPPORTED_NOT_YET,
    E_INVALID_ARGS, HostError, HostResult,
};
use radix_device_core::runtime::{
    Arg, BUFFER_BINDING_ALIGNMENT_BYTES, BindingWriteRange, InlineWord, LaunchGeometry, LaunchId,
    LaunchSpan, Layout, LayoutKind, ModuleSource, PartitionBinding, PartitionOperation,
    ReadbackToken, SlabBinding, SlabReadWindow, SpanFallback, StreamEvent, UnitExtent, UnitWrite,
};
use radix_device_core::stream::{Ring, StreamHostInputs, StreamOutcome};
use radix_device_core::{
    backend::DeviceBackend,
    session::{self, DeviceSession, SessionHandle},
    session_backing::{BackingSource, BackingTransfer, BindingTransfer, ResidentBinding},
};
use radix_kir_lower::device_program::launch_geometry::{
    GEOMETRY_SCAN_LANE_COUNT_LIMIT, GEOMETRY_ZERO_EXTENT, GeometryError, LaunchStages,
    grid_reduce_combine_entry, lane_head_elements, launch_stages_for_call, launched_entries,
    matmul_class_entry, matmul_launch_plan, matmul_operand_shapes, scan_apply_entry,
    scan_carries_entry, scan_layout_for_call,
};
use radix_kir_lower::device_program::{BufferRole, DeviceResource, KernelUnit};
use radix_kir_lower::kernel_plan::{CollectionKernelPlan, MatMulDims, RowOpDims};
use radix_mir::MirFunctionId;
use radix_mir::MirSlabOriginBinding;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::abi::MirKernelResultLayout;
use radix_mir::abi::MirKernelResultShape;
use radix_mir_values::dense::{DenseCell, DenseStorage, RecordLayout, ReleaseQueue};
use radix_mir_values::kernel_dispatch::{
    DeviceFault, DeviceToken, ElementRange, KernelDispatcher, ResidencyHook,
};
use radix_mir_values::value::TensorValue;
#[allow(unused_imports)]
use radix_mir_values::{EXIT_CLASS_ARG, EXIT_CLASS_UNAVAILABLE, RunnerError, Value};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::{Rc, Weak};
use std::sync::Arc;

// Validate even an empty tensor, and allocate each mutable vector independently.
fn zero_elements(kind: ElementKind, len: usize) -> Result<Vec<Value>, UnsupportedElement> {
    let first = kind.zero()?;
    if len == 0 {
        return Ok(Vec::new());
    }
    std::iter::once(Ok(first))
        .chain((1..len).map(|_| kind.zero()))
        .collect()
}

/// Typed function-level result contract. Output-resource count is not a substitute: a tuple
/// return can contain exactly one value, and an empty tuple contains none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionReturnShape {
    Value,
    Tuple { arity: usize },
    OptionalTuple { arity: usize },
}

#[path = "field_session.rs"]
pub mod field_session;
pub use field_session::{
    BoundFieldView, FieldDispatchOutcome, FieldLaunchArg, FieldViewSnapshot,
    to_core_field_descriptor,
};
#[path = "partition_dispatch.rs"]
mod partition_dispatch;
#[path = "session_args.rs"]
mod session_args;
use super::{KirRowUnits, kir_target};
pub(in crate::device) use session_args::LaunchSlot;
pub use session_args::SCALAR_SLOT_STRIDE_BYTES;
use session_args::{
    DispatchScratch, KirRefusal, PlannedKirLaunch, ScalarArena, SlotBytes, encode_scalar_slot,
    encode_vector_slot, fill_kir_extents, grown_buffer, pack_constants, with_launch_args,
    with_stream_host_inputs,
};
pub(in crate::device) use session_residency::genus_below;
use session_residency::*;
use session_runtime_checks::*;
#[cfg(test)]
#[path = "partition_dispatch_test.rs"]
mod partition_dispatch_test;
#[path = "runtime_rope.rs"]
pub mod runtime_rope;
#[path = "runtime_shape_dispatch.rs"]
mod runtime_shape_dispatch;
#[path = "session_fusion.rs"]
mod session_fusion;
#[path = "session_lifecycle.rs"]
mod session_lifecycle;
#[path = "session_residency.rs"]
mod session_residency;
#[path = "session_runtime_checks.rs"]
mod session_runtime_checks;
#[path = "stream_dispatch.rs"]
pub mod stream_dispatch;

#[path = "kir_launch_span.rs"]
mod kir_launch_span;
use kir_launch_span::kir_launch_span;
use runtime_shape_dispatch::check_elementwise_runtime_shapes;

use crate::device::element::ScalarKind;
#[cfg(test)]
use crate::device::element::typed_upload_bytes;
#[cfg(test)]
use radix_mir::{MAX_STRUCT_LAYOUT_BYTES, MirDeviceViewElement, MirScalarLayout, MirStructLayout};
#[cfg(test)]
use radix_mir_values::dense::DenseKind;
#[cfg(test)]
use radix_types::Type;
#[cfg(test)]
use radix_types::{NumericWidth, Primitive};

/// Sentinel selecting a tensor's whole element count instead of one axis extent.
///
/// An [`ExtentArg`] with this axis supplies the shape product for a reflected
/// `TensorElementCount` input, used to bounds-check flat indices. It is reserved for that
/// purpose, not an addressable axis. The computed count must fit `u32` at dispatch.
pub const ELEMENT_COUNT_AXIS: u32 = u32::MAX;

/// One reflected `u32` extent input derived from a tensor's call-site shape.
///
/// These inputs follow ordinary resources and any plan-owned scratch, in reflection order;
/// they are not entries in `KernelUnit.resources`. The selected resource must be present and
/// its extent/count must fit `u32`, or dispatch returns `E_INVALID_ARGS`. Encoding is inline
/// or through the scalar arena according to the session ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtentArg {
    /// Declared resource binding number, not an argument position or program buffer ID.
    pub tensor_binding: u32,
    /// Zero-based shape axis, or [`ELEMENT_COUNT_AXIS`] for the shape product.
    pub axis: u32,
}

use super::residency_machine::ResidencyTable;

/// One kernel the dispatcher can launch: the device-program unit plus the
/// per-resource element kinds resolved once here, so a launch never re-asks
/// the type table.
/// One KIR class program of a kernel: its dispatch record and the module its
/// printed text compiles into at the class's first selection.
#[derive(Clone)]
pub struct KirClass {
    pub record: radix_kir::DispatchRecord,
    /// `record` with every extent keyed by binding slot, built once here so a
    /// launch never resolves a name.
    resolved: radix_kir::ResolvedRecord,
    /// Index into [`SessionKernelDispatcher::kir_modules`].
    module: usize,
    /// This class's index among every class the dispatcher installed, which
    /// keys its program scratch.
    pub class_id: usize,
    /// What every launch of this class binds, resolved once with the image.
    template: KirLaunchTemplate,
}

/// Per-class experimental schedule and its compiled device module. A shape
/// change discards the selection; no failed proof changes ordinary dispatch.
struct MetalPlanState {
    shapes: Vec<Vec<u64>>,
    plan: Option<Arc<super::metal_schedule::ProducerPlan>>,
    module: Option<SessionHandle>,
    failed: bool,
}

/// One KIR class's launch plan: the parts of a launch that never change for
/// the class, resolved with the image, so a launch parses no binding name and
/// builds no scratch map.
#[derive(Clone)]
struct KirLaunchTemplate {
    /// One entry per record stage, in stage order.
    stages: Vec<KirStageTemplate>,
    /// One entry per record scratch declaration, in declaration order.
    scratch: Vec<KirScratchTemplate>,
    /// How many stages bind a device fault record.
    fault_stages: u64,
}

/// One stage's resolved bindings.
#[derive(Clone)]
struct KirStageTemplate {
    /// One entry per stage binding, in binding order.
    bindings: Vec<KirBindingTemplate>,
    /// The resolved values of each `BindingSource::Constants` binding of the
    /// stage, in binding order: a `Constants(index)` binding names its row.
    constants: Vec<Vec<KirConstantTemplate>>,
    /// Whether the stage binds the device fault record.
    fault: bool,
}

/// What one stage binding resolves to for every launch of the class.
#[derive(Clone)]
enum KirBindingTemplate {
    /// A buffer or scalar parameter, at this position in the call's `bound`.
    Bound(usize),
    /// A buffer or scalar parameter whose binding names no resource: refused
    /// by the binding's name at launch.
    Unbound,
    /// A `BindingSource::Constants` binding: its block is `constants[index]`.
    /// Every folded value (extent, window, slab origin, folded scalar) rides
    /// its block's entries.
    Constants(usize),
    /// The device fault record.
    FaultRecord,
    /// A program scratch buffer, at this index; `None` is a binding whose
    /// declaration the record does not state, refused by name at launch.
    Scratch(Option<usize>),
}

/// One value of a constants block, resolved against the image.
#[derive(Clone)]
enum KirConstantTemplate {
    /// The lane window, two `u32` words.
    Window,
    /// Partition-local slab addressing, two `u32` words.
    SlabOrigin,
    /// A logical extent, already keyed by binding slot.
    Extent(radix_kir::SlotSize),
    /// A scalar parameter, at this position in the call's `bound` when bound.
    Scalar { slot: Option<usize> },
}

/// One program scratch declaration's resolved launch facts.
#[derive(Clone)]
struct KirScratchTemplate {
    /// The declaration's element size in bytes; `None` is a non-scalar
    /// declaration, refused by name at launch.
    elem_bytes: Option<u64>,
    /// Whether a stage other than `First` binds it, so every partition's copy
    /// must be current.
    shared: bool,
}

/// The binding slot a KIR buffer name states, or `None` when it states none.
///
/// A name resolves only when it round-trips through the recipe's spelling, so
/// `"b2"` is binding 2 while `"b02"` is no binding at all.
pub(in crate::device) fn binding_slot(name: &str) -> Option<u32> {
    let slot: u32 = name.strip_prefix('b')?.parse().ok()?;
    (radix_kir_lower::recipes::buffer_name(slot) == name).then_some(slot)
}

/// The parameter a buffer or scalar binding names, or `""` for another
/// source. A refusal built from it keeps the binding's name.
fn param_name(binding: &radix_kir::Binding) -> &str {
    match &binding.source {
        radix_kir::BindingSource::Param(param) => param.name(),
        _ => "",
    }
}

fn virtual_presence_bytes(plan: &CollectionKernelPlan) -> Option<u64> {
    let cells = match plan {
        CollectionKernelPlan::GridReduce {
            virtual_extents: Some(_),
            group_shape: Some(shape),
            ..
        } => shape
            .iter()
            .try_fold(1u64, |n, extent| n.checked_mul(*extent))?,
        _ => 1,
    };
    cells.checked_mul(4)
}

fn is_presence_binding(binding: &radix_kir::Binding, expected: &str) -> bool {
    use radix_kir::{Access, BindingSource, BoundParam, ElemType, ScalarType, Type};
    matches!(
        &binding.source,
        BindingSource::Param(BoundParam::Buffer {
            name,
            elem: ElemType::Value(Type::Scalar(ScalarType::U32)),
            access: Access::Write | Access::ReadWrite,
            ..
        }) if name == expected
    )
}

fn decode_device_presence(bytes: &[u8], span: Span) -> Result<bool, RunnerError> {
    let bytes: [u8; 4] = bytes.try_into().map_err(|_| {
        missing_fact(
            span,
            E_INVALID_ARGS,
            "device result presence is not a u32 cell",
        )
    })?;
    match u32::from_le_bytes(bytes) {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(missing_fact(
            span,
            E_INVALID_ARGS,
            "invalid device result presence",
        )),
    }
}

fn grid_source_empty(plan: &CollectionKernelPlan, shapes: &[Vec<u64>]) -> bool {
    let CollectionKernelPlan::GridReduce {
        source_resource,
        virtual_extents,
        ..
    } = plan
    else {
        return false;
    };
    if let Some(extents) = virtual_extents {
        return extents.contains(&0);
    }
    source_resource
        .and_then(|slot| shapes.get(slot))
        .is_some_and(|shape| shape.contains(&0))
}

/// The scratch declaration a scratch binding names, or `""` for another
/// source. A refusal built from it keeps the binding's name.
fn scratch_name(binding: &radix_kir::Binding) -> &str {
    match &binding.source {
        radix_kir::BindingSource::Scratch(name) => name,
        _ => "",
    }
}

/// Build one class's launch template: where each buffer and scalar binding's
/// argument sits in a call's `bound` (the resources and the genus arguments in
/// binding order), the scratch declarations by index, and the stages that bind
/// a fault record.
fn kir_launch_template(
    record: &radix_kir::DispatchRecord,
    resources: &[DeviceResource],
    genus_bindings: &[u32],
) -> KirLaunchTemplate {
    use radix_kir::BindingSource;
    // The position of a parameter's argument in `bound`, which holds the
    // resources and the genus arguments in binding order. A record parameter is
    // the one argument that holds the genus's packed bytes.
    let bound_slot = |name: &str| -> Option<usize> {
        let binding: u32 = name.strip_prefix('b')?.parse().ok()?;
        if genus_bindings.contains(&binding) {
            let resources_below = resources
                .iter()
                .filter(|resource| resource.binding.binding < binding)
                .count();
            return Some(resources_below + genus_below(genus_bindings, binding));
        }
        resources
            .iter()
            .position(|resource| resource.binding.binding == binding)
            .map(|slot| slot + genus_below(genus_bindings, binding))
    };
    let scratch_index: BTreeMap<&str, usize> = record
        .scratch
        .iter()
        .enumerate()
        .map(|(index, declaration)| (declaration.name.as_str(), index))
        .collect();
    // Scratch a later split or replicated stage reads must be current on every
    // partition; scratch only `First` stages touch stays local.
    let mut shared = vec![false; record.scratch.len()];
    for stage in &record.stages {
        if matches!(stage.span, radix_kir::StageSpan::First { .. }) {
            continue;
        }
        for binding in &stage.bindings {
            if let BindingSource::Scratch(name) = &binding.source
                && let Some(index) = scratch_index.get(name.as_str())
            {
                shared[*index] = true;
            }
        }
    }
    let scratch: Vec<KirScratchTemplate> = record
        .scratch
        .iter()
        .zip(shared)
        .map(|(declaration, shared)| KirScratchTemplate {
            elem_bytes: match declaration.elem {
                radix_kir::Type::Scalar(elem) => Some(u64::from(elem.size_bytes())),
                _ => None,
            },
            shared,
        })
        .collect();
    let mut fault_stages = 0u64;
    let stages: Vec<KirStageTemplate> = record
        .stages
        .iter()
        .map(|stage| {
            let mut constants: Vec<Vec<KirConstantTemplate>> = Vec::new();
            let mut fault = false;
            let bindings: Vec<KirBindingTemplate> = stage
                .bindings
                .iter()
                .map(|binding| match &binding.source {
                    BindingSource::Param(param) => bound_slot(param.name())
                        .map_or(KirBindingTemplate::Unbound, KirBindingTemplate::Bound),
                    BindingSource::Constants(block) => {
                        constants.push(
                            block
                                .entries
                                .iter()
                                .map(|entry| match &entry.value {
                                    radix_kir::ConstantValue::Window(_) => {
                                        KirConstantTemplate::Window
                                    }
                                    radix_kir::ConstantValue::SlabOrigin { .. } => {
                                        KirConstantTemplate::SlabOrigin
                                    }
                                    radix_kir::ConstantValue::Extent { buffer, axis } => {
                                        KirConstantTemplate::Extent(radix_kir::SlotSize::Extent {
                                            slot: binding_slot(buffer),
                                            axis: *axis,
                                            buffer: buffer.clone(),
                                        })
                                    }
                                    radix_kir::ConstantValue::Scalar { name, .. } => {
                                        KirConstantTemplate::Scalar {
                                            slot: bound_slot(name),
                                        }
                                    }
                                })
                                .collect(),
                        );
                        KirBindingTemplate::Constants(constants.len() - 1)
                    }
                    BindingSource::FaultRecord => {
                        fault = true;
                        KirBindingTemplate::FaultRecord
                    }
                    BindingSource::Scratch(name) => {
                        KirBindingTemplate::Scratch(scratch_index.get(name.as_str()).copied())
                    }
                })
                .collect();
            if fault {
                fault_stages += 1;
            }
            KirStageTemplate {
                bindings,
                constants,
                fault,
            }
        })
        .collect();
    KirLaunchTemplate {
        stages,
        scratch,
        fault_stages,
    }
}

/// One KIR class module before its first selection: the printed text the device
/// compiles, held until a call selects the class, then compiled once.
pub struct KirModule {
    pub source: Option<radix_device_core::runtime::ModuleSource>,
    pub compiled: Option<SessionHandle>,
    pub failure: Option<String>,
}

pub struct KernelBinding {
    /// The unit as the device image declared it: plan, resources, entry.
    pub unit: KernelUnit,
    /// Element kind per resource, in resource order; `Err` = unsupported, with
    /// the message a call fails closed with.
    pub kinds: Vec<Result<ElementKind, UnsupportedElement>>,
}

/// One device buffer the dispatcher owns, keyed by its residency token (the
/// session handle's id). `sweep` removes entries whose host backing dropped;
/// `relayout` re-keys a moved buffer and leaves a trail in `forwarded`.
pub struct BufferState {
    /// The session allocation behind the buffer.
    pub handle: SessionHandle,
    /// The element kind the buffer was uploaded as and is read back as.
    pub kind: ElementKind,
    /// Backing element count (host `data.len()` at upload). Packed buffers use
    /// whole-backing ranges; their byte lengths come from packed word storage.
    len: usize,
    /// The host tensor's backing, for ranged downloads and drop detection.
    data: std::sync::Weak<DenseCell>,
    /// How the buffer is held across the partitions of a spanned device.
    layout: LayoutKind,
    /// The entry whose binding chose the layout at first upload.
    laid_out_by: String,
}

impl BufferState {
    pub(super) fn new_field(
        handle: SessionHandle,
        kind: ElementKind,
        len: usize,
        data: std::sync::Weak<DenseCell>,
        layout: LayoutKind,
    ) -> Self {
        Self {
            handle,
            kind,
            len,
            data,
            layout,
            laid_out_by: "field_view".to_owned(),
        }
    }
}

/// Host backing registered for a streamed tensor before its first device use.
pub struct StreamedBacking {
    pub kind: ElementKind,
    pub len: usize,
    pub data: std::sync::Weak<DenseCell>,
    /// The entry that produced or admitted the stream, retained for provenance.
    #[allow(dead_code)]
    streamed_by: String,
}

/// A tensor backing that is either allocated on this session or awaiting its
/// first materialization from the streamed host backing.
pub enum Residency {
    Resident(BufferState),
    Streamed(StreamedBacking),
}

/// Logical tensor transfer counters, excluding scalar, scratch, and fault-arena I/O.
///
/// One upload counts a whole backing, even when slab placement uses several session writes.
/// Downloads count nonempty successful readbacks into live host backings, including observation
/// reads and relayouts. Counters start at zero; failed transfers are not successful uploads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransferStats {
    /// Whole-backing uploads and re-uploads; slab share writes count as one upload.
    pub uploads: u64,
    /// Device-to-host range reads.
    pub downloads: u64,
    /// Elements downloaded across all reads.
    pub downloaded_elements: u64,
    /// Bytes host-to-device across every upload.
    pub uploaded_bytes: u64,
    /// Uploads encoded wholly through matching typed little-endian byte views.
    pub typed_uploads: u64,
    /// Downloads whose backing accepted the typed little-endian byte write.
    pub typed_downloads: u64,
    /// Bytes of first-use buffers the device cleared itself because their host
    /// twin was still deferred zeros: allocated, never sent, not in `uploads`.
    pub device_cleared_bytes: u64,
    /// Bytes device-to-host for accounted tensor reads, excluding fault records.
    pub downloaded_bytes: u64,
    /// Bytes sent by first-use uploads only (fresh buffers); stale re-uploads
    /// and relayout re-sends are excluded. A subset of `uploaded_bytes`.
    pub first_use_bytes: u64,
}

/// Clock used by the host-side transfer-duration measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransferClock {
    /// Rust's monotonic host clock; these are not CUDA event durations.
    #[default]
    MonotonicHostInstant,
}

/// Exactly which host-side work the transfer durations cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransferTimingScope {
    /// Wall duration of tensor-upload/readback session calls, including failed calls,
    /// session/driver overhead, and synchronization they perform. Scalar, scratch, and fault
    /// I/O is excluded, as is encoding/decoding outside the calls. This does not isolate
    /// device execution from copy time.
    #[default]
    DeviceSessionWriteReadCalls,
}

/// Host transfer timing measured with [`std::time::Instant`], a monotonic host
/// clock. These are wall times around the `DeviceSession` API calls, not CUDA
/// event timings: `read_api_ns` includes synchronization for queued device
/// work, and neither field isolates device execution from transfer overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TransferTiming {
    /// The source clock used for both durations.
    pub clock: TransferClock,
    /// The boundary used to time both directions.
    pub scope: TransferTimingScope,
    /// Saturating nanoseconds inside tensor-upload `DeviceSession::write` calls, even on error.
    /// Scalar, scratch, empty-reduction fallback, and fault-arena writes are excluded.
    pub write_api_ns: u64,
    /// Saturating nanoseconds inside tensor-readback `DeviceSession::read` calls, even on error.
    /// Fault-arena reads are excluded.
    pub read_api_ns: u64,
    /// Saturating nanoseconds inside the first-use upload calls (the write calls of fresh
    /// buffers); a subset of `write_api_ns`.
    pub first_use_write_api_ns: u64,
}

/// The scope of the measured host-memory high-water mark in a receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HostTransferMemoryScope {
    /// Capacity of dispatcher-owned staging Vecs only; excludes tensor
    /// backing/fixture allocations and all device allocations.
    #[default]
    TransferStagingVecCapacities,
}

/// Whether a recorded launch is a forward kernel or a backward companion (a
/// device-resident gradient function registered with
/// `set_backward_functions`). Consumed by test fixtures asserting which
/// physical launches a run made.
#[cfg(feature = "test-device")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelLaunchRole {
    /// A kernel of the program's forward evaluation.
    Forward,
    /// A gradient companion of a forward kernel.
    Backward,
}

/// Snapshot of one dispatcher's cumulative work; collecting it performs no device I/O.
///
/// Runtime counters cover session activity, while transfer counters/timings cover tensor paths
/// only. Zero means no accounted work, not that an asynchronous device has completed. Host memory
/// figures distinguish peak staging capacity from cumulative fresh-output materialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatcherReceipt {
    /// Session runtime counters; `peak_allocated_bytes` is device allocation,
    /// not host memory.
    pub runtime: radix_device_core::runtime::RuntimeStats,
    /// Transfer counters so far.
    pub transfers: TransferStats,
    /// Transfer API-call wall timings, measured with monotonic host `Instant`.
    pub transfer_timing: TransferTiming,
    /// Simultaneous capacities of dispatcher-owned transfer staging Vecs.
    pub peak_host_transfer_staging_bytes: usize,
    /// Explicitly identifies the memory included in the preceding field.
    pub host_transfer_memory_scope: HostTransferMemoryScope,
    /// Cumulative host bytes fresh kernel-output twins materialized during
    /// the run. A launch materializes none; the first host access that needs
    /// real bytes materializes the twin's whole zeros buffer and its size
    /// lands here once. A steady launch loop that reads one element reports
    /// the same figure regardless of its iteration count.
    pub host_fresh_output_bytes: u64,
    /// Test-only: one row per successful launch, in launch order.
    #[cfg(feature = "test-device")]
    pub launch_log: Vec<(String, KernelLaunchRole)>,
    /// Accounted host launch-encoding nanoseconds, excluding delivery reads and the blocked
    /// portion of measured windows (`host_blocked_ns`). Empty/failed early-return paths do not
    /// necessarily contribute a window.
    pub host_encode_ns: u64,
    /// Pure launch-entry selection and geometry/stage derivation from bound shapes. No session
    /// calls, buffer allocation, upload, execution, or readback; a subset of `host_encode_ns`.
    pub launch_plan_ns: u64,
    /// Host time inside session launch calls, excluding their reported blocking waits.
    /// A subset of `host_encode_ns`; CPU work normally runs later when the queue is drained.
    pub launch_submit_ns: u64,
    /// Host time blocked in commit-and-wait calls the driver made while a
    /// launch was being encoded (a write into a buffer the open command
    /// buffer binds), in nanoseconds.
    /// This is GPU wait, not host work.
    pub host_blocked_ns: u64,
    /// Cumulative host wall time the session's runtime spent inside driver
    /// module loads, in nanoseconds. Includes lazily compiled KIR class
    /// modules, so it can overlap `execution_ns`-covered work; a module-cache
    /// hit adds nothing.
    pub driver_module_load_ns: u64,
    /// The avoidable cross-partition syncs the spanned run's calls implied,
    /// by entry (the planner audit); empty on an unspanned device.
    pub span_avoidable: Vec<(String, span_plan::Avoidable)>,
    /// The calls KIR launched: entry, class program, target, call count.
    pub kir_launches: Vec<(String, String, String, u64)>,
    /// The row kernels KIR does not lower yet, by entry, with the form; they
    /// ran their existing body.
    pub kir_not_yet: Vec<(String, String, DeviceRefusalClass)>,
    /// Every session launch KIR class stages made (a call launches one per stage).
    pub kir_stage_launches: u64,
    /// The kernel calls whose launch was not KIR's: entry, target, reason, calls, launches.
    pub old_path: Vec<(String, String, String, u64, u64, Option<DeviceRefusalClass>)>,
    /// Streaming eligibility and fallback counters.
    pub stream: crate::receipt::StreamReceipt,
}

/// The structured facts behind a KIR-only refusal, so a caller identifies it by the
/// entry and the reason KIR gave rather than by the rendered refusal sentence.
#[derive(Clone, Debug)]
struct RefusalFacts {
    /// The device entry KIR does not launch.
    kernel: String,
    /// The form KIR declined, or the old-path reason the device class gives.
    reason: String,
}

#[derive(Clone, Debug)]
pub struct RefusedKernel {
    pub reason: String,
    pub class: DeviceRefusalClass,
}

/// Session-backed [`KernelDispatcher`] owning one program's module, buffers, and queued work.
///
/// The package run route constructs the shared `Rc<RefCell<Self>>` with
/// `with_kir_owned_and_records`, installs the matching image's metadata through `set_*`, and
/// lends the same hook to the runner and tensor residency markers. Raw tokens name allocations
/// in this session, not persistent program buffers. Unsupported calls fail rather than being
/// interpreted here; successful dispatch does not imply completion or absence of deferred faults.
///
/// Use trait `finish` to flush and release resources while errors can still be reported. Dropping
/// the last strong reference attempts session teardown but ignores its result. Live tensor
/// residency hooks can keep the dispatcher alive after the run route releases its own reference.
///
/// # Panics
///
/// Dispatch compares and borrows tensor/struct arguments through `RefCell`. Callers must release
/// conflicting argument borrows and must not reenter the dispatcher through its residency hook.
pub struct SessionKernelDispatcher {
    /// Host identities to inferred entries or identity-mapped image units.
    inferred_entries: BTreeMap<MirFunctionId, MirFunctionId>,
    /// Kernel function IDs to host prelaunch check function IDs.
    prelaunch_checks: BTreeMap<MirFunctionId, MirFunctionId>,
    /// Weak self-reference used to mint residency hooks without retaining ourselves forever.
    me: Weak<RefCell<Self>>,
    /// The device session every allocation, transfer and launch goes through.
    pub session: session::DeviceSession,
    /// Keep the session and its compiled/resident resources open when a run
    /// finishes, so a reusable owner can issue another request. The one-shot
    /// route leaves this off and tears down at program end as before.
    retain_session: bool,
    /// Whether a successful sync covers all submitted work.
    pub(super) settlement_proven: bool,
    /// The compiled module handle the artifact was loaded into; `None` when every kernel of the
    /// session launches through KIR, so the artifact registers no entry to compile.
    pub module: Option<SessionHandle>,
    /// Kernels whose launch KIR owns, by entry: their class programs in
    /// selection order, each in the module it compiles into at first selection.
    pub kir: BTreeMap<String, Arc<Vec<KirClass>>>,
    /// The printed module behind each KIR class program, compiled when a call
    /// first selects the class.
    pub kir_modules: Vec<KirModule>,
    metal_candidates: BTreeMap<String, Arc<radix_kir::Program>>,
    metal_plans: BTreeMap<usize, MetalPlanState>,
    metal_fusion: Option<session_fusion::FusionState>,
    metal_fused_cache: BTreeMap<(usize, usize), session_fusion::CachedCombine>,
    /// The CPU image a late class module compiles through, held until teardown.
    #[cfg(feature = "mir-clif")]
    cpu_image: Option<std::sync::Arc<super::cpu_engine::CpuImage>>,
    /// Row kernels in a form KIR does not lower yet, by entry, with the
    /// form: they run their existing body.
    kir_not_yet: Vec<(String, String, DeviceRefusalClass)>,
    /// The call shapes of fused attention kernels KIR launches, by entry.
    kir_attention: BTreeMap<String, super::kir_target::AttentionShapes>,
    kir_rope_operands: BTreeMap<String, radix_kir_lower::recipes::RopeOperands>,
    /// Partial counts consumed by installed KIR reduction tails, by entry.
    kir_reduction_tails: BTreeMap<String, u64>,
    /// Calls KIR launched, by entry: one count per class of the entry's
    /// class list, in list order. Keyed by the entry alone so a launch
    /// counts without building a key.
    pub kir_launches: BTreeMap<String, Vec<u64>>,
    /// Session launches the stages of KIR calls made.
    kir_stage_launches: u64,
    /// Kernel calls whose launch ran an older body, by (entry, reason): calls and the session
    /// launches they made.
    old_path: BTreeMap<(String, String), (u64, u64)>,
    /// Program scratch of KIR classes, grow-only, keyed by (class index,
    /// scratch index): the buffer and its length in bytes.
    pub kir_scratch: BTreeMap<(usize, usize), (SessionHandle, u64)>,
    /// Presence cell for the KIR call currently being delivered.
    kir_result_presence: Option<SessionHandle>,
    /// The scratch the KIR call in flight binds, by scratch index. One
    /// allocation serves every launch: it is cleared and refilled per call.
    kir_scratch_slots: Vec<(SessionHandle, u64)>,
    /// The extents of the KIR call in flight, keyed by binding slot. One
    /// allocation serves every launch: it is emptied and refilled per call.
    kir_extents: radix_kir::ExtentBindings,
    /// Reusable scratch buffers for steady-state zero-allocation launch planning and dispatch.
    scratch: DispatchScratch,
    /// PERF: immutable per-kernel metadata is shared across launches. Cloning
    /// this Arc avoids copying resource names and optional shape vectors.
    /// One or more units per function, already decomposed by image construction. Grouping
    /// preserves their supplied program order; a call runs them back to back.
    pub kernels: BTreeMap<MirFunctionId, Arc<[Arc<KernelBinding>]>>,
    /// The device-resident companion functions, set by the run route.
    backward: BTreeSet<MirFunctionId>,
    /// Test-only: one row per successful launch, in launch order.
    #[cfg(feature = "test-device")]
    launch_log: Vec<(String, KernelLaunchRole)>,
    /// One deterministic timing sample for the next encoded launch. The tuple
    /// is `(window_ns, blocked_ns)` and lets tests verify the receipt split
    /// without tying it to host scheduling or sleeping.
    #[cfg(test)]
    encode_timing_override: Option<(u64, u64)>,
    /// Physical launches the current [`KernelDispatcher::dispatch`] call has
    /// issued so far (the kernel trace reports a call that took several).
    call_launches: u32,
    /// Kernels that did not lower, with the message a call to one fails
    /// closed with, naming the function.
    omitted: BTreeMap<MirFunctionId, String>,
    /// Functions whose units lowered but whose unit sequence cannot run, with
    /// the message a call to one fails with. Their units stay in `kernels`
    /// because the module declares every entry the artifact carries.
    pub refused: BTreeMap<MirFunctionId, RefusedKernel>,
    /// The structured facts behind each KIR-only refusal: the device entry KIR
    /// does not launch and the reason its old-path row carries (the form KIR
    /// declined, or the kind of kernel the device sends to its own body).
    refusal_facts: BTreeMap<MirFunctionId, RefusalFacts>,
    /// Reflected extent scalars per entry, in declaration order. Missing entries mean no
    /// extent arguments. Immutable slices are shared without allocating for absent rows.
    extents: BTreeMap<String, Arc<[ExtentArg]>>,
    /// Per whole-grid-reduction kernel, the store its call makes when the
    /// reduced source is empty: the `coalesce` fallback and the cell it lands
    /// in. A kernel without one refuses an empty source at launch.
    empty_reductions: BTreeMap<String, EmptyReduction>,
    /// Per ungrouped whole-grid-reduction kernel, its result layout. A
    /// `Tuple { arity }` shape makes `finish_dispatch` assemble the call's
    /// result from `arity` host-current output cells; an absent or `Scalar`
    /// row keeps the scalar and tensor result paths.
    result_layouts: BTreeMap<String, MirKernelResultLayout>,
    virtual_point_results: BTreeMap<String, super::VirtualPointResult>,
    /// Genus parameter layouts per kernel, in binding order.
    /// PERF: layouts are shared as immutable slices across launches.
    genus: BTreeMap<String, Arc<[GenusArg]>>,
    /// Per kernel entry, host argument `(param_index, field)` origins matching `unit.resources`.
    resource_sources: BTreeMap<String, Arc<[Option<ResourceSource>]>>,
    /// Interner for the field names of genus layouts.
    interner: Option<radix_lexer::Interner>,
    /// Row layout of each record element type a kernel resource names,
    /// resolved by the run route (`resolve_struct_layout`; a `TypeTable`
    /// cannot see struct fields). Its size is the element width; it also
    /// types the host backing of a fresh record output.
    records: HashMap<radix_types::TypeId, Arc<RecordLayout>>,
    /// Every device buffer the dispatcher owns, keyed by residency token.
    pub residency: ResidencyTable<Residency>,
    /// Semantic identity and layout stamps for bound scalar field views, keyed by `field_id`.
    field_stamps: BTreeMap<u64, radix_device_core::session_backing::FieldResidencyStamp>,
    /// Current device residency token bound to each logical `field_id` (updated on swap).
    field_tokens: BTreeMap<u64, DeviceToken>,
    /// Descending IDs reserved for pre-allocation streamed residency tokens.
    next_stream_token: u64,
    /// Output byte-size/layout pairs for which one spare has already been
    /// allocated and returned to the runtime pool. A repeated output can then
    /// consume that spare before its previous destination becomes dead.
    output_spares: HashSet<(u64, Layout)>,
    /// Partials scratch of each `GridReduce` kernel, allocated on the
    /// kernel's first dispatch and reused by every later one. Kept apart from
    /// `buffers`: its sweep frees entries whose host tensor dropped, and a
    /// scratch has no host tensor. Released at `finish`.
    partials: BTreeMap<String, SessionHandle>,
    /// Padded source-shaped prefix scratch, cached by capacity.
    scan_prefixes: BTreeMap<String, (SessionHandle, u64)>,
    /// Transfer counters so far (uploads, downloads, bytes).
    transfers: TransferStats,
    /// Wall timings of the transfer API calls so far.
    transfer_timing: TransferTiming,
    /// High-water mark of live host staging Vec capacities in transfer paths.
    /// Tensor backing and fixture memory are not included.
    peak_host_transfer_staging_bytes: usize,
    /// Host bytes fresh kernel-output twins materialized so far, cumulative.
    /// A launch materializes none (the twin is deferred zeros); the first
    /// host access that needs real bytes materializes the whole buffer, and
    /// its size lands here once. Flat across a steady launch loop whose host
    /// reads stay small, where eager zero twins grew with every launch.
    host_fresh_output_bytes: u64,
    /// First device error met by a host read, kept until the next flush: the
    /// host accessors that trigger a read do not carry the dispatcher's error.
    deferred: Option<RunnerError>,
    /// First recoverable kernel error a delivery point surfaced, kept until
    /// the runner takes it through `KernelDispatcher::deliver_faults`.
    recoverable: Option<DeviceFault>,
    /// Fault site table, arena and launch queue; the sibling `fault` module
    /// owns the details.
    faults: FaultChannel,
    /// Snapshot and replay data for the single synchronous transactional launch.
    prefix_replay: Option<PrefixReplay>,
    /// The runner's one-shot source-level call ordinal for the current dispatch.
    call_ordinal: Option<u64>,
    /// Source-level call ordinal of each physical launch, so a fault reported by
    /// the runtime's own error channel (rather than the fault arena) can still
    /// name its call. Session launch ids are unique for this dispatcher, and a
    /// successful sync retires the entries it settled.
    call_by_launch: BTreeMap<LaunchId, u64>,
    /// Whether a scalar argument binds as a device buffer rather than inline
    /// bytes. CUDA KIR entries override this for their inline parameters.
    scalars_by_buffer: bool,
    cuda_kir_inline: bool,
    /// The persistent scalar/extent argument arena: slots handed out per
    /// launch and recycled at each flush's sync.
    pub scalar_arena: ScalarArena,
    /// Host clock spent encoding launches (argument binding, buffer binding
    /// and launch encode), in nanoseconds; the scalar-result delivery reads
    /// that follow a launch are excluded, and so is the time spent blocked
    /// in waits inside the encode window (`host_blocked_ns`).
    host_encode_ns: u64,
    /// Launch-selection/geometry wall time; see `DispatcherReceipt::launch_plan_ns`.
    launch_plan_ns: u64,
    /// Session launch-call host time; see `DispatcherReceipt::launch_submit_ns`.
    launch_submit_ns: u64,
    /// Host clock blocked in commit-and-wait calls inside the encode window,
    /// in nanoseconds.
    host_blocked_ns: u64,
    /// Whether normal launches attach a `LaunchSpan` describing partition participation.
    /// The run route enables this only for an artifact emitted with the spanned ABI.
    spanned: bool,
    /// Streaming chunk limit; absent disables eligibility decisions.
    stream_chunk_bytes: Option<std::num::NonZeroU64>,
    /// Runtime partition count supplied by admission.
    stream_partitions: usize,
    /// Streaming eligibility and fallback counters retained in receipts.
    stream: crate::receipt::StreamReceipt,
    /// The chunk ring of the streamed launch in flight; `stream_lanes` replaces
    /// it with a ring over this call's chunk count.
    stream_ring: Ring<StreamEvent, Option<ReadbackToken>>,
    /// The session requires typed per-launch partition operations in addition to an artifact.
    /// Such sessions cannot use the deferred/fused launch path, which supplies no operation.
    private_facts_enabled: bool,
    /// Per `LaneGrid` entry, the binding of its lane-range input (the kernel
    /// reflection's `lane_range_binding`).
    lane_ranges: BTreeMap<String, u32>,
    /// Per entry, the slab-origin inputs of the kernel (the reflection's
    /// `slab_origin_bindings`): the buffer and the launch position of each.
    slab_origins: BTreeMap<String, Vec<MirSlabOriginBinding>>,
    /// Per function, the program buffer of each parameter, in declaration
    /// order. A decomposed function's first unit takes a subset of them, so a
    /// call binds its arguments by identity through this row.
    param_buffers: BTreeMap<MirFunctionId, Vec<Option<u32>>>,
    /// Per function, which parameters are `mut`, in the same order as `param_buffers`.
    mut_params: BTreeMap<MirFunctionId, Vec<bool>>,
    /// Per function, the declared return shape used to assemble dispatch results at the call
    /// boundary, independently of fresh-output count.
    return_shapes: BTreeMap<MirFunctionId, FunctionReturnShape>,
    /// Per function, the buffers of its return tuple, in source order.
    result_buffers: BTreeMap<MirFunctionId, Vec<u32>>,
    /// Per function, the lane write maps of the device image, read by the
    /// span planner.
    write_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneWriteMap>>,
    /// Bindings requiring full-domain coverage in prefix groups; missing rows are conservative.
    group_full_writes: BTreeMap<MirFunctionId, BTreeSet<u32>>,
    /// Lane-relative read-window proofs consumed by `partition_dispatch`, not inferred at launch.
    read_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneReadMap>>,
    /// Source binding of each proven ungrouped i32 identity sum; absence refuses that private
    /// partition operation rather than approximating a more general reduction.
    identity_sums: BTreeMap<MirFunctionId, u32>,
    /// Kernels already advised that they run on one partition.
    advised: BTreeSet<String>,
    /// The planner audit of the spanned calls so far.
    span_audit: span_plan::SpanAudit,
    /// The placement of every program buffer, from which a buffer is laid out
    /// at first upload. `None` lays every buffer out as a replica.
    placement: Option<span_plan::PlacementPlan>,
    /// Validated compiler semantic sidecar and prepared regions installed from `DeviceImage`.
    pub(in crate::device) semantics_state: super::handoff_trace::InstalledDeviceSemantics,
    /// Optional runtime handoff trace for launch/byte/generation/observation/fault auditing.
    pub(in crate::device) handoff_trace: Option<super::handoff_trace::HandoffTrace>,
    /// Buffers moved to a new handle by a relayout: old token to new token. A
    /// view that still carries the old token follows it.
    /// Tokens of the buffers whose host backing dropped, reported by the backing itself, so
    /// `sweep` frees exactly those and never scans the buffers that are still live.
    releases: Arc<ReleaseQueue>,
}

/// Shape law for a run-time matmul: `left` has `[batch..., m, k]`, and `right` is
/// a vector `[k]` only for an unbatched left, or `[right_batch..., k, n]` with
/// right batch extents sharing a prefix of the left batch axes. Each shared
/// right extent partitions its left extent evenly; the result preserves all
/// left batch axes followed by `[m, n]` (`[m]` for a vector right). The `Err`
/// text names both shapes (same wording as the cpu runner's
/// `ERR_MATMUL_INNER_DIMENSION` for the inner-dimension case).

impl SessionKernelDispatcher {
    /// Add one launch-encode window to the receipt's counters: `window_ns` of
    /// host wall time minus `blocked_ns`, the part of it the host spent
    /// blocked inside the driver's commit-and-wait (GPU wait, reported
    /// separately, never as host work). Test builds may substitute a fixed
    /// sample so the split can be asserted without sleeping.
    fn record_encode_timing(&mut self, window_ns: u64, blocked_ns: u64) {
        #[cfg(test)]
        let (window_ns, blocked_ns) = self
            .encode_timing_override
            .take()
            .unwrap_or((window_ns, blocked_ns));
        let blocked_ns = blocked_ns.min(window_ns);
        self.host_encode_ns = self.host_encode_ns.saturating_add(window_ns - blocked_ns);
        self.host_blocked_ns = self.host_blocked_ns.saturating_add(blocked_ns);
    }

    /// Derive the result shape of an unbound fresh output resource from its
    /// declared shape or earlier bound resource shapes.
    fn fresh_output_shape(
        &self,
        unit: &KernelUnit,
        resource: &DeviceResource,
        shapes: &[Vec<u64>],
        span: Span,
    ) -> Result<Vec<u64>, RunnerError> {
        if let Some(shape) = resource.version.shape.clone() {
            return Ok(shape);
        }
        match &unit.plan {
            CollectionKernelPlan::Rope(_) => runtime_rope::output_shape(
                unit,
                self.kir_rope_operands.get(&unit.entry),
                shapes,
                span,
            ),
            _ if runtime_row_preserving_recipe(&unit.plan) => {
                shapes.first().cloned().ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: runtime row recipe is missing its input shape",
                            unit.entry
                        ),
                    )
                })
            }
            CollectionKernelPlan::Transpose(plan)
                if plan.dispatch_x == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT =>
            {
                let mut source = shapes.first().cloned().ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: transpose is missing its input shape",
                            unit.entry
                        ),
                    )
                })?;
                if !(2..=4).contains(&source.len()) || (source.len() == 2) != plan.batched.is_none()
                {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: runtime transpose input rank does not match its plan",
                            unit.entry
                        ),
                    ));
                }
                let last = source.len() - 1;
                source.swap(last - 1, last);
                Ok(source)
            }
            CollectionKernelPlan::TiledMatMul(plan) => {
                let logical = matmul_operand_shapes(plan, shapes);
                let operands = logical.get(..2).ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: matmul is missing an operand", unit.entry),
                    )
                })?;
                matmul_fresh_output_shape(&operands[0], &operands[1]).map_err(|message| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: {message}", unit.entry),
                    )
                })
            }
            CollectionKernelPlan::QuantizedMatMul(plan) => Ok(vec![plan.m, plan.n]),
            CollectionKernelPlan::GroupedMatMul(plan)
                if [plan.m, plan.k, plan.n, plan.groups].contains(&0) =>
            {
                Ok(vec![plan.groups, plan.m, plan.n])
            }
            CollectionKernelPlan::SsmConv1d(plan) if plan.length == 0 || plan.channels == 0 => {
                Ok(vec![plan.length, plan.channels])
            }
            CollectionKernelPlan::SsmScan(plan) if plan.length == 0 || plan.state_dim == 0 => {
                Ok(vec![plan.length, plan.state_dim])
            }
            CollectionKernelPlan::BatchedAttention(plan) if plan.seq == 0 => {
                use radix_kir_lower::kernel_plan::BatchedAttentionKind;
                match plan.kind {
                    BatchedAttentionKind::ProjectionQ => {
                        Ok(vec![plan.kv_heads, plan.q_per_kv, 0, plan.head_dim])
                    }
                    BatchedAttentionKind::ProjectionK | BatchedAttentionKind::ProjectionV => {
                        Ok(vec![plan.kv_heads, 0, plan.head_dim])
                    }
                    BatchedAttentionKind::Scores | BatchedAttentionKind::Softmax => {
                        Ok(vec![plan.kv_heads, plan.q_per_kv, 0, 0])
                    }
                    BatchedAttentionKind::ContextSequenceMajor => Ok(vec![0, plan.hidden]),
                }
            }
            CollectionKernelPlan::BatchedAttention(plan)
                if plan.kind
                    == radix_kir_lower::kernel_plan::BatchedAttentionKind::ContextSequenceMajor =>
            {
                let rows = shapes
                    .first()
                    .and_then(|shape| shape.get(2))
                    .copied()
                    .ok_or_else(|| {
                        missing_fact(span, E_INVALID_ARGS, "attention query must have rank four")
                    })?;
                Ok(vec![rows, plan.hidden])
            }
            CollectionKernelPlan::Indexed(plan) => {
                let input_shape = |binding| {
                    unit.resources
                        .iter()
                        .zip(shapes)
                        .find_map(|(resource, shape)| {
                            (resource.binding.binding == binding).then_some(shape.as_slice())
                        })
                };
                input_shape(0)
                    .zip(input_shape(1))
                    .ok_or("indexed receiver or ids binding is missing")
                    .and_then(|(base, ids)| plan.output_shape(base, ids))
                    .map_err(|message| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!("kernel `{}`: {message}", unit.entry),
                        )
                    })
            }
            // A run-time gather has no compile-time result shape either; its
            // `[T, D]` comes from the ids count and the table width bound before it.
            CollectionKernelPlan::Gather(plan)
                if plan.table_rows.is_runtime()
                    || plan.table_cols.is_runtime()
                    || plan.id_count.is_runtime() =>
            {
                let operands = shapes.get(..2).ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: gather is missing an operand", unit.entry),
                    )
                })?;
                gather_fresh_output_shape(&operands[0], &operands[1]).map_err(|message| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: {message}", unit.entry),
                    )
                })
            }
            // A run-time row operation (softmax, causal softmax, RMS or layer
            // norm over each row) keeps its source's shape, bound first.
            CollectionKernelPlan::RowSoftmax(radix_kir_lower::kernel_plan::RowSoftmaxPlan {
                dims: RowOpDims::Runtime { .. },
                ..
            })
            | CollectionKernelPlan::RmsNormalization(
                radix_kir_lower::kernel_plan::RmsNormalizationPlan {
                    dims: RowOpDims::Runtime { .. },
                    ..
                },
            )
            | CollectionKernelPlan::LayerNormalization(
                radix_kir_lower::kernel_plan::LayerNormalizationPlan {
                    dims: RowOpDims::Runtime { .. },
                    ..
                },
            )
            | CollectionKernelPlan::CausalMaskedSoftmax(
                radix_kir_lower::kernel_plan::CausalMaskedSoftmaxPlan {
                    dims: RowOpDims::Runtime { .. },
                    ..
                },
            ) => shapes.first().cloned().ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: row operation source shape is not bound before its output",
                        unit.entry
                    ),
                )
            }),
            // Coordinate tuples are one output buffer, not one scalar cell.
            // Their ABI layout supplies its extent when there is no tensor shape.
            CollectionKernelPlan::GridReduce {
                group_shape: None, ..
            } => match self
                .result_layouts
                .get(&unit.entry)
                .map(|layout| layout.shape)
            {
                Some(MirKernelResultShape::Tuple { arity }) => Ok(vec![u64::from(arity)]),
                _ => Ok(Vec::new()),
            },
            CollectionKernelPlan::DistributedSum(_) => Ok(Vec::new()),
            // A launch-bound tree reduction writes one partial per workgroup.
            CollectionKernelPlan::TreeReduction(plan)
                if plan.partials == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT =>
            {
                runtime_reduction::launch_bound_partials(unit, shapes, span, plan.workgroup_x)
            }
            // A tree reduction writes one partial per workgroup; the host combines
            // them into the result.
            CollectionKernelPlan::TreeReduction(plan) => Ok(vec![plan.partials]),
            CollectionKernelPlan::Scan {
                source_resource, ..
            } => shapes.get(*source_resource).cloned().ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "scan source shape is not bound before its output",
                )
            }),
            _ => Err(missing_fact(
                span,
                E_INVALID_ARGS,
                format!(
                    "kernel `{}`: fresh output has no declared result shape",
                    unit.entry
                ),
            )),
        }
    }

    /// Pre-plan all tensor and fresh-output layouts for one launch in a single two-pass batch.
    ///
    /// Populates `self.scratch.planned_layouts` with one `Option<Option<Layout>>` per resource
    /// slot and returns `true`, or returns `false` without allocating when no batch placement plan
    /// is active or any slot fails pre-validation.
    #[allow(clippy::too_many_arguments)]
    fn plan_launch_layouts(
        &mut self,
        unit: &KernelUnit,
        kinds: &[Result<ElementKind, UnsupportedElement>],
        args: &[Value],
        genus_bindings: &[u32],
        sources: Option<&[Option<ResourceSource>]>,
        span: Span,
        reserved_floor: u64,
    ) -> bool {
        let Some(plan) = self.placement.as_ref() else {
            return false;
        };
        struct SlotBacking<'a> {
            slot: usize,
            placement: Option<&'a span_plan::BufferPlacement>,
            dims: Vec<i64>,
            backing_bytes: u64,
            whole_backing: bool,
            group: usize,
        }
        let mut pre_shapes: Vec<Vec<u64>> = Vec::with_capacity(unit.resources.len());
        let mut backings: Vec<SlotBacking<'_>> = Vec::new();
        // Assigns aliased contiguous tensors the same physical backing `group` so
        // `layouts_for_backings` reconciles every aliased slot's requirements while counting
        // each physical backing once in the aggregate budget.
        let mut seen_groups: Vec<(*const DenseCell, usize)> = Vec::new();
        let mut next_group: usize = 0;

        for (slot, resource) in unit.resources.iter().enumerate() {
            let Ok(kind) = kinds[slot] else {
                return false;
            };
            let resolved = resolve_resource_value(slot, resource, args, sources, genus_bindings);
            let value = resolved.as_ref().map(|(_, value)| value);
            if matches!(
                value,
                Some(
                    Value::Int(_)
                        | Value::UInt(_)
                        | Value::Float(_)
                        | Value::Bool(_)
                        | Value::Vector(_)
                )
            ) {
                pre_shapes.push(vec![1]);
                continue;
            }
            if let Some((_, Value::Tensor(tensor))) = resolved {
                let borrowed = tensor.borrow();
                let Some(shape) = call_shape_from_dims(&borrowed.shape) else {
                    return false;
                };
                let dims = borrowed.shape.clone();
                let width = kind.width() as u64;
                let (placement, backing_bytes, whole_backing) = match kind.scalar {
                    ScalarKind::PackedWord { bits, .. } => {
                        let Some(bytes) = radix_types::packed_tensor_word_count(&shape, bits)
                            .and_then(|words| words.checked_mul(4))
                        else {
                            return false;
                        };
                        (None, bytes, true)
                    }
                    _ if !borrowed.is_contiguous() => {
                        let Some(count) = borrowed.logical_len() else {
                            return false;
                        };
                        let Some(bytes) = (count as u64).checked_mul(width) else {
                            return false;
                        };
                        (plan.buffer(resource.buffer.id), bytes, true)
                    }
                    _ => {
                        let len = borrowed.data.len();
                        let count = borrowed.logical_len().unwrap_or(len);
                        let Some(offset_elems) = usize::try_from(borrowed.offset).ok() else {
                            return false;
                        };
                        let offset_bytes = (offset_elems as u64).saturating_mul(width);
                        let span_bytes = (count as u64).saturating_mul(width);
                        let backing_bytes = (len as u64).saturating_mul(width);
                        let whole = offset_bytes == 0 && span_bytes == backing_bytes;
                        (plan.buffer(resource.buffer.id), backing_bytes, whole)
                    }
                };
                let data_ptr = Arc::as_ptr(&borrowed.data);
                let group = if borrowed.is_contiguous() {
                    if let Some(&(_, existing)) =
                        seen_groups.iter().find(|&&(ptr, _)| ptr == data_ptr)
                    {
                        existing
                    } else {
                        let id = next_group;
                        next_group += 1;
                        seen_groups.push((data_ptr, id));
                        id
                    }
                } else {
                    let id = next_group;
                    next_group += 1;
                    id
                };
                backings.push(SlotBacking {
                    slot,
                    placement,
                    dims,
                    backing_bytes,
                    whole_backing,
                    group,
                });
                pre_shapes.push(shape);
            } else if resource.access == MirKernelResourceAccess::Read {
                return false;
            } else {
                let Ok(shape) = self.fresh_output_shape(unit, resource, &pre_shapes, span) else {
                    return false;
                };
                let Some(count) = shape.iter().try_fold(1_u64, |acc, e| acc.checked_mul(*e)) else {
                    return false;
                };
                let Some(span_bytes) = count.checked_mul(kind.width() as u64) else {
                    return false;
                };
                let group = next_group;
                next_group += 1;
                backings.push(SlotBacking {
                    slot,
                    placement: plan.buffer(resource.buffer.id),
                    dims: dims_of(&shape),
                    backing_bytes: span_bytes,
                    whole_backing: true,
                    group,
                });
                pre_shapes.push(shape);
            }
        }

        if backings.is_empty() {
            return false;
        }
        let specs: Vec<span_plan::BackingSpec<'_>> = backings
            .iter()
            .map(|entry| span_plan::BackingSpec {
                placement: entry.placement,
                shape: &entry.dims,
                backing_bytes: entry.backing_bytes,
                whole_backing: entry.whole_backing,
                group: entry.group,
            })
            .collect();
        let layouts = plan.layouts_for_backings(&specs, reserved_floor);
        self.scratch.planned_layouts.clear();
        self.scratch
            .planned_layouts
            .resize(unit.resources.len(), None);
        for (entry, layout) in backings.iter().zip(layouts) {
            self.scratch.planned_layouts[entry.slot] = Some(layout);
        }
        true
    }

    /// Bind and encode one unit.
    ///
    /// `args` are positional for this unit, with by-value structs interleaved at their reflected
    /// bindings. Missing readable resources fail; unbound writable resources become fresh
    /// results. The caller sequences decomposed units. Empty scans/reductions follow their
    /// explicit no-launch paths.
    ///
    /// Success returns the result assembled by `finish_dispatch`; it does not generally wait.
    /// Runtime shape, overlap, encoding, geometry, reflection, and session errors return
    /// `RunnerError`. Earlier allocations/uploads or already encoded stages are not rolled back.
    fn dispatch_unit(
        &mut self,
        function: MirFunctionId,
        binding: &Arc<KernelBinding>,
        args: &mut [Value],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        self.dispatch_unit_with_sources(function, binding, args, true, span)
    }

    fn dispatch_unit_with_sources(
        &mut self,
        function: MirFunctionId,
        binding: &Arc<KernelBinding>,
        args: &mut [Value],
        use_resource_sources: bool,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        self.kir_result_presence = None;
        let encode_started = std::time::Instant::now();
        let waited_before = self.session.blocking_wait_ns();
        let unit = &binding.unit;
        let kinds = &binding.kinds;
        let hook = self.hook(span)?;
        // PERF: keep absent layouts allocation-free while cloning only the
        // immutable layout Arc when one exists.
        let genus_layout = self.genus.get(&unit.entry).cloned();
        let genus_args = genus_layout.as_deref().unwrap_or(&[]);
        let genus_bindings: Vec<u32> = genus_args.iter().map(|arg| arg.binding).collect();
        let resource_sources = use_resource_sources
            .then(|| self.resource_sources.get(&unit.entry).cloned())
            .flatten();
        let sources = resource_sources.as_deref();

        // An omitted `optional` tensor parameter reaches the bridge as a unit cell. The kernel
        // never reads it, but its read resource still needs storage to bind: stand a zero tensor
        // of the declared shape in its place. A resource with no declared shape stays unbound
        // and the binding loop refuses it by name.
        for (slot, resource) in unit.resources.iter().enumerate() {
            let source_slot =
                resolve_resource_source_slot(slot, resource, sources, &genus_bindings);
            let is_unit = match (source_slot.field, args.get(source_slot.param_index)) {
                (None, Some(Value::Unit)) => true,
                (Some(field), Some(Value::Struct(_, fields))) => {
                    matches!(fields.borrow().get(&field), Some(Value::Unit))
                }
                _ => false,
            };
            if resource.access != MirKernelResourceAccess::Read || !is_unit {
                continue;
            }
            let (Some(shape), Some(Ok(kind))) = (resource.version.shape.as_ref(), kinds.get(slot))
            else {
                continue;
            };
            let Some(len) = shape
                .iter()
                .try_fold(1_u64, |acc, extent| acc.checked_mul(*extent))
                .and_then(|count| usize::try_from(count).ok())
            else {
                continue;
            };
            let dims: Vec<i64> = shape
                .iter()
                .map(|extent| i64::try_from(*extent).unwrap_or(i64::MAX))
                .collect();
            let host =
                match self.fresh_storage(*kind, resource.version.element_ty.semantic_id(), len) {
                    Some(storage) => TensorValue::try_contiguous_typed(storage, dims),
                    None => {
                        let lanes = zero_elements(*kind, len).map_err(|unsupported| {
                            let mut error =
                                missing_fact(span, E_DEVICE_UNSUPPORTED, unsupported.message);
                            if let Some(reason) = unsupported.reason {
                                error.args.push(("reason".to_owned(), reason));
                            }
                            error
                        })?;
                        TensorValue::try_contiguous(lanes, dims)
                    }
                };
            if let Some(host) = host {
                let replacement = Value::Tensor(Rc::new(RefCell::new(host)));
                match (source_slot.field, args.get_mut(source_slot.param_index)) {
                    (None, Some(slot_value)) => *slot_value = replacement,
                    (Some(field), Some(Value::Struct(_, fields))) => {
                        fields.borrow_mut().insert(field, replacement);
                    }
                    _ => {}
                }
            }
        }

        // A statically empty batch has no legal objective. Diagnose before binding
        // its zero-byte inputs (several devices do not admit such bindings).
        if matches!(&unit.plan, CollectionKernelPlan::IntegerCrossEntropy(plan) if plan.rows == 0) {
            let error = HostError::device_kernel_fault(
                format!(
                    "kernel `{}`: integer cross-entropy has zero total weight",
                    unit.entry
                ),
                Vec::new(),
            );
            return Err(device_error(span, &error));
        }

        // Work out an empty domain before binding: devices need not support zero-byte
        // buffers. Arguments have already been evaluated by the host caller.
        if matches!(
            unit.plan,
            CollectionKernelPlan::LaneGrid { .. }
                | CollectionKernelPlan::Elementwise
                | CollectionKernelPlan::Scan { .. }
                | CollectionKernelPlan::Gather(_)
                | CollectionKernelPlan::Transpose(_)
                | CollectionKernelPlan::Permute(_)
                | CollectionKernelPlan::ScatterAdd(_)
                | CollectionKernelPlan::LogSumExp(_)
                | CollectionKernelPlan::CausalMaskedSoftmax(_)
                | CollectionKernelPlan::RowSoftmax(_)
                | CollectionKernelPlan::LayerNormalization(_)
                | CollectionKernelPlan::RmsNormalization(_)
                | CollectionKernelPlan::Rope(_)
                | CollectionKernelPlan::TiledMatMul(_)
                | CollectionKernelPlan::QuantizedMatMul(_)
                | CollectionKernelPlan::GroupedMatMul(_)
                | CollectionKernelPlan::SsmConv1d(_)
                | CollectionKernelPlan::SsmScan(_)
                | CollectionKernelPlan::BatchedAttention(_)
                | CollectionKernelPlan::SharedInputGemv(_)
        ) {
            let mut shapes = Vec::with_capacity(unit.resources.len());
            let mut complete = true;
            for (slot, resource) in unit.resources.iter().enumerate() {
                let shape =
                    match resolve_resource_value(slot, resource, args, sources, &genus_bindings) {
                        Some((_, Value::Tensor(tensor))) => {
                            call_shape_from_dims(&tensor.borrow().shape)
                        }
                        Some((
                            _,
                            Value::Int(_)
                            | Value::UInt(_)
                            | Value::Float(_)
                            | Value::Bool(_)
                            | Value::Vector(_),
                        )) => Some(vec![1]),
                        _ if resource.access != MirKernelResourceAccess::Read => self
                            .fresh_output_shape(unit, resource, &shapes, span)
                            .ok()
                            .or_else(|| {
                                let CollectionKernelPlan::Scan {
                                    source_resource, ..
                                } = &unit.plan
                                else {
                                    return None;
                                };
                                let source = unit.resources.get(*source_resource)?;
                                let (_, Value::Tensor(tensor)) = resolve_resource_value(
                                    *source_resource,
                                    source,
                                    args,
                                    sources,
                                    &genus_bindings,
                                )?
                                else {
                                    return None;
                                };
                                call_shape_from_dims(&tensor.borrow().shape)
                            }),
                        _ => None,
                    };
                if let Some(shape) = shape {
                    shapes.push(shape);
                } else {
                    complete = false;
                    break;
                }
            }
            let stages = if complete {
                match launch_stages_for_call(unit, &shapes) {
                    Err(error)
                        if shapes.iter().any(|shape| shape.contains(&0))
                            || matches!(&unit.plan, CollectionKernelPlan::QuantizedMatMul(plan)
                            if plan.m == 0 || plan.k == 0 || plan.n == 0)
                            || matches!(&unit.plan, CollectionKernelPlan::GroupedMatMul(plan)
                            if [plan.m, plan.k, plan.n, plan.groups].contains(&0))
                            || matches!(&unit.plan, CollectionKernelPlan::SsmConv1d(plan)
                            if plan.length == 0 || plan.channels == 0)
                            || matches!(&unit.plan, CollectionKernelPlan::SsmScan(plan)
                            if plan.length == 0 || plan.state_dim == 0)
                            || matches!(&unit.plan, CollectionKernelPlan::BatchedAttention(plan)
                            if plan.seq == 0) =>
                    {
                        let code = if error.code == radix_kir_lower::device_program::launch_geometry::GEOMETRY_EMPTY_REDUCTION_AXIS {
                            E_DEVICE_UNSUPPORTED
                        } else {
                            E_INVALID_ARGS
                        };
                        return Err(geometry_refusal(span, &error, code));
                    }
                    result => result.ok(),
                }
            } else {
                None
            };
            if matches!(stages, Some(LaunchStages::Empty)) {
                if matches!(&unit.plan, CollectionKernelPlan::BatchedAttention(plan)
                    if plan.kind == radix_kir_lower::kernel_plan::BatchedAttentionKind::ContextSequenceMajor)
                {
                    let check = self.kir_attention.get(&unit.entry).ok_or_else(|| {
                        missing_fact(
                            span,
                            E_DEVICE_UNSUPPORTED,
                            "attention has no admitted KIR recipe",
                        )
                    })?;
                    let shape_of = |binding: u32| {
                        unit.resources
                            .iter()
                            .position(|resource| resource.binding.binding == binding)
                            .and_then(|slot| shapes.get(slot))
                            .map(Vec::as_slice)
                    };
                    check_attention_runtime_shapes(check, shape_of)
                        .map_err(|message| missing_fact(span, E_INVALID_ARGS, message))?;
                }
                // Recipe-less empty units still respect target capability refusals.
                if matches!(
                    &unit.plan,
                    CollectionKernelPlan::GroupedMatMul(_)
                        | CollectionKernelPlan::SsmConv1d(_)
                        | CollectionKernelPlan::SsmScan(_)
                ) || matches!(&unit.plan, CollectionKernelPlan::BatchedAttention(plan)
                    if plan.kind != radix_kir_lower::kernel_plan::BatchedAttentionKind::ContextSequenceMajor)
                {
                    if self.session.class().backend() == Some(DeviceBackend::Amd)
                        && kinds
                            .iter()
                            .flatten()
                            .any(|kind| kind.scalar == ScalarKind::F64)
                    {
                        return Err(missing_fact(
                            span,
                            E_DEVICE_UNSUPPORTED,
                            "f64 is not supported on AMDGCN",
                        ));
                    }
                }
                // Geometry has no type arena. Compare resolved encodings here rather than
                // semantic type IDs, which can differ for aliases of the same scalar type.
                if let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan {
                    use radix_mir::MirScalarLayout;
                    let scalar = |layout| match layout {
                        MirScalarLayout::F16 => Some(ScalarKind::F16),
                        MirScalarLayout::Bf16 => Some(ScalarKind::Bf16),
                        MirScalarLayout::F32 => Some(ScalarKind::F32),
                        _ => None,
                    };
                    for (slot, kind) in kinds.iter().enumerate() {
                        if let Ok(kind) = kind {
                            let expected = match slot {
                                0 if !matches!(plan.dims, MatMulDims::Runtime { .. }) => {
                                    scalar(plan.left_layout)
                                }
                                1 if !matches!(plan.dims, MatMulDims::Runtime { .. }) => {
                                    scalar(plan.right_layout)
                                }
                                _ => Some(kind.scalar).filter(|scalar| {
                                    matches!(
                                        scalar,
                                        ScalarKind::F32 | ScalarKind::F16 | ScalarKind::Bf16
                                    )
                                }),
                            };
                            if expected != Some(kind.scalar) || kind.lanes.is_some() {
                                return Err(missing_fact(
                                    span,
                                    E_INVALID_ARGS,
                                    "matmul resource encoding differs from plan",
                                ));
                            }
                        }
                    }
                }
                if matches!(&unit.plan, CollectionKernelPlan::QuantizedMatMul(_)) {
                    for slot in [0, 2] {
                        if let Ok(kind) = &kinds[slot]
                            && (!matches!(kind.scalar, ScalarKind::F32 | ScalarKind::Bf16)
                                || kind.lanes.is_some())
                        {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "quantized matmul requires scalar f32 or bf16 input and output",
                            ));
                        }
                    }
                }
                if let CollectionKernelPlan::GroupedMatMul(plan) = &unit.plan {
                    let right_scalar = match plan.layout {
                        radix_mir::abi::PackedStorageLayout::F32 => Some(ScalarKind::F32),
                        radix_mir::abi::PackedStorageLayout::F16 => Some(ScalarKind::F16),
                        radix_mir::abi::PackedStorageLayout::Bf16 => Some(ScalarKind::Bf16),
                        _ => None,
                    };
                    for slot in [0, 1, 2] {
                        if let Ok(kind) = &kinds[slot]
                            && (!matches!(
                                kind.scalar,
                                ScalarKind::F32 | ScalarKind::F16 | ScalarKind::Bf16
                            ) || kind.lanes.is_some()
                                || (slot == 1
                                    && right_scalar
                                        .is_some_and(|expected| expected != kind.scalar))
                                || kinds[0]
                                    .as_ref()
                                    .is_ok_and(|left| left.scalar != kind.scalar))
                        {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "grouped matmul requires scalar floating input and output",
                            ));
                        }
                    }
                }
                if let CollectionKernelPlan::SsmConv1d(plan) = &unit.plan {
                    let expected = match plan.layout {
                        radix_mir::abi::PackedStorageLayout::F32 => Some(ScalarKind::F32),
                        radix_mir::abi::PackedStorageLayout::F16 => Some(ScalarKind::F16),
                        radix_mir::abi::PackedStorageLayout::Bf16 => Some(ScalarKind::Bf16),
                        _ => None,
                    };
                    if let (Some(expected), Ok(kernel)) = (expected, &kinds[1])
                        && (kernel.scalar != expected || kernel.lanes.is_some())
                    {
                        return Err(missing_fact(
                            span,
                            E_INVALID_ARGS,
                            "SSM convolution kernel encoding differs from layout",
                        ));
                    }
                }
                if let CollectionKernelPlan::BatchedAttention(plan) = &unit.plan
                    && matches!(
                        plan.kind,
                        radix_kir_lower::kernel_plan::BatchedAttentionKind::ProjectionQ
                            | radix_kir_lower::kernel_plan::BatchedAttentionKind::ProjectionK
                            | radix_kir_lower::kernel_plan::BatchedAttentionKind::ProjectionV
                    )
                {
                    let expected = match plan.layout {
                        Some(radix_mir::abi::PackedStorageLayout::F32) => Some(ScalarKind::F32),
                        Some(radix_mir::abi::PackedStorageLayout::F16) => Some(ScalarKind::F16),
                        Some(radix_mir::abi::PackedStorageLayout::Bf16) => Some(ScalarKind::Bf16),
                        _ => None,
                    };
                    if let (Some(expected), Some(Ok(weights))) = (expected, kinds.get(1))
                        && (weights.scalar != expected || weights.lanes.is_some())
                    {
                        return Err(missing_fact(
                            span,
                            E_INVALID_ARGS,
                            "attention projection weight encoding differs from layout",
                        ));
                    }
                }
                // These recipes carry the input encoding through to the result. Preserve
                // declared types in the signature, then reject mismatches before skipping.
                if matches!(
                    &unit.plan,
                    CollectionKernelPlan::SsmConv1d(_) | CollectionKernelPlan::SsmScan(_)
                ) || matches!(&unit.plan, CollectionKernelPlan::BatchedAttention(plan)
                    if matches!(plan.kind,
                        radix_kir_lower::kernel_plan::BatchedAttentionKind::Scores
                            | radix_kir_lower::kernel_plan::BatchedAttentionKind::Softmax))
                {
                    if let (Some(Ok(input)), Some(Ok(output))) = (kinds.first(), kinds.last())
                        && input != output
                    {
                        return Err(missing_fact(
                            span,
                            E_INVALID_ARGS,
                            "empty kernel output encoding differs from input",
                        ));
                    }
                }
                if let CollectionKernelPlan::SharedInputGemv(_) = &unit.plan {
                    for kind in kinds.iter().flatten() {
                        if !matches!(
                            kind.scalar,
                            ScalarKind::F32 | ScalarKind::F16 | ScalarKind::Bf16
                        ) || kind.lanes.is_some()
                        {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "shared GEMV requires scalar f32, f16, or bf16 buffers",
                            ));
                        }
                    }
                }
                if let CollectionKernelPlan::ScatterAdd(plan) = &unit.plan {
                    use radix_mir::MirScalarLayout;
                    let ids = match plan.ids_layout {
                        MirScalarLayout::I32 => ScalarKind::I32,
                        MirScalarLayout::U32 => ScalarKind::U32,
                        _ => {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "invalid scatter-add ID layout",
                            ));
                        }
                    };
                    let element = match plan.element_layout {
                        MirScalarLayout::F16 => ScalarKind::F16,
                        MirScalarLayout::Bf16 => ScalarKind::Bf16,
                        MirScalarLayout::F32 => ScalarKind::F32,
                        MirScalarLayout::F64 => ScalarKind::F64,
                        _ => {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "invalid scatter-add element layout",
                            ));
                        }
                    };
                    for (slot, resource) in unit.resources.iter().enumerate() {
                        let expected = if resource.access == MirKernelResourceAccess::Read
                            && shapes[slot].len() == 1
                        {
                            ids
                        } else {
                            element
                        };
                        if let Some(Ok(kind)) = kinds.get(slot)
                            && (kind.scalar != expected || kind.lanes.is_some())
                        {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "scatter-add resource encoding differs from plan",
                            ));
                        }
                    }
                }
                if matches!(unit.plan, CollectionKernelPlan::Rope(_)) {
                    if !self.kir_rope_operands.contains_key(&unit.entry) {
                        return Err(not_yet(span, "empty RoPE without recognized operands"));
                    }
                    self.check_rope_launch(unit, args, &genus_bindings, sources, &shapes, span)?;
                }
                // The geometry sees scalar epsilon and rank-one tensors as buffers;
                // inspect the actual values before treating an affine input as optional.
                if matches!(
                    unit.plan,
                    CollectionKernelPlan::LayerNormalization(_)
                        | CollectionKernelPlan::RmsNormalization(_)
                ) {
                    let output_slot = unit
                        .resources
                        .iter()
                        .position(|r| r.access != MirKernelResourceAccess::Read)
                        .ok_or_else(|| {
                            missing_fact(span, E_INVALID_ARGS, "normalization has no output")
                        })?;
                    for (slot, resource) in unit.resources.iter().enumerate().skip(1) {
                        if slot != output_slot
                            && resource.access == MirKernelResourceAccess::Read
                            && resource.version.element_ty != unit.resources[0].version.element_ty
                            && resolve_resource_value(
                                slot,
                                resource,
                                args,
                                sources,
                                &genus_bindings,
                            )
                            .is_some_and(|(_, value)| matches!(value, Value::Tensor(_)))
                        {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "normalization affine element type differs from input",
                            ));
                        }
                    }
                    let affine: Vec<&[u64]> = unit
                        .resources
                        .iter()
                        .enumerate()
                        .skip(1)
                        .filter(|(slot, resource)| {
                            *slot != output_slot && resource.access == MirKernelResourceAccess::Read
                        })
                        .filter_map(|(slot, resource)| {
                            resolve_resource_value(slot, resource, args, sources, &genus_bindings)
                                .filter(|(_, value)| matches!(value, Value::Tensor(_)))
                                .and_then(|_| shapes.get(slot).map(Vec::as_slice))
                        })
                        .collect();
                    check_runtime_row_normalization_shapes(
                        "normalization",
                        &shapes[0],
                        &shapes[output_slot],
                        &affine,
                    )
                    .map_err(|message| missing_fact(span, E_INVALID_ARGS, message))?;
                }
                let tensors: Vec<usize> = args
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| matches!(v, Value::Tensor(_)).then_some(i))
                    .collect();
                if sources.is_none() && tensors.len() > unit.resources.len() {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "kernel call has more tensor arguments than device resources",
                    ));
                }
                refuse_written_overlap(
                    unit,
                    kinds,
                    &tensors,
                    args,
                    &genus_bindings,
                    sources,
                    span,
                )?;
                let mut next_genus = 0;
                let mut outputs = Vec::new();
                for (slot, resource) in unit.resources.iter().enumerate() {
                    while let Some(genus) = genus_args
                        .get(next_genus)
                        .filter(|genus| genus.binding < resource.binding.binding)
                    {
                        self.genus_bytes(genus, args, &unit.entry, span)?;
                        next_genus += 1;
                    }
                    let kind = kinds[slot].as_ref().map_err(|unsupported| {
                        let mut error =
                            missing_fact(span, E_DEVICE_UNSUPPORTED, unsupported.message.clone());
                        if let Some(width) = unsupported.vector_width {
                            error
                                .args
                                .push(("vector_width".to_owned(), width.to_string()));
                        }
                        if let Some(reason) = &unsupported.reason {
                            error.args.push(("reason".to_owned(), reason.clone()));
                        }
                        error
                    })?;
                    if matches!(kind.scalar, ScalarKind::PackedWord { .. })
                        && resource.access != MirKernelResourceAccess::Read
                    {
                        return Err(missing_fact(
                            span,
                            E_DEVICE_UNSUPPORTED,
                            "packed resources are read-only",
                        ));
                    }
                    match resolve_resource_value(slot, resource, args, sources, &genus_bindings) {
                        Some((_, Value::Tensor(tensor))) => {
                            if let (Some(actual), Some(expected)) =
                                (tensor.borrow().data.kind(), dense_kind_of(*kind))
                                && actual != expected
                            {
                                return Err(session_residency::tensor_encoding_error(span));
                            }
                            if tensor.borrow().is_contiguous() {
                                self.validate_streamed_tensor(&tensor, *kind, span)?;
                                if tensor.borrow().device_residency().is_none() {
                                    session_residency::encode_upload(
                                        *kind,
                                        &tensor.borrow().data,
                                        span,
                                    )?;
                                }
                            } else if resource.access == MirKernelResourceAccess::Read
                                && tensor.borrow().data.packed_facts().is_none()
                            {
                                if let Some((token, true)) = tensor.borrow().device_residency() {
                                    let len = tensor.borrow().data.len();
                                    self.make_host_current(token, 0..len)?;
                                    tensor
                                        .borrow()
                                        .mark_device_resident(token, hook.clone(), true);
                                }
                                let values = tensor.borrow().logical_values().ok_or_else(|| missing_fact(span, E_INVALID_ARGS, "kernel tensor argument's non-contiguous view cannot be read for binding"))?;
                                kind.encode(&values, &mut Vec::new()).ok_or_else(|| {
                                    session_residency::tensor_encoding_error(span)
                                })?;
                            } else {
                                return Err(not_yet(
                                    span,
                                    "kernel tensor argument is a non-contiguous view",
                                ));
                            }
                        }
                        Some((
                            _,
                            value @ (Value::Int(_)
                            | Value::UInt(_)
                            | Value::Float(_)
                            | Value::Bool(_)),
                        )) => {
                            encode_scalar_slot(&value, *kind, &mut Vec::new(), &unit.entry, span)?;
                        }
                        Some((_, value @ Value::Vector(_))) => {
                            encode_vector_slot(&value, *kind, &mut Vec::new(), &unit.entry, span)?;
                        }
                        _ if resource.access == MirKernelResourceAccess::Read => {
                            return Err(missing_fact(
                                span,
                                E_INVALID_ARGS,
                                "kernel call is missing a tensor argument for a read resource",
                            ));
                        }
                        _ => {
                            let shape = &shapes[slot];
                            let count = shape
                                .iter()
                                .try_fold(1_u64, |n, extent| n.checked_mul(*extent))
                                .and_then(|n| usize::try_from(n).ok())
                                .ok_or_else(|| {
                                    missing_fact(
                                        span,
                                        E_INVALID_ARGS,
                                        "kernel output shape overflows",
                                    )
                                })?;
                            let dims: Vec<i64> = shape
                                .iter()
                                .map(|extent| i64::try_from(*extent).unwrap_or(i64::MAX))
                                .collect();
                            let host = if let Some(storage) = self.fresh_storage(
                                *kind,
                                resource.version.element_ty.semantic_id(),
                                count,
                            ) {
                                TensorValue::try_contiguous_typed(storage, dims)
                            } else {
                                let values =
                                    zero_elements(*kind, count).map_err(|unsupported| {
                                        missing_fact(
                                            span,
                                            E_DEVICE_UNSUPPORTED,
                                            unsupported.message,
                                        )
                                    })?;
                                TensorValue::try_contiguous(values, dims)
                            }
                            .ok_or_else(|| {
                                missing_fact(span, E_INVALID_ARGS, "empty kernel output shape")
                            })?;
                            outputs.push(if host.shape.is_empty() {
                                host.data.get(0).ok_or_else(|| {
                                    missing_fact(
                                        span,
                                        E_INVALID_ARGS,
                                        "kernel scalar result is empty",
                                    )
                                })?
                            } else {
                                Value::Tensor(Rc::new(RefCell::new(host)))
                            });
                        }
                    }
                }
                for genus in &genus_args[next_genus..] {
                    self.genus_bytes(genus, args, &unit.entry, span)?;
                }
                // Empty contractions have a nonempty output: clear exactly the bound view
                // after every ordinary argument and encoding check has succeeded.
                if matches!(
                    unit.plan,
                    CollectionKernelPlan::TiledMatMul(_)
                        | CollectionKernelPlan::QuantizedMatMul(_)
                        | CollectionKernelPlan::GroupedMatMul(_)
                ) && shapes[2].iter().all(|&extent| extent != 0)
                {
                    let resource = &unit.resources[2];
                    if let Some((_, Value::Tensor(tensor))) =
                        resolve_resource_value(2, resource, args, sources, &genus_bindings)
                    {
                        let kind = *kinds[2].as_ref().map_err(|error| {
                            missing_fact(span, E_DEVICE_UNSUPPORTED, error.message.clone())
                        })?;
                        let (token, offset, len, _) = self.bind_tensor_with_layout(
                            &tensor,
                            kind,
                            Some((&unit.entry, resource)),
                            span,
                            0,
                            None,
                        )?;
                        let handle = self
                            .residency
                            .get(token.0)
                            .and_then(|entry| match entry {
                                Residency::Resident(state) => Some(state.handle),
                                Residency::Streamed(_) => None,
                            })
                            .ok_or_else(|| {
                                missing_fact(span, E_INVALID_ARGS, "matmul output is not resident")
                            })?;
                        self.settlement_proven = false;
                        self.session
                            .clear_range(handle, offset, len)
                            .map_err(|error| device_error(span, &error))?;
                        tensor
                            .borrow()
                            .mark_device_resident(token, Rc::clone(&hook), false);
                    }
                }
                return Ok(match outputs.len() {
                    0 => None,
                    1 => outputs.pop(),
                    _ => Some(Value::Tuple(outputs)),
                });
            }
        }

        let stream_decision = self.stream_decision(unit, kinds, args, &genus_bindings, sources);
        let stream_plan = self.stream_plan(
            unit,
            kinds,
            args,
            &genus_bindings,
            sources,
            &stream_decision,
        );
        self.record_stream_decision(&unit.entry, stream_decision);

        // Scalars/vectors occupy their own data-resource slots rather than a trailing scalar
        // list. Struct arguments have reflected bindings but no data-resource row, so without
        // explicit resource sources the argument index must include every preceding struct.
        let mut tensors = std::mem::take(&mut self.scratch.dispatch_tensors);
        tensors.clear();
        tensors.extend(
            args.iter()
                .enumerate()
                .filter(|(_, value)| matches!(value, Value::Tensor(_)))
                .map(|(index, _)| index),
        );
        if sources.is_none() && tensors.len() > unit.resources.len() {
            self.scratch.dispatch_tensors = tensors;
            return Err(missing_fact(
                span,
                E_INVALID_ARGS,
                "kernel call has more tensor arguments than device resources",
            ));
        }
        // Fail closed before any upload or launch: a written binding must not
        // overlap another binding of the same backing storage.
        let overlap =
            refuse_written_overlap(unit, kinds, &tensors, args, &genus_bindings, sources, span);
        self.scratch.dispatch_tensors = tensors;
        overlap?;
        // `shapes` collects every resource's call-site shape, count-one slots
        // included: the launch geometry, the extent scalars and the run-time
        // matmul and gather checks below all read it.
        let mut shapes: Vec<Vec<u64>> = Vec::with_capacity(unit.resources.len());
        let mut bound = std::mem::take(&mut self.scratch.dispatch_bound);
        bound.clear();
        let mut written_args: Vec<(usize, DeviceToken)> = Vec::new();
        // `(arg_slot, launch_position, resource_slot)` for caller-supplied `mut`
        // tensor arguments written by a streamed launch (never whole-allocated).
        // For a selected KIR class admission requires single geometry and a
        // single SplitLanes stage. Its ring buffers replace these placeholders;
        // ordinary launches must never consume them (the id is invalid too).
        let mut streamed_written_args: Vec<(usize, usize, usize)> = Vec::new();
        // Every written tensor binding, for the launch's span proof.
        let mut written_bindings = std::mem::take(&mut self.scratch.dispatch_written_bindings);
        written_bindings.clear();
        let mut outputs: Vec<(DeviceToken, TensorValue)> = Vec::new();
        // `(host_tensor, launch_position, resource_slot)` for fresh outputs of a
        // streamed launch (never whole-allocated).
        let mut streamed_outputs: Vec<(TensorValue, usize, usize)> = Vec::new();
        let mut next_genus = 0;
        // The launch's reserved working set starts at the fault arena's reservation floor.
        // Pre-plan all tensor and fresh-output layouts across the launch in one two-pass batch
        // so pairs of large slab candidates promote together instead of OOMing as Replica + Slab.
        let reserved_floor = self.faults.reserved_arena_floor(&unit.entry);
        let has_planned_layouts = self.plan_launch_layouts(
            unit,
            kinds,
            args,
            &genus_bindings,
            sources,
            span,
            reserved_floor,
        );
        let mut reserved_bytes = reserved_floor;
        for (slot, resource) in unit.resources.iter().enumerate() {
            // Pack every genus parameter bound below this resource, at its own
            // launch slot.
            while let Some(genus) = genus_args
                .get(next_genus)
                .filter(|genus| genus.binding < resource.binding.binding)
            {
                bound.push(self.genus_slot(genus, args, &unit.entry, span)?);
                next_genus += 1;
            }
            let resolved = resolve_resource_value(slot, resource, args, sources, &genus_bindings);
            let value = resolved.as_ref().map(|(_, value)| value);
            let kind = match &kinds[slot] {
                Ok(kind) => *kind,
                Err(unsupported) => {
                    let mut error =
                        missing_fact(span, E_DEVICE_UNSUPPORTED, unsupported.message.clone());
                    if let Some(width) = unsupported.vector_width {
                        error
                            .args
                            .push(("vector_width".to_owned(), width.to_string()));
                    }
                    if let Some(reason) = &unsupported.reason {
                        error.args.push(("reason".to_owned(), reason.clone()));
                    }
                    return Err(error);
                }
            };
            if matches!(kind.scalar, ScalarKind::PackedWord { .. })
                && resource.access != MirKernelResourceAccess::Read
            {
                let mut error =
                    missing_fact(span, E_DEVICE_UNSUPPORTED, "packed resources are read-only");
                error.args.extend([
                    ("code".to_owned(), "SEM008".to_owned()),
                    (
                        "reason".to_owned(),
                        "packed_tensor_write_not_supported".to_owned(),
                    ),
                ]);
                return Err(error);
            }
            if let Some(
                value @ (Value::Int(_) | Value::UInt(_) | Value::Float(_) | Value::Bool(_)),
            ) = value
            {
                shapes.push(vec![1]); // count-one resource
                let mut scratch = std::mem::take(&mut self.scratch.encode);
                scratch.clear();
                let result = encode_scalar_slot(value, kind, &mut scratch, &unit.entry, span)
                    .and_then(|()| self.scalar_slot_for(&scratch, &unit.entry, span));
                self.scratch.encode = scratch;
                bound.push(result?);
                continue;
            }
            // A by-value vector parameter (`vf32[4]`) is a count-one resource
            // whose element is the vector: the lanes pack tightly at the
            // resource's own slot, exactly like a scalar's bytes (the same
            // rule as a genus parameter).
            if let Some(value @ Value::Vector(_)) = value {
                shapes.push(vec![1]);
                let mut scratch = std::mem::take(&mut self.scratch.encode);
                scratch.clear();
                let result = encode_vector_slot(value, kind, &mut scratch, &unit.entry, span)
                    .and_then(|()| self.scalar_slot_for(&scratch, &unit.entry, span));
                self.scratch.encode = scratch;
                bound.push(result?);
                continue;
            }
            if let Some((arg_slot, Value::Tensor(tensor))) = resolved {
                if self.metal_candidates.contains_key(&unit.entry)
                    && resource.access == MirKernelResourceAccess::Read
                    && matches!((slot, kind.width()), (1, 4) | (2, 1))
                    && let Some(bytes) = u64::try_from(tensor.borrow().data.len())
                        .ok()
                        .and_then(|n| n.checked_mul(kind.width() as u64))
                    && bytes > 0
                {
                    self.session.watch_first_upload_size(bytes);
                }
                if stream_plan
                    .as_ref()
                    .is_some_and(|plan| plan.covers_argument(bound.len()))
                {
                    let (shape, span_bytes) = self.validate_streamed_tensor(&tensor, kind, span)?;
                    let position = bound.len();
                    if resource.access != MirKernelResourceAccess::Read {
                        streamed_written_args.push((arg_slot, position, slot));
                        written_bindings.push(WrittenBinding {
                            position,
                            binding: resource.binding.binding,
                            slot,
                            span_bytes,
                            width: kind.width() as u64,
                        });
                    }
                    shapes.push(shape);
                    bound.push(LaunchSlot::Buffer {
                        id: u64::MAX,
                        offset: 0,
                        span_bytes,
                    });
                } else {
                    let shape = call_shape_from_dims(&tensor.borrow().shape).ok_or_else(|| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            "tensor argument has a negative extent",
                        )
                    })?;
                    let planned_layout = if has_planned_layouts {
                        self.scratch.planned_layouts[slot].take()
                    } else {
                        None
                    };
                    let (token, offset_bytes, span_bytes, occupied) = self
                        .bind_tensor_with_layout(
                            &tensor,
                            kind,
                            Some((&unit.entry, resource)),
                            span,
                            reserved_bytes,
                            planned_layout,
                        )?;
                    reserved_bytes += occupied;
                    if resource.access != MirKernelResourceAccess::Read {
                        written_args.push((arg_slot, token));
                        written_bindings.push(WrittenBinding {
                            position: bound.len(),
                            binding: resource.binding.binding,
                            slot,
                            span_bytes,
                            width: kind.width() as u64,
                        });
                    }
                    shapes.push(shape);
                    bound.push(LaunchSlot::Buffer {
                        id: token.0,
                        offset: offset_bytes,
                        span_bytes,
                    });
                }
            } else if resource.access == MirKernelResourceAccess::Read {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "kernel call is missing a tensor argument for a read resource",
                ));
            } else {
                // Every fresh output is its own Write resource, so a kernel
                // that returns a tuple (a gradient companion) collects one
                // here per element, in resource order.
                // The result shape is the program's: use the kernel's
                // declared result dims when present. A run-time matmul has
                // no compile-time result shape; its `[m, n]` comes from the
                // operand shapes bound before it. Runtime row recipes that
                // preserve their operand shape use that exact shape law.
                let shape = self.fresh_output_shape(unit, resource, &shapes, span)?;
                let count = shape
                    .iter()
                    .try_fold(1_u64, |acc, e| acc.checked_mul(*e))
                    .ok_or_else(|| {
                        missing_fact(span, E_INVALID_ARGS, "kernel output shape overflows")
                    })?;
                let len = usize::try_from(count).map_err(|_| {
                    missing_fact(span, E_INVALID_ARGS, "kernel output shape overflows")
                })?;
                let span_bytes = count * kind.width() as u64;
                let dims: Vec<i64> = shape
                    .iter()
                    .map(|e| i64::try_from(*e).unwrap_or(i64::MAX))
                    .collect();
                // All admitted output element kinds begin as deferred zeros;
                // vector lanes remain independent when their host twin is
                // first read or materialized.
                let host = match self.fresh_storage(
                    kind,
                    resource.version.element_ty.semantic_id(),
                    len,
                ) {
                    Some(storage) => TensorValue::try_contiguous_typed(storage, dims),
                    None => {
                        let lanes = zero_elements(kind, len).map_err(|unsupported| {
                            let mut error =
                                missing_fact(span, E_DEVICE_UNSUPPORTED, unsupported.message);
                            if let Some(reason) = unsupported.reason {
                                error.args.push(("reason".to_owned(), reason));
                            }
                            error
                        })?;
                        TensorValue::try_contiguous(lanes, dims)
                    }
                }
                .ok_or_else(|| {
                    missing_fact(span, E_INVALID_ARGS, "kernel output shape is invalid")
                })?;
                if stream_plan
                    .as_ref()
                    .is_some_and(|plan| plan.covers_argument(bound.len()))
                {
                    let position = bound.len();
                    shapes.push(shape);
                    written_bindings.push(WrittenBinding {
                        position,
                        binding: resource.binding.binding,
                        slot,
                        span_bytes,
                        width: kind.width() as u64,
                    });
                    bound.push(LaunchSlot::Buffer {
                        id: u64::MAX,
                        offset: 0,
                        span_bytes,
                    });
                    streamed_outputs.push((host, position, slot));
                } else {
                    let planned_layout = if has_planned_layouts {
                        self.scratch.planned_layouts[slot].take()
                    } else {
                        None
                    };
                    let layout = match planned_layout {
                        Some(planned) => planned,
                        None => self.wanted_layout(
                            resource,
                            &dims_of(&shape),
                            span_bytes,
                            true,
                            reserved_bytes,
                        ),
                    }
                    .unwrap_or_else(Layout::replica);
                    let handle = match &layout {
                        Layout::Replica { forced_by: None } => self.session.alloc(span_bytes),
                        _ => self.session.alloc_laid_out(span_bytes, &layout),
                    }
                    .map_err(|e| device_error(span, &e))?;
                    self.reserve_output_spare(span_bytes, &layout, span)?;
                    reserved_bytes += span_plan::layout_occupancy_bytes(
                        Some(&layout),
                        span_bytes,
                        self.placement
                            .as_ref()
                            .map_or(0, span_plan::PlacementPlan::partitions),
                    );
                    let token = DeviceToken(handle.id());
                    self.residency.insert(
                        token.0,
                        Residency::Resident(BufferState {
                            handle,
                            kind,
                            len,
                            data: Arc::downgrade(&host.data),
                            layout: layout.kind(),
                            laid_out_by: unit.entry.clone(),
                        }),
                    );
                    host.data.watch_release(&self.releases, token.0);
                    shapes.push(shape);
                    written_bindings.push(WrittenBinding {
                        position: bound.len(),
                        binding: resource.binding.binding,
                        slot,
                        span_bytes,
                        width: kind.width() as u64,
                    });
                    bound.push(LaunchSlot::Buffer {
                        id: token.0,
                        offset: 0,
                        span_bytes,
                    });
                    outputs.push((token, host));
                }
            }
        }

        for genus in &genus_args[next_genus..] {
            bound.push(self.genus_slot(genus, args, &unit.entry, span)?);
        }

        // A whole-grid reduction over an empty source folds nothing: its
        // result is its `coalesce` fallback, stored here from the run-time
        // extent without a launch.
        let virtual_grouped = matches!(
            unit.plan,
            CollectionKernelPlan::GridReduce {
                virtual_extents: Some(_),
                group_shape: Some(_),
                ..
            }
        );
        if !virtual_grouped
            && grid_source_empty(&unit.plan, &shapes)
            && matches!(
                &unit.plan,
                CollectionKernelPlan::GridReduce {
                    virtual_extents: Some(_),
                    ..
                }
            )
            && self.result_layouts.get(&unit.entry).is_some_and(|layout| {
                layout.presence == Some(radix_mir::abi::ResultPresence::DeviceCell)
            })
        {
            self.scratch.dispatch_bound = bound;
            self.scratch.dispatch_written_bindings = written_bindings;
            return Ok(Some(Value::Nil));
        }
        if !virtual_grouped
            && matches!(unit.plan, CollectionKernelPlan::GridReduce { .. })
            && matches!(
                launch_stages_for_call(unit, &shapes),
                Ok(LaunchStages::Empty)
            )
        {
            let empty_result =
                self.store_empty_reduction(unit, kinds, &genus_bindings, &bound, span);
            self.scratch.dispatch_bound = bound;
            self.scratch.dispatch_written_bindings = written_bindings;
            if let Some(value) = empty_result? {
                return Ok(Some(value));
            }
            return self.finish_dispatch(unit, args, written_args, outputs, hook, span);
        }

        // Every lane may write its corresponding output element. Refuse an undersized
        // written resource before launch rather than rely on a device fault to preserve a
        // complete output. Reflected extent inputs are appended after plan-owned scratch.
        //
        // An authored `thread group` launches one workgroup per outer-prefix coordinate
        // (`group_outer_axes`), so group-scoped writes (row maxima, totals, …) cover that
        // prefix product. Inner-loop and unknown writes still require the full source count.
        if let CollectionKernelPlan::LaneGrid {
            source_resource,
            head_axes,
            group_outer_axes,
            ..
        } = &unit.plan
        {
            let product = |shape: &[u64]| {
                shape
                    .iter()
                    .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
                    .ok_or_else(|| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!("kernel `{}`: shape element count overflows", unit.entry),
                        )
                    })
            };
            let source = source_resource.and_then(|index| shapes.get(index));
            let domain = if !head_axes.is_empty() {
                lane_head_elements(head_axes, &shapes)
                    .map_err(|error| geometry_refusal(span, &error, E_INVALID_ARGS))?
            } else if let Some(outer_axes) = *group_outer_axes {
                let source = source.ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: lane source resource is missing", unit.entry),
                    )
                })?;
                let prefix = source.get(..usize::from(outer_axes)).ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: group prefix exceeds source rank", unit.entry),
                    )
                })?;
                product(prefix)?
            } else {
                let source = source.ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: lane source resource is missing", unit.entry),
                    )
                })?;
                product(source)?
            };
            for (slot, resource) in unit.resources.iter().enumerate() {
                let domain = if group_outer_axes.is_some()
                    && self
                        .group_full_writes
                        .get(&function)
                        .is_none_or(|writes| writes.contains(&resource.binding.binding))
                {
                    let source = source.ok_or_else(|| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!("kernel `{}`: lane source resource is missing", unit.entry),
                        )
                    })?;
                    product(source)?
                } else {
                    domain
                };
                let covered = product(&shapes[slot])?;
                if resource.access != MirKernelResourceAccess::Read && covered < domain {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: written argument {slot} has {covered} elements but the lane domain is {domain}",
                            unit.entry
                        ),
                    ));
                }
            }
        }
        // Whole-grid reduction: the dispatcher-owned partials scratch
        // sits after the declared bindings and before the tensor extents.
        // Launch slots are positional, so pushing it here puts it at its
        // `PartialsScratch` binding. The lane-domain cover check above does
        // not apply: the destination of a reduction is a small tensor.
        let mut partials_position = None;
        let mut prefix_position = None;
        // A scan whose launch KIR owns declares its own scratch.
        let scan_layout = if matches!(unit.plan, CollectionKernelPlan::Scan { .. })
            && !self.kir.contains_key(&unit.entry)
        {
            Some(
                scan_layout_for_call(unit, &shapes)
                    .map_err(|error| geometry_refusal(span, &error, E_INVALID_ARGS))?,
            )
        } else {
            None
        };
        if let Some(layout) = scan_layout {
            let prefix = self.scan_prefix_buffer(&unit.entry, layout.prefix_bytes, span)?;
            let partials = if let Some(handle) = self.partials.get(&unit.entry) {
                *handle
            } else {
                let handle = self
                    .session
                    .alloc(layout.partials_bytes)
                    .map_err(|error| device_error(span, &error))?;
                self.partials.insert(unit.entry.clone(), handle);
                handle
            };
            prefix_position = Some(bound.len());
            bound.push(LaunchSlot::Buffer {
                id: prefix.id(),
                offset: 0,
                span_bytes: layout.prefix_bytes,
            });
            partials_position = Some(bound.len());
            bound.push(LaunchSlot::Buffer {
                id: partials.id(),
                offset: 0,
                span_bytes: layout.partials_bytes,
            });
        }
        // A grid reduction whose launch KIR owns declares its own partials
        // scratch; an empty source never reaches KIR and keeps the old path.
        if let CollectionKernelPlan::GridReduce { partial_layout, .. } = &unit.plan
            && !(self.kir.contains_key(&unit.entry)
                && (!grid_source_empty(&unit.plan, &shapes) || virtual_grouped))
        {
            let bytes = unit
                .plan
                .grid_reduce_partial_slots()
                .and_then(|slots| slots.checked_mul(u64::from(partial_layout.element_bytes())))
                .ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "grouped reduction scratch size overflows",
                    )
                })?;
            let handle = if let Some(handle) = self.partials.get(&unit.entry) {
                *handle
            } else {
                let handle = self
                    .session
                    .alloc(bytes)
                    .map_err(|e| device_error(span, &e))?;
                self.partials.insert(unit.entry.clone(), handle);
                handle
            };
            partials_position = Some(bound.len());
            bound.push(LaunchSlot::Buffer {
                id: handle.id(),
                offset: 0,
                span_bytes: bytes,
            });
        }
        // Runtime matmul validates inner dimensions, batch-prefix sharing, and the complete
        // output shape before launch; rank-one right operands produce vectors, not matrices.
        // Binding may already have allocated/uploaded buffers, so refusal is not a rollback.
        let logical = match &unit.plan {
            CollectionKernelPlan::TiledMatMul(plan) => matmul_operand_shapes(plan, &shapes),
            _ => Cow::Borrowed(shapes.as_slice()),
        };
        if let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan
            && matches!(plan.dims, MatMulDims::Runtime { .. })
            && let [left, right, out, ..] = &*logical
        {
            check_matmul_runtime_shapes(left, right, out).map_err(|message| {
                let mut error = missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {message}", unit.entry),
                );
                if let ([_, left_k], Some((_, right_k, _))) =
                    (left.as_slice(), matmul_right_extents(right))
                    && *left_k != right_k
                {
                    error.args.push((
                        "shape_issue".to_owned(),
                        "matmul_inner_dimension_mismatch".to_owned(),
                    ));
                }
                error
            })?;
        }
        // KIR indexes updates with the ID count and result width. Validate
        // their runtime pairing before either stage can touch device memory.
        if let CollectionKernelPlan::ScatterAdd(plan) = &unit.plan {
            radix_kir_lower::device_program::launch_geometry::check_scatter_add_shapes(
                plan, unit, &shapes,
            )
            .map_err(|message| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {message}", unit.entry),
                )
            })?;
        }
        if let CollectionKernelPlan::Indexed(plan) = &unit.plan {
            let mut bindings: Vec<_> = unit.resources.iter().zip(&shapes).collect();
            bindings.sort_by_key(|(resource, _)| resource.binding.binding);
            let logical_shapes: Vec<_> =
                bindings.iter().map(|(_, shape)| shape.as_slice()).collect();
            plan.check_shapes(&logical_shapes).map_err(|message| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {message}", unit.entry),
                )
            })?;
        }
        // A run-time elementwise expression reads same-shape operands at the
        // result's position and trailing-suffix reads modulo their extent;
        // reject incompatible call shapes before any launch.
        if matches!(unit.plan, CollectionKernelPlan::Elementwise) {
            check_elementwise_runtime_shapes(&unit.resources, &shapes).map_err(|message| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {message}", unit.entry),
                )
            })?;
        }
        // Run-time row softmax reads its extents from the input, so the
        // destination must have exactly the same positive shape. Validate
        // before encoding a launch: otherwise a mismatched destination can
        // leave output unwritten or let the kernel address beyond it.
        if let CollectionKernelPlan::RowSoftmax(plan) = &unit.plan
            && matches!(
                plan.dims,
                radix_kir_lower::kernel_plan::RowOpDims::Runtime { .. }
            )
        {
            let operands = shapes.get(..2).ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: row softmax is missing an input or output",
                        unit.entry
                    ),
                )
            })?;
            check_runtime_row_softmax_shapes(&operands[0], &operands[1]).map_err(|message| {
                let mut error = missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {message}", unit.entry),
                );
                error.args.push((
                    "shape_issue".to_owned(),
                    "row_softmax_invalid_runtime_shape".to_owned(),
                ));
                error
            })?;
        }
        // Runtime row normalization consumes rank-one or rank-two rows. Its output must
        // retain the input shape, and every affine vector must match the run-time row width.
        // Dynamic scalar epsilon operands (when present) are not affine tensors and are
        // deliberately excluded by inspecting the original call arguments below.
        let normalization = match &unit.plan {
            CollectionKernelPlan::RmsNormalization(plan)
                if matches!(
                    plan.dims,
                    radix_kir_lower::kernel_plan::RowOpDims::Runtime { .. }
                ) =>
            {
                Some(("rms norm", "rms_norm_invalid_runtime_shape"))
            }
            CollectionKernelPlan::LayerNormalization(plan)
                if matches!(
                    plan.dims,
                    radix_kir_lower::kernel_plan::RowOpDims::Runtime { .. }
                ) =>
            {
                Some(("layer norm", "layer_norm_invalid_runtime_shape"))
            }
            _ => None,
        };
        if let Some((operation, issue)) = normalization {
            let output_slot = unit
                .resources
                .iter()
                .position(|resource| resource.access != MirKernelResourceAccess::Read)
                .ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: {operation} has no output resource",
                            unit.entry
                        ),
                    )
                })?;
            let input = shapes.first().ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {operation} is missing its input", unit.entry),
                )
            })?;
            let output = shapes.get(output_slot).ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: {operation} is missing its output shape",
                        unit.entry
                    ),
                )
            })?;
            let affine_inputs: Vec<&[u64]> = unit
                .resources
                .iter()
                .enumerate()
                .take(output_slot)
                .skip(1)
                .filter(|(_, resource)| resource.access == MirKernelResourceAccess::Read)
                .filter_map(|(slot, resource)| {
                    resolve_resource_value(slot, resource, args, sources, &genus_bindings)
                        .filter(|(_, value)| matches!(value, Value::Tensor(_)))
                        .and_then(|_| shapes.get(slot).map(Vec::as_slice))
                })
                .collect();
            check_runtime_row_normalization_shapes(operation, input, output, &affine_inputs)
                .map_err(|message| {
                    let mut error = missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: {message}", unit.entry),
                    );
                    error
                        .args
                        .push(("shape_issue".to_owned(), issue.to_owned()));
                    error
                })?;
        }
        // Run-time gather: the ids count rows and the table width
        // sets the row width, so the output must be `[T, D]`, checked on the
        // call-site shapes before any launch. No silent reshape.
        if let CollectionKernelPlan::Gather(plan) = &unit.plan
            && (plan.table_rows.is_runtime()
                || plan.table_cols.is_runtime()
                || plan.id_count.is_runtime())
        {
            let operands = shapes.get(..3).ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: gather is missing an operand", unit.entry),
                )
            })?;
            check_gather_runtime_shapes(&operands[0], &operands[1], &operands[2]).map_err(
                |message| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: {message}", unit.entry),
                    )
                },
            )?;
        }
        // Validate RoPE before launch.
        self.check_rope_launch(unit, args, &genus_bindings, sources, &shapes, span)?;
        // A fused attention call's operands must agree with its plan and
        // with each other before any launch: the GPU kernel indexes K, V and
        // the output from the plan's strides and checks nothing itself.
        if let Some(check) = self.kir_attention.get(&unit.entry) {
            let shape_of = |binding: u32| {
                unit.resources
                    .iter()
                    .position(|resource| resource.binding.binding == binding)
                    .and_then(|slot| shapes.get(slot))
                    .map(Vec::as_slice)
            };
            check_attention_runtime_shapes(check, shape_of).map_err(|message| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("kernel `{}`: {message}", unit.entry),
                )
            })?;
        }
        // A kernel whose launch KIR owns: its class program states the
        // launch, the extents and the split; no planner geometry is read.
        // An empty reduction source launches nothing: the existing path
        // answers it from the `coalesce` value.
        let empty_grid_source = grid_source_empty(&unit.plan, &shapes);
        if matches!(
            &unit.plan,
            CollectionKernelPlan::GridReduce {
                virtual_extents: Some(_),
                ..
            }
        ) && !self.kir.contains_key(&unit.entry)
        {
            return Err(not_yet(span, "virtual grid reduction requires KIR"));
        }
        if let Some(classes) = self
            .kir
            .get(&unit.entry)
            .filter(|_| !empty_grid_source || virtual_grouped)
            .cloned()
        {
            let streamed = self.launch_kir(
                function,
                unit,
                &classes,
                &shapes,
                &bound,
                span,
                stream_plan.as_ref(),
            );
            self.scratch.dispatch_bound = bound;
            self.scratch.dispatch_written_bindings = written_bindings;
            let streamed = streamed?;
            let window_ns = u64::try_from(encode_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let blocked_ns = self
                .session
                .blocking_wait_ns()
                .saturating_sub(waited_before);
            self.record_encode_timing(window_ns, blocked_ns);
            if let Some(outcome) = streamed {
                return self.finish_stream(
                    unit,
                    kinds,
                    args,
                    streamed_written_args,
                    streamed_outputs,
                    outcome,
                    span,
                );
            }
            if stream_plan.is_some() {
                return Err(impossible(
                    span,
                    format!(
                        "kernel `{}`: planned stream launch did not execute through stream_lanes",
                        unit.entry
                    ),
                ));
            }
            return self.finish_dispatch(unit, args, written_args, outputs, hook, span);
        }
        if stream_plan.is_some() {
            self.scratch.dispatch_bound = bound;
            self.scratch.dispatch_written_bindings = written_bindings;
            return Err(impossible(
                span,
                format!(
                    "kernel `{}`: planned stream launch has no KIR stage",
                    unit.entry
                ),
            ));
        }
        let extent_layout = self.extents.get(&unit.entry).cloned();
        let extents = extent_layout.as_deref().unwrap_or(&[]);
        for extent in extents {
            let value = unit
                .resources
                .iter()
                .position(|resource| resource.binding.binding == extent.tensor_binding)
                .and_then(|slot| shapes.get(slot))
                .and_then(|shape| {
                    if extent.axis == ELEMENT_COUNT_AXIS {
                        Some(shape.iter().product::<u64>())
                    } else {
                        shape.get(extent.axis as usize).copied()
                    }
                })
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: no 32-bit extent for tensor binding {} axis {}",
                            unit.entry, extent.tensor_binding, extent.axis
                        ),
                    )
                })?;
            bound.push(self.scalar_slot_for(&value.to_le_bytes(), &unit.entry, span)?);
        }

        // Keep planning separate from the preceding binding/uploads and the following runtime
        // calls. This clock measures the pure launch policy, not compilation or buffer staging.
        let plan_started = std::time::Instant::now();
        let launch_entry = launch_entry_for_call(unit, &shapes).map_err(|message| {
            missing_fact(
                span,
                E_DEVICE_UNSUPPORTED,
                format!("kernel `{}`: {message}", unit.entry),
            )
        })?;
        let stages = launch_stages_for_call(unit, &shapes)
            .map_err(|error| geometry_refusal(span, &error, E_DEVICE_UNSUPPORTED))?;
        self.launch_plan_ns = self
            .launch_plan_ns
            .saturating_add(u64::try_from(plan_started.elapsed().as_nanos()).unwrap_or(u64::MAX));

        // The shape and dtype checks above have already admitted the call. Do not reserve
        // fault storage or submit an empty single-stage dispatch to a device driver.
        if stream_plan.is_none()
            && matches!(&stages, LaunchStages::Single(geometry) if geometry.grid.contains(&0))
        {
            self.scratch.dispatch_bound = bound;
            self.scratch.dispatch_written_bindings = written_bindings;
            // No existing argument was written: keep its host copy current.
            return self.finish_dispatch(unit, args, Vec::new(), outputs, hook, span);
        }

        // Reserve fault storage only after argument/geometry admission. Deliver a full arena
        // before reserving again: wrapping would overwrite undelivered launches. The default
        // arena holds 262 144 minimum-sized records, fewer for entries with more sites.
        if self.faults.needs_delivery_first(&unit.entry) {
            self.sync_and_defer_faults();
        }
        // Reserving a new fault arena may enqueue a device-side zero fill.
        self.settlement_proven = false;
        let reservation: Option<Reservation> = self
            .faults
            .reserve(&mut self.session, &unit.entry)
            .map_err(|e| device_error(span, &e))?;
        let record_position = reservation.as_ref().map(|_| bound.len());
        if let Some(r) = &reservation {
            bound.push(LaunchSlot::Record {
                id: r.arena.id(),
                offset: r.offset,
                span_bytes: r.size,
            });
        }

        let span_constants = if self.spanned {
            self.span_constants(launch_entry.as_ref(), span)?
        } else {
            None
        };
        let mut launch_args: Vec<Arg<'_>> = bound
            .iter()
            .map(|slot| match slot {
                LaunchSlot::Buffer {
                    id,
                    offset,
                    span_bytes,
                }
                | LaunchSlot::Record {
                    id,
                    offset,
                    span_bytes,
                }
                | LaunchSlot::ScalarBuffer {
                    id,
                    offset,
                    span_bytes,
                    ..
                } => Arg::Buffer {
                    id: *id,
                    offset_bytes: *offset,
                    span_bytes: *span_bytes,
                },
                LaunchSlot::Bytes(bytes) => Arg::Bytes(bytes.as_slice()),
            })
            .collect();
        // Staged launches encode into the same pending command buffer, so there
        // is no host sync between a reduction's partials and combine.
        let combine = grid_reduce_combine_entry(&unit.entry);
        let scan_carries = scan_carries_entry(&unit.entry);
        let scan_apply = scan_apply_entry(&unit.entry);
        let launches: Vec<(&str, _)> = match stages {
            // Handled above, before the scratch or a fault record is
            // reserved: no launch is encoded.
            LaunchStages::Empty => Vec::new(),
            LaunchStages::Single(geometry) => vec![(launch_entry.as_ref(), geometry)],
            LaunchStages::Scan([blocks, carries, apply]) => vec![
                (unit.entry.as_str(), blocks),
                (scan_carries.as_str(), carries),
                (scan_apply.as_str(), apply),
            ],
            LaunchStages::Staged([first, second]) => {
                vec![(unit.entry.as_str(), first), (combine.as_str(), second)]
            }
        };
        #[cfg(feature = "test-device")]
        let role = if self.backward.contains(&function) {
            KernelLaunchRole::Backward
        } else {
            KernelLaunchRole::Forward
        };
        // A spanned launch states, per stage, which partitions each buffer
        // covers; the planner derives that statement from the bound facts.
        let spans = if self.spanned {
            let lane_range = self.push_lane_range(
                launch_entry.as_ref(),
                &mut launch_args,
                span_constants.as_ref(),
                span,
            )?;
            self.push_slab_origins(
                launch_entry.as_ref(),
                &mut launch_args,
                lane_range,
                span_constants.as_ref(),
                span,
            )?;
            let geometries: Vec<LaunchGeometry> = launches
                .iter()
                .map(|(_, geometry)| LaunchGeometry::new(geometry.grid, geometry.block))
                .collect();
            let spans = span_plan::launch_spans(&span_plan::SpanFacts {
                plan: &unit.plan,
                lane_range,
                shapes: &shapes,
                written: &written_bindings,
                write_maps: self.write_maps.get(&function).map(Vec::as_slice),
                scalar_args: args,
                record: record_position.zip(reservation.as_ref().map(|record| record.size)),
                partials: partials_position,
                prefixes: prefix_position,
                scan: scan_layout,
                geometries: &geometries,
            });
            self.advise_one_partition(&unit.entry, &spans);
            let buffer_at = |position: usize| match bound.get(position) {
                Some(LaunchSlot::Buffer { id, .. }) => Some(*id),
                _ => None,
            };
            let reduces = match &unit.plan {
                CollectionKernelPlan::GridReduce {
                    source_resource, ..
                } => source_resource.and_then(|slot| {
                    unit.resources.get(slot).and_then(|resource| {
                        buffer_at(slot + genus_below(&genus_bindings, resource.binding.binding))
                    })
                }),
                _ => None,
            };
            self.span_audit.observe(
                &unit.entry,
                &unit.plan,
                reduces,
                written_bindings
                    .iter()
                    .filter_map(|written| buffer_at(written.position))
                    .collect(),
                &spans,
            );
            if let Some(plan) = &self.placement {
                self.span_audit
                    .placement_classes(&unit.entry, plan.writer_classes(&unit.entry));
            }
            Some(spans)
        } else {
            None
        };
        let mut launch_ids = Vec::with_capacity(launches.len());
        for (stage, (entry, geometry)) in launches.into_iter().enumerate() {
            let geometry = LaunchGeometry::new(geometry.grid, geometry.block);
            if self.private_facts_enabled {
                let positions: Vec<usize> = unit
                    .resources
                    .iter()
                    .enumerate()
                    .map(|(slot, resource)| {
                        slot + genus_below(&genus_bindings, resource.binding.binding)
                    })
                    .collect();
                let operation = self
                    .private_partition_operation(
                        unit,
                        kinds,
                        &shapes,
                        &positions,
                        stage,
                        record_position,
                    )
                    .map_err(|error| device_error(span, &error))?;
                let module = self
                    .image_module()
                    .map_err(|error| device_error(span, &error))?;
                self.session
                    .configure_partitioned_launch(module, entry, operation)
                    .map_err(|error| device_error(span, &error))?;
            }
            let submit_started = std::time::Instant::now();
            let submit_waited_before = self.session.blocking_wait_ns();
            let module = self
                .image_module()
                .map_err(|error| device_error(span, &error))?;
            self.settlement_proven = false;
            let launch_result = match &spans {
                Some(spans) => {
                    let stage_span = stage_span(&unit.entry, spans, stage)
                        .map_err(|error| missing_fact(span, E_DEVICE_UNSUPPORTED, error))?;
                    self.session
                        .launch_spanned(module, entry, &launch_args, geometry, stage_span)
                }
                None => self.session.launch(module, entry, &launch_args, geometry),
            };
            let submit_ns = u64::try_from(submit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let submit_wait_ns = self
                .session
                .blocking_wait_ns()
                .saturating_sub(submit_waited_before);
            self.launch_submit_ns = self
                .launch_submit_ns
                .saturating_add(submit_ns.saturating_sub(submit_wait_ns));
            let id = launch_result.map_err(|e| device_error(span, &e))?;
            self.remember_launch(id);
            self.trace_unit_launch(
                function,
                entry,
                id,
                &unit.resources,
                &bound,
                &genus_bindings,
            );
            launch_ids.push(id);
            self.call_launches += 1;
            #[cfg(feature = "test-device")]
            self.launch_log.push((entry.to_owned(), role));
        }
        if !launch_ids.is_empty() {
            let empty_grid =
                self.kir.contains_key(&unit.entry) && grid_source_empty(&unit.plan, &shapes);
            self.note_old_path(
                unit,
                u64::try_from(launch_ids.len()).unwrap_or(u64::MAX),
                empty_grid.then_some(old_path::EMPTY_GRID_SOURCE),
            );
        }
        // Argument binding, buffer binding and launch encoding are done; the
        // delivery reads below are transfer/delivery work, not encode, and stay excluded.
        // The driver may commit and wait inside this window; that time is the
        // GPU's, so it is reported as blocked time and taken out of encode.
        let window_ns = u64::try_from(encode_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let blocked_ns = self
            .session
            .blocking_wait_ns()
            .saturating_sub(waited_before);
        self.record_encode_timing(window_ns, blocked_ns);
        if let Some(reservation) = reservation {
            self.faults
                .enqueue(function, &unit.entry, span, reservation, launch_ids);
        }
        drop(launch_args);
        self.scratch.dispatch_bound = bound;
        self.scratch.dispatch_written_bindings = written_bindings;

        self.finish_dispatch(unit, args, written_args, outputs, hook, span)
    }

    /// Validate a contiguous tensor argument for a windowed streamed binding
    /// without allocating or uploading a whole device buffer.
    fn validate_streamed_tensor(
        &self,
        tensor: &Rc<RefCell<TensorValue>>,
        kind: ElementKind,
        span: Span,
    ) -> Result<(Vec<u64>, u64), RunnerError> {
        let tensor = tensor.borrow();
        if !tensor.is_contiguous() {
            return Err(not_yet(
                span,
                "kernel tensor argument is a non-contiguous view",
            ));
        }
        let shape = call_shape_from_dims(&tensor.shape).ok_or_else(|| {
            missing_fact(
                span,
                E_INVALID_ARGS,
                "tensor argument has a negative extent",
            )
        })?;
        let len = tensor.data.len();
        let count = tensor.logical_len().unwrap_or(len);
        let in_bounds = usize::try_from(tensor.offset)
            .ok()
            .and_then(|first| first.checked_add(count))
            .is_some_and(|end| end <= len);
        if !in_bounds {
            return Err(missing_fact(
                span,
                E_INVALID_ARGS,
                "kernel tensor argument's view lies outside its backing",
            ));
        }
        if let Some((token, _)) = tensor.device_residency()
            && let Some((_, entry)) = self.residency.get_resolved(token.0)
        {
            let existing = match entry {
                Residency::Resident(state) => state.kind,
                Residency::Streamed(backing) => backing.kind,
            };
            if existing != kind {
                return Err(session_residency::tensor_encoding_error(span));
            }
        }
        Ok((shape, count as u64 * kind.width() as u64))
    }

    /// Finish a call whose single lane stage streamed: `stream_lanes` reassembled
    /// every written binding's host bytes from its chunks, so those bytes are the
    /// call's result. Each written `mut` argument and fresh output has its host
    /// twin updated and registered as streamed, so its next non-eligible device
    /// use uploads the whole tensor once, and no device token is marked written.
    #[allow(clippy::too_many_arguments)]
    fn finish_stream(
        &mut self,
        unit: &KernelUnit,
        kinds: &[Result<ElementKind, UnsupportedElement>],
        args: &[Value],
        streamed_written_args: Vec<(usize, usize, usize)>,
        streamed_outputs: Vec<(TensorValue, usize, usize)>,
        outcome: StreamOutcome,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let output_bytes = |position: usize| -> Result<&[u8], RunnerError> {
            outcome
                .outputs
                .iter()
                .find(|(argument, _)| *argument == position)
                .map(|(_, bytes)| bytes.as_slice())
                .ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: streamed output at argument {position} has no bytes",
                            unit.entry
                        ),
                    )
                })
        };
        let output_kind = |slot: usize| -> Result<ElementKind, RunnerError> {
            kinds
                .get(slot)
                .and_then(|kind| kind.as_ref().ok())
                .copied()
                .ok_or_else(|| {
                    missing_fact(span, E_DEVICE_UNSUPPORTED, "streamed output element kind")
                })
        };
        for (arg_slot, position, slot) in streamed_written_args {
            let bytes = output_bytes(position)?;
            let Some(Value::Tensor(tensor)) = args.get(arg_slot) else {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: streamed written argument {arg_slot} is not a tensor",
                        unit.entry
                    ),
                ));
            };
            let prior = {
                let host = tensor.borrow();
                if !host.data.write_le_bytes(0..host.data.len(), bytes) {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: streamed output bytes do not match its backing",
                            unit.entry
                        ),
                    ));
                }
                host.device_residency().map(|(token, _)| token)
            };
            if let Some(old_token) = prior
                && let Some(Residency::Resident(state)) = self.residency.remove(old_token.0)
            {
                self.session
                    .release(state.handle)
                    .map_err(|error| device_error(span, &error))?;
            }
            let kind = output_kind(slot)?;
            self.mark_streamed(tensor, kind, unit.entry.clone())?;
        }
        let mut values = Vec::with_capacity(streamed_outputs.len());
        for (host, position, slot) in streamed_outputs {
            let bytes = output_bytes(position)?;
            if !host.data.write_le_bytes(0..host.data.len(), bytes) {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: streamed output bytes do not match its backing",
                        unit.entry
                    ),
                ));
            }
            let kind = output_kind(slot)?;
            let host = Rc::new(RefCell::new(host));
            self.mark_streamed(&host, kind, unit.entry.clone())?;
            values.push(Value::Tensor(host));
        }
        Ok(match values.len() {
            0 => None,
            1 => values.pop(),
            _ => Some(Value::Tuple(values)),
        })
    }

    /// Store the empty whole-grid reduction result in place of the launch. A scalar identity or
    /// `coalesce` fallback is written to its output cell; an optional arg-reduction returns `none`
    /// directly. The fact is read from MIR when the image is built and output bounds/encoding
    /// are checked here.
    fn store_empty_reduction(
        &mut self,
        unit: &KernelUnit,
        kinds: &[Result<ElementKind, UnsupportedElement>],
        genus_bindings: &[u32],
        bound: &[LaunchSlot],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let Some(empty) = self.empty_reductions.get(&unit.entry).copied() else {
            return Err(not_yet(
                span,
                format!(
                    "kernel `{}`: {GEOMETRY_ZERO_EXTENT}: the reduced source is empty and the kernel's coalesce fallback is not a plain store the dispatcher can write",
                    unit.entry
                ),
            ));
        };
        if empty.fallback == EmptyFallback::None {
            return Ok(Some(Value::Nil));
        }
        let unsupported = |message: &str| {
            missing_fact(
                span,
                E_DEVICE_UNSUPPORTED,
                format!("kernel `{}`: empty reduction {message}", unit.entry),
            )
        };
        let resource = unit
            .resources
            .get(empty.output_resource)
            .ok_or_else(|| unsupported("names a resource the kernel does not have"))?;
        let kind = match kinds.get(empty.output_resource) {
            Some(Ok(kind)) => *kind,
            _ => return Err(unsupported("output has no device element kind")),
        };
        let position =
            empty.output_resource + genus_below(genus_bindings, resource.binding.binding);
        let Some(LaunchSlot::Buffer {
            id,
            offset: bound_offset,
            span_bytes,
        }) = bound.get(position)
        else {
            return Err(unsupported("output is not bound to a buffer"));
        };
        let width = kind.width() as u64;
        let offset = empty
            .element
            .checked_mul(width)
            .filter(|offset| offset.checked_add(width).is_some_and(|end| end <= *span_bytes))
            .ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: the reduction stores to element {} of an output with {} elements",
                        unit.entry,
                        empty.element,
                        span_bytes / width.max(1)
                    ),
                )
            })?;
        let value = match (empty.fallback, kind.scalar) {
            (EmptyFallback::None, _) => return Ok(Some(Value::Nil)),
            (EmptyFallback::Bool(value), _) => Value::Bool(value),
            (EmptyFallback::Int(value), ScalarKind::F32 | ScalarKind::F64) => {
                // cast: converting an i64 fallback to f64 intentionally rounds values beyond f64's exact integer range.
                Value::Float(value as f64)
            }
            (EmptyFallback::UInt(value), ScalarKind::F32 | ScalarKind::F64) => {
                // cast: converting a u64 fallback to f64 intentionally rounds values beyond f64's exact integer range.
                Value::Float(value as f64)
            }
            (EmptyFallback::Int(value), _) => Value::Int(value),
            (EmptyFallback::UInt(value), _) => Value::UInt(value),
            (EmptyFallback::Float(value), _) => Value::Float(value),
        };
        let bytes = encode_scalar(&value, kind)
            .ok_or_else(|| unsupported("fallback does not fit the output element type"))?;
        let handle = self
            .residency
            .get(*id)
            .and_then(|residency| match residency {
                Residency::Resident(buffer) => Some(buffer.handle),
                Residency::Streamed(_) => None,
            })
            .ok_or_else(|| unsupported("output buffer is not live"))?;
        self.session
            .write(handle, bound_offset + offset, &bytes)
            .map_err(|error| device_error(span, &error))?;
        Ok(None)
    }

    /// Publish written residency and assemble values after encoding, deferral, or an empty store.
    ///
    /// Existing written tensors become host-stale. Every output remains resident, and is
    /// downloaded when the host reads it, except where a scalar or tree-reduction result requires
    /// host values immediately. Such reads are also fault delivery points.
    ///
    /// No fresh outputs returns `None`. One returns a tensor, a rank-zero scalar element, or
    /// the tree reduction's result: the host-combined partials, or — for an entry whose
    /// device tail already folded them in the host's order — the output cell that tail wrote.
    /// Such reads are also fault delivery points.
    fn finish_dispatch(
        &mut self,
        unit: &KernelUnit,
        args: &[Value],
        written_args: Vec<(usize, DeviceToken)>,
        mut outputs: Vec<(DeviceToken, TensorValue)>,
        hook: ResidencyHook,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        // Kernel writes leave the device copy current and the host stale. Every output stays
        // device-resident until the host reads it, and the residency hook downloads it then, so
        // a write never costs a wait and a host read always sees the device's latest value. A
        // fault the launch recorded is delivered at the next delivery point: a host read of any
        // kernel output, a flush, or the next host output.
        for (slot, token) in written_args {
            if let Some(value) = args.get(slot) {
                mark_written_value_residency(value, token, &hook);
            }
        }
        let optional_device_cell = self.result_layouts.get(&unit.entry).is_some_and(|layout| {
            layout.presence == Some(radix_mir::abi::ResultPresence::DeviceCell)
        });
        let grouped_presence = match &unit.plan {
            CollectionKernelPlan::GridReduce {
                virtual_extents: Some(_),
                group_shape: Some(shape),
                result_presence: Some(_),
                ..
            } => Some(shape),
            _ => None,
        };
        if let Some(shape) = grouped_presence {
            if outputs.len() != 1 {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "grouped presence requires one result buffer",
                ));
            }
            let shape: Vec<i64> = shape
                .iter()
                .map(|extent| i64::try_from(*extent))
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "grouped result extent exceeds host range",
                    )
                })?;
            let count = shape
                .iter()
                .try_fold(1usize, |n, extent| {
                    n.checked_mul(usize::try_from(*extent).ok()?)
                })
                .ok_or_else(|| {
                    missing_fact(span, E_INVALID_ARGS, "grouped result shape overflow")
                })?;
            let bytes_len = count.checked_mul(4).ok_or_else(|| {
                missing_fact(span, E_INVALID_ARGS, "grouped presence size overflow")
            })?;
            let handle = self.kir_result_presence.take().ok_or_else(|| {
                missing_fact(
                    span,
                    E_DEVICE_UNSUPPORTED,
                    "grouped result presence is not bound",
                )
            })?;
            let bytes = self
                .session
                .read(handle, 0, bytes_len as u64)
                .map_err(|error| device_error(span, &error))?;
            self.deliver_faults_as_error()?;
            if bytes.len() != bytes_len {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "grouped presence length mismatch",
                ));
            }
            let flags = bytes
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect::<Vec<_>>();
            let (token, host) = outputs.remove(0);
            if host.shape != shape || host.data.len() != count {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "grouped result shape mismatch",
                ));
            }
            host.mark_device_resident(token, Rc::clone(&hook), false);
            self.make_host_current(
                token,
                ElementRange {
                    start: 0,
                    end: count,
                },
            )?;
            let cells = (0..count)
                .map(|index| host.data.get(index))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    missing_fact(span, E_INVALID_ARGS, "grouped result payload is incomplete")
                })?;
            let tensor =
                super::grouped_result::reconstruct_grouped_coordinates(&shape, &cells, &flags)
                    .map_err(|error| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!("invalid grouped result: {error:?}"),
                        )
                    })?;
            return Ok(Some(Value::Tensor(Rc::new(RefCell::new(tensor)))));
        }
        if optional_device_cell || self.kir_result_presence.is_some() {
            if optional_device_cell && outputs.len() != 1 {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "device presence requires one result buffer",
                ));
            }
            let handle = self.kir_result_presence.take().ok_or_else(|| {
                missing_fact(
                    span,
                    E_DEVICE_UNSUPPORTED,
                    "device result presence is not bound",
                )
            })?;
            let bytes = self
                .session
                .read(handle, 0, 4)
                .map_err(|error| device_error(span, &error))?;
            self.deliver_faults_as_error()?;
            if !decode_device_presence(&bytes, span)? {
                if optional_device_cell {
                    return Ok(Some(Value::Nil));
                }
                return Err(not_yet(span, "an empty virtual extremum needs a fallback"));
            }
        }
        // No fresh output: the call is a statement. One: the forward return
        // (scalar value or device-resident tensor). Two or more: a gradient
        // tuple, one element per fresh output in resource order (the
        // multi-output ABI gives every result-tuple element a distinct Write
        // resource).
        if outputs.is_empty() {
            return Ok(None);
        }
        if outputs.len() == 1 {
            let (token, host) = outputs.remove(0);
            // The fresh tensor's host copy is stale until the host reads it.
            host.mark_device_resident(token, Rc::clone(&hook), false);
            // A tree reduction's single output holds one partial per
            // workgroup.
            if let CollectionKernelPlan::TreeReduction(plan) = &unit.plan {
                // A tail-consuming entry's program folded its partials
                // on-device in the host combine's ascending order, so output
                // cell 0 already holds the final result; combining again
                // would fold the stale partial cells into it. The recorded
                // count must match the plan; a stale fact cannot safely be
                // interpreted either as a final result or as partials.
                if let Some(&partials) = self.kir_reduction_tails.get(&unit.entry) {
                    if partials != plan.partials {
                        return Err(missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!(
                                "kernel `{}`: reduction tail partial count {partials} does not match plan count {}",
                                unit.entry, plan.partials
                            ),
                        ));
                    }
                    self.make_host_current(token, ElementRange { start: 0, end: 1 })?;
                    return Ok(Some(host.data.get(0).ok_or_else(|| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!("kernel `{}`: reduction tail result is empty", unit.entry),
                        )
                    })?));
                }
                // A tree reduction's single output holds one partial per
                // workgroup; combine them exactly as the plan declares.
                let len = host.data.len();
                self.make_host_current(token, ElementRange { start: 0, end: len })?;
                let values: Vec<Value> =
                    (0..len).filter_map(|index| host.data.get(index)).collect();
                let value = combine_partials(&values, plan).ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("kernel `{}`: reduction has no partials", unit.entry),
                    )
                })?;
                return Ok(Some(Value::Float(f64::from(value))));
            }
            // A tuple result (a rank-r arg reduction's coordinates) is `arity`
            // identically typed cells of one output buffer. The download decodes
            // each cell with the output element kind — the image derives that
            // kind from this layout's `value_ty` — so the decoded cells are the
            // layout's element values. A short output fails closed.
            if let Some(layout) = self.result_layouts.get(&unit.entry)
                && let MirKernelResultShape::Tuple { arity } = layout.shape
            {
                let arity = usize::from(arity);
                if host.data.len() < arity {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!(
                            "kernel `{}`: tuple result needs {} cells but its output holds {}",
                            unit.entry,
                            arity,
                            host.data.len()
                        ),
                    ));
                }
                self.make_host_current(
                    token,
                    ElementRange {
                        start: 0,
                        end: arity,
                    },
                )?;
                let cells: Vec<Value> = (0..arity)
                    .filter_map(|index| host.data.get(index))
                    .collect();
                return Ok(Some(Value::Tuple(cells)));
            }
            if host.shape.is_empty() {
                // A scalar result is itself an explicit host result.
                self.make_host_current(token, ElementRange { start: 0, end: 1 })?;
                let value = host.data.get(0).ok_or_else(|| {
                    missing_fact(span, E_INVALID_ARGS, "kernel scalar result is empty")
                })?;
                if let Some(mapping) = self.virtual_point_results.get(&unit.entry) {
                    let ordinal = match value {
                        Value::Int(value) => u128::try_from(value).ok(),
                        Value::UInt(value) => Some(u128::from(value)),
                        _ => None,
                    }
                    .ok_or_else(|| {
                        missing_fact(span, E_INVALID_ARGS, "invalid virtual point ordinal")
                    })?;
                    let point = match &unit.plan {
                        CollectionKernelPlan::GridReduce {
                            virtual_extents: Some(extents),
                            ..
                        } => mapping.reconstruct_checked(extents, ordinal),
                        _ => mapping.reconstruct(ordinal),
                    }
                    .map_err(|error| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            format!("invalid virtual point result: {error:?}"),
                        )
                    })?;
                    return Ok(Some(point));
                }
                return Ok(Some(value));
            }
            return Ok(Some(Value::Tensor(Rc::new(RefCell::new(host)))));
        }
        let mut elements = Vec::with_capacity(outputs.len());
        for (token, host) in outputs {
            host.mark_device_resident(token, Rc::clone(&hook), false);
            if !host.shape.is_empty() {
                elements.push(Value::Tensor(Rc::new(RefCell::new(host))));
                continue;
            }
            self.make_host_current(token, ElementRange { start: 0, end: 1 })?;
            let value = host.data.get(0).ok_or_else(|| {
                missing_fact(span, E_INVALID_ARGS, "kernel scalar result is empty")
            })?;
            elements.push(value);
        }
        Ok(Some(Value::Tuple(elements)))
    }

    /// Reorder a single unit's arguments by source parameter identity when its reflected
    /// resources differ from the source ABI (for example, an unused tensor was removed).
    /// Keep the ordinary positional path allocation-free, including genus-bearing kernels.
    /// A read with no caller or earlier producer is an error, never a fresh zero buffer.
    fn single_unit_args(
        &self,
        function: MirFunctionId,
        unit: &KernelUnit,
        args: &[Value],
        span: Span,
    ) -> Result<Option<Vec<Value>>, RunnerError> {
        let Some(params) = self.param_buffers.get(&function) else {
            return Ok(None);
        };
        if self
            .genus
            .get(&unit.entry)
            .is_some_and(|row| !row.is_empty())
            || self
                .resource_sources
                .get(&unit.entry)
                .is_some_and(|row| row.iter().flatten().any(|source| source.field.is_some()))
        {
            return Ok(None);
        }
        let position = |resource: &radix_kir_lower::device_program::DeviceResource| {
            params
                .iter()
                .position(|buffer| *buffer == Some(resource.buffer.id.0))
        };
        // A written resource may ride a caller tensor in place only as the function's
        // explicit output parameter (`y ⇇ d`, or a written buffer of a `mut` parameter);
        // an update aliasing a read parameter (`InOut`) must stay a fresh output, so
        // identity-slot shapes with such an alias still take the reorder path below.
        let explicit_output =
            |index: usize, resource: &radix_kir_lower::device_program::DeviceResource| {
                resource.buffer.role == BufferRole::Output
                    || self
                        .mut_params
                        .get(&function)
                        .and_then(|row| row.get(index))
                        .copied()
                        .unwrap_or(false)
            };
        if args.len() <= unit.resources.len()
            && unit
                .resources
                .iter()
                .enumerate()
                .all(|(slot, resource)| match position(resource) {
                    Some(index) if resource.access == MirKernelResourceAccess::Read => {
                        index == slot
                    }
                    Some(index) => index == slot && explicit_output(index, resource),
                    None => resource.access == MirKernelResourceAccess::Write && slot >= args.len(),
                })
        {
            return Ok(None);
        }
        let mut bound = Vec::with_capacity(args.len());
        let mut fresh_output = false;
        for resource in &unit.resources {
            let matched = position(resource);
            let resolved = matched.and_then(|index| args.get(index));
            // A written buffer that is the parameter row matches a caller tensor, but the
            // in-place contract is the explicit output parameter only. An `InOut` update
            // alias (a trainable parameter or gradient result the same unit also reads)
            // stays a fresh output the dispatcher allocates and returns — the same unit
            // sequence rule. Binding it to the caller tensor would write a launch binding
            // over the same backing the unit reads, which the overlap admission refuses
            // (`E_INVALID_ARGS`) and which is unsound across independent lanes.
            let in_place = if resource.access == MirKernelResourceAccess::Read {
                resolved
            } else {
                resolved.filter(|_| matched.is_some_and(|index| explicit_output(index, resource)))
            };
            match in_place {
                Some(value) if !fresh_output => bound.push(value.clone()),
                Some(_) => {
                    return Err(missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        format!(
                            "kernel `{}`: parameter buffer `{}` follows a fresh output",
                            unit.entry, resource.buffer.name
                        ),
                    ));
                }
                None if resource.access == MirKernelResourceAccess::Write => fresh_output = true,
                None => {
                    let mut error = missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        format!(
                            "kernel `{}`: no producer for buffer `{}` in the unit sequence",
                            unit.entry, resource.buffer.name
                        ),
                    );
                    error.args.extend([
                        ("kernel".to_owned(), unit.entry.clone()),
                        ("buffer".to_owned(), resource.buffer.name.clone()),
                    ]);
                    return Err(error);
                }
            }
        }
        Ok(Some(bound))
    }

    /// Run the ordered unit sequence of a decomposed function as one call.
    ///
    /// Seed: the caller's arguments are recorded by program buffer through the
    /// function's `param_buffers` row, so a unit that reads a subset or a
    /// reordering of the parameters still binds each one by identity; a
    /// function with no row has no seed, and a unit input with no producer
    /// fails closed. Every unit collects its `Read` resources from that
    /// record, and its fresh writes are recorded under the same identity for
    /// the units after it. A tuple result is assembled from the function's
    /// `result_buffers` row in source order; a function with no row returns
    /// the last unit's result. An empty result row has the same fallback. Image construction
    /// records refusals for unsupported sequence shapes; outer dispatch must honor them before
    /// entering here. This helper still fails closed on missing producer/result values or an
    /// explicit output parameter following a fresh output in one unit. Earlier units are not
    /// rolled back if a later binding or launch fails.
    fn dispatch_sequence(
        &mut self,
        function: MirFunctionId,
        bindings: &[Arc<KernelBinding>],
        args: &mut [Value],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        // Seed every parameter the call supplies by its program buffer, so any
        // later unit can read a parameter the first unit did not touch.
        let mut values: BTreeMap<u32, Value> = BTreeMap::new();
        if let Some(params) = self.param_buffers.get(&function) {
            for (position, buffer) in params.iter().enumerate() {
                if let (Some(buffer), Some(value)) = (buffer, args.get(position)) {
                    values.insert(*buffer, value.clone());
                }
            }
        }
        let mut result: Option<Value> = None;
        for binding in bindings {
            let mut unit_args: Vec<Value> = Vec::new();
            let mut fresh_output = false;
            for resource in &binding.unit.resources {
                if resource.access != MirKernelResourceAccess::Read {
                    // An `Output` buffer that is a parameter's buffer, or any
                    // written buffer of a `mut` parameter, is the function's
                    // explicit output parameter (`y ⇇ d`): the unit stores into
                    // the caller's tensor in place, exactly as a single-unit
                    // call does, so the argument rides at the resource's slot.
                    // A `mut` output that a later kernel reads carries the
                    // program role `InOut`; it is still the caller's tensor,
                    // never a fresh result the call statement would drop. Any
                    // other write — a fresh result, or an update aliasing a read
                    // parameter (`InOut`) — stays a fresh output the dispatcher
                    // allocates and returns.
                    let output_arg = self.param_buffers.get(&function).and_then(|row| {
                        let position = row
                            .iter()
                            .position(|buffer| *buffer == Some(resource.buffer.id.0))?;
                        let explicit = resource.buffer.role == BufferRole::Output
                            || self
                                .mut_params
                                .get(&function)
                                .and_then(|row| row.get(position))
                                .copied()
                                .unwrap_or(false);
                        explicit.then(|| args.get(position)).flatten()
                    });
                    match output_arg {
                        Some(arg) if !fresh_output => unit_args.push(arg.clone()),
                        Some(_) => {
                            return Err(missing_fact(
                                span,
                                E_DEVICE_UNSUPPORTED,
                                format!(
                                    "kernel `{}`: output parameter buffer `{}` follows a fresh \
                                     output in the unit sequence",
                                    binding.unit.entry, resource.buffer.name
                                ),
                            ));
                        }
                        None => fresh_output = true,
                    }
                    continue;
                }
                let value = values.get(&resource.buffer.id.0).cloned().ok_or_else(|| {
                    missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        format!(
                            "kernel `{}`: no producer for buffer `{}` in the unit sequence",
                            binding.unit.entry, resource.buffer.name
                        ),
                    )
                })?;
                unit_args.push(value);
            }
            let produced =
                self.dispatch_unit_with_sources(function, binding, &mut unit_args, false, span)?;
            let produced_values: Vec<Value> = match produced.clone() {
                None => Vec::new(),
                Some(Value::Tuple(elements)) => elements,
                Some(value) => vec![value],
            };
            let mut produced_values = produced_values.into_iter();
            for resource in binding
                .unit
                .resources
                .iter()
                .filter(|resource| resource.access != MirKernelResourceAccess::Read)
            {
                if let Some(value) = produced_values.next() {
                    values.insert(resource.buffer.id.0, value);
                }
            }
            result = produced;
        }
        if let Some(row) = self.result_buffers.get(&function).cloned()
            && !row.is_empty()
        {
            let mut elements = Vec::with_capacity(row.len());
            for buffer in row {
                let value = values.get(&buffer).cloned().ok_or_else(|| {
                    missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        format!(
                            "function {}: return buffer {} has no value in the unit sequence",
                            function.0, buffer
                        ),
                    )
                })?;
                elements.push(value);
            }
            return Ok(Some(Value::Tuple(elements)));
        }
        Ok(result)
    }

    /// The prefix scratch of a scan entry, cached per entry and reallocated
    /// (after a sync, so no queued stage still reads it) when a later call
    /// needs more bytes than the cached buffer holds.
    fn scan_prefix_buffer(
        &mut self,
        entry: &str,
        bytes: u64,
        span: Span,
    ) -> Result<SessionHandle, RunnerError> {
        grown_buffer(
            &mut self.session,
            &mut self.scan_prefixes,
            entry.to_owned(),
            bytes,
        )
        .map(|(handle, _)| handle)
        .map_err(|error| device_error(span, &error))
    }

    /// Prepare the single bytes argument shared by a lane window and its slab origins.
    /// Its offsets are the constants-block offsets reflected for this entry.
    fn span_constants(
        &self,
        entry: &str,
        span: Span,
    ) -> Result<Option<(u32, Vec<u8>)>, RunnerError> {
        let Some(&position) = self.lane_ranges.get(entry) else {
            return Ok(None);
        };
        let Some(origins) = self.slab_origins.get(entry) else {
            return Ok(None);
        };
        let mut shared = origins
            .iter()
            .filter(|origin| origin.position == position)
            .peekable();
        if shared.peek().is_none() {
            return Ok(None);
        }
        let mut size = 8usize;
        for origin in shared {
            let offset = origin.offset_bytes as usize;
            let end = offset
                .checked_add(span_plan::REPLICA_SLAB_ORIGIN.len())
                .ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "slab-origin constants offset overflows",
                    )
                })?;
            if offset < 8 || offset % 8 != 0 {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{entry}` has an invalid slab-origin constants offset {offset}"
                    ),
                ));
            }
            size = size.max(end);
        }
        let mut bytes = vec![0; size];
        bytes[..8].copy_from_slice(&span_plan::WHOLE_LANE_RANGE);
        for origin in origins.iter().filter(|origin| origin.position == position) {
            let offset = origin.offset_bytes as usize;
            bytes[offset..offset + span_plan::REPLICA_SLAB_ORIGIN.len()]
                .copy_from_slice(&span_plan::REPLICA_SLAB_ORIGIN);
        }
        Ok(Some((position, bytes)))
    }

    /// Push the whole lane range `[0, u32::MAX)` for an entry emitted with a
    /// lane-range input; returns its launch position. The spanning runtime
    /// rewrites it per partition. A constants block shared with slab origins
    /// is pushed once, by this range binding.
    fn push_lane_range<'a>(
        &self,
        entry: &str,
        launch_args: &mut Vec<Arg<'a>>,
        span_constants: Option<&'a (u32, Vec<u8>)>,
        span: Span,
    ) -> Result<Option<usize>, RunnerError> {
        let Some(binding) = self.lane_ranges.get(entry) else {
            return Ok(None);
        };
        if *binding as usize != launch_args.len() {
            return Err(missing_fact(
                span,
                E_INVALID_ARGS,
                format!(
                    "kernel `{entry}`: lane range binding {binding} is not the next launch \
                     argument ({})",
                    launch_args.len()
                ),
            ));
        }
        if let Some((_, bytes)) = span_constants.filter(|(position, _)| position == binding) {
            launch_args.push(Arg::Bytes(bytes));
        } else {
            launch_args.push(Arg::Bytes(&span_plan::WHOLE_LANE_RANGE));
        }
        Ok(Some(launch_args.len() - 1))
    }

    /// Push the slab-origin words of an entry emitted with slab origins: one
    /// `[0, 0]` per listed buffer, which is a replica (the kernel then
    /// addresses what the unspanned kernel does). Origins sharing the lane
    /// range's constants argument were packed by `push_lane_range`.
    fn push_slab_origins(
        &self,
        entry: &str,
        launch_args: &mut Vec<Arg<'_>>,
        lane_range: Option<usize>,
        span_constants: Option<&(u32, Vec<u8>)>,
        span: Span,
    ) -> Result<(), RunnerError> {
        let Some(origins) = self.slab_origins.get(entry) else {
            return Ok(());
        };
        for origin in origins {
            if lane_range == Some(origin.position as usize)
                && span_constants.is_some_and(|(position, bytes)| {
                    *position == origin.position
                        && (origin.offset_bytes as usize + span_plan::REPLICA_SLAB_ORIGIN.len())
                            <= bytes.len()
                })
            {
                continue;
            }
            if origin.offset_bytes != 0 {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{entry}`: slab origin of buffer {} has a nonzero offset outside its constants block",
                        origin.buffer
                    ),
                ));
            }
            if origin.position as usize != launch_args.len() {
                return Err(missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{entry}`: slab origin of buffer {} is at launch position {}, \
                         not the next launch argument ({})",
                        origin.buffer,
                        origin.position,
                        launch_args.len()
                    ),
                ));
            }
            launch_args.push(Arg::Bytes(&span_plan::REPLICA_SLAB_ORIGIN));
        }
        Ok(())
    }

    /// One stderr advice line per kernel the first time it runs on one
    /// partition of a spanned device: never a silent fallback.
    fn advise_one_partition(&mut self, kernel: &str, spans: &[LaunchSpan]) {
        let reason = spans.iter().find_map(|span| match span {
            LaunchSpan::First { reason, .. } => Some(*reason),
            _ => None,
        });
        if let Some(reason) = reason
            && !self.advised.contains(kernel)
        {
            self.advised.insert(kernel.to_owned());
            eprintln!(
                "note: kernel `{kernel}` runs on one partition: {}",
                reason.reason()
            );
        }
    }
}

impl SessionKernelDispatcher {
    /// Function IDs a host caller may dispatch: every compiled kernel entry,
    /// plus each admitted inferred entry (present variant, neither omitted nor
    /// refused). The clif device bridge routes calls to exactly this set.
    pub fn dispatch_targets(&self) -> std::collections::BTreeSet<MirFunctionId> {
        let mut targets = self
            .kernels
            .keys()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        for (source, variant) in &self.inferred_entries {
            if self.kernels.contains_key(variant)
                && !self.refused.contains_key(variant)
                && !self.omitted.contains_key(source)
            {
                targets.insert(*source);
            }
        }
        targets
    }

    /// Why each declared kernel outside [`Self::dispatch_targets`] is not dispatchable:
    /// the omission message of a kernel that did not lower, or the refusal of one whose
    /// units cannot run. The clif device bridge names these in its strict refusal.
    pub fn declined(&self) -> std::collections::BTreeMap<MirFunctionId, String> {
        let mut declined = self.omitted.clone();
        for (function, refusal) in &self.refused {
            declined
                .entry(*function)
                .or_insert_with(|| refusal.reason.clone());
        }
        declined
    }

    /// Dispatched kernel IDs (including admitted inferred entries) mapped to their host prelaunch checks.
    pub fn prelaunch_checks_map(&self) -> BTreeMap<MirFunctionId, MirFunctionId> {
        let mut checks = self.prelaunch_checks.clone();
        for (source, variant) in &self.inferred_entries {
            if let Some(prelaunch) = self.prelaunch_checks.get(variant).copied() {
                checks.entry(*source).or_insert(prelaunch);
            }
        }
        checks
    }
}

impl SessionKernelDispatcher {
    /// Launch a kernel whose launch KIR owns (launch ownership, design unit
    /// 5). The call's shapes bind the logical extents (`b<binding>` axis
    /// `k`); the first class whose predicate holds is launched; each stage's
    /// launch is its record's, evaluated over those extents; a zero grid is a
    /// successful no-launch. Arguments follow the record's bindings: a
    /// resource by its binding, an extent as an inline `u32`, the window as
    /// the whole range (the runtime rewrites it per partition), scratch from
    /// a grow-only cache zeroed before the run when declared `Zero`.
    ///
    /// Every stage is planned before any launches, so a spanned call gets the
    /// same bookkeeping as any other: one advice line when a stage runs on
    /// one partition, the span audit, and the private partition facts a
    /// private-placement runtime needs (see [`Self::kir_partition_operation`]:
    /// refused by name for every stage today).
    ///
    /// A program with a `Fault` (or a trapping store) binds the device fault
    /// record: each stage that faults reserves its own record of the fault
    /// arena and queues it, in stage order, once its launch is encoded, so the
    /// earliest stage's fault is the one delivered. The faults are delivered at the same points, with
    /// the same diagnostics and exit status, as those of the other lane
    /// kernels (see `fault`). On a spanned launch a lane split numbers a
    /// fault's lane by the partition's window (its first lane plus the grid
    /// position), and the spanning runtime keeps, over the partitions' records,
    /// the whole record of the lowest lane; a stage that splits by workgroup
    /// and faults is refused by name (its lanes are numbered by its own
    /// launch, so partitions cannot be ordered), and a first-partition stage's
    /// record is broadcast with its written buffers.
    #[allow(
        clippy::too_many_arguments,
        reason = "the call's facts, each read once"
    )]
    fn launch_kir(
        &mut self,
        function: MirFunctionId,
        unit: &KernelUnit,
        classes: &[KirClass],
        shapes: &[Vec<u64>],
        bound: &[LaunchSlot],
        span: Span,
        stream: Option<&stream_dispatch::StreamPlan>,
    ) -> Result<Option<StreamOutcome>, RunnerError> {
        // One slot-keyed binding set serves every launch: taken here and put
        // back on every exit path, so its capacity is reused.
        let mut extents = std::mem::take(&mut self.kir_extents);
        let mut scratch_slots = std::mem::take(&mut self.kir_scratch_slots);
        scratch_slots.clear();
        let result = self.launch_kir_bound_streamed(
            function,
            unit,
            classes,
            shapes,
            bound,
            span,
            &mut extents,
            &mut scratch_slots,
            stream,
        );
        self.kir_extents = extents;
        self.kir_scratch_slots = scratch_slots;
        result
    }

    /// Test direct ordinary KIR dispatch without a streaming plan.
    #[cfg(feature = "test-device")]
    #[allow(clippy::too_many_arguments)]
    pub fn launch_kir_bound(
        &mut self,
        function: MirFunctionId,
        unit: &KernelUnit,
        classes: &[KirClass],
        shapes: &[Vec<u64>],
        bound: &[LaunchSlot],
        span: Span,
        extents: &mut radix_kir::ExtentBindings,
        scratch_slots: &mut Vec<(SessionHandle, u64)>,
    ) -> Result<Option<StreamOutcome>, RunnerError> {
        self.launch_kir_bound_streamed(
            function,
            unit,
            classes,
            shapes,
            bound,
            span,
            extents,
            scratch_slots,
            None,
        )
    }

    /// Grow and initialize the selected class's reusable scratch buffers.
    fn prepare_kir_scratch(
        &mut self,
        class: &KirClass,
        extents: &radix_kir::ExtentBindings,
        scratch_slots: &mut Vec<(SessionHandle, u64)>,
        refusals: &KirRefusal,
    ) -> Result<(), RunnerError> {
        use radix_kir::ScratchInit;
        let template = &class.template;
        // Program scratch, grow-only per (function, class index, scratch
        // index), zeroed per run.
        for (scratch_index, ((declaration, len), template)) in class
            .record
            .scratch
            .iter()
            .zip(&class.resolved.scratch)
            .zip(&template.scratch)
            .enumerate()
        {
            let Some(elem_bytes) = template.elem_bytes else {
                return Err(refusals.not_yet(format!("non-scalar scratch `{}`", declaration.name)));
            };
            let bytes = len
                .eval(extents)
                .map_err(|error| {
                    refusals.impossible(format!("scratch `{}`: {error}", declaration.name))
                })?
                .checked_mul(elem_bytes)
                .ok_or_else(|| {
                    refusals.impossible(format!(
                        "scratch `{}` is larger than 2^64 bytes",
                        declaration.name
                    ))
                })?
                .max(4);
            let key = (class.class_id, scratch_index);
            let (handle, len) = grown_buffer(&mut self.session, &mut self.kir_scratch, key, bytes)
                .map_err(|error| device_error(refusals.span, &error))?;
            if declaration.init == ScratchInit::Zero {
                self.settlement_proven = false;
                self.session
                    .clear_range(handle, 0, len)
                    .map_err(|error| device_error(refusals.span, &error))?;
            }
            scratch_slots.push((handle, len));
        }
        Ok(())
    }

    /// Audit the spans belonging to the stages that will actually launch.
    fn announce_kir_spans(&mut self, unit: &KernelUnit, class: &KirClass) {
        use radix_kir::BindingSource;
        if self.spanned {
            let spans: Vec<LaunchSpan> = self
                .scratch
                .kir_planned
                .iter()
                .filter_map(|launch| launch.span.clone())
                .collect();
            self.advise_one_partition(&unit.entry, &spans);
            // Each planned launch carries its own stage: a skipped empty stage has no launch to pair.
            let writes: Vec<u64> = self
                .scratch
                .kir_planned
                .iter()
                .flat_map(|launch| {
                    let stage = &class.record.stages[launch.stage_index];
                    stage
                        .bindings
                        .iter()
                        .zip(&self.scratch.kir_slots[launch.slots.clone()])
                        .filter_map(|(binding, slot)| match (&binding.source, slot) {
                            (
                                BindingSource::Param(radix_kir::BoundParam::Buffer {
                                    access: radix_kir::Access::Write | radix_kir::Access::ReadWrite,
                                    ..
                                }),
                                LaunchSlot::Buffer { id, .. },
                            ) => Some(*id),
                            _ => None,
                        })
                })
                .collect();
            self.span_audit
                .observe(&unit.entry, &unit.plan, None, writes, &spans);
            if let Some(plan) = &self.placement {
                self.span_audit
                    .placement_classes(&unit.entry, plan.writer_classes(&unit.entry));
            }
        }
    }

    /// Count calls only after at least one stage has been planned.
    fn record_kir_call(
        &mut self,
        unit: &KernelUnit,
        class_count: usize,
        index: usize,
        has_launch: bool,
    ) {
        // A call counts once it reaches a launch: not when it is refused or empty.
        if has_launch {
            match self.kir_launches.get_mut(unit.entry.as_str()) {
                Some(counts) => counts[index] += 1,
                None => {
                    let mut counts = vec![0u64; class_count];
                    counts[index] += 1;
                    self.kir_launches.insert(unit.entry.clone(), counts);
                }
            }
        }
    }

    /// [`Self::launch_kir`] with the dispatcher's reused extents borrowed.
    ///
    /// The protocol lives in focused helpers, in call order:
    /// [`Self::prepare_kir_scratch`] grows the scratch,
    /// [`Self::plan_kir_launches`] plans every stage and reserves each fault
    /// record there, [`Self::announce_kir_spans`] audits a spanned call,
    /// [`Self::record_kir_call`] counts it, and [`Self::stream_kir_launch_stage`] /
    /// [`Self::submit_kir_launch_stage`] run the planned launches.
    #[allow(
        clippy::too_many_arguments,
        reason = "the call's facts, each read once"
    )]
    pub fn launch_kir_bound_streamed(
        &mut self,
        function: MirFunctionId,
        unit: &KernelUnit,
        classes: &[KirClass],
        shapes: &[Vec<u64>],
        bound: &[LaunchSlot],
        span: Span,
        extents: &mut radix_kir::ExtentBindings,
        scratch_slots: &mut Vec<(SessionHandle, u64)>,
        stream: Option<&stream_dispatch::StreamPlan>,
    ) -> Result<Option<StreamOutcome>, RunnerError> {
        let refusals = KirRefusal::new(span, &unit.entry);
        let plan_started = std::time::Instant::now();
        let plan_waited = self.session.blocking_wait_ns();
        let index = select_kir_class_index(classes, unit, shapes, extents)
            .map_err(|error| refusals.impossible(format!("class selection: {error}")))?;
        let class = &classes[index];
        let expects_cell = self.result_layouts.get(&unit.entry).is_some_and(|layout| {
            layout.presence == Some(radix_mir::abi::ResultPresence::DeviceCell)
        });
        let has_cell = matches!(
            &unit.plan,
            CollectionKernelPlan::GridReduce {
                result_presence: Some(_),
                ..
            }
        );
        if expects_cell && !has_cell {
            return Err(refusals.impossible("result presence plan has no cell".to_owned()));
        }
        if let CollectionKernelPlan::GridReduce {
            result_presence: Some(name),
            ..
        } = &unit.plan
        {
            let valid = class.record.stages.last().is_some_and(|stage| {
                stage
                    .bindings
                    .iter()
                    .filter(|binding| is_presence_binding(binding, name))
                    .count()
                    == 1
            });
            if !valid {
                return Err(refusals.impossible(format!(
                    "result presence `{name}` is not a writable u32 buffer in the final stage"
                )));
            }
            let presence_bytes = virtual_presence_bytes(&unit.plan)
                .ok_or_else(|| refusals.impossible("grouped presence size overflow".to_owned()))?;
            let (handle, _) = grown_buffer(
                &mut self.session,
                &mut self.kir_scratch,
                (class.class_id, usize::MAX),
                presence_bytes,
            )
            .map_err(|error| device_error(span, &error))?;
            self.settlement_proven = false;
            self.session
                .clear_range(handle, 0, presence_bytes)
                .map_err(|error| device_error(span, &error))?;
            self.kir_result_presence = Some(handle);
        }
        if self.session.class().backend().is_some()
            && class.template.fault_stages > 0
            && self.faults.has_recoverable_sites(&unit.entry)
        {
            // Fault delivery must precede the snapshot.
            self.deliver_faults_as_error()?;
            if self.recoverable.is_some() {
                return Err(
                    refusals.not_yet("a prior recoverable fault awaits delivery".to_owned())
                );
            }
            if class.record.stages.len() != 1 || stream.is_some() {
                return Err(
                    refusals.not_yet(radix_kir_lower::lane::RECOVERABLE_LANE_RECIPE.to_owned())
                );
            }
        }
        // A class whose unit the dispatcher does not hold has no template.
        if class.template.stages.len() != class.record.stages.len()
            || class.template.scratch.len() != class.record.scratch.len()
        {
            return Err(refusals.impossible(format!(
                "class `{}` has no launch template for its unit",
                class.record.program
            )));
        }
        // The class's module compiles at its first selection, not when the session opens.
        let module = self.compile_kir_module(class.module).map_err(|reason| {
            refusals.impossible(format!("class `{}`: {reason}", class.record.program))
        })?;
        // A tensor past a stage's index domain is refused rather than wrapped.
        class
            .resolved
            .check_index_domain(extents)
            .map_err(|error| refusals.impossible(error.to_string()))?;
        self.prepare_kir_scratch(class, extents, scratch_slots, &refusals)?;
        // A private-placement launch cannot deliver a device fault record.
        if class.template.fault_stages > 0 && self.private_facts_enabled {
            return Err(refusals.not_yet(
                "the program binds a device fault record, which a private-placement launch does not deliver".to_owned(),
            ));
        }
        self.plan_kir_launches(unit, class, bound, extents, scratch_slots, &refusals)?;
        if self.kir_result_presence.is_some()
            && !self
                .scratch
                .kir_planned
                .iter()
                .any(|launch| launch.stage_index + 1 == class.record.stages.len())
        {
            return Err(
                refusals.impossible("result presence final stage was not launched".to_owned())
            );
        }
        let plan_ns = u64::try_from(plan_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let plan_wait = self.session.blocking_wait_ns().saturating_sub(plan_waited);
        self.launch_plan_ns = self
            .launch_plan_ns
            .saturating_add(plan_ns.saturating_sub(plan_wait));
        self.announce_kir_spans(unit, class);
        self.record_kir_call(
            unit,
            classes.len(),
            index,
            !self.scratch.kir_planned.is_empty(),
        );
        #[cfg(feature = "test-device")]
        let role = if self.backward.contains(&function) {
            KernelLaunchRole::Backward
        } else {
            KernelLaunchRole::Forward
        };
        // A routed stream applies to a call whose whole launch is one lane
        // split: the ring cuts that stage's lane range into chunks itself.
        let stream_stage = stream.filter(|_| {
            self.scratch.kir_planned.len() == 1
                && self.scratch.kir_planned.first().is_some_and(|launch| {
                    matches!(
                        class.record.stages[launch.stage_index].span,
                        radix_kir::StageSpan::SplitLanes { .. }
                    )
                })
        });
        if stream.is_some() && stream_stage.is_none() {
            return Err(refusals
                .impossible("planned stream launch is not a single SplitLanes stage".to_owned()));
        }
        // Take the reused buffers across stage submission so `&slots_buf[range]` does not
        // alias `&mut self`, then restore both buffers before returning to keep their capacity.
        let mut slots_buf = std::mem::take(&mut self.scratch.kir_slots);
        let mut planned_buf = std::mem::take(&mut self.scratch.kir_planned);
        let mut streamed: Option<StreamOutcome> = None;
        let run_result: Result<(), RunnerError> = (|| {
            for launch in planned_buf.drain(..) {
                let stage = &class.record.stages[launch.stage_index];
                let stage_slots = &slots_buf[launch.slots];
                if let Some(plan) = stream_stage {
                    let outcome = self.stream_kir_launch_stage(
                        module,
                        &stage.entry,
                        launch.geometry,
                        stage_slots,
                        plan,
                        span,
                    )?;
                    #[cfg(feature = "test-device")]
                    self.launch_log.push((stage.entry.clone(), role));
                    streamed = Some(outcome);
                    continue;
                }
                let alternative = if launch.stage_index == 0
                    && classes.len() == 1
                    && launch.span.is_none()
                    && stream.is_none()
                {
                    self.metal_producer(
                        unit,
                        class,
                        shapes,
                        launch.geometry,
                        stage_slots,
                        launch.record.as_ref(),
                    )
                    .map_err(|error| device_error(span, &error))?
                } else {
                    None
                };
                if launch.stage_index == 0
                    && classes.len() == 1
                    && launch.span.is_none()
                    && stream.is_none()
                    && self
                        .try_metal_fusion(
                            unit,
                            class,
                            shapes,
                            launch.geometry,
                            stage_slots,
                            launch.record.as_ref(),
                            alternative.as_ref(),
                        )
                        .map_err(|error| device_error(span, &error))?
                {
                    continue;
                }
                let (selected_module, selected_entry, selected_geometry, readonly) =
                    match &alternative {
                        Some((module, geometry, readonly)) => (
                            *module,
                            "scheduled_producer",
                            *geometry,
                            Some(readonly.as_slice()),
                        ),
                        None => (module, stage.entry.as_str(), launch.geometry, None),
                    };
                self.submit_kir_launch_stage(
                    function,
                    selected_module,
                    unit,
                    stage,
                    selected_entry,
                    selected_geometry,
                    stage_slots,
                    launch.span.as_ref(),
                    launch.record,
                    readonly,
                    span,
                )?;
                #[cfg(feature = "test-device")]
                self.launch_log.push((selected_entry.to_owned(), role));
            }
            Ok(())
        })();
        planned_buf.clear();
        slots_buf.clear();
        self.scratch.kir_planned = planned_buf;
        self.scratch.kir_slots = slots_buf;
        run_result?;
        Ok(streamed)
    }

    /// Plan every stage the call launches, in stage order, into `self.scratch.kir_planned`
    /// and `self.scratch.kir_slots`. Each stage's geometry is admitted first (a zero
    /// workgroup refuses; a zero grid launches nothing and plans no stage), then its
    /// slots are bound. Each stage that binds the fault record gets its own, reserved
    /// when the stage is planned, after its geometry is admitted (an empty call needs
    /// none). Stages share nothing: a later stage cannot overwrite an earlier stage's
    /// fault, and delivery finds the earliest stage's.
    #[allow(clippy::too_many_arguments)]
    fn plan_kir_launches(
        &mut self,
        unit: &KernelUnit,
        class: &KirClass,
        bound: &[LaunchSlot],
        extents: &radix_kir::ExtentBindings,
        scratch_slots: &[(SessionHandle, u64)],
        refusals: &KirRefusal<'_>,
    ) -> Result<(), RunnerError> {
        let template = &class.template;
        let record_stages = template.fault_stages;
        let mut reserved = 0u64;
        self.scratch.kir_halos.clear();
        if self.spanned
            && let Some(plan) = &self.placement
        {
            // The planned halo of each binding whose settled verdict is a slab, by
            // resource binding number. A lane split checks its stated read against it.
            self.scratch
                .kir_halos
                .extend(unit.resources.iter().filter_map(|resource| {
                    let placement = plan.buffer(resource.buffer.id)?;
                    let span_plan::Verdict::Slab { halo_bytes, .. } = placement.verdict else {
                        return None;
                    };
                    Some((resource.binding.binding, halo_bytes))
                }));
        }
        self.scratch.kir_planned.clear();
        self.scratch.kir_slots.clear();
        for (stage_index, ((stage, stage_template), resolved)) in class
            .record
            .stages
            .iter()
            .zip(&template.stages)
            .zip(&class.resolved.stages)
            .enumerate()
        {
            let (workgroup, grid) = resolved
                .launch
                .eval(extents)
                .map_err(|error| refusals.impossible(format!("launch: {error}")))?;
            if workgroup.contains(&0) {
                return Err(refusals.impossible(format!(
                    "stage `{}` has a zero workgroup {workgroup:?}",
                    stage.entry
                )));
            }
            if grid.contains(&0) {
                // An empty call launches nothing; it is not an error.
                continue;
            }
            if stage_template.fault {
                // Metal's compare-exchange is on the low 32 bits of the lane word.
                let limit = if self.session.class().backend() == Some(DeviceBackend::Metal) {
                    i32::MAX as u64
                } else {
                    radix_kir::FAULT_LANE_LIMIT
                };
                radix_kir::check_fault_lanes_with_limit(workgroup, grid, limit).map_err(
                    |error| refusals.impossible(format!("stage `{}`: {error}", stage.entry)),
                )?;
            }
            let narrow = |values: [u64; 3]| -> Result<[u32; 3], RunnerError> {
                let mut out = [0u32; 3];
                for (o, v) in out.iter_mut().zip(values) {
                    // target: a launch dimension is 32-bit
                    *o = u32::try_from(v)
                        .map_err(|_| refusals.impossible("a launch above 2^32 - 1".into()))?;
                }
                Ok(out)
            };
            let geometry = LaunchGeometry::new(narrow(grid)?, narrow(workgroup)?);
            let mut stage_record: Option<Reservation> = None;
            let slot_start = self.scratch.kir_slots.len();
            self.plan_stage_slots(
                stage,
                stage_template,
                &mut stage_record,
                &mut reserved,
                record_stages,
                unit,
                bound,
                extents,
                scratch_slots,
                refusals,
            )?;
            let slot_end = self.scratch.kir_slots.len();
            let launch_span = if self.spanned {
                Some(
                    kir_launch_span(
                        stage,
                        stage_template,
                        resolved,
                        &self.scratch.kir_slots[slot_start..slot_end],
                        extents,
                        &self.scratch.kir_halos,
                        &template.scratch,
                    )
                    .map_err(|error| refusals.impossible(error))?,
                )
            } else {
                None
            };
            self.scratch.kir_planned.push(PlannedKirLaunch {
                stage_index,
                geometry,
                slots: slot_start..slot_end,
                span: launch_span,
                record: stage_record,
            });
        }
        Ok(())
    }

    /// Bind one stage's slots into `self.scratch.kir_slots` in binding order. A stage's
    /// fault record is reserved on its first fault-record binding, and a full arena is
    /// delivered before reserving again: wrapping would overwrite undelivered launches.
    #[allow(clippy::too_many_arguments)]
    fn plan_stage_slots(
        &mut self,
        stage: &radix_kir::StageRecord,
        stage_template: &KirStageTemplate,
        stage_record: &mut Option<Reservation>,
        reserved: &mut u64,
        record_stages: u64,
        unit: &KernelUnit,
        bound: &[LaunchSlot],
        extents: &radix_kir::ExtentBindings,
        scratch_slots: &[(SessionHandle, u64)],
        refusals: &KirRefusal<'_>,
    ) -> Result<(), RunnerError> {
        use radix_kir::BindingSource;
        for (binding, binding_template) in stage.bindings.iter().zip(&stage_template.bindings) {
            let slot = match binding_template {
                KirBindingTemplate::Bound(position) => {
                    bound.get(*position).cloned().ok_or_else(|| {
                        refusals
                            .impossible(format!("resource `{}` is not bound", param_name(binding)))
                    })?
                }
                KirBindingTemplate::Unbound => {
                    if let CollectionKernelPlan::GridReduce {
                        result_presence: Some(name),
                        ..
                    } = &unit.plan
                        && is_presence_binding(binding, name)
                        && let Some(handle) = self.kir_result_presence
                    {
                        let span_bytes = virtual_presence_bytes(&unit.plan).ok_or_else(|| {
                            refusals.impossible("grouped presence size overflow".to_owned())
                        })?;
                        self.scratch.kir_slots.push(LaunchSlot::Buffer {
                            id: handle.id(),
                            offset: 0,
                            span_bytes,
                        });
                        continue;
                    }
                    return Err(
                        refusals.impossible(format!("no resource for `{}`", param_name(binding)))
                    );
                }
                KirBindingTemplate::Constants(index) => {
                    let BindingSource::Constants(block) = &binding.source else {
                        return Err(refusals.impossible(format!(
                            "binding `{}` has no constants block",
                            param_name(binding)
                        )));
                    };
                    let mut scratch = std::mem::take(&mut self.scratch.consts);
                    let packed = pack_constants(
                        block,
                        &stage_template.constants[*index],
                        extents,
                        bound,
                        &mut scratch,
                    );
                    self.scratch.consts = scratch;
                    packed.map_err(|error| refusals.impossible(error))?;
                    LaunchSlot::Bytes(SlotBytes::from_slice(&self.scratch.consts))
                }
                KirBindingTemplate::FaultRecord => {
                    let record = match stage_record.as_ref() {
                        Some(record) => record,
                        None => {
                            // Deliver a full arena before reserving again:
                            // wrapping would overwrite undelivered launches.
                            if *reserved == 0 && self.faults.needs_kir_delivery_first(record_stages)
                            {
                                self.sync_and_defer_faults();
                            }
                            self.settlement_proven = false;
                            let record = self
                                .faults
                                .reserve_kir(&mut self.session, &unit.entry, *reserved)
                                .map_err(|error| device_error(refusals.span, &error))?;
                            *reserved += 1;
                            stage_record.insert(record)
                        }
                    };
                    LaunchSlot::Record {
                        id: record.arena.id(),
                        offset: record.offset,
                        span_bytes: record.size,
                    }
                }
                KirBindingTemplate::Scratch(scratch_index) => {
                    let (handle, len) = scratch_index
                        .and_then(|scratch_index| scratch_slots.get(scratch_index))
                        .ok_or_else(|| {
                            refusals.impossible(format!(
                                "scratch `{}` is not declared",
                                scratch_name(binding)
                            ))
                        })?;
                    LaunchSlot::Buffer {
                        id: handle.id(),
                        offset: 0,
                        span_bytes: *len,
                    }
                }
            };
            self.scratch.kir_slots.push(slot);
        }
        Ok(())
    }

    /// Stream one launch through the routed stream: the ring cuts the stage's
    /// lane range into chunks, and the outcome is recorded and counted.
    fn stream_kir_launch_stage(
        &mut self,
        module: SessionHandle,
        entry: &str,
        geometry: LaunchGeometry,
        slots: &[LaunchSlot],
        plan: &stream_dispatch::StreamPlan,
        span: Span,
    ) -> Result<StreamOutcome, RunnerError> {
        self.settlement_proven = false;
        let outcome = with_launch_args(slots, |args| {
            with_stream_host_inputs(&plan.host_bytes, |host| {
                self.session.stream_lanes(
                    module,
                    entry,
                    args,
                    geometry,
                    plan.lane_range_arg,
                    &plan.op,
                    plan.chunk_bytes,
                    StreamHostInputs { buffers: host },
                    &mut self.stream_ring,
                )
            })
        });
        let outcome = outcome.map_err(|error| device_error(span, &error))?;
        self.record_stream_outcome(&outcome);
        self.call_launches += 1;
        self.kir_stage_launches += 1;
        Ok(outcome)
    }

    /// Select only the fully admitted, explicitly registered single-stage producer.
    /// Any missing fact, unsupported layout, or compilation failure retains the
    /// original stage and its existing scratch and fault bindings.
    fn metal_producer(
        &mut self,
        unit: &KernelUnit,
        class: &KirClass,
        shapes: &[Vec<u64>],
        geometry: LaunchGeometry,
        slots: &[LaunchSlot],
        record: Option<&Reservation>,
    ) -> HostResult<Option<(SessionHandle, LaunchGeometry, [SessionHandle; 2])>> {
        let mut fatal = None;
        let result = (|| {
            if !self.metal_candidates.contains_key(&unit.entry) {
                return None;
            }
            if self.session.class().backend() != Some(DeviceBackend::Metal)
                || self.spanned
                || self.private_facts_enabled
                || self.faults.has_recoverable_sites(&unit.entry)
                || class.record.stages.len() != 1
                || geometry.grid[1..] != [1, 1]
                || geometry.block[1..] != [1, 1]
            {
                return None;
            }
            let [
                LaunchSlot::Bytes(scalar),
                LaunchSlot::Buffer {
                    id: table,
                    offset: 0,
                    span_bytes: table_bytes,
                },
                LaunchSlot::Buffer {
                    id: prefix,
                    offset: 0,
                    span_bytes: prefix_bytes,
                },
                LaunchSlot::Buffer {
                    id: output,
                    offset: 0,
                    span_bytes: output_bytes,
                },
                LaunchSlot::Record {
                    id: fault,
                    offset: fault_offset,
                    span_bytes: fault_bytes,
                },
            ] = slots
            else {
                return None;
            };
            let scalar = scalar.as_slice();
            let record = record?;
            if scalar.len() != 8
                || shapes.len() != 4
                || shapes[0] != [1]
                || !record.kir
                || record.arena.id() != *fault
                || record.offset != *fault_offset
                || record.size != *fault_bytes
                || *fault_bytes != radix_device_core::runtime::FAULT_RECORD_BYTES
            {
                return None;
            }
            let start = i32::from_le_bytes(scalar[..4].try_into().ok()?);
            let start = u32::try_from(start).ok()?;
            let physical = |id| match self.residency.get_resolved(id) {
                Some((_, Residency::Resident(state))) => Some(state.handle),
                _ => None,
            };
            let table_handle = physical(*table)?;
            let prefix_handle = physical(*prefix)?;
            let output_handle = physical(*output)?;
            let program = self.metal_candidates.get(&unit.entry)?.clone();
            if let Some(previous) = self.metal_plans.get(&class.class_id) {
                if previous.shapes != shapes {
                    return None;
                }
            } else {
                let plan = super::metal_schedule::candidate(&program, shapes).map(Arc::new);
                self.metal_plans.insert(
                    class.class_id,
                    MetalPlanState {
                        shapes: shapes.to_vec(),
                        plan,
                        module: None,
                        failed: false,
                    },
                );
            }
            let plan = self.metal_plans.get(&class.class_id)?.plan.clone()?;
            let lanes = u64::from(geometry.grid[0]).checked_mul(u64::from(geometry.block[0]))?;
            let shape_bytes = |slot: usize, width: u64| {
                shapes
                    .get(slot)?
                    .iter()
                    .try_fold(width, |a, n| a.checked_mul(*n))
            };
            if shape_bytes(1, 4)? != *table_bytes
                || shape_bytes(2, 1)? != *prefix_bytes
                || shape_bytes(3, 4)? != *output_bytes
            {
                return None;
            }
            if !super::metal_schedule::valid_resources(
                [*table, *prefix, *output],
                [table_handle.id(), prefix_handle.id(), output_handle.id()],
                *fault,
                *output_bytes,
                lanes,
            ) {
                return None;
            }
            let table_facts = self.session.upload_facts(table_handle);
            let prefix_facts = self.session.upload_facts(prefix_handle);
            let table_facts = table_facts?;
            let prefix_facts = prefix_facts?;
            if table_facts.bytes != *table_bytes || prefix_facts.bytes != *prefix_bytes {
                return None;
            }
            if !super::metal_schedule::admits(
                &plan,
                start,
                lanes,
                table_facts.i32_min?,
                table_facts.i32_max?,
                prefix_facts.u8_max,
            ) {
                return None;
            }
            let cached = self.metal_plans.get(&class.class_id)?;
            if cached.failed {
                return None;
            }
            let module = if let Some(module) = cached.module {
                module
            } else {
                let source = ModuleSource::new(
                    plan.source.as_bytes().to_vec(),
                    vec!["scheduled_producer".to_owned()],
                );
                match self.session.compile(&source) {
                    Ok(module) => {
                        self.metal_plans.get_mut(&class.class_id)?.module = Some(module);
                        module
                    }
                    Err(error) => {
                        self.metal_plans.get_mut(&class.class_id)?.failed = true;
                        if !error.is_recoverable() {
                            fatal = Some(error);
                        }
                        return None;
                    }
                }
            };
            Some((
                module,
                LaunchGeometry::new([plan.rows, 1, 1], [128, 1, 1]),
                [table_handle, prefix_handle],
            ))
        })();
        match fatal {
            Some(error) => Err(error),
            None => Ok(result),
        }
    }

    /// Submit one launch on the ordinary path: the private-placement runtime's
    /// partition configure, the launch (spanned when planned) with its submit
    /// timing, and the stage's fault record queued once its launch is encoded:
    /// a later stage that fails to encode leaves the encoded stages' records
    /// queued and the arena's bump pointer past them, so the next launch cannot
    /// reuse a record a live launch will write.
    #[allow(clippy::too_many_arguments)]
    fn submit_kir_launch_stage(
        &mut self,
        function: MirFunctionId,
        module: SessionHandle,
        unit: &KernelUnit,
        stage: &radix_kir::StageRecord,
        entry: &str,
        geometry: LaunchGeometry,
        slots: &[LaunchSlot],
        launch_span: Option<&LaunchSpan>,
        record: Option<Reservation>,
        readonly: Option<&[SessionHandle]>,
        span: Span,
    ) -> Result<(), RunnerError> {
        if self.private_facts_enabled {
            let operation = self
                .kir_partition_operation(unit, stage)
                .map_err(|error| device_error(span, &error))?;
            self.session
                .configure_partitioned_launch(module, entry, operation)
                .map_err(|error| device_error(span, &error))?;
        }
        let recoverable_writes = self.session.class().backend().is_some()
            && self.faults.has_recoverable_sites(&unit.entry)
            && stage.bindings.iter().any(|binding| {
                matches!(
                    &binding.source,
                    radix_kir::BindingSource::Param(radix_kir::BoundParam::Buffer {
                        access: radix_kir::Access::Write | radix_kir::Access::ReadWrite,
                        ..
                    })
                )
            });
        // A reflected recoverable writer without a record cannot be replayed:
        // no winning lane can be identified. Never submit it speculatively.
        if recoverable_writes && record.is_none() {
            return Err(device_refusal(
                span,
                DeviceRefusalClass::NotYet,
                radix_kir_lower::lane::RECOVERABLE_LANE_RECIPE.to_owned(),
            ));
        }
        let transactional = recoverable_writes;
        if transactional {
            self.prepare_prefix_replay_slots(
                module,
                stage,
                entry,
                geometry,
                slots,
                launch_span,
                record.as_ref(),
                span,
            )?;
        }
        let submit_started = std::time::Instant::now();
        let submit_waited_before = self.session.blocking_wait_ns();
        self.settlement_proven = false;
        let result = with_launch_args(slots, |args| match (launch_span, readonly) {
            (None, Some(readonly)) => {
                // SAFETY: the registered producer is admitted only for its
                // validated read-only table and prefix bindings; all other
                // bindings, including the fault record, are physically disjoint.
                unsafe {
                    self.session
                        .launch_with_readonly(module, entry, args, geometry, readonly)
                }
            }
            (Some(launch_span), None) => {
                self.session
                    .launch_spanned(module, entry, args, geometry, launch_span)
            }
            (None, None) => self.session.launch(module, entry, args, geometry),
            (Some(_), Some(_)) => {
                return Err(HostError::invalid_args(
                    "scheduled producer cannot be spanned",
                ));
            }
        });
        let submit_ns = u64::try_from(submit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let submit_wait_ns = self
            .session
            .blocking_wait_ns()
            .saturating_sub(submit_waited_before);
        // The encode is the one fallible step: a failed encode still spent its
        // submit window, so the refusal carries it before it propagates. After
        // this match no step fails, and the commit below runs whole.
        let launch_id = match result {
            Ok(launch_id) => launch_id,
            Err(error) => {
                self.prefix_replay = None;
                self.launch_submit_ns = self
                    .launch_submit_ns
                    .saturating_add(submit_ns.saturating_sub(submit_wait_ns));
                return Err(device_error(span, &error));
            }
        };
        self.launch_submit_ns = self
            .launch_submit_ns
            .saturating_add(submit_ns.saturating_sub(submit_wait_ns));
        self.remember_launch(launch_id);
        self.trace_kir_launch(function, entry, launch_id, unit, stage, slots);
        if let Some(record) = record {
            self.faults
                .enqueue_one(function, &unit.entry, span, record, launch_id);
        }
        self.call_launches += 1;
        self.kir_stage_launches += 1;
        if transactional {
            // No subsequent launch or host download may observe speculative writes.
            self.deliver_faults_as_error()?;
        }
        Ok(())
    }

    #[cfg(all(test, target_os = "macos"))]
    fn submit_kir_launch(
        &mut self,
        function: MirFunctionId,
        module: SessionHandle,
        unit: &KernelUnit,
        launch: KirLaunch<'_>,
        span: Span,
    ) -> Result<(), RunnerError> {
        self.submit_kir_launch_stage(
            function,
            module,
            unit,
            launch.stage,
            launch.entry,
            launch.geometry,
            &launch.slots,
            launch.span.as_ref(),
            launch.record,
            None,
            span,
        )
    }

    #[cfg(all(test, target_os = "macos"))]
    fn prepare_prefix_replay(
        &mut self,
        module: SessionHandle,
        launch: &KirLaunch<'_>,
        span: Span,
    ) -> Result<(), RunnerError> {
        self.prepare_prefix_replay_slots(
            module,
            launch.stage,
            launch.entry,
            launch.geometry,
            &launch.slots,
            launch.span.as_ref(),
            launch.record.as_ref(),
            span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_prefix_replay_slots(
        &mut self,
        module: SessionHandle,
        stage: &radix_kir::StageRecord,
        entry: &str,
        geometry: LaunchGeometry,
        slots: &[LaunchSlot],
        launch_span: Option<&LaunchSpan>,
        record: Option<&Reservation>,
        span: Span,
    ) -> Result<(), RunnerError> {
        use radix_kir::{Access, BindingSource, BoundParam, ConstantValue, StageSpan};
        let refuse = || {
            device_refusal(
                span,
                DeviceRefusalClass::NotYet,
                radix_kir_lower::lane::RECOVERABLE_LANE_RECIPE.to_owned(),
            )
        };
        if stage.bindings.len() != slots.len()
            || launch_span.is_some()
            || self.prefix_replay.is_some()
            || geometry.block[1..] != [1, 1]
            || geometry.grid[1..] != [1, 1]
        {
            return Err(refuse());
        }
        let StageSpan::SplitLanes { range, .. } = &stage.span else {
            return Err(refuse());
        };
        let Some(record) = record else {
            return Err(refuse());
        };
        // A read-only parameter may alias a writer at runtime even when the
        // KIR names differ. In that case speculative reads can change which
        // lane throws, so the original fault record is not authoritative.
        let mut ranges = Vec::new();
        for (binding, slot) in stage.bindings.iter().zip(slots) {
            let BindingSource::Param(BoundParam::Buffer { access, .. }) = &binding.source else {
                continue;
            };
            let LaunchSlot::Buffer {
                id,
                offset,
                span_bytes,
            } = slot
            else {
                return Err(refuse());
            };
            let Some(Residency::Resident(state)) = self.residency.get(*id) else {
                return Err(refuse());
            };
            let end = offset.checked_add(*span_bytes).ok_or_else(refuse)?;
            let writable = matches!(access, Access::Write | Access::ReadWrite);
            for (handle, first, last, other_writable) in &ranges {
                if state.handle == *handle
                    && *offset < *last
                    && *first < end
                    && (writable || *other_writable)
                {
                    return Err(refuse());
                }
            }
            ranges.push((state.handle, *offset, end, writable));
        }
        let mut record_bound = false;
        let mut window = None;
        let mut snapshots = Vec::new();
        for (index, (binding, slot)) in stage.bindings.iter().zip(slots).enumerate() {
            match (&binding.source, slot) {
                (
                    BindingSource::FaultRecord,
                    LaunchSlot::Record {
                        id,
                        offset,
                        span_bytes,
                    },
                ) if !record_bound
                    && *id == record.arena.id()
                    && *offset == record.offset
                    && *span_bytes == record.size =>
                {
                    record_bound = true;
                }
                (BindingSource::FaultRecord, _) | (_, LaunchSlot::Record { .. }) => {
                    return Err(refuse());
                }
                (BindingSource::Constants(block), LaunchSlot::Bytes(_)) => {
                    for entry in &block.entries {
                        if matches!(&entry.value, ConstantValue::Window(name) if name == range) {
                            if window.replace((index, entry.offset as usize)).is_some() {
                                return Err(refuse());
                            }
                        }
                    }
                }
                (
                    BindingSource::Param(BoundParam::Buffer {
                        access: Access::Write | Access::ReadWrite,
                        ..
                    }),
                    LaunchSlot::Buffer {
                        id,
                        offset,
                        span_bytes,
                    },
                ) => {
                    let handle = match self.residency.get(*id) {
                        Some(Residency::Resident(state)) => state.handle,
                        _ => return Err(refuse()),
                    };
                    let bytes = self
                        .session
                        .read(handle, *offset, *span_bytes)
                        .map_err(|error| device_error(span, &error))?;
                    snapshots.push((handle, *offset, bytes));
                }
                (
                    BindingSource::Param(BoundParam::Buffer {
                        access: Access::Write | Access::ReadWrite,
                        ..
                    }),
                    _,
                ) => return Err(refuse()),
                (BindingSource::Scratch(_), _) => return Err(refuse()),
                _ => {}
            }
        }
        let (window_arg, window_offset) = window.ok_or_else(refuse)?;
        if snapshots.is_empty() || !record_bound {
            return Err(refuse());
        }
        let Some(LaunchSlot::Bytes(bytes)) = slots.get(window_arg) else {
            return Err(refuse());
        };
        let Some(end) = window_offset.checked_add(span_plan::WHOLE_LANE_RANGE.len()) else {
            return Err(refuse());
        };
        // Replay starts at lane zero, so only the whole-domain launch has
        // the same lower bound. Validate before speculative stores occur.
        if bytes.as_slice().get(window_offset..end) != Some(&span_plan::WHOLE_LANE_RANGE)
            || geometry.block[0] == 0
        {
            return Err(refuse());
        }
        self.prefix_replay = Some(PrefixReplay {
            module,
            entry: entry.to_owned(),
            geometry,
            slots: slots.to_vec(),
            window_arg,
            window_offset,
            snapshots,
        });
        Ok(())
    }
}

/// Owned state held until the fault record of one transactional launch is read.
struct PrefixReplay {
    module: SessionHandle,
    entry: String,
    geometry: LaunchGeometry,
    slots: Vec<LaunchSlot>,
    window_arg: usize,
    window_offset: usize,
    snapshots: Vec<(SessionHandle, u64, Vec<u8>)>,
}

/// One planned KIR stage launch (used by macOS fault_test unit fixtures).
#[cfg(all(test, target_os = "macos"))]
struct KirLaunch<'a> {
    stage: &'a radix_kir::StageRecord,
    entry: &'a str,
    geometry: LaunchGeometry,
    slots: Vec<LaunchSlot>,
    span: Option<LaunchSpan>,
    record: Option<Reservation>,
}

/// The runtime's fallback reason for a KIR stage that runs on the first
/// partition.
pub(super) fn span_fallback(reason: radix_kir::SpanReason) -> SpanFallback {
    match reason {
        radix_kir::SpanReason::WritesNotLaneLocal => SpanFallback::WritesNotLaneLocal,
        radix_kir::SpanReason::Recipe => SpanFallback::Recipe,
        radix_kir::SpanReason::Staged => SpanFallback::Staged,
        radix_kir::SpanReason::NoLaneRange => SpanFallback::NoLaneRange,
        radix_kir::SpanReason::NotLinear => SpanFallback::NotLinear,
        radix_kir::SpanReason::Unstated => SpanFallback::Unstated,
    }
}

#[path = "fault.rs"]
mod fault;

#[path = "runtime_reduction.rs"]
mod runtime_reduction;

#[path = "old_path.rs"]
mod old_path;

use super::span_plan::{self, WrittenBinding};

#[cfg(all(test, target_os = "macos"))]
#[path = "fault_test.rs"]
mod fault_test;

#[cfg(test)]
#[path = "fault_capacity_test.rs"]
mod fault_capacity_test;

#[cfg(test)]
#[path = "kir_dispatch_perf_test.rs"]
mod kir_dispatch_perf_test;

#[cfg(test)]
#[path = "genus_pack_test.rs"]
mod genus_pack_test;

// The multi-package reverse-AD fixture runs its oracle and CPU device
// session halves everywhere; the Metal and CUDA halves skip without their
// device (FABER_REQUIRE_CUDA turns a missing CUDA device into a failure
// when set). The gate is OS-free so the CUDA half compiles on the Linux
// GPU host; verify:cuda runs this test with CUDA required.

#[cfg(test)]
#[path = "kir_extents_test.rs"]
mod kir_extents_test;

#[cfg(test)]
#[path = "kir_launch_span_test.rs"]
mod kir_launch_span_test;

// The cross-entropy primal (the two-stage crux row-loss program) and its
// generated companion on the production device routes: the CPU leg runs on
// every host, the Metal leg skips at runtime without its device.

#[cfg(test)]
#[path = "session_dispatch_fixture_test.rs"]
mod session_dispatch_fixture_test;

#[cfg(test)]
#[path = "session_dispatch_cpu_test.rs"]
mod session_dispatch_cpu_test;

#[cfg(all(test, target_os = "macos"))]
#[path = "session_dispatch_test.rs"]
mod session_dispatch_test;

#[cfg(all(test, target_os = "macos"))]
#[path = "ov_test.rs"]
mod ov_test;

#[cfg(all(test, target_os = "macos"))]
#[path = "g15_host_test.rs"]
mod g15_host_test;

// The lane-local-tensor reference case on a physical Metal device; a person
// runs it on the studio (skips without a Metal device).

/// Shared rank-one lane fixture for dispatcher and image-construction tests; not a runtime API.

#[cfg(all(test, target_os = "macos"))]
#[path = "view_range_test.rs"]
mod view_range_test;

// The fake CUDA driver is platform-independent, so this fixture is not
// target-gated the way the Metal-backed ones are.
#[cfg(test)]
#[path = "cuda_transport_test.rs"]
mod cuda_transport_test;

// The AMD twin of the CUDA transport fixture, over `FakeAmdDriver` and `AmdRuntime`.

// Physical CUDA receipt tests use the dynamically loaded system driver, so
// they compile on every platform and skip when libcuda is unavailable.

// The fake Metal driver needs no physical device, but its transport dependency is macOS-only,
// so this fixture follows the same platform gate.
#[cfg(all(test, target_os = "macos"))]
#[path = "typed_transport_test.rs"]
mod typed_transport_test;

// Qualify typed dense transfers across a real Metal launch on an enumerated
// physical device; no-device Macs report a skip from the test itself.

// Unlike the Metal hardware modules, this CUDA proof must also compile on
// Linux hosts that have an NVIDIA device.
// The in-repo training rungs against their pinned stdout on CUDA; skips without
// a CUDA device (FABER_REQUIRE_CUDA makes that a failure).
// The production CUDA run route against the reference runner; skips without
// a CUDA device (FABER_REQUIRE_CUDA makes that a failure).
// The flattened class-parameter device ABI on the production run route: the
// three corpus bundle packages run on the CPU device route and, when the
// hardware is present, on physical Metal and CUDA; FABER_REQUIRE_METAL /
// FABER_REQUIRE_CUDA turn a missing device into a failure.
// The production AMD run route against the reference runner; ignored, and fails (never skips)
// without an AMD device. Run on a ROCm machine: see the module's header.
#[cfg(test)]
#[path = "upload_representation_test.rs"]
mod upload_representation_test;

// A lane body with a serial inner loop (the lane-region identity regression):
// the acceptance package runs on the cpu device session and on a physical
// Metal device, printing exactly what the reference route prints.

#[cfg(test)]
#[path = "kir_template_test.rs"]
mod kir_template_test;
