//! MIR to KIR lowering.
//!
//! This crate depends on both `radix-kir` and `radix-mir`; `radix-mir` never
//! depends on it, and `radix-kir` never depends on `radix-mir`. KIR flows
//! forward from MIR into the printers and never re-lowers into MIR. The
//! test-only reference executor (`radix-kir-oracle`) depends on `radix-kir`
//! alone, with no edge to this crate, so the reference cannot share the code
//! it checks.
//!
//! # What lands here, in which order
//!
//! * **[`records`] (landed).** KIR [`Record`](radix_kir::Record) layouts built
//!   from MIR's `resolve_struct_layout`, the single source of record offsets.
//!   The device fault record and the ordered-partial record are KIR-owned and
//!   live in `radix-kir` itself.
//! * **[`row_stats`] (landed).** The row-statistics builder (softmax, causal
//!   softmax, RMS norm, layer norm) from a [`row_stats::RowStatSpec`]. It is
//!   checked against the oracle, a closed form and physical Metal; the
//!   product does not dispatch it until launch ownership (design unit 5) and
//!   the Metal cutover after it.
//! * **[`gemv`] (landed).** The direct GEMV and the shared-input GEMV, with
//!   `Dot` and a cross-lane fold whose order is data
//!   ([`gemv::CrossLaneFold`]). Checked against the oracle's f64 reference,
//!   physical Metal and `llc` for NVPTX and AMDGCN. [`gemv_recipe`] maps a
//!   plan and its emitted body onto it and refuses every other matrix form
//!   by name.
//! * **[`product`] (landed).** Matrix products: the tile body over the
//!   target's fragment table (`TileMma`, or a plain `Fma` tile where the
//!   table has no `f32` entry), the one-row class routed to GEMV-class
//!   bodies, and batched products with the grouped-query share. Checked
//!   against the oracle (the `Fma` tile and one-row bodies), physical Metal
//!   (fragments) and `llc` for NVPTX and AMDGCN. [`product_recipe`] maps a
//!   plan and its emitted body onto it.
//! * **[`scan`] (landed).** Sum, product, extremum, count, all and any scans
//!   (an extremum inclusive only), forward or reverse, as a three-stage program (blocks,
//!   carries, apply) with prefixes written in place to the output, using
//!   summary and optional group-total scratch; the order is data
//!   ([`radix_kir::scan::ScanOrder::Blocked`] or
//!   [`radix_kir::scan::ScanOrder::TwoLevel`]; sum and product default to
//!   two-level); and the grouped form, four stages with one running total per
//!   group, whose keys are term helpers lowered inline
//!   ([`lane::lower_term`]). Checked bit for bit against the oracle's `Scan`
//!   statement (or the grouped blocked order) and on physical Metal; the
//!   product launches it on Metal, CUDA and AMD. Integer identity sums use a
//!   checked per-bucket traversal; integer products remain refused by name.
//! * **[`recipes`].** [`recipes::lower_plan`] is the entry from a
//!   `CollectionKernelPlan` to a KIR [`Program`](radix_kir::Program), and
//!   [`recipes::recipe_of`] is its classifier: one kernel unit selects one
//!   [`Recipe`](recipes::Recipe) — the family whose spec builds its program —
//!   or one refusal by name, from the plan alone, so classification does not
//!   depend on the order a session's families run in. A session dispatches
//!   every unit through the classifier and hands it to the selected family's
//!   reader, so no family sees another family's units and a unit's outcome,
//!   refusal reason included, never depends on pass order.
//!   This plan-only entry lowers
//!   table-row gather with symbolic bindings; emission-carrying sessions bind
//!   actual gather and isolated cross-entropy operands through the recipe
//!   readers. Plans the classifier selects but no recipe lowers plan-only
//!   remain refused by name. The recipes are:
//!   1. row statistics (softmax, causal softmax, RMS norm, layer norm), built
//!      by [`row_stats`];
//!   2. the direct GEMV and the shared-input GEMV, with `Dot` ([`gemv`]);
//!   3. products: the tiled body with `TileMma`, the one-row class routed to
//!      GEMV-class bodies, batched products ([`product`]);
//!   4. grid reduce, with grid-stage fold data and the ordered combine law;
//!   5. attention, with the streaming-softmax serial law;
//!   6. quantized products, with `Packed` types and integer dot;
//!   7. scans, starting narrow (f32 sum and product): see [`scan`];
//!   8. rotary position embedding: see [`rope`];
//!   9. table-row gather: see [`gather`];
//!   10. isolated cross-entropy scalar output: see [`crux_rows`].
//! * **[`lane`] (seam only).** User lane-kernel lowering, MIR to KIR, and the
//!   GPU cutover (unit 9b), gated on the Cranelift printer matching the MIR
//!   runner byte for byte across the lane corpus. It refuses by name today.
//!   Its body lowering also decodes every read of a read-only bit-packed
//!   `tensor<uK|iK>` parameter from the `u32` word buffer (prior work Phase 2,
//!   `lane::body::packed`): one decode, ordinary integer KIR, no printer
//!   changes.
//!
//! The test-only parity harness lives in `tests/common/parity.rs`: recipe
//! migrations supply their lowering closure, inputs and output bounds; the
//! harness runs the independent oracle and compares an executed printed
//! artifact. It enforces launch/extent-map equality, reduction bounds or
//! route agreement for bounded floats, and bits for exact domains and
//! deterministic programs. `tests/common/metal.rs` executes printed MSL on
//! physical Metal; the smoke fixtures do not pretend the still-refused recipe
//! and lane lowering seams have migrated.
//!
//! Nothing here falls back: a plan or kernel that is not lowered is
//! [`LowerError::NotYet`], by name, and the caller keeps its existing path.

pub use radix_kir::printer::RefusalClass;
use radix_mir::StructLayoutRefusal;
use std::fmt;

pub mod artifact_completeness;
pub mod attention;
pub mod attention_operands;
pub mod boundary_abi;
pub mod constant_fold;
pub mod crux_entropia_int;
pub mod crux_rows;
pub mod device_plan_compiler;
pub mod device_plan_ingress;
pub mod device_program;
pub mod device_program_plans;
pub mod device_semantics;
/// Target-neutral placement and execution plans above a single-device semantic program.
pub mod distributed;
pub mod distributed_sum;
pub mod elementwise_plan;
mod exact_f32_sum;
pub mod gather;
pub mod gemm_epilogue;
#[cfg(test)]
mod gemm_epilogue_test;
pub mod gemv;
pub mod gemv_recipe;
pub mod grid_recipe;
pub mod grid_reduce;
pub mod host_partition;
pub mod indexed;
pub mod integer_cross_entropy_recipe;
pub mod kernel_decomposition;
pub mod kernel_plan;
pub mod kir_build;
pub mod lane;
pub mod logsumexp;
pub mod logsumexp_recipe;
#[cfg(test)]
mod packed_negative_matrix_test;
pub mod pointwise_fusion;
pub mod product;
pub mod product_recipe;
mod product_view;
pub mod profile;
pub mod profile_resources;
pub mod quantized;
pub mod recipes;
pub mod records;
pub mod reduce_tail;
pub mod rope;
pub mod routed_contraction;
pub mod row_stats;
pub mod row_wide;
pub mod scan;
pub mod scatter_add;
pub mod shaped_compare;
#[cfg(test)]
mod shaped_compare_test;
pub mod signature;
pub mod static_shape_fold;
pub mod stop_gate;
pub mod tensor_topk;
pub mod tensor_topk_recipe;

pub use artifact_completeness::{
    ArtifactPacketFacts, CompletenessError, EntrypointSymbolFact, LaunchDimensionFact,
    PreparedResourceFact, ReflectedKernelFact, ReflectedResourceFact, RegionPreparationFacts,
    check_preparation_completeness, derive_region_preparation_facts,
};
pub use boundary_abi::{
    BoundaryAbiError, BoundaryAbiKind, BoundaryCall, CallBinding, CallBindingRole,
    CallFailureBehavior, ExecutionDescriptor, HOST_CALL_ABI_VERSION, HostDeviceCall, MemberKernel,
    PreparedLaunchOccurrence, PreparedLaunchRegion, PreparedRegion, RegionArgumentLayout,
    derive_boundary_calls_with_program, derive_host_device_calls, derive_prepared_launch_regions,
    execution_descriptor_hash, validate_boundary_abi,
};
pub use device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRegistry, BufferRole, BufferVersion,
    DataFlowPair, DeviceProgram, DeviceProgramError, DeviceProgramLifetime, DeviceResource,
    KernelEmission, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit, ObservationCadence,
    RegistryBuffer, RegistryVersion, ResultBuffer,
};
pub use device_program_plans::{
    BackendRequirement, BindDescriptor, BindLayout, DECODE_GEMV_SELECTION_ENABLED,
    DECODE_GEMV_UNIFORM, ExecutorPlanExtension, KernelLaunchDescriptor, LaunchBufferSlot,
    LibraryBind, LibrarySelection, LogicalSignature, OffsetBinding, PACKED_BLOCK_BYTES_UNIFORM,
    PACKED_BLOCK_ELEMENTS_UNIFORM, PACKED_BYTES_UNIFORM, PACKED_LAYOUT_GGML_TYPE_ID_UNIFORM,
    PlanMappingError, PlanProvenance, QUANTIZED_GEMM_ENTRY, QUANTIZED_GEMV_ENTRY, RecipeKind,
    UniformBinding, UniformType, WorkspaceBinding, carried_plan_agrees, executor_plan_extension,
    kernel_plan_for_function, launch_descriptors, plan_for_collection_op,
    subchain_signature_for_emission,
};
pub use elementwise_plan::{
    COMPLEX_ELEMENT_NOT_YET, ConcreteTensorShape, ElementwiseBarrierError, ElementwiseExpr,
    ElementwiseInput, ElementwiseOp, ElementwiseOutput, ElementwisePlan, IndexMapping,
    NumericalPolicy, ReassociationPolicy, SourceSpanFact, plan_elementwise,
};
pub use host_partition::{
    CallsiteId, CallsiteRecord, EffectBoundaryRecord, HostPartition, HostPartitionError,
    PartitionMember, PartitionRecord, PartitionRole, RegionRecord, callee_function_ids,
    derive_host_partition, derive_partition_record, derive_partition_record_with_metadata,
};
pub use kernel_decomposition::{
    KernelDecomposition, KernelSubchain, decompose_kernel_function,
    decompose_kernel_function_matching, decompose_kernel_function_split,
    decompose_kernel_function_with_limit, decompose_kernel_function_with_options,
};
pub use kernel_plan::{
    BarrierPhase, BarrierPoint, CollectionKernelPlan, GroupedMatMulPlan, MatMulClass, MatMulDims,
    MatMulPlan, MatMulShapes, OobPaddingPolicy, PackedAdmissionError, PackedDequantError,
    PackedDequantKind, PackedDequantResolution, PlanValidationError, QuantizedGatherPlan,
    QuantizedMatMulPlan, ROW_REDUCTION_WORKGROUP_X, ReduceOp, ReductionPlan, RowReductionFacts,
    SIMDGROUP_MATMUL_MAX_N, SharedMemoryLayout, SimdgroupMatMulFacts, SsmConv1dPlan, SsmScanPlan,
    TRANSPOSE_WORKGROUP_X, TransposePlan, admit_quantized_gather, admit_quantized_matmul,
    causal_softmax_row_reduction_admission, layernorm_row_reduction_admission,
    matmul_class_for_extents, rmsnorm_row_reduction_admission, simdgroup_matmul_admission,
};
pub use static_shape_fold::{
    FoldedShapeFact, ShapeFactSource, ShapeFoldError, ShapeFoldKind, ShapeFoldOutcome,
    ShapeFoldReport, ShapeFoldedAdmission, admit_device_shape_materialization, fold_static_shapes,
    fold_validated_device_program,
};
pub use stop_gate::{
    DEFAULT_STOP_FLAG_BUFFER, STOP_FLAG_WORD_BYTES, StopGateError, StopGateSpec, gate_kernel,
    gate_program, stop_gate_stmt,
};

/// Why a lowering did not produce KIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LowerError {
    /// This recipe or kernel form is not lowered yet. `recipe` names it.
    /// Class [`RefusalClass::NotYet`].
    NotYet { recipe: &'static str },
    /// MIR's resolver refused the record layout (see
    /// [`StructLayoutRefusal::identifier`]). A refusal that is a broken
    /// lowering invariant (the type is not a record genus, or its fields are
    /// unknown) is class [`RefusalClass::Internal`], the packed width-three
    /// vector is [`RefusalClass::NotYet`], and every other resolver-subset
    /// refusal is [`RefusalClass::Impossible`].
    Layout {
        refusal: StructLayoutRefusal,
        class: RefusalClass,
    },
    /// The record layout is fine for the host but has no KIR representation.
    /// Class [`RefusalClass::Impossible`], except a field-name list that does
    /// not match the layout or a layout that resolves to an inconsistent
    /// record, which are broken invariants: [`RefusalClass::Internal`].
    RecordField {
        field: String,
        reason: &'static str,
        class: RefusalClass,
    },
    /// The validation context carries no interner, so field names cannot be
    /// resolved. Class [`RefusalClass::Internal`].
    NoInterner,
    /// The source ABI cannot be projected unambiguously.
    /// Class [`RefusalClass::Internal`].
    Signature { reason: &'static str },
    /// The plan's shape or operands do not fit the recipe's builder.
    /// Class is recorded at the refusal site.
    Shape {
        reason: &'static str,
        class: RefusalClass,
    },
    /// A user kernel form the lane lowering does not take, named. The old
    /// emitter path keeps the kernel.
    Unsupported {
        form: String,
        /// Why the form is not taken; the refusal's text does not depend on it.
        class: RefusalClass,
    },
    /// A single-word bit operation is unsupported on the target (e.g. `width > 32`
    /// without [`radix_kir::Feature::Int64`]). Carries the flat `E1952`
    /// (`WordBitTargetUnsupported`) diagnostic identity and structured facts.
    WordBitTargetUnsupported {
        method: &'static str,
        target: String,
        width: u32,
    },
}

impl LowerError {
    /// The class of this refusal: a construct the lowering can never express
    /// ([`RefusalClass::Impossible`]), work not done yet
    /// ([`RefusalClass::NotYet`]), or a broken lowering invariant
    /// ([`RefusalClass::Internal`]). A caller that decides between keeping
    /// its existing path and reporting a bug reads this, not the message.
    pub fn class(&self) -> RefusalClass {
        match self {
            Self::NotYet { .. } => RefusalClass::NotYet,
            Self::Layout { class, .. }
            | Self::RecordField { class, .. }
            | Self::Unsupported { class, .. } => *class,
            Self::WordBitTargetUnsupported { .. } => RefusalClass::Impossible,
            Self::NoInterner | Self::Signature { .. } => RefusalClass::Internal,
            Self::Shape { class, .. } => *class,
        }
    }

    /// Return the structured flat-code diagnostic for errors that carry a
    /// registered [`radix_diagnostics::DiagnosticId`].
    #[must_use]
    pub fn diagnostic(&self) -> Option<radix_diagnostics::Diagnostic> {
        match self {
            Self::WordBitTargetUnsupported {
                method,
                target,
                width,
            } => Some(
                radix_diagnostics::Diagnostic::from_id_bridged_with_message(
                    radix_diagnostics::DiagnosticId::WordBitTargetUnsupported,
                    format!(
                        "word-bit method `{method}` at width {width} is unsupported on target `{target}`"
                    ),
                )
                .with_arg("method", *method)
                .with_arg("target", target.clone())
                .with_arg("width", width.to_string()),
            ),
            _ => None,
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotYet { recipe } => write!(f, "`{recipe}` is not lowered to KIR yet"),
            Self::Layout { refusal, .. } => write!(f, "record layout refused: {refusal}"),
            Self::RecordField { field, reason, .. } => {
                write!(f, "record field `{field}`: {reason}")
            }
            Self::Signature { reason } => write!(f, "MIR kernel signature: {reason}"),
            Self::Shape { reason, .. } => write!(f, "plan shape: {reason}"),
            Self::Unsupported { form, .. } => {
                write!(f, "lane kernel form not lowered to KIR: {form}")
            }
            Self::WordBitTargetUnsupported {
                method,
                target,
                width,
            } => write!(
                f,
                "[{}] word-bit method `{method}` at width {width} is unsupported on target `{target}`",
                radix_diagnostics::DiagnosticId::WordBitTargetUnsupported.code()
            ),
            Self::NoInterner => {
                f.write_str("the validation context carries no interner to name record fields")
            }
        }
    }
}

impl std::error::Error for LowerError {}

impl From<StructLayoutRefusal> for LowerError {
    fn from(refusal: StructLayoutRefusal) -> Self {
        // The class of a resolver refusal: not a record genus or no recorded
        // field facts is a broken invariant, the packed width-three vector is
        // work not done yet, and every other refusal is the resolver's
        // admitted subset, which a KIR record field can never express.
        let class = match refusal {
            StructLayoutRefusal::NotAClass | StructLayoutRefusal::UnknownFields => {
                RefusalClass::Internal
            }
            StructLayoutRefusal::Vec3PackedNotYet => RefusalClass::NotYet,
            _ => RefusalClass::Impossible,
        };
        Self::Layout { refusal, class }
    }
}

#[cfg(test)]
#[path = "product_recipe_test.rs"]
mod product_recipe_test;

/// Write-scope facts for prefix thread groups.
pub mod group_write_scope;

#[cfg(test)]
mod runtime_empty_rope_test;

#[cfg(test)]
mod empty_attention_test;
