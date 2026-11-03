//! Recognition and static executor-plan construction for typed model graphs.
//!
//! [`PlanCompiler`] borrows a [`TypedModelGraph`] and returns a [`CompiledDevicePlan`]: scheduled
//! operations, per-layer decomposition evidence, and a version-one [`ExecutorPlanExtension`] with
//! logical signatures, view bindings, uniforms, and provenance. This is a model-operation graph,
//! not MIR lowered from analyzed HIR. Graph IDs and predecessor edges are local to that graph;
//! no type arena, interner, or MIR validation context accompanies the input.
//!
//! The producer supplies topologically ordered nodes, positive shapes, and trustworthy semantic
//! tags. Entry validation checks unique IDs, predecessor order, and supplied attention,
//! expert-routing, and state facts; shape positivity belongs to [`TensorShape::new`]. Recognizers
//! check only their implemented pattern constraints. Overlapping candidates are errors; every
//! unclaimed node gets a generated-call row. Calls are ordered by their earliest source position,
//! not by sorting the contracted graph, and only already-scheduled dependencies are recorded.
//! Consumers must not infer complete dependency preservation from successful graph validation.
//!
//! Compilation validates the executor section's version, indices, and primary descriptors before
//! returning it. Named views have element strides and offsets but no allocation identities; their
//! metadata is not a runtime binding plan. Success is neither a `ValidatedMir` token nor proof of
//! backend support, valid physical buffer wiring, or numerical equivalence.
//!
//! Failures return [`GraphError`] without emitting diagnostics or partial output. Some patterns
//! decline to fuse; malformed attention/router/state patterns can instead stop compilation. This
//! module only constructs owned data and strings: it does not read weights, allocate device
//! buffers, write files, launch tools, or execute kernels.
//!
//! [`crate::device_plan_ingress`] constructs the dense graph from model facts. MIR kernel recipe
//! mapping and the existing [`DeviceProgram`] adapter live in [`crate::device_program_plans`].
//! [`executor_plan_for_program`] exposes that separate projection without graph recognition; it
//! does not turn a compiled graph schedule into an executable device program. Runtime allocation
//! and view validation belong to `ExecutorPlanV2Facts` in `crate::device_program_plans`.

use crate::MirKernelWorkgroupCount;
use crate::abi::PackedStorageLayout;
use crate::device_program::{Binding, DeviceProgram};
use crate::device_program_plans::{
    BackendRequirement, BindDescriptor, BindLayout, EXECUTOR_PLAN_BIND_ABI_VERSION,
    ExecutorPlanExtension, LibraryBind, LibrarySelection, LogicalSignature, OffsetBinding,
    PlanProvenance, UniformBinding, WorkspaceBinding,
};
use crate::text::push_line;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Recognition revision recorded in selection provenance and ingress semantic-plan identities.
///
/// This identifies the compiler rules, not the executor section's independent ABI version.
pub const PLAN_COMPILER_REVISION: u32 = 1;

/// Identity of one node within a [`TypedModelGraph`].
///
/// The public `u32` payload (`.0`) is an opaque graph-local label, not a vector index, MIR function
/// ID, or persistent source identity. Zero is valid; IDs need not be dense or numerically
/// topological. The same number in a different graph has no implied relationship to this node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphNodeId(pub u32);

/// Target-neutral logical result shape, without element type, storage layout, or buffer identity.
///
/// [`Self::new`] enforces a nonempty list of positive axes. Public field construction and mutation
/// can bypass that check; graph validation does not repeat it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShape {
    /// Logical element extents, outermost first; empty and zero axes are invalid.
    /// Products are not checked here for representability as an allocation size.
    pub dims: Vec<u64>,
}

impl TensorShape {
    /// Construct a shape, rejecting empty or zero axes.
    ///
    /// # Errors
    /// Returns [`GraphError::InvalidShape`] with the supplied dimensions if the rank is zero or
    /// any extent is zero. No product or stride-overflow check is performed.
    pub fn new(dims: impl Into<Vec<u64>>) -> Result<Self, GraphError> {
        let dims = dims.into();
        if dims.is_empty() || dims.contains(&0) {
            return Err(GraphError::InvalidShape { dims });
        }
        Ok(Self { dims })
    }
}

/// Grouped-query attention (GQA) dimensions and frozen score scale for library recognition.
///
/// Graph validation requires positive head/sequence extents, `hidden == kv_heads * q_per_kv *
/// head_dim`, and representable packed Q/K/V strides. It does not inspect `scale_bits` or establish
/// that every node's shape matches these facts; attention recognition checks selected shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionFacts {
    /// Number of key/value groups.
    pub kv_heads: u64,
    /// Query heads sharing each key/value group.
    pub q_per_kv: u64,
    /// Sequence block length.
    pub seq: u64,
    /// Per-head feature width.
    pub head_dim: u64,
    /// Sequence-major hidden width, equal to `kv_heads * q_per_kv * head_dim` in valid facts.
    pub hidden: u64,
    /// Frozen score multiplier as IEEE-754 `f32` bits, copied into the `scale_bits` uniform.
    /// Graph validation does not reject non-finite or zero bit patterns.
    pub scale_bits: u32,
}

impl AttentionFacts {
    /// Check dimensions and the products used by packed input strides, without inspecting scale.
    fn valid(self) -> bool {
        let Some(hidden) = self
            .kv_heads
            .checked_mul(self.q_per_kv)
            .and_then(|heads| heads.checked_mul(self.head_dim))
        else {
            return false;
        };
        let Some(kv_stride) = self.seq.checked_mul(self.head_dim) else {
            return false;
        };
        if self.q_per_kv.checked_mul(kv_stride).is_none() {
            return false;
        }
        self.kv_heads > 0
            && self.q_per_kv > 0
            && self.seq > 0
            && self.head_dim > 0
            && self.hidden == hidden
    }

    /// Logical Q axes: key/value group, query head within the group, sequence row, feature.
    pub(crate) fn q_dims(self) -> Vec<u64> {
        vec![self.kv_heads, self.q_per_kv, self.seq, self.head_dim]
    }

    /// Logical K/V axes; one key or value head is shared by all query heads in its group.
    pub(crate) fn kv_dims(self) -> Vec<u64> {
        vec![self.kv_heads, self.seq, self.head_dim]
    }

    /// Packed element strides for the Q view; callers must first establish `valid()`.
    fn q_strides(self) -> Vec<u64> {
        vec![
            self.q_per_kv * self.seq * self.head_dim,
            self.seq * self.head_dim,
            self.head_dim,
            1,
        ]
    }

    /// Packed element strides for K/V views; callers must first establish `valid()`.
    fn kv_strides(self) -> Vec<u64> {
        vec![self.seq * self.head_dim, self.head_dim, 1]
    }

    /// Output-view element strides attached to logical `[group, q-head, row, feature]` axes.
    ///
    /// Both head axes currently use `head_dim`; the row axis uses `hidden`. These are the stored
    /// descriptor values, not a proof of an injective mapping to `[row, hidden]` storage. Section
    /// validation checks positive strides and matching rank, not whether distinct heads alias.
    fn sequence_major_output_strides(self) -> Vec<u64> {
        // The fused body addresses logical [group, q-head, row, d] while the
        // next O projection consumes sequence-major [row, hidden].
        vec![self.head_dim, self.head_dim, self.hidden, 1]
    }
}

/// Mixture-of-experts (`MoE`) dimensions and declared top-k policy for library recognition.
///
/// Graph validation requires positive dimensions and `active <= experts`. Router and grouped-expert
/// recognition additionally compare the facts and result shapes within each matched chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoEFacts {
    /// Declared expert count; also the router logit width.
    pub experts: u64,
    /// Declared active experts per token (top-k).
    pub active: u64,
    /// Token rows in this step.
    pub rows: u64,
    /// Model hidden width.
    pub hidden: u64,
    /// Per-expert FFN intermediate width.
    pub intermediate: u64,
}

impl MoEFacts {
    /// Reject empty dimensions and a top-k selection larger than the declared expert set.
    fn valid(self) -> bool {
        self.experts > 0
            && self.active > 0
            && self.active <= self.experts
            && self.rows > 0
            && self.hidden > 0
            && self.intermediate > 0
    }
}

/// State-space model (SSM) operation facts carried by a hybrid model graph.
///
/// The dimensions correspond to [`crate::SsmConv1dPlan`] and [`crate::SsmScanPlan`]. Graph
/// validation checks positive extents and rejects supplied facts on an incompatible operation.
/// Recognition requires facts to be present, the state-element product to fit `u64`, matching
/// operand shapes, and plain [`PackedStorageLayout::F32`] storage. Other layouts return a pattern
/// error; no implicit conversion is inserted. Actual backend execution is not verified by these
/// checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsmFacts {
    /// Causal convolution over `[length, channels]` state rows.
    Conv1d {
        /// Number of time rows.
        length: u64,
        /// Number of state channels per row.
        channels: u64,
        /// Number of causal kernel taps.
        kernel_width: u64,
        /// Stored kernel/state layout.
        layout: PackedStorageLayout,
    },
    /// Linear recurrence over `[length, state_dim]` state rows.
    Scan {
        /// Number of time rows.
        length: u64,
        /// Number of state values per row.
        state_dim: u64,
        /// Stored state/update layout.
        layout: PackedStorageLayout,
    },
}

impl SsmFacts {
    /// Structural validity is separate from whether the library can serve the declared layout.
    fn valid(self) -> bool {
        match self {
            Self::Conv1d {
                length,
                channels,
                kernel_width,
                ..
            } => length > 0 && channels > 0 && kernel_width > 0,
            Self::Scan {
                length, state_dim, ..
            } => length > 0 && state_dim > 0,
        }
    }

    /// Only plain F32 storage has a library-body admission path here.
    fn servable(self) -> bool {
        match self {
            Self::Conv1d { layout, .. } | Self::Scan { layout, .. } => {
                layout == PackedStorageLayout::F32
            }
        }
    }

    /// State axes in time-major order, used for both the primary bind and shape comparison.
    fn state_dims(self) -> Vec<u64> {
        match self {
            Self::Conv1d {
                length, channels, ..
            } => vec![length, channels],
            Self::Scan {
                length, state_dim, ..
            } => vec![length, state_dim],
        }
    }

    /// Flattened state-element count for the launch grid; `None` means multiplication overflow.
    fn extent(self) -> Option<u64> {
        match self {
            Self::Conv1d {
                length, channels, ..
            } => length.checked_mul(channels),
            Self::Scan {
                length, state_dim, ..
            } => length.checked_mul(state_dim),
        }
    }
}

/// Semantic model-graph operations, distinct from MIR collection recipes and library selections.
///
/// An operation tag alone does not authorize fusion: recognizers also inspect edges and selected
/// facts/shapes. Unclaimed operations retain a [`LibraryOperation::Generated`] schedule row. The
/// scores/scale/softmax/context chain can become one causal-attention call without consuming Q/K/V
/// projections, which may independently become one projection call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedOp {
    /// Shared input activation.
    Input,
    /// Query projection, with logical shape `[kv_heads, q_per_kv, seq, head_dim]`.
    ProjectionQ,
    /// Key projection, with logical shape `[kv_heads, seq, head_dim]`.
    ProjectionK,
    /// Value projection, with logical shape `[kv_heads, seq, head_dim]`.
    ProjectionV,
    /// Grouped Q·Kᵀ score operation.
    GroupedScores,
    /// Explicit score scaling operation.
    Scale,
    /// Causal row softmax operation.
    CausalSoftmax,
    /// Grouped probability·V context operation.
    GroupedContext,
    /// RMS normalization.
    RmsNorm,
    /// Residual addition.
    ResidualAdd,
    /// `SwiGLU` gate projection feeding the separate activation node.
    SwiGluGate,
    /// `SwiGLU` up projection.
    SwiGluUp,
    /// `SwiGLU` activation.
    SwiGluActivation,
    /// `SwiGLU` gate/up product.
    SwiGluMul,
    /// Router logits projection (one logit per declared expert).
    RouterProjection,
    /// Deterministic top-k + softmax router selection (device router body).
    RouterTopK,
    /// Grouped-expert `SwiGLU` gate projection.
    ExpertGate,
    /// Grouped-expert `SwiGLU` up projection.
    ExpertUp,
    /// Grouped-expert `SwiGLU` activation.
    ExpertActivation,
    /// Grouped-expert gate/up product.
    ExpertMul,
    /// Causal SSM convolution state operation.
    SsmConv1d,
    /// SSM linear-recurrence state operation.
    SsmScan,
    /// An ordinary operation with no admitted fusion pattern; the string is a descriptive label.
    /// The label is not parsed to infer a library body or included in the generic signature.
    Other(String),
}

/// One operation result and its direct data-flow edges in a model graph.
///
/// The producer supplies semantic tags and facts; this is not independently typechecked HIR.
/// There are no weight handles or physical allocations in a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedOpNode {
    /// Unique identity within the containing graph, independent of vector position.
    pub id: GraphNodeId,
    /// Producer-assigned layer label used for matching and decomposition, not an arena index.
    /// Zero is an ordinary layer; labels need not be dense.
    pub layer: u32,
    /// Semantic operation.
    pub op: TypedOp,
    /// Logical result extents; construct with [`TensorShape::new`] to enforce positive axes.
    pub shape: TensorShape,
    /// Direct predecessor IDs in this graph, all earlier in the node vector.
    /// Empty means no graph inputs. Some recognizers compare order or interpret positions.
    /// These edges do not identify which logical input view or weight slot a predecessor supplies.
    pub inputs: Vec<GraphNodeId>,
    /// GQA facts for attention recognition; `None` means no facts were supplied.
    /// Missing facts may prevent Q/K/V fusion or reject an otherwise recognized attention chain.
    pub attention: Option<AttentionFacts>,
    /// Expert-policy facts; `None` is allowed structurally but rejected by router or matched
    /// grouped-expert recognition when those operations require them.
    pub moe: Option<MoEFacts>,
    /// State dimensions/layout for convolution or scan. `Some` must match the operation variant;
    /// `None` passes structural validation but is rejected when recognizing an SSM operation.
    pub ssm: Option<SsmFacts>,
}

/// Ordered operation graph consumed by [`PlanCompiler`], without external arenas or side tables.
///
/// [`Self::new`] validates IDs, edges, and supplied facts. Because `nodes` is public, this value is
/// not a proof token: compilation validates it again. An empty graph is accepted and compiles to
/// an empty schedule and executor section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedModelGraph {
    /// Nodes in producer-supplied topological order; this order influences scheduling and identity.
    /// Validation neither sorts nodes nor requires their numeric IDs to increase.
    pub nodes: Vec<TypedOpNode>,
}

impl TypedModelGraph {
    /// Take ownership of a node vector after [`Self::validate`] accepts its structure and facts.
    ///
    /// The caller supplies topological order and valid [`TensorShape`] values. Construction does
    /// not sort, check arbitrary operation arity, or verify all result shapes.
    ///
    /// # Errors
    /// Returns the first [`GraphError`] from structural validation; no partial graph is returned.
    pub fn new(nodes: Vec<TypedOpNode>) -> Result<Self, GraphError> {
        let graph = Self { nodes };
        graph.validate()?;
        Ok(graph)
    }

    /// Check unique IDs, strictly earlier predecessors, and supplied attention/MoE/SSM facts.
    ///
    /// Missing optional facts are permitted. Present SSM facts must match the operation kind.
    /// This does not revalidate tensor shapes, scales, general arity, cross-layer edges, or
    /// operation-specific shape compatibility; those remain producer/recognizer responsibilities.
    ///
    /// # Errors
    /// Returns the first duplicate ID, unknown predecessor, self-edge, or invalid supplied fact.
    /// An absent or later predecessor is reported as [`GraphError::UnknownInput`]; a self-edge is
    /// [`GraphError::NonTopologicalEdge`]. Validation does not mutate the graph.
    pub fn validate(&self) -> Result<(), GraphError> {
        let mut positions = BTreeMap::new();
        for (position, node) in self.nodes.iter().enumerate() {
            if positions.insert(node.id, position).is_some() {
                return Err(GraphError::DuplicateNode(node.id));
            }
            if node.attention.is_some_and(|facts| !facts.valid()) {
                return Err(GraphError::InvalidAttentionFacts(node.id));
            }
            if node.moe.is_some_and(|facts| !facts.valid()) {
                return Err(GraphError::InvalidMoeFacts(node.id));
            }
            if node.ssm.is_some_and(|facts| !facts.valid())
                || !matches!(
                    (&node.op, node.ssm),
                    (TypedOp::SsmConv1d, Some(SsmFacts::Conv1d { .. }))
                        | (TypedOp::SsmScan, Some(SsmFacts::Scan { .. }))
                        | (_, None)
                )
            {
                return Err(GraphError::InvalidSsmFacts(node.id));
            }
            for input in &node.inputs {
                let Some(input_position) = positions.get(input) else {
                    return Err(GraphError::UnknownInput {
                        node: node.id,
                        input: *input,
                    });
                };
                if *input_position >= position {
                    return Err(GraphError::NonTopologicalEdge {
                        node: node.id,
                        input: *input,
                    });
                }
            }
        }
        Ok(())
    }

    /// Resolve a graph-local label without assuming dense IDs; `None` means no node has that ID.
    fn node(&self, id: GraphNodeId) -> Option<&TypedOpNode> {
        self.nodes.iter().find(|node| node.id == id)
    }
}

/// Logical executor body selected by recognition, not a `CollectionKernelPlan` variant.
///
/// A named entry expresses requested library work, not proof that a backend is present or admits
/// it. Backend requirements are carried separately in the executor selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryOperation {
    /// Fused grouped scores, scaling, causal softmax, and context.
    CausalAttention,
    /// Q/K/V projection group.
    QkvProjection,
    /// Residual add followed by RMS normalization.
    ResidualRmsNorm,
    /// `SwiGLU` gate/up/activation/product chain.
    SwiGlu,
    /// Router logits projection plus deterministic top-k/softmax selection.
    /// Its signature names expert-ID/weight outputs, but recognition does not connect physical
    /// buffers or require a graph edge to grouped-expert execution.
    RouterSelection,
    /// Grouped expert gate/up/activation/product library call.
    /// Recognition carries dimensions and policy, not a packed-weight layout or weight handles.
    GroupedExpertGemm,
    /// Causal SSM convolution body over state channels.
    SsmConv1d,
    /// SSM linear-recurrence scan body over state rows.
    SsmScan,
    /// Leave the source node unfused and select no named library entry.
    /// This is a fallback marker, not a generated kernel body or proof one can be emitted.
    Generated,
}

impl LibraryOperation {
    /// Stable logical library entry spelling, or `None` for [`Self::Generated`].
    /// Returning a name does not resolve or load an implementation.
    #[must_use]
    pub const fn entry(self) -> Option<&'static str> {
        match self {
            Self::CausalAttention => Some("CausalAttention"),
            Self::QkvProjection => Some("QkvProjection"),
            Self::ResidualRmsNorm => Some("ResidualRmsNorm"),
            Self::SwiGlu => Some("SwiGlu"),
            Self::RouterSelection => Some("RouterSelection"),
            Self::GroupedExpertGemm => Some("GroupedExpertGemm"),
            Self::SsmConv1d => Some("SsmConv1d"),
            Self::SsmScan => Some("SsmScan"),
            Self::Generated => None,
        }
    }

    /// Ordered logical view names for binding assignment, independent of graph node labels.
    /// Generic rows deliberately use a placeholder input/output signature, not inferred operands.
    fn signature(self) -> LogicalSignature {
        let (operation, inputs, outputs) = match self {
            Self::CausalAttention => ("CausalAttention", vec!["q", "k", "v"], vec!["output"]),
            Self::QkvProjection => (
                "QkvProjection",
                vec!["input", "q_weight", "k_weight", "v_weight"],
                vec!["q", "k", "v"],
            ),
            Self::ResidualRmsNorm => (
                "ResidualRmsNorm",
                vec!["residual", "skip", "gamma"],
                vec!["output"],
            ),
            Self::SwiGlu => ("SwiGlu", vec!["gate", "up"], vec!["output"]),
            Self::RouterSelection => (
                "RouterSelection",
                vec!["input", "router_weight"],
                vec!["expert_ids", "expert_weights"],
            ),
            Self::GroupedExpertGemm => (
                "GroupedExpertGemm",
                vec!["expert_ids", "expert_weights", "gate_weight", "up_weight"],
                vec!["output"],
            ),
            Self::SsmConv1d => ("SsmConv1d", vec!["input", "kernel"], vec!["output"]),
            Self::SsmScan => ("SsmScan", vec!["input"], vec!["output"]),
            Self::Generated => ("Generated", vec!["input"], vec!["output"]),
        };
        LogicalSignature {
            operation: operation.to_owned(),
            inputs: inputs.into_iter().map(str::to_owned).collect(),
            outputs: outputs.into_iter().map(str::to_owned).collect(),
        }
    }
}

/// One compiled call and the graph nodes represented by it.
///
/// Compiler-produced calls have nonempty, disjoint source lists that together cover every graph
/// node exactly once. Dependencies record external predecessors already assigned to earlier calls;
/// this record is not a full graph-validation proof. No per-source output mapping is retained for
/// a fused call, so this type alone cannot recover an intermediate result used outside the fusion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledCall {
    /// Zero-based position in the schedule and the matching executor selection index.
    pub index: usize,
    /// Producer-assigned layer label copied from the recognized pattern or unclaimed node.
    pub layer: u32,
    /// Selected executor operation.
    pub operation: LibraryOperation,
    /// Graph-local IDs consumed by this call; generated calls contain exactly one.
    /// Fused lists use the recognizer's operation order, not necessarily numeric ID order.
    pub source_nodes: Vec<GraphNodeId>,
    /// Sorted, unique indices of previously scheduled external predecessors.
    /// Internal edges within the fusion are omitted; empty means no such recorded dependencies.
    pub depends_on: Vec<usize>,
}

/// Per-layer accounting of graph nodes and compiled calls, not a measured dispatch count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerDecomposition {
    /// Producer-assigned layer label; zero is valid and absent labels have no row.
    pub layer: u32,
    /// Number of graph nodes before recognition.
    pub before_kernel_count: usize,
    /// Number of scheduled calls after recognition.
    pub after_kernel_count: usize,
    /// Non-generated selections in schedule order; empty means no fusion/library recognition.
    /// Generated calls still contribute to `after_kernel_count`.
    pub recognized: Vec<DecompositionRow>,
}

/// One recognized library selection in a layer's decomposition evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecompositionRow {
    /// Selected operation.
    pub operation: LibraryOperation,
    /// Nonempty graph-local source IDs in the same order as the scheduled call.
    pub source_nodes: Vec<GraphNodeId>,
}

/// Owned static planning result, not an executable device program or validated MIR.
///
/// [`PlanCompiler::compile`] produces one executor selection per call and sorted per-layer
/// accounting. Public mutation can invalidate these relationships. Empty input produces empty
/// vectors; no kernel body, weight payload, or device allocation is included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledDevicePlan {
    /// Calls ordered by earliest source-node position, with indices matching vector positions.
    pub schedule: Vec<ScheduledCall>,
    /// Before/after counts and recognized selections, sorted by ascending layer label.
    pub layers: Vec<LayerDecomposition>,
    /// Static version-one executor section checked against `schedule.len()` by the compiler.
    /// Its indices address this schedule, not an independently constructed program's kernel list.
    /// Named bindings use per-call slots without allocation handles or inter-call buffer links.
    pub executor_plan: ExecutorPlanExtension,
}

impl CompiledDevicePlan {
    /// Count all scheduled calls assigned to `layer`, including generated rows.
    /// Returns zero for an absent layer; the count is not read from cached decomposition evidence.
    #[must_use]
    pub fn kernel_count(&self, layer: u32) -> usize {
        self.schedule
            .iter()
            .filter(|call| call.layer == layer)
            .count()
    }

    /// Render the stored per-layer evidence as a Markdown table, without performing I/O.
    ///
    /// Source IDs within a selection are slash-separated; selections are comma-separated. An em
    /// dash denotes no recognized operations or sources. An empty plan still emits the header.
    /// This does not recompute or validate evidence after public-field mutation.
    #[must_use]
    pub fn decomposition_table(&self) -> String {
        let mut text = String::from(
            "| layer | before | after | recognized | source nodes |\n|---:|---:|---:|---|---|\n",
        );
        for layer in &self.layers {
            let recognized = layer
                .recognized
                .iter()
                .map(|row| row.operation.entry().unwrap_or("generated"))
                .collect::<Vec<_>>()
                .join(", ");
            let source_nodes = layer
                .recognized
                .iter()
                .map(|row| {
                    row.source_nodes
                        .iter()
                        .map(|node| node.0.to_string())
                        .collect::<Vec<_>>()
                        .join("/")
                })
                .collect::<Vec<_>>()
                .join(", ");
            push_line!(
                text,
                "| {} | {} | {} | {} | {} |",
                layer.layer,
                layer.before_kernel_count,
                layer.after_kernel_count,
                if recognized.is_empty() {
                    "—"
                } else {
                    &recognized
                },
                if source_nodes.is_empty() {
                    "—"
                } else {
                    &source_nodes
                },
            );
        }
        text
    }
}

/// Structural, recognition, or executor-section admission failure.
///
/// Compilation returns one error rather than diagnostics or a partial plan. Some recognizers
/// simply decline nonmatching candidates; errors indicate a rejected structure or admitted pattern
/// whose required facts are missing/inconsistent. These errors have graph/layer labels, not source
/// spans. [`fmt::Display`] supplies human-readable detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// The payload is a graph-local node ID declared more than once.
    DuplicateNode(GraphNodeId),
    /// A predecessor has not been seen in the node vector, either because it is absent or later.
    UnknownInput {
        /// Consumer whose predecessor could not be resolved.
        node: GraphNodeId,
        /// Unresolved predecessor label in the same graph.
        input: GraphNodeId,
    },
    /// A seen predecessor is not strictly earlier; the current validator uses this for self-edges.
    NonTopologicalEdge {
        /// Consumer that violates strict predecessor ordering.
        node: GraphNodeId,
        /// Seen predecessor label whose position is not earlier than the consumer.
        input: GraphNodeId,
    },
    /// Shape construction rejected rank zero or a zero axis; `dims` contains the rejected extents.
    InvalidShape { dims: Vec<u64> },
    /// The payload identifies a node with invalid supplied attention extents/products.
    InvalidAttentionFacts(GraphNodeId),
    /// The payload identifies a node with invalid supplied expert dimensions or top-k count.
    InvalidMoeFacts(GraphNodeId),
    /// The payload identifies a node with nonpositive state extents or mismatched SSM fact kind.
    InvalidSsmFacts(GraphNodeId),
    /// Recognition, overlap, or executor admission failed. `layer` identifies the candidate layer;
    /// zero also serves for whole-plan failures. `detail` is a human-readable reason, not a stable
    /// machine-readable subcode.
    PatternMismatch { layer: u32, detail: String },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateNode(id) => write!(f, "typed graph repeats node {}", id.0),
            Self::UnknownInput { node, input } => {
                write!(
                    f,
                    "typed graph node {} references unknown input {}",
                    node.0, input.0
                )
            }
            Self::NonTopologicalEdge { node, input } => write!(
                f,
                "typed graph edge {} -> {} is not in canonical topological order",
                input.0, node.0
            ),
            Self::InvalidShape { dims } => write!(f, "typed graph shape is invalid: {dims:?}"),
            Self::InvalidAttentionFacts(id) => {
                write!(
                    f,
                    "typed graph attention facts for node {} are invalid",
                    id.0
                )
            }
            Self::InvalidMoeFacts(id) => {
                write!(f, "typed graph MoE facts for node {} are invalid", id.0)
            }
            Self::InvalidSsmFacts(id) => {
                write!(f, "typed graph SSM facts for node {} are invalid", id.0)
            }
            Self::PatternMismatch { layer, detail } => {
                write!(f, "typed graph fusion miss in layer {layer}: {detail}")
            }
        }
    }
}

impl std::error::Error for GraphError {}

/// Stateless recognizer and static-plan builder for the supported model-operation patterns.
///
/// A compiler instance holds no cache, arenas, target selection, or device state.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlanCompiler;

impl PlanCompiler {
    /// Recognize a graph and construct deterministic schedule, binding, and decomposition data.
    ///
    /// The caller supplies semantically meaningful tags, edges, positive shapes, and any facts
    /// needed by its patterns. Structural validation runs again even for a graph built with
    /// [`TypedModelGraph::new`]. Unclaimed nodes get generated rows; overlapping fusions are
    /// rejected instead of choosing one by priority. Candidate order follows earliest source-node
    /// position, not a separate topological sort of the fused graph. Dependencies include only
    /// predecessors assigned to earlier calls; callers must not treat this as proof that arbitrary
    /// fusion boundaries preserve all graph dependencies or external uses of intermediate results.
    ///
    /// Success establishes the executor section's structural checks and one selection per call,
    /// not complete operand-buffer compatibility or backend capability admission. The primary
    /// descriptor must have nonempty positive dimensions and strides of equal rank and a positive
    /// grid; secondary view extents, allocation bounds, and stride aliasing are not checked here.
    /// Default row-major strides saturate on overflow and wide operation uniforms clamp to
    /// `u32::MAX`, so success is not proof that all extents are exactly representable on a host.
    /// Input is borrowed unchanged; no kernels are emitted or executed.
    ///
    /// # Errors
    /// Returns [`GraphError`] for invalid graph structure/facts, malformed recognized patterns,
    /// overlapping source sets, unsupported SSM storage, or invalid executor primary descriptors.
    /// Some nonmatching Q/K/V, residual, and `SwiGLU` candidates merely remain generated rows.
    pub fn compile(&self, graph: &TypedModelGraph) -> Result<CompiledDevicePlan, GraphError> {
        graph.validate()?;
        let candidates = Self::find_candidates(graph)?;
        let claimed = claim_fusion_nodes(&candidates)?;

        let mut all_candidates = candidates;
        for node in &graph.nodes {
            if !claimed.contains(&node.id) {
                all_candidates.push(Candidate {
                    layer: node.layer,
                    operation: LibraryOperation::Generated,
                    source_nodes: vec![node.id],
                });
            }
        }
        // Use graph positions, not numeric IDs: labels need not be monotonic. This preserves the
        // earliest source position of each candidate rather than topologically sorting fused calls.
        all_candidates.sort_by_key(|candidate| {
            candidate
                .source_nodes
                .iter()
                .filter_map(|id| graph.nodes.iter().position(|node| node.id == *id))
                .min()
                .unwrap_or(usize::MAX)
        });

        let mut node_to_schedule = BTreeMap::new();
        let mut schedule = Vec::with_capacity(all_candidates.len());
        let mut selections = Vec::with_capacity(all_candidates.len());
        for (index, candidate) in all_candidates.iter().enumerate() {
            // Internal fusion edges disappear from the call graph. The ordered set gives stable,
            // duplicate-free indices for external inputs already assigned to a schedule row.
            // An unassigned external input is omitted, not rejected. Because a fusion is placed
            // at its earliest source, topological node order alone does not establish call order.
            let mut depends_on = BTreeSet::new();
            for source in &candidate.source_nodes {
                let node = graph.node(*source).ok_or(GraphError::UnknownInput {
                    node: *source,
                    input: *source,
                })?;
                for input in &node.inputs {
                    if !candidate.source_nodes.contains(input)
                        && let Some(dependency) = node_to_schedule.get(input)
                    {
                        depends_on.insert(*dependency);
                    }
                }
            }
            if depends_on.iter().any(|dependency| *dependency >= index) {
                return Err(GraphError::PatternMismatch {
                    layer: candidate.layer,
                    detail: "fusion dependency is not earlier in the schedule".to_owned(),
                });
            }
            for source in &candidate.source_nodes {
                node_to_schedule.insert(*source, index);
            }
            let bind = Self::bind_for_candidate(graph, candidate)?;
            let attention_facts = candidate
                .source_nodes
                .iter()
                .find_map(|id| graph.node(*id).and_then(|node| node.attention));
            let moe_facts = candidate
                .source_nodes
                .iter()
                .find_map(|id| graph.node(*id).and_then(|node| node.moe));
            let ssm_facts = candidate
                .source_nodes
                .iter()
                .find_map(|id| graph.node(*id).and_then(|node| node.ssm));
            let seq_extent = Self::projection_step_rows(graph, candidate, attention_facts);
            selections.push(Self::selection_for_candidate(
                candidate,
                index,
                bind,
                attention_facts,
                moe_facts,
                ssm_facts,
                seq_extent,
            )?);
            schedule.push(ScheduledCall {
                index,
                layer: candidate.layer,
                operation: candidate.operation,
                source_nodes: candidate.source_nodes.clone(),
                depends_on: depends_on.into_iter().collect(),
            });
        }

        let layers = layer_decompositions(graph, &schedule);

        let executor_plan = ExecutorPlanExtension {
            abi_version: EXECUTOR_PLAN_BIND_ABI_VERSION,
            selections,
        };
        // Section validation is narrower than graph semantics: it checks version/index alignment
        // and primary descriptors, not the compatibility of every named view or backend feature.
        executor_plan
            .validate_for_kernel_count(schedule.len())
            .map_err(|detail| GraphError::PatternMismatch { layer: 0, detail })?;
        Ok(CompiledDevicePlan {
            schedule,
            layers,
            executor_plan,
        })
    }

    /// Run each recognizer before claiming nodes so overlap is diagnosed rather than hidden by
    /// whichever recognizer ran first. Numeric-ID sorting gives deterministic overlap traversal.
    fn find_candidates(graph: &TypedModelGraph) -> Result<Vec<Candidate>, GraphError> {
        let mut candidates = Vec::new();
        candidates.extend(Self::find_qkv(graph));
        candidates.extend(Self::find_attention(graph)?);
        candidates.extend(Self::find_residual_rms(graph));
        candidates.extend(Self::find_swiglu(graph));
        candidates.extend(Self::find_moe_router(graph)?);
        candidates.extend(Self::find_grouped_experts(graph)?);
        candidates.extend(Self::find_ssm(graph)?);
        candidates.sort_by_key(|candidate| candidate.source_nodes[0]);
        Ok(candidates)
    }

    /// Admit at most one Q/K/V group per layer, requiring identical ordered inputs, GQA facts,
    /// and expected output shapes. A partial group remains generated rather than rejecting.
    /// Inputs need not contain exactly one activation; weight presence and layout are not checked.
    fn find_qkv(graph: &TypedModelGraph) -> Vec<Candidate> {
        let mut candidates = Vec::new();
        let mut seen_layers = BTreeSet::new();
        for q in graph
            .nodes
            .iter()
            .filter(|node| node.op == TypedOp::ProjectionQ)
        {
            if seen_layers.contains(&q.layer) {
                continue;
            }
            let Some(facts) = q.attention else {
                continue;
            };
            if q.shape.dims != facts.q_dims() {
                continue;
            }
            let Some(k) = graph.nodes.iter().find(|node| {
                node.layer == q.layer
                    && node.op == TypedOp::ProjectionK
                    && node.inputs == q.inputs
                    && node.attention == Some(facts)
                    && node.shape.dims == facts.kv_dims()
            }) else {
                continue;
            };
            let Some(v) = graph.nodes.iter().find(|node| {
                node.layer == q.layer
                    && node.op == TypedOp::ProjectionV
                    && node.inputs == q.inputs
                    && node.attention == Some(facts)
                    && node.shape.dims == facts.kv_dims()
            }) else {
                continue;
            };
            seen_layers.insert(q.layer);
            candidates.push(Candidate {
                layer: q.layer,
                operation: LibraryOperation::QkvProjection,
                source_nodes: vec![q.id, k.id, v.id],
            });
        }
        candidates
    }

    /// Trace backward from context through softmax, scale, and scores. Without a two-input context
    /// and softmax this is not a candidate; once that prefix matches, missing links are errors.
    /// Q/K/V are checked but not consumed, so projection fusion remains independent.
    fn find_attention(graph: &TypedModelGraph) -> Result<Vec<Candidate>, GraphError> {
        let mut candidates = Vec::new();
        for context in graph
            .nodes
            .iter()
            .filter(|node| node.op == TypedOp::GroupedContext)
        {
            if context.inputs.len() != 2 {
                continue;
            }
            let Some(softmax) = context.inputs.iter().find_map(|id| {
                graph
                    .node(*id)
                    .filter(|node| node.op == TypedOp::CausalSoftmax)
            }) else {
                continue;
            };
            let Some(value) = context.inputs.iter().find_map(|id| {
                graph
                    .node(*id)
                    .filter(|node| node.op == TypedOp::ProjectionV)
            }) else {
                return Err(GraphError::PatternMismatch {
                    layer: context.layer,
                    detail: "attention context is missing its typed V projection".to_owned(),
                });
            };
            if softmax.inputs.len() != 1 {
                return Err(GraphError::PatternMismatch {
                    layer: context.layer,
                    detail: "causal softmax must have exactly one scale input".to_owned(),
                });
            }
            let Some(scale) = graph
                .node(softmax.inputs[0])
                .filter(|node| node.op == TypedOp::Scale && node.inputs.len() == 1)
            else {
                return Err(GraphError::PatternMismatch {
                    layer: context.layer,
                    detail: "causal softmax is not directly fed by a scale node".to_owned(),
                });
            };
            let Some(scores) = graph
                .node(scale.inputs[0])
                .filter(|node| node.op == TypedOp::GroupedScores && node.inputs.len() == 2)
            else {
                return Err(GraphError::PatternMismatch {
                    layer: context.layer,
                    detail: "attention scale is not directly fed by grouped scores".to_owned(),
                });
            };
            let Some(query) = scores.inputs.iter().find_map(|id| {
                graph
                    .node(*id)
                    .filter(|node| node.op == TypedOp::ProjectionQ)
            }) else {
                return Err(GraphError::PatternMismatch {
                    layer: context.layer,
                    detail: "attention scores are missing their typed Q projection".to_owned(),
                });
            };
            let Some(key) = scores.inputs.iter().find_map(|id| {
                graph
                    .node(*id)
                    .filter(|node| node.op == TypedOp::ProjectionK)
            }) else {
                return Err(GraphError::PatternMismatch {
                    layer: context.layer,
                    detail: "attention scores are missing their typed K projection".to_owned(),
                });
            };
            Self::attention_chain_facts(context, softmax, scale, scores, query, key, value)?;
            candidates.push(Candidate {
                layer: context.layer,
                operation: LibraryOperation::CausalAttention,
                source_nodes: vec![scores.id, scale.id, softmax.id, context.id],
            });
        }
        Ok(candidates)
    }

    /// Require common GQA facts and layer membership for the whole attention chain. Shape checks
    /// cover Q/K/V, scores, and final context, but not the intermediate scale/softmax results.
    fn attention_chain_facts(
        context: &TypedOpNode,
        softmax: &TypedOpNode,
        scale: &TypedOpNode,
        scores: &TypedOpNode,
        query: &TypedOpNode,
        key: &TypedOpNode,
        value: &TypedOpNode,
    ) -> Result<(), GraphError> {
        let facts = [context, softmax, scale, scores, query, key, value]
            .into_iter()
            .map(|node| node.attention)
            .collect::<Option<Vec<_>>>();
        let Some(facts) = facts else {
            return Err(GraphError::PatternMismatch {
                layer: context.layer,
                detail: "attention chain is missing typed GQA facts".to_owned(),
            });
        };
        if facts.iter().any(|fact| *fact != facts[0]) {
            return Err(GraphError::PatternMismatch {
                layer: context.layer,
                detail: "attention chain has inconsistent GQA facts".to_owned(),
            });
        }
        if [softmax, scale, scores, query, key, value]
            .into_iter()
            .any(|node| node.layer != context.layer)
        {
            return Err(GraphError::PatternMismatch {
                layer: context.layer,
                detail: "attention chain crosses transformer layers".to_owned(),
            });
        }
        let facts = facts[0];
        if query.shape.dims != facts.q_dims()
            || key.shape.dims != facts.kv_dims()
            || value.shape.dims != facts.kv_dims()
            || scores.shape.dims != vec![facts.kv_heads, facts.q_per_kv, facts.seq, facts.seq]
            || context.shape.dims != vec![facts.seq, facts.hidden]
        {
            return Err(GraphError::PatternMismatch {
                layer: context.layer,
                detail: "attention chain shapes do not match its GQA facts".to_owned(),
            });
        }
        Ok(())
    }

    /// Match a one-input RMS node fed by a same-layer two-input residual add. No result-shape or
    /// external-consumer check is performed here; a nonmatching edge shape leaves both generated.
    fn find_residual_rms(graph: &TypedModelGraph) -> Vec<Candidate> {
        let mut candidates = Vec::new();
        for rms in graph
            .nodes
            .iter()
            .filter(|node| node.op == TypedOp::RmsNorm)
        {
            if rms.inputs.len() != 1 {
                continue;
            }
            let Some(residual_id) = rms.inputs.iter().copied().find(|id| {
                graph.node(*id).is_some_and(|node| {
                    node.layer == rms.layer
                        && node.op == TypedOp::ResidualAdd
                        && node.inputs.len() == 2
                })
            }) else {
                continue;
            };
            candidates.push(Candidate {
                layer: rms.layer,
                operation: LibraryOperation::ResidualRmsNorm,
                source_nodes: vec![residual_id, rms.id],
            });
        }
        candidates
    }

    /// Match same-layer gate/up projections with identical ordered inputs, gate activation, and
    /// the final product. Arity/connectivity are checked; tensor-shape equivalence is not.
    fn find_swiglu(graph: &TypedModelGraph) -> Vec<Candidate> {
        let mut candidates = Vec::new();
        for mul in graph
            .nodes
            .iter()
            .filter(|node| node.op == TypedOp::SwiGluMul)
        {
            if mul.inputs.len() != 2 {
                continue;
            }
            let Some(activation) = mul.inputs.iter().find_map(|id| {
                graph
                    .node(*id)
                    .filter(|node| node.op == TypedOp::SwiGluActivation)
            }) else {
                continue;
            };
            let Some(up) = mul
                .inputs
                .iter()
                .find_map(|id| graph.node(*id).filter(|node| node.op == TypedOp::SwiGluUp))
            else {
                continue;
            };
            if activation.inputs.len() != 1 {
                continue;
            }
            let Some(gate) = graph
                .node(activation.inputs[0])
                .filter(|node| node.op == TypedOp::SwiGluGate && node.layer == mul.layer)
            else {
                continue;
            };
            if up.layer != mul.layer || activation.layer != mul.layer || gate.inputs != up.inputs {
                continue;
            }
            candidates.push(Candidate {
                layer: mul.layer,
                operation: LibraryOperation::SwiGlu,
                source_nodes: vec![gate.id, up.id, activation.id, mul.id],
            });
        }
        candidates
    }

    /// Recognize logits projection plus deterministic top-k/softmax as one router row.
    /// A top-k tag commits to explicit policy, arity, layer, and shape checks: an undeclared or
    /// inconsistent expert policy is rejected rather than guessed or left as a different body.
    fn find_moe_router(graph: &TypedModelGraph) -> Result<Vec<Candidate>, GraphError> {
        let mut candidates = Vec::new();
        for topk in graph
            .nodes
            .iter()
            .filter(|node| node.op == TypedOp::RouterTopK)
        {
            let Some(facts) = topk.moe else {
                return Err(GraphError::PatternMismatch {
                    layer: topk.layer,
                    detail: "router selection has no declared expert policy".to_owned(),
                });
            };
            if topk.inputs.len() != 1 {
                return Err(GraphError::PatternMismatch {
                    layer: topk.layer,
                    detail: "router top-k must have exactly one logits input".to_owned(),
                });
            }
            let Some(logits) = graph
                .node(topk.inputs[0])
                .filter(|node| node.op == TypedOp::RouterProjection)
            else {
                return Err(GraphError::PatternMismatch {
                    layer: topk.layer,
                    detail: "router top-k is not directly fed by router logits".to_owned(),
                });
            };
            if logits.layer != topk.layer || logits.moe != Some(facts) {
                return Err(GraphError::PatternMismatch {
                    layer: topk.layer,
                    detail: "router chain has inconsistent expert policy facts".to_owned(),
                });
            }
            if logits.shape.dims != vec![facts.rows, facts.experts]
                || topk.shape.dims != vec![facts.rows, facts.active]
            {
                return Err(GraphError::PatternMismatch {
                    layer: topk.layer,
                    detail: "router chain shapes do not match its expert policy".to_owned(),
                });
            }
            candidates.push(Candidate {
                layer: topk.layer,
                operation: LibraryOperation::RouterSelection,
                source_nodes: vec![logits.id, topk.id],
            });
        }
        Ok(candidates)
    }

    /// Match the expert gate/up/activation/product chain as one grouped-expert row. Once the
    /// connectivity matches, require common policy and `[rows, intermediate]` result shapes.
    /// This does not verify a graph edge from a router or connect its physical output buffers.
    fn find_grouped_experts(graph: &TypedModelGraph) -> Result<Vec<Candidate>, GraphError> {
        let mut candidates = Vec::new();
        for mul in graph
            .nodes
            .iter()
            .filter(|node| node.op == TypedOp::ExpertMul)
        {
            if mul.inputs.len() != 2 {
                continue;
            }
            let Some(activation) = mul.inputs.iter().find_map(|id| {
                graph
                    .node(*id)
                    .filter(|node| node.op == TypedOp::ExpertActivation)
            }) else {
                continue;
            };
            let Some(up) = mul
                .inputs
                .iter()
                .find_map(|id| graph.node(*id).filter(|node| node.op == TypedOp::ExpertUp))
            else {
                continue;
            };
            if activation.inputs.len() != 1 {
                continue;
            }
            let Some(gate) = graph
                .node(activation.inputs[0])
                .filter(|node| node.op == TypedOp::ExpertGate && node.layer == mul.layer)
            else {
                continue;
            };
            if up.layer != mul.layer || activation.layer != mul.layer || gate.inputs != up.inputs {
                continue;
            }
            let facts = [gate, up, activation, mul]
                .into_iter()
                .map(|node| node.moe)
                .collect::<Option<Vec<_>>>()
                .ok_or(GraphError::PatternMismatch {
                    layer: mul.layer,
                    detail: "grouped expert chain is missing expert policy facts".to_owned(),
                })?;
            if facts.iter().any(|fact| *fact != facts[0]) {
                return Err(GraphError::PatternMismatch {
                    layer: mul.layer,
                    detail: "grouped expert chain has inconsistent expert policy facts".to_owned(),
                });
            }
            let facts = facts[0];
            if [gate, up, activation, mul]
                .into_iter()
                .any(|node| node.shape.dims != vec![facts.rows, facts.intermediate])
            {
                return Err(GraphError::PatternMismatch {
                    layer: mul.layer,
                    detail: "grouped expert chain shapes do not match its expert policy".to_owned(),
                });
            }
            candidates.push(Candidate {
                layer: mul.layer,
                operation: LibraryOperation::GroupedExpertGemm,
                source_nodes: vec![gate.id, up.id, activation.id, mul.id],
            });
        }
        Ok(candidates)
    }

    /// Recognize single-node SSM operations with declared state facts and matching inputs.
    /// Only F32 state storage is admitted; other layouts are errors rather than implicit
    /// conversions or fallback dense kernels. Convolution additionally needs a same-layer kernel
    /// vector of exactly `kernel_width` elements.
    fn find_ssm(graph: &TypedModelGraph) -> Result<Vec<Candidate>, GraphError> {
        let mut candidates = Vec::new();
        for node in graph
            .nodes
            .iter()
            .filter(|node| matches!(node.op, TypedOp::SsmConv1d | TypedOp::SsmScan))
        {
            let Some(facts) = node.ssm else {
                return Err(GraphError::PatternMismatch {
                    layer: node.layer,
                    detail: "SSM state operation has no declared state facts".to_owned(),
                });
            };
            if !facts.servable() {
                return Err(GraphError::PatternMismatch {
                    layer: node.layer,
                    detail: format!("SSM state layout {facts:?} is not servable"),
                });
            }
            let Some(extent) = facts.extent() else {
                return Err(GraphError::PatternMismatch {
                    layer: node.layer,
                    detail: "SSM state extent overflows the plan grid".to_owned(),
                });
            };
            if extent == 0 || node.shape.dims != facts.state_dims() {
                return Err(GraphError::PatternMismatch {
                    layer: node.layer,
                    detail: "SSM state shape does not match its typed facts".to_owned(),
                });
            }
            match facts {
                SsmFacts::Conv1d { kernel_width, .. } => {
                    if node.inputs.len() != 2 {
                        return Err(GraphError::PatternMismatch {
                            layer: node.layer,
                            detail: "SSM conv1d requires state and kernel inputs".to_owned(),
                        });
                    }
                    let Some(input) = graph.node(node.inputs[0]) else {
                        return Err(GraphError::UnknownInput {
                            node: node.id,
                            input: node.inputs[0],
                        });
                    };
                    let Some(kernel) = graph.node(node.inputs[1]) else {
                        return Err(GraphError::UnknownInput {
                            node: node.id,
                            input: node.inputs[1],
                        });
                    };
                    if input.layer != node.layer || input.shape.dims != node.shape.dims {
                        return Err(GraphError::PatternMismatch {
                            layer: node.layer,
                            detail: "SSM conv1d input shape is not the declared state shape"
                                .to_owned(),
                        });
                    }
                    if kernel.layer != node.layer || kernel.shape.dims != vec![kernel_width] {
                        return Err(GraphError::PatternMismatch {
                            layer: node.layer,
                            detail: "SSM conv1d kernel shape is not the declared width".to_owned(),
                        });
                    }
                    candidates.push(Candidate {
                        layer: node.layer,
                        operation: LibraryOperation::SsmConv1d,
                        source_nodes: vec![node.id],
                    });
                }
                SsmFacts::Scan { .. } => {
                    if node.inputs.len() != 1 {
                        return Err(GraphError::PatternMismatch {
                            layer: node.layer,
                            detail: "SSM scan requires exactly one state input".to_owned(),
                        });
                    }
                    let Some(input) = graph.node(node.inputs[0]) else {
                        return Err(GraphError::UnknownInput {
                            node: node.id,
                            input: node.inputs[0],
                        });
                    };
                    if input.layer != node.layer || input.shape.dims != node.shape.dims {
                        return Err(GraphError::PatternMismatch {
                            layer: node.layer,
                            detail: "SSM scan input shape is not the declared state shape"
                                .to_owned(),
                        });
                    }
                    candidates.push(Candidate {
                        layer: node.layer,
                        operation: LibraryOperation::SsmScan,
                        source_nodes: vec![node.id],
                    });
                }
            }
        }
        Ok(candidates)
    }

    /// Build a primary launch view. Attention uses logical Q axes with output strides and a
    /// head-group grid; SSM uses state axes with a flattened element grid. Other operations use
    /// the first source shape and a unit grid, not independently inferred per-operand shapes.
    fn bind_for_candidate(
        graph: &TypedModelGraph,
        candidate: &Candidate,
    ) -> Result<BindDescriptor, GraphError> {
        if candidate.operation == LibraryOperation::CausalAttention {
            let facts = candidate
                .source_nodes
                .iter()
                .find_map(|id| graph.node(*id).and_then(|node| node.attention))
                .ok_or_else(|| GraphError::PatternMismatch {
                    layer: candidate.layer,
                    detail: "causal attention selection has no bind facts".to_owned(),
                })?;
            let dims = facts.q_dims();
            return Ok(BindDescriptor {
                dims,
                strides: facts.sequence_major_output_strides(),
                layout: BindLayout::Strided,
                grid: MirKernelWorkgroupCount {
                    x: facts.kv_heads,
                    y: facts.q_per_kv,
                    z: 1,
                },
            });
        }
        if matches!(
            candidate.operation,
            LibraryOperation::SsmConv1d | LibraryOperation::SsmScan
        ) {
            let facts = candidate
                .source_nodes
                .iter()
                .find_map(|id| graph.node(*id).and_then(|node| node.ssm))
                .ok_or_else(|| GraphError::PatternMismatch {
                    layer: candidate.layer,
                    detail: "SSM selection has no state facts".to_owned(),
                })?;
            let extent = facts.extent().ok_or_else(|| GraphError::PatternMismatch {
                layer: candidate.layer,
                detail: "SSM state extent overflows the plan grid".to_owned(),
            })?;
            let dims = facts.state_dims();
            let strides = row_major_strides(&dims);
            return Ok(BindDescriptor {
                dims,
                strides,
                layout: BindLayout::RowMajor,
                grid: MirKernelWorkgroupCount {
                    x: extent,
                    y: 1,
                    z: 1,
                },
            });
        }
        let node =
            graph
                .node(candidate.source_nodes[0])
                .ok_or_else(|| GraphError::PatternMismatch {
                    layer: candidate.layer,
                    detail: "selection source node disappeared".to_owned(),
                })?;
        let dims = node.shape.dims.clone();
        let strides = row_major_strides(&dims);
        Ok(BindDescriptor {
            dims,
            strides,
            layout: BindLayout::RowMajor,
            grid: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        })
    }

    /// Derive the current projection/token-row extent rather than assuming it equals the retained
    /// attention context length. Q and K/V store that axis at different positions. Prefer shape
    /// for projection/FFN/router/expert rows and attention facts otherwise; zero means unavailable.
    /// The result controls the `decode_gemv` metadata bit for Q/K/V and `SwiGLU`; setting it does
    /// not select a different library entry or override the consumer's GEMV admission policy.
    fn projection_step_rows(
        graph: &TypedModelGraph,
        candidate: &Candidate,
        attention_facts: Option<AttentionFacts>,
    ) -> u64 {
        let from_shape = candidate.source_nodes.first().and_then(|id| {
            graph.node(*id).and_then(|node| match node.op {
                TypedOp::ProjectionQ => node.shape.dims.get(2).copied(),
                TypedOp::ProjectionK | TypedOp::ProjectionV => node.shape.dims.get(1).copied(),
                _ => node.shape.dims.first().copied(),
            })
        });
        if matches!(
            candidate.operation,
            LibraryOperation::QkvProjection
                | LibraryOperation::SwiGlu
                | LibraryOperation::RouterSelection
                | LibraryOperation::GroupedExpertGemm
        ) {
            return from_shape
                .or_else(|| attention_facts.map(|facts| facts.seq))
                .unwrap_or(0);
        }
        attention_facts
            .map(|facts| facts.seq)
            .or(from_shape)
            .unwrap_or(0)
    }

    /// Assemble one versioned executor row. Named views use sequential group-zero binding slots
    /// and zero offsets; they are static metadata, not allocated or connected device resources.
    /// Attention has distinct Q/K/V/output views, a scale uniform, and zero-byte workspace with
    /// 16-byte alignment; other signatures mostly reuse the primary shape for all views.
    #[allow(clippy::too_many_arguments)]
    fn selection_for_candidate(
        candidate: &Candidate,
        index: usize,
        bind: BindDescriptor,
        attention_facts: Option<AttentionFacts>,
        moe_facts: Option<MoEFacts>,
        ssm_facts: Option<SsmFacts>,
        seq_extent: u64,
    ) -> Result<LibrarySelection, GraphError> {
        let operation = candidate.operation;
        let logical_signature = operation.signature();
        let library_entry = operation.entry().map(str::to_owned);
        let mut binds = Vec::new();
        let mut offsets = Vec::new();
        let causal_facts = if operation == LibraryOperation::CausalAttention {
            Some(attention_facts.ok_or_else(|| missing_facts(candidate, "attention"))?)
        } else {
            None
        };
        if let Some(facts) = causal_facts {
            push_causal_attention_binds(facts, &mut binds, &mut offsets);
        } else {
            push_signature_binds(
                operation,
                &logical_signature,
                &bind,
                ssm_facts,
                candidate,
                &mut binds,
                &mut offsets,
            )?;
        }
        let (mut uniforms, workspace, mut requirements) = if let Some(facts) = causal_facts {
            (
                vec![u32_uniform("scale_bits", u64::from(facts.scale_bits))],
                Some(WorkspaceBinding {
                    bytes: 0,
                    alignment: 16,
                }),
                vec![BackendRequirement {
                    backend: "metal".to_owned(),
                    feature: "CausalAttention".to_owned(),
                }],
            )
        } else {
            (Vec::new(), None, Vec::new())
        };
        // A logical entry does not imply backend support. Carry operation-specific uniforms
        // and Metal capability requirements so a later dispatcher can admit or refuse the body.
        push_operation_uniforms(
            operation,
            moe_facts,
            ssm_facts,
            candidate,
            &mut uniforms,
            &mut requirements,
        )?;
        if matches!(
            operation,
            LibraryOperation::QkvProjection | LibraryOperation::SwiGlu
        ) {
            uniforms.push(UniformBinding {
                name: crate::DECODE_GEMV_UNIFORM.to_owned(),
                ty: crate::device_program_plans::UniformType::U32,
                bits: u32::from(seq_extent == 1),
            });
        }
        Ok(LibrarySelection {
            kernel_index: index,
            library_entry,
            logical_signature,
            bind,
            binds,
            uniforms,
            offsets,
            workspace,
            backend_requirements: requirements,
            provenance: PlanProvenance {
                pass: "device-plan-compiler".to_owned(),
                revision: PLAN_COMPILER_REVISION,
                source_nodes: candidate.source_nodes.iter().map(|id| id.0).collect(),
            },
        })
    }
}

/// Reject overlapping recognized source sets before generated fallback rows are added. Silently
/// taking the first candidate would make recognition priority change which computation is replaced.
fn claim_fusion_nodes(candidates: &[Candidate]) -> Result<BTreeSet<GraphNodeId>, GraphError> {
    let mut claimed = BTreeSet::new();
    for candidate in candidates {
        for node in &candidate.source_nodes {
            if !claimed.insert(*node) {
                return Err(GraphError::PatternMismatch {
                    layer: candidate.layer,
                    detail: format!("node {} belongs to multiple fusions", node.0),
                });
            }
        }
    }
    Ok(claimed)
}

/// Attribute every graph node and call to its producer-supplied layer. Only named selections get
/// evidence rows, but generated calls remain in the after-count so reductions are not overstated.
fn layer_decompositions(
    graph: &TypedModelGraph,
    schedule: &[ScheduledCall],
) -> Vec<LayerDecomposition> {
    let mut layers = Vec::new();
    let mut layer_ids = graph
        .nodes
        .iter()
        .map(|node| node.layer)
        .collect::<Vec<_>>();
    layer_ids.sort_unstable();
    layer_ids.dedup();
    for layer in layer_ids {
        let recognized = schedule
            .iter()
            .filter(|call| call.layer == layer && call.operation != LibraryOperation::Generated)
            .map(|call| DecompositionRow {
                operation: call.operation,
                source_nodes: call.source_nodes.clone(),
            })
            .collect();
        layers.push(LayerDecomposition {
            layer,
            before_kernel_count: graph
                .nodes
                .iter()
                .filter(|node| node.layer == layer)
                .count(),
            after_kernel_count: schedule.iter().filter(|call| call.layer == layer).count(),
            recognized,
        });
    }
    layers
}

/// Packed row-major element strides, with the innermost axis contiguous.
///
/// Each outer stride is the next inner stride times the inner extent. Products saturate rather
/// than error on overflow; positive strides do not prove exact buffer-span arithmetic. Empty
/// dimensions produce an empty vector.
fn row_major_strides(dims: &[u64]) -> Vec<u64> {
    let mut strides = vec![1u64; dims.len()];
    for axis in (0..dims.len()).rev().skip(1) {
        strides[axis] = strides[axis + 1].saturating_mul(dims[axis + 1]);
    }
    strides
}

/// A `u32` uniform binding, clamping an over-wide extent to `u32::MAX`.
fn u32_uniform(name: &str, value: u64) -> UniformBinding {
    UniformBinding {
        name: name.to_owned(),
        ty: crate::device_program_plans::UniformType::U32,
        bits: u32::try_from(value).unwrap_or(u32::MAX),
    }
}

/// Copy the packed Q/K/V input views and the output strides declared by the attention facts.
/// Mirror each view in offset metadata so consumers need not recover layout from a kernel body.
fn push_causal_attention_binds(
    facts: AttentionFacts,
    binds: &mut Vec<LibraryBind>,
    offsets: &mut Vec<OffsetBinding>,
) {
    let views = [
        ("q", facts.q_dims(), facts.q_strides()),
        ("k", facts.kv_dims(), facts.kv_strides()),
        ("v", facts.kv_dims(), facts.kv_strides()),
        (
            "output",
            facts.q_dims(),
            facts.sequence_major_output_strides(),
        ),
    ];
    for (binding, (name, dims, strides)) in views.into_iter().enumerate() {
        binds.push(LibraryBind {
            name: name.to_owned(),
            binding: Binding {
                group: 0,
                binding: u32::try_from(binding).unwrap_or(u32::MAX),
            },
            dims,
            strides: strides.clone(),
            offset_elements: 0,
        });
        offsets.push(OffsetBinding {
            name: name.to_owned(),
            offset_elements: 0,
            strides,
        });
    }
}

/// Assign signature-ordered group-zero slots, inputs before outputs, with matching offset rows.
/// All views inherit the primary descriptor except the SSM convolution's one-dimensional kernel;
/// this helper does not derive actual projection-weight dimensions or physical buffer aliases.
/// Binding/offset strides are measured in elements, not bytes. The zero base offsets do not
/// declare shared storage: graph edges are not translated into allocation or alias identities.
fn push_signature_binds(
    operation: LibraryOperation,
    logical_signature: &LogicalSignature,
    bind: &BindDescriptor,
    ssm_facts: Option<SsmFacts>,
    candidate: &Candidate,
    binds: &mut Vec<LibraryBind>,
    offsets: &mut Vec<OffsetBinding>,
) -> Result<(), GraphError> {
    for (binding, name) in logical_signature.inputs.iter().enumerate() {
        let binding = Binding {
            group: 0,
            binding: u32::try_from(binding).unwrap_or(u32::MAX),
        };
        let (dims, strides) = if operation == LibraryOperation::SsmConv1d && name == "kernel" {
            let Some(SsmFacts::Conv1d { kernel_width, .. }) = ssm_facts else {
                return Err(missing_facts(candidate, "SSM conv"));
            };
            (vec![kernel_width], vec![1])
        } else {
            (bind.dims.clone(), bind.strides.clone())
        };
        binds.push(LibraryBind {
            name: name.clone(),
            binding,
            dims,
            strides: strides.clone(),
            offset_elements: 0,
        });
        offsets.push(OffsetBinding {
            name: name.clone(),
            offset_elements: 0,
            strides,
        });
    }
    for (offset, name) in logical_signature.outputs.iter().enumerate() {
        let binding = Binding {
            group: 0,
            binding: u32::try_from(logical_signature.inputs.len() + offset).unwrap_or(u32::MAX),
        };
        binds.push(LibraryBind {
            name: name.clone(),
            binding,
            dims: bind.dims.clone(),
            strides: bind.strides.clone(),
            offset_elements: 0,
        });
        offsets.push(OffsetBinding {
            name: name.clone(),
            offset_elements: 0,
            strides: bind.strides.clone(),
        });
    }
    Ok(())
}

/// Attach declared expert/state extents and Metal body requirements for operation-specific
/// admission. Missing matching facts are errors; wide uniform extents use `u32_uniform`'s clamp.
fn push_operation_uniforms(
    operation: LibraryOperation,
    moe_facts: Option<MoEFacts>,
    ssm_facts: Option<SsmFacts>,
    candidate: &Candidate,
    uniforms: &mut Vec<UniformBinding>,
    requirements: &mut Vec<BackendRequirement>,
) -> Result<(), GraphError> {
    match operation {
        LibraryOperation::RouterSelection => {
            let facts = moe_facts.ok_or_else(|| missing_facts(candidate, "router"))?;
            uniforms.push(u32_uniform("expert_count", facts.experts));
            uniforms.push(u32_uniform("active_experts", facts.active));
            requirements.push(BackendRequirement {
                backend: "metal".to_owned(),
                feature: "RouterSelection".to_owned(),
            });
        }
        LibraryOperation::GroupedExpertGemm => {
            let facts = moe_facts.ok_or_else(|| missing_facts(candidate, "expert"))?;
            uniforms.push(u32_uniform("expert_count", facts.experts));
            requirements.push(BackendRequirement {
                backend: "metal".to_owned(),
                feature: "GroupedExpertGemm".to_owned(),
            });
        }
        LibraryOperation::SsmConv1d => {
            let Some(SsmFacts::Conv1d { kernel_width, .. }) = ssm_facts else {
                return Err(missing_facts(candidate, "SSM conv"));
            };
            uniforms.push(u32_uniform("kernel_width", kernel_width));
            requirements.push(BackendRequirement {
                backend: "metal".to_owned(),
                feature: "SsmConv1d".to_owned(),
            });
        }
        LibraryOperation::SsmScan => {
            let Some(SsmFacts::Scan { state_dim, .. }) = ssm_facts else {
                return Err(missing_facts(candidate, "SSM scan"));
            };
            uniforms.push(u32_uniform("state_dim", state_dim));
            requirements.push(BackendRequirement {
                backend: "metal".to_owned(),
                feature: "SsmScan".to_owned(),
            });
        }
        _ => {}
    }
    Ok(())
}

/// A candidate reached selection without the typed facts its operation needs.
fn missing_facts(candidate: &Candidate, kind: &str) -> GraphError {
    GraphError::PatternMismatch {
        layer: candidate.layer,
        detail: format!("{kind} candidate carries no matching typed facts"),
    }
}

/// Project an existing [`DeviceProgram`] into a static executor section without graph fusion.
///
/// Delegates to [`crate::executor_plan_extension`]: one row per kernel in existing kernel order,
/// using carried plans, library-operation facts, and resource metadata, never emitted entry names.
/// Empty kernel lists produce empty selections. This borrows the program unchanged and neither
/// validates the returned section nor checks backend capabilities; consumers must do that before
/// interpreting selections. No kernel bodies or device resources are created.
///
/// Unlike graph compilation, provenance source numbers come from each kernel's MIR function ID,
/// not from `GraphNodeId`. Recipe-derived names and resource-derived `bufferN` views also differ
/// from the model recognizers' logical signatures; the two projections are not interchangeable.
#[must_use]
pub fn executor_plan_for_program(program: &DeviceProgram) -> ExecutorPlanExtension {
    crate::executor_plan_extension(program)
}

/// Internal recognition result; recognizers must supply a nonempty ordered source list because
/// later stages index its first element. Global overlap checking happens after all recognizers run.
#[derive(Debug, Clone)]
struct Candidate {
    layer: u32,
    operation: LibraryOperation,
    source_nodes: Vec<GraphNodeId>,
}

#[cfg(test)]
#[path = "device_plan_compiler_test.rs"]
mod tests;
