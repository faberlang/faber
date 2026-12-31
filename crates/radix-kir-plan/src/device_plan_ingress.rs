//! Dense model-fact ingress into the static device-plan compiler.
//!
//! Callers supply [`ModelGraphFacts`] with GGUF-style architecture/dimension facts and a chosen
//! sequence regime. This module does not parse GGUF, inspect weights, or run source/HIR analysis;
//! "analyzed" ingress means caller-supplied model facts, not the compiler's analyzed-HIR carrier.
//! [`ModelGraphFacts::new`] checks positive dimensions and grouped-query attention (GQA)
//! consistency, fixes batch to one, and derives the score scale. Public field mutation can bypass
//! those checks; materialization does not repeat all of them.
//!
//! [`materialize_typed_graph`] creates the same dense attention/FFN topology for every architecture
//! spelling, with graph-local IDs and facts embedded in its nodes; no type arena or interner is
//! required. Each layer is an independent graph fragment, not linked to the previous layer's
//! output. Regime labels do not introduce a KV cache or a separate single-token decode graph.
//! [`compile_analyzed_ingress`] then delegates recognition and static executor-section validation
//! to [`PlanCompiler`] in [`crate::device_plan_compiler`]. Neither operation constructs kernel
//! bodies, binds weights, or returns a MIR validation token.
//!
//! Invalid dimensions, graph structure, or recognized patterns return [`GraphError`], not rendered
//! diagnostics or a partial plan. Unchecked facts can also violate the divisor and node-ID limits
//! documented on [`materialize_typed_graph`]. Identity and debug helpers only build strings: there
//! is no cache storage, filesystem/process I/O, or device execution here. [`emit_debug_faber`] is
//! descriptive output, not source consumed by this ingress. Backend availability and numerical
//! execution are not verified here; static planning is separate from executable device-program
//! construction in [`crate::device_program`].

use crate::device_plan_compiler::{
    AttentionFacts, CompiledDevicePlan, GraphError, GraphNodeId, LibraryOperation,
    PLAN_COMPILER_REVISION, PlanCompiler, TensorShape, TypedModelGraph, TypedOp, TypedOpNode,
};
use radix_mir::text::push_line;

/// Materialization revision included in semantic-plan identities and debug output.
/// This is separate from the plan compiler's recognition revision and artifact ABI.
pub const INGRESS_REVISION: u32 = 1;

/// Prefix distinguishing semantic-plan identity strings from backend-artifact identities.
/// This module formats keys but does not own a cache.
pub const SEMANTIC_PLAN_KEY_CLASS: &str = "semantic-plan";

/// Prefix for backend-artifact identity strings composed by [`BackendArtifactKey::identity`].
pub const BACKEND_ARTIFACT_KEY_CLASS: &str = "backend-artifact";

/// Caller-supplied prefill or first-continuation label for semantic-plan identity and debug output.
///
/// The label and `ModelGraphFacts::seq` are independent inputs: this enum does not derive or
/// validate sequence length and does not change graph topology. Different regimes produce different
/// semantic identities even when all dimensions are equal. In particular, `Decode` does not imply
/// one projection row: graph construction uses the supplied sequence extent for all token rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanRegime {
    /// Prompt-end prefill.
    Prefill,
    /// First-continuation decode, conventionally `seq = prompt_len + 1`.
    /// The caller establishes that relationship; the materializer does not check it.
    Decode,
}

impl PlanRegime {
    /// Lowercase regime spelling used in identity strings and debug Faber.
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// Model dimensions and regime supplied by a header reader or another trusted producer.
///
/// [`Self::new`] establishes positive extents, an integral GQA ratio, matching hidden width, a
/// finite nonzero derived scale, and batch one. Public fields permit unchecked construction or
/// mutation; callers must preserve these facts before invoking graph/attention helpers. The struct
/// carries neither the header hash nor weights and does not prove support for the named
/// architecture. Batch, vocabulary, architecture, and regime affect identity/debug output, not
/// dense node topology.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelGraphFacts {
    /// Nonempty architecture label, conventionally GGUF's `general.architecture`.
    /// No supported-name allowlist, normalization, or identity-string escaping is applied.
    pub architecture: String,
    /// Number of independent dense layer fragments to materialize; positive after construction.
    /// Each fragment needs 20 graph IDs, but construction does not check the total ID budget.
    pub layers: u32,
    /// Hidden feature width, required by construction to equal `heads * head_dim`.
    pub hidden: u64,
    /// Query-head count; positive and divisible by `kv_heads` after construction.
    pub heads: u64,
    /// Positive key/value-head count used as the denominator of the GQA ratio.
    pub kv_heads: u64,
    /// Positive per-head feature width used to derive the frozen attention scale.
    pub head_dim: u64,
    /// Positive feed-forward intermediate width for gate/up/activation/product result shapes.
    pub ffn: u64,
    /// Positive vocabulary width carried in identity/debug output.
    /// Materialization does not create a vocabulary projection or logits node.
    pub vocab: u64,
    /// Positive sequence extent used for activation rows and both axes of attention scores.
    /// It is caller-selected, not derived from prompt length or the regime label.
    pub seq: u64,
    /// Batch extent recorded in identity/debug output; [`Self::new`] fixes this to one.
    /// Materialization has no batch axis and does not implement larger batches.
    pub batch: u64,
    /// Regime label for identity/debug output; does not select a different materialization path.
    pub regime: PlanRegime,
    /// IEEE-754 `f32` bits of `1 / sqrt(head_dim as f32)`, copied to attention facts.
    /// This derived value is not independently included in the semantic identity.
    pub scale_bits: u32,
}

impl ModelGraphFacts {
    /// Construct batch-one facts, deriving the frozen attention scale from the head width.
    ///
    /// All dimensions must be positive, query-head count must be divisible by key/value-head count,
    /// and `hidden` must equal `heads * head_dim`, evaluated with checked multiplication. The
    /// architecture need only be nonempty; it does not select a model-specific topology. `seq` and
    /// `regime` are accepted as supplied, without a prompt-length relationship check. This does not
    /// bound node counts or check packed attention strides; graph validation checks the strides
    /// during materialization.
    ///
    /// # Errors
    /// Returns [`GraphError::PatternMismatch`] with layer zero for an empty architecture, invalid
    /// dimensions/GQA ratio, an overflowing or mismatched hidden-width product, or invalid scale.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub fn new(
        architecture: impl Into<String>,
        layers: u32,
        hidden: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        ffn: u64,
        vocab: u64,
        seq: u64,
        regime: PlanRegime,
    ) -> Result<Self, GraphError> {
        let architecture = architecture.into();
        if architecture.is_empty()
            || layers == 0
            || hidden == 0
            || heads == 0
            || kv_heads == 0
            || head_dim == 0
            || ffn == 0
            || vocab == 0
            || seq == 0
            || !heads.is_multiple_of(kv_heads)
        {
            return Err(GraphError::PatternMismatch {
                layer: 0,
                detail: "analyzed GGUF header facts are incomplete or inconsistent".to_owned(),
            });
        }
        let q_per_kv = heads / kv_heads;
        let expected_hidden = kv_heads
            .checked_mul(q_per_kv)
            .and_then(|heads| heads.checked_mul(head_dim));
        if expected_hidden != Some(hidden) {
            return Err(GraphError::PatternMismatch {
                layer: 0,
                detail: format!(
                    "hidden {hidden} does not equal kv_heads {kv_heads} * q_per_kv {q_per_kv} * head_dim {head_dim}"
                ),
            });
        }
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        if !scale.is_finite() || scale == 0.0 {
            return Err(GraphError::PatternMismatch {
                layer: 0,
                detail: "attention scale derived from head_dim is invalid".to_owned(),
            });
        }
        Ok(Self {
            architecture,
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            ffn,
            vocab,
            seq,
            batch: 1,
            regime,
            scale_bits: scale.to_bits(),
        })
    }

    /// Return query heads per key/value group, assuming the constructor's divisibility invariant.
    /// Unchecked inconsistent fields can yield truncating division; this does not revalidate them.
    ///
    /// # Panics
    /// Panics if unchecked construction or mutation has made `kv_heads` zero.
    #[must_use]
    pub fn q_per_kv(&self) -> u64 {
        self.heads / self.kv_heads
    }

    /// Copy shared GQA dimensions and scale into the plan compiler's attention-fact representation.
    /// Does not revalidate extents or packed-stride products; graph validation does that later.
    ///
    /// # Panics
    /// Panics through [`Self::q_per_kv`] if `kv_heads` has been made zero.
    #[must_use]
    pub fn attention_facts(&self) -> AttentionFacts {
        AttentionFacts {
            kv_heads: self.kv_heads,
            q_per_kv: self.q_per_kv(),
            seq: self.seq,
            head_dim: self.head_dim,
            hidden: self.hidden,
            scale_bits: self.scale_bits,
        }
    }

    /// Format model dimensions, regime, and compiler/ingress revisions as a semantic-plan identity.
    ///
    /// This is a descriptive string, not a digest or cache lookup. It omits header hashes, weight
    /// hashes, and backend facts. The scale is assumed derived from `head_dim` and is not encoded
    /// separately, so callers must preserve that invariant. Architecture text is inserted verbatim,
    /// without escaping delimiters; this method does not validate mutated fields. Two values with
    /// different manually assigned scales can therefore share an identity while producing different
    /// attention uniforms. Do not use this string alone as content authentication for a plan.
    #[must_use]
    pub fn semantic_plan_identity(&self) -> String {
        format!(
            "{class}/arch={arch}/layers={layers}/hidden={hidden}/heads={heads}/kv={kv}/hd={hd}/ffn={ffn}/vocab={vocab}/batch={batch}/seq={seq}/regime={regime}/compiler={compiler}/ingress={ingress}",
            class = SEMANTIC_PLAN_KEY_CLASS,
            arch = self.architecture,
            layers = self.layers,
            hidden = self.hidden,
            heads = self.heads,
            kv = self.kv_heads,
            hd = self.head_dim,
            ffn = self.ffn,
            vocab = self.vocab,
            batch = self.batch,
            seq = self.seq,
            regime = self.regime.spelling(),
            compiler = PLAN_COMPILER_REVISION,
            ingress = INGRESS_REVISION,
        )
    }
}

/// Identity ingredients for a backend artifact derived from a semantic plan.
///
/// This separates semantic identity from backend/device/ABI/library policy. It is not a key for
/// packed weights or a prepared execution session and neither probes hardware nor validates that
/// an artifact exists. Public fields may be customized before formatting. Default ABI and library
/// revisions are literals, not values queried from a serializer or backend; callers must establish
/// agreement with the artifact they actually store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendArtifactKey {
    /// Semantic-plan identity the artifact is associated with; typically
    /// [`ModelGraphFacts::semantic_plan_identity`]. No provenance check is performed.
    pub semantic_identity: String,
    /// Backend label, set to `metal` by [`Self::metal`]; arbitrary text is accepted.
    pub backend: String,
    /// Device/capability-class label, fixed to `macos-arm64` by [`Self::metal`].
    /// This is declared key policy, not runtime capability detection.
    pub device_class: String,
    /// Artifact ABI identity label, set to the literal 8 by [`Self::metal`].
    /// It is not synchronized with the current FMIR wire version and is distinct from the
    /// executor extension's separately versioned ABI; formatting performs no compatibility check.
    pub artifact_abi: u32,
    /// Kernel-library revision policy, set to one by [`Self::metal`].
    pub kernel_library_revision: u32,
}

impl BackendArtifactKey {
    /// Construct a Metal artifact key with fixed `macos-arm64`, ABI 8, and library revision 1.
    ///
    /// Takes any semantic-identity string, including empty text, without validation. These
    /// constants are identity policy only: no device is queried, backend loaded, or artifact built.
    /// In particular, ABI 8 is not read from `radix-mir-fmir`'s `WIRE_DEVICE_PROGRAM_VERSION`.
    #[must_use]
    pub fn metal(semantic_identity: impl Into<String>) -> Self {
        Self {
            semantic_identity: semantic_identity.into(),
            backend: "metal".to_owned(),
            device_class: "macos-arm64".to_owned(),
            artifact_abi: 8,
            kernel_library_revision: 1,
        }
    }

    /// Format all fields under [`BACKEND_ARTIFACT_KEY_CLASS`] without cache access or hashing.
    ///
    /// Values, including the nested semantic identity, are inserted verbatim without escaping or
    /// validation. Callers must use consistent label conventions when comparing keys.
    #[must_use]
    pub fn identity(&self) -> String {
        format!(
            "{class}/semantic={semantic}/backend={backend}/device={device}/abi={abi}/lib={lib}",
            class = BACKEND_ARTIFACT_KEY_CLASS,
            semantic = self.semantic_identity,
            backend = self.backend,
            device = self.device_class,
            abi = self.artifact_abi,
            lib = self.kernel_library_revision,
        )
    }
}

/// Format the ordered layer/operation/source-node portion of a compiled schedule.
///
/// Calls are comma-separated and source IDs slash-separated; an empty schedule returns an empty
/// string. This is not a complete semantic or artifact digest: it omits shapes, binding metadata,
/// dependency lists, uniforms, backend requirements, and the text labels of `TypedOp::Other` nodes.
/// Equal strings alone do not prove that two plans execute equivalently. The plan is neither
/// mutated nor validated, and stored call indices are ignored in favor of vector order.
#[must_use]
pub fn schedule_identity(plan: &CompiledDevicePlan) -> String {
    plan.schedule
        .iter()
        .map(|call| {
            format!(
                "{}:{}:{}",
                call.layer,
                operation_spelling(call.operation),
                call.source_nodes
                    .iter()
                    .map(|node| node.0.to_string())
                    .collect::<Vec<_>>()
                    .join("/")
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Use the library entry name when present and an explicit `Generated` marker for fallback rows.
fn operation_spelling(operation: LibraryOperation) -> &'static str {
    operation.entry().unwrap_or("Generated")
}

/// Materialize a dense attention/FFN graph with 20 nodes per declared layer.
///
/// Callers must preserve [`ModelGraphFacts::new`]'s invariants and provide a feasible layer count.
/// Layers receive consecutive graph-local IDs from zero and independent input nodes; no edge links
/// one layer to the next. Each fragment represents input normalization, Q/K/V projections, causal
/// attention, output projection and residual normalization, then a gate/up FFN and final residual.
/// Unrecognized output/down projections and output/observation nodes remain ordinary graph nodes;
/// weight tensors, rotary embeddings, and persistent attention state are not represented.
/// Every architecture spelling and regime uses this same topology. Batch and vocabulary do not
/// introduce axes or nodes. The returned graph has passed structural/fact validation, not source
/// analysis, backend admission, or execution validation.
///
/// # Errors
/// Returns [`GraphError`] for invalid constructed shapes, invalid attention facts (including packed
/// stride overflow), or rejected node/edge structure. Unchecked zero layers yield an empty graph
/// rather than an error; this function does not repeat the full model-fact constructor checks.
///
/// # Panics
/// Panics if `kv_heads` is zero. Node-ID increment overflow can panic when overflow checks are
/// enabled; there is no checked allocation for a layer count requiring more than `u32` IDs. The
/// current allocator increments after every node, so callers must keep `20 * layers <= u32::MAX`
/// in addition to providing enough host memory for the graph.
pub fn materialize_typed_graph(facts: &ModelGraphFacts) -> Result<TypedModelGraph, GraphError> {
    let attention = facts.attention_facts();
    let mut nodes = Vec::new();
    let mut next_id = 0_u32;
    for layer in 0..facts.layers {
        nodes.extend(canonical_layer_nodes(
            layer,
            &mut next_id,
            facts,
            attention,
        )?);
    }
    TypedModelGraph::new(nodes)
}

/// Materialize dense model facts and pass the graph to [`PlanCompiler::compile`].
///
/// The facts are borrowed unchanged. Success returns only static schedule/binding/evidence data,
/// not generated kernel bodies or a device program. Preconditions are those of
/// [`materialize_typed_graph`]; no source front end or weight loader is invoked.
///
/// It does not accept or validate an `AnalyzedModule` or analyzed HIR despite its name. Projection
/// and FFN row extents come from `facts.seq`, not the regime label; a decode-labelled plan with a
/// longer sequence is not automatically a single-row GEMV plan.
///
/// # Errors
/// Propagates [`GraphError`] from graph materialization or pattern/executor-section admission.
/// No partial plan or rendered diagnostics are returned.
///
/// # Panics
/// Inherits [`materialize_typed_graph`]'s unchecked-zero-divisor and node-ID overflow conditions.
pub fn compile_analyzed_ingress(facts: &ModelGraphFacts) -> Result<CompiledDevicePlan, GraphError> {
    PlanCompiler.compile(&materialize_typed_graph(facts)?)
}

/// Build descriptive Faber text containing model facts, revisions, and semantic identity.
///
/// The returned string contains metadata comments and an empty `dense_plan` module, not a model
/// implementation. It is never parsed by this ingress and is not proof of source-language validity.
/// Facts are printed without validation or escaping; this performs no file I/O.
#[must_use]
pub fn emit_debug_faber(facts: &ModelGraphFacts) -> String {
    let mut source = String::new();
    push_line!(
        source,
        "# generated by device-plan-ingress revision {INGRESS_REVISION}"
    );
    push_line!(source, "# live path: purpose-built model-graph → plan");
    push_line!(source, "# architecture {}", facts.architecture);
    push_line!(source, "# layers {}", facts.layers);
    push_line!(source, "# hidden {}", facts.hidden);
    push_line!(source, "# heads {}", facts.heads);
    push_line!(source, "# kv_heads {}", facts.kv_heads);
    push_line!(source, "# head_dim {}", facts.head_dim);
    push_line!(source, "# ffn {}", facts.ffn);
    push_line!(source, "# vocab {}", facts.vocab);
    push_line!(source, "# batch {}", facts.batch);
    push_line!(source, "# seq {}", facts.seq);
    push_line!(source, "# regime {}", facts.regime.spelling());
    push_line!(source, "# compiler_revision {PLAN_COMPILER_REVISION}");
    push_line!(
        source,
        "# semantic_plan_key {}",
        facts.semantic_plan_identity()
    );
    source.push_str("modulus dense_plan {\n}\n");
    source
}

/// Build one independent dense layer fragment in dependency order. Preallocate labels so edges
/// can name later-constructed nodes while the returned vector still places every predecessor first.
/// The caller shares `next_id` across layers solely to prevent graph-local ID collisions.
fn canonical_layer_nodes(
    layer: u32,
    next_id: &mut u32,
    facts: &ModelGraphFacts,
    attention: AttentionFacts,
) -> Result<Vec<TypedOpNode>, GraphError> {
    let seq = facts.seq;
    let hidden = facts.hidden;
    let ffn = facts.ffn;
    let q = attention.q_dims();
    let kv = attention.kv_dims();
    let scores = vec![attention.kv_heads, attention.q_per_kv, seq, seq];
    // IDs are labels for graph provenance, not MIR function identities. Allocation is monotonic
    // across fragments; there is no checked overflow or remapping step in this materializer.
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        GraphNodeId(id)
    };
    // This graph records logical work for recognition, not weight ownership. Keeping projections
    // as semantic tags lets the compiler recognize shared Q/K/V and gate/up subgraphs without
    // fabricating buffer handles or a particular packed-weight representation.
    let input = alloc();
    let rms_attn = alloc();
    let proj_q = alloc();
    let proj_k = alloc();
    let proj_v = alloc();
    let grouped_scores = alloc();
    let scale = alloc();
    let softmax = alloc();
    let context = alloc();
    let output_proj = alloc();
    let residual_attn = alloc();
    let rms_ffn = alloc();
    let gate = alloc();
    let up = alloc();
    let activation = alloc();
    let mul = alloc();
    let down = alloc();
    let residual_ffn = alloc();
    let output = alloc();
    let observation = alloc();
    Ok(vec![
        node(input, layer, TypedOp::Input, &[seq, hidden], &[], None)?,
        node(
            rms_attn,
            layer,
            TypedOp::RmsNorm,
            &[seq, hidden],
            &[input],
            None,
        )?,
        node(
            proj_q,
            layer,
            TypedOp::ProjectionQ,
            &q,
            &[rms_attn],
            Some(attention),
        )?,
        node(
            proj_k,
            layer,
            TypedOp::ProjectionK,
            &kv,
            &[rms_attn],
            Some(attention),
        )?,
        node(
            proj_v,
            layer,
            TypedOp::ProjectionV,
            &kv,
            &[rms_attn],
            Some(attention),
        )?,
        node(
            grouped_scores,
            layer,
            TypedOp::GroupedScores,
            &scores,
            &[proj_q, proj_k],
            Some(attention),
        )?,
        node(
            scale,
            layer,
            TypedOp::Scale,
            &scores,
            &[grouped_scores],
            Some(attention),
        )?,
        node(
            softmax,
            layer,
            TypedOp::CausalSoftmax,
            &scores,
            &[scale],
            Some(attention),
        )?,
        node(
            context,
            layer,
            TypedOp::GroupedContext,
            &[seq, hidden],
            &[softmax, proj_v],
            Some(attention),
        )?,
        node(
            output_proj,
            layer,
            TypedOp::Other("output-projection".to_owned()),
            &[seq, hidden],
            &[context],
            None,
        )?,
        node(
            residual_attn,
            layer,
            TypedOp::ResidualAdd,
            &[seq, hidden],
            &[rms_attn, output_proj],
            None,
        )?,
        node(
            rms_ffn,
            layer,
            TypedOp::RmsNorm,
            &[seq, hidden],
            &[residual_attn],
            None,
        )?,
        node(
            gate,
            layer,
            TypedOp::SwiGluGate,
            &[seq, ffn],
            &[rms_ffn],
            None,
        )?,
        node(up, layer, TypedOp::SwiGluUp, &[seq, ffn], &[rms_ffn], None)?,
        node(
            activation,
            layer,
            TypedOp::SwiGluActivation,
            &[seq, ffn],
            &[gate],
            None,
        )?,
        node(
            mul,
            layer,
            TypedOp::SwiGluMul,
            &[seq, ffn],
            &[activation, up],
            None,
        )?,
        node(
            down,
            layer,
            TypedOp::Other("down-projection".to_owned()),
            &[seq, hidden],
            &[mul],
            None,
        )?,
        node(
            residual_ffn,
            layer,
            TypedOp::ResidualAdd,
            &[seq, hidden],
            &[residual_attn, down],
            None,
        )?,
        node(
            output,
            layer,
            TypedOp::Other("output".to_owned()),
            &[seq, hidden],
            &[residual_ffn],
            None,
        )?,
        node(
            observation,
            layer,
            TypedOp::Other("observation".to_owned()),
            &[seq, hidden],
            &[output],
            None,
        )?,
    ])
}

/// Construct a dense node through the positive-shape boundary. Only projection/attention nodes
/// carry GQA facts; expert-routing and state facts are absent because this topology has neither.
fn node(
    id: GraphNodeId,
    layer: u32,
    op: TypedOp,
    dims: &[u64],
    inputs: &[GraphNodeId],
    attention: Option<AttentionFacts>,
) -> Result<TypedOpNode, GraphError> {
    Ok(TypedOpNode {
        id,
        layer,
        op,
        shape: TensorShape::new(dims.to_vec())?,
        inputs: inputs.to_vec(),
        attention,
        moe: None,
        ssm: None,
    })
}

#[cfg(test)]
#[path = "device_plan_ingress_test.rs"]
mod tests;
