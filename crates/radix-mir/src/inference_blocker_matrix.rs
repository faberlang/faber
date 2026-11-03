//! Static inventory separating inference building blocks from end-to-end support claims.
//!
//! This module owns descriptive blocker categories, support postures, and explicit non-claims.
//! The two compiled-in slices are its complete inputs and outputs: accessors borrow them without
//! allocation, target filtering, feature detection, or MIR/arena state. Labels are fixed English
//! display text; callers should match enum variants rather than parse labels or row prose.
//!
//! These records are not target admission checks, structured diagnostics, or a model/session
//! runtime. Reading a row cannot enable a target, validate a program, load a model, or launch
//! work. There are no fallible operations, I/O, environment probes, or mutable side tables here.
//!
//! Row text and evidence strings are maintained separately from implementation. Evidence is
//! opaque display text: this module does not resolve paths, check symbols, or establish that a
//! cited proof still applies. Its continued accuracy is not verified. Use `tensor_systems_target`
//! for operation/target classifications, `tensor_placement` for placement policy, and target
//! services in `radix-module` for product command capabilities. A row's presence or absence is
//! never permission to emit or execute a program.

/// One descriptive blocker category, its posture, and explanatory source pointers.
///
/// Text fields are static strings compiled into the binary. No constructor verifies the prose
/// against the current compiler, and the row is not an executable capability gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceBlockerRow {
    /// Subsystem whose missing or delegated support this row describes.
    pub category: InferenceBlockerKind,
    /// Descriptive support posture, not an availability bit or severity ordering.
    pub status: InferenceBlockerStatus,
    /// Human-readable limitation text; not a diagnostic key or a machine-parsed contract.
    pub blocker: &'static str,
    /// Unresolved source-pointer text; existence and freshness are not verified by this module.
    pub evidence: &'static str,
}

/// Subsystem categories used to identify blocker rows independently of display labels.
///
/// Equality identifies a category within this API; declaration order is not a priority or a
/// dependency sequence. The inventory does not calculate categories from a program's tensor
/// operations or from an installed runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceBlockerKind {
    /// Model-format parsing and materialization, distinct from compiler tensor support.
    ModelLoading,
    /// Operation/type/target coverage required by inference graphs.
    TensorOps,
    /// Host/device data movement and synchronization policy.
    Placement,
    /// Advertised compiler/product target routes, distinct from a runtime implementation.
    TargetSurface,
    /// Loaded-model lifecycle and repeated inference execution ownership.
    Session,
}

impl InferenceBlockerKind {
    /// Return the fixed English display label for this variant; performs no locale lookup.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ModelLoading => "model loading",
            Self::TensorOps => "tensor ops",
            Self::Placement => "placement",
            Self::TargetSurface => "target surface",
            Self::Session => "session",
        }
    }
}

/// Descriptive postures used by the static blocker inventory.
///
/// Variants are not ordered progress states and do not enable or disable compiler routes. In
/// particular, delegated ownership is not evidence that the delegate implements the capability,
/// and checked debt does not mean every operation in that category has been exercised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceBlockerStatus {
    /// Work explicitly left outside the current support claim.
    Parked,
    /// Known coverage gaps retained despite some supported lower-level operations.
    CheckedDebt,
    /// An explicit operation is reserved; implicit behavior is not thereby supported.
    ReservedExplicitOperation,
    /// Compiler or artifact support without an associated runtime support claim.
    NoRuntimeClaim,
    /// Responsibility assigned outside this compiler surface, not implemented by this row.
    Delegated,
}

impl InferenceBlockerStatus {
    /// Return the fixed English display label for this variant; performs no locale lookup.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Parked => "parked",
            Self::CheckedDebt => "checked debt",
            Self::ReservedExplicitOperation => "reserved explicit operation",
            Self::NoRuntimeClaim => "no runtime claim",
            Self::Delegated => "delegated",
        }
    }
}

/// One explicitly unclaimed capability and its descriptive evidence pointer.
///
/// A row prevents interpreting lower-level tensor/compiler support as an end-to-end runtime
/// claim; it performs no check of a particular program or installed runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceNonClaim {
    /// Capability whose availability is deliberately not asserted by this inventory.
    pub claim: InferenceNonClaimKind,
    /// Unresolved explanatory source-pointer text; not a checked link or executable proof.
    pub evidence: &'static str,
}

/// End-to-end inference capabilities not established by compiler building blocks alone.
///
/// Each variant names the scope of a non-claim, not a hard-coded rejection reason. A supported
/// lower-level operation does not contradict an unclaimed complete runtime or model workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceNonClaimKind {
    /// Parity with a complete llama.cpp-style model inference stack.
    LlamaCppEquivalent,
    /// A production-grade model format loader and materializer.
    ProductionModelLoader,
    /// Runtime text/token conversion for model inputs and outputs.
    TokenizerRuntime,
    /// End-to-end execution of quantized inference models.
    QuantizedExecution,
    /// A GPU launch/runtime facility, rather than shader or artifact production alone.
    GpuLaunchRuntime,
    /// A loaded-model session runner with an inference lifecycle.
    InferenceSessionRunner,
}

impl InferenceNonClaimKind {
    /// Return the fixed English display label for this variant; performs no locale lookup.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::LlamaCppEquivalent => "llama.cpp-equivalent inference",
            Self::ProductionModelLoader => "production model loader",
            Self::TokenizerRuntime => "tokenizer runtime",
            Self::QuantizedExecution => "quantized execution",
            Self::GpuLaunchRuntime => "GPU launch/runtime",
            Self::InferenceSessionRunner => "inference session runner",
        }
    }
}

/// Compiled-in blocker inventory, in model, tensor, placement, target, and session order.
///
/// The table currently contains one row per category. Its prose and evidence are descriptive, not
/// dynamically checked support facts; prefer [`inference_blocker_rows`] for borrowed access.
/// Consumers needing one category should search by `category`, not rely on a fixed numeric slot.
pub const INFERENCE_BLOCKER_ROWS: &[InferenceBlockerRow] = &[
    InferenceBlockerRow {
        category: InferenceBlockerKind::ModelLoading,
        status: InferenceBlockerStatus::Parked,
        blocker: "GGUF parsing, tokenizer ownership, quantization, and dynamic-shape handoff remain parked; no production model loader is claimed. F32 safetensors tensor materialization lives in Gradus (`gradus/src/model/`). Inference fragment architecture (tiny linear → BERT-shaped) defines the vertical integration path (docs/factory/mir-swarm/fragment-architecture.md).",
        evidence: "docs/factory/mir-swarm/fragment-architecture.md; gradus/src/model/; docs/factory/safetensors-gguf-breakpoint-spike/goal.md",
    },
    InferenceBlockerRow {
        category: InferenceBlockerKind::TensorOps,
        status: InferenceBlockerStatus::CheckedDebt,
        blocker: "Native systems targets prove rank-1 f32 device-view elementwise arithmetic and reductions; rank-2 matmul promoted to NativeSupport on WgslText; batched matmul (rank-3+), non-WGSL targets (Metal, LLVM, Wasm), and f16/bf16 remain checked debt. Activations (ReLU, Sqrt, Gelu, Softmax forward) are available on Rust reference carrier; device-native activations are checked debt. Softmax VJP is deferred. Normalizations (LayerNorm) are available on Rust reference carrier; device-native normalizations are checked debt.",
        evidence: "crates/radix/src/mir/tensor_systems_target.rs::TENSOR_SYSTEMS_TARGET_ROWS",
    },
    InferenceBlockerRow {
        category: InferenceBlockerKind::Placement,
        status: InferenceBlockerStatus::ReservedExplicitOperation,
        blocker: "Host/device placement descriptors exist, but copy-in, readback, and sync are reserved explicit operations and implicit movement is fail-closed.",
        evidence: "crates/radix/src/mir/tensor_placement.rs::TENSOR_PLACEMENT_POLICY_ROWS",
    },
    InferenceBlockerRow {
        category: InferenceBlockerKind::TargetSurface,
        status: InferenceBlockerStatus::NoRuntimeClaim,
        blocker: "Metal/WGSL emit shader source only and report run/package=false; Radix FMIR image targets are check-only and delegated to Faber package builds.",
        evidence: "crates/radix/src/tool/commands/targets.rs::target_capabilities_for_surface",
    },
    InferenceBlockerRow {
        category: InferenceBlockerKind::Session,
        status: InferenceBlockerStatus::Delegated,
        blocker: "Radix owns compiler inspection and fail-closed emitters, not a loaded-model session lifecycle or product inference runner.",
        evidence: "crates/radix/src/mir/tensor_runtime_abi.rs::TENSOR_RUNTIME_ABI_ROWS",
    },
];

/// Compiled-in list of explicitly unclaimed inference capabilities, in declaration order.
///
/// These rows describe the inventory's scope, not exhaustive runtime capability detection.
/// Evidence is stored verbatim and is not checked when the table is read.
pub const INFERENCE_NON_CLAIMS: &[InferenceNonClaim] = &[
    InferenceNonClaim {
        claim: InferenceNonClaimKind::LlamaCppEquivalent,
        evidence: "crates/radix/src/mir/inference_blocker_matrix.rs::INFERENCE_BLOCKER_ROWS",
    },
    InferenceNonClaim {
        claim: InferenceNonClaimKind::ProductionModelLoader,
        evidence: "docs/factory/safetensors-gguf-breakpoint-spike/goal.md",
    },
    InferenceNonClaim {
        claim: InferenceNonClaimKind::TokenizerRuntime,
        evidence: "docs/factory/safetensors-gguf-breakpoint-spike/goal.md",
    },
    InferenceNonClaim {
        claim: InferenceNonClaimKind::QuantizedExecution,
        evidence: "docs/factory/safetensors-gguf-breakpoint-spike/goal.md",
    },
    InferenceNonClaim {
        claim: InferenceNonClaimKind::GpuLaunchRuntime,
        evidence: "crates/radix/src/tool/commands/targets.rs::radix_target_capabilities",
    },
    InferenceNonClaim {
        claim: InferenceNonClaimKind::InferenceSessionRunner,
        evidence: "crates/radix/src/mir/tensor_runtime_abi.rs::TENSOR_RUNTIME_ABI_ROWS",
    },
];

/// Borrow all compiled-in blocker rows without allocation or runtime inspection.
///
/// Returns [`INFERENCE_BLOCKER_ROWS`] unchanged, in its declared order; no filtering by target,
/// Cargo features, or installed tools is performed.
#[must_use]
pub fn inference_blocker_rows() -> &'static [InferenceBlockerRow] {
    INFERENCE_BLOCKER_ROWS
}

/// Borrow all compiled-in non-claims without allocation or capability probing.
///
/// Returns [`INFERENCE_NON_CLAIMS`] unchanged, in its declared order. A missing row would not
/// establish support for the omitted capability. This is the non-claim list, not a projection of
/// [`inference_blocker_rows`]; the two inventories have distinct categories and no index pairing.
#[must_use]
pub fn inference_non_claims() -> &'static [InferenceNonClaim] {
    INFERENCE_NON_CLAIMS
}
