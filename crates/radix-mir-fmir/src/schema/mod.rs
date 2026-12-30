//! Schema root of the FMIR device wire model.
//!
//! This module re-exports the optional device section with its typed device
//! program, backend artifacts, and optional distributed and session carriers
//! (`wire`, `device`, `distributed`, `executor_plan`), the artifact admission
//! gates and compatibility tables (`admit`, `requirements`,
//! `executor_plan_admission`), the identity digests (`hash`), the wire-level
//! semantic validation (`validate`), and the v1 physical execution/invocation
//! packets with their projection (`host_execution`,
//! `host_execution_project`). Every failure these schemas can produce is a
//! structured [`crate::error::FmirImageError`].
//!
//! The constants below are the format's version ratchets. Each one is an
//! exact-match clean break: a carried value that differs fails admission
//! with a structured version diagnostic, and no compatibility decoder
//! upgrades an older shape. The nested device-program wire version and each
//! optional section's own version are admitted independently, so a consumer
//! never silently misreads a newer sibling field it does not know.

mod admit;
mod device;
mod distributed;
mod distributed_identity;
mod executor_plan;
mod executor_plan_admission;
mod hash;
mod host_execution;
mod host_execution_project;
mod requirements;
mod scatter;
mod validate;
#[cfg(test)]
pub(crate) use validate::PRODUCER_INDEX_OPERATIONS;
mod wire;

pub use admit::admit_device_section_with_compat;
pub(crate) use admit::*;
pub use device::*;
pub use distributed::*;
pub use distributed_identity::*;
pub use executor_plan::*;
pub use executor_plan_admission::*;
pub use hash::*;
pub use host_execution::*;
pub use host_execution_project::*;
pub use requirements::*;
pub use scatter::*;
pub(crate) use validate::*;
pub use wire::*;

#[cfg(all(test, feature = "kir"))]
#[path = "distributed_identity_test.rs"]
mod distributed_identity_test;

#[cfg(test)]
#[path = "distributed_test.rs"]
mod distributed_test;

#[cfg(all(test, feature = "kir"))]
#[path = "md3h_distributed_test.rs"]
mod md3h_distributed_test;

#[cfg(all(test, feature = "kir"))]
#[path = "md3j_distributed_test.rs"]
mod md3j_distributed_test;

#[cfg(test)]
#[path = "session_test.rs"]
mod session_test;

#[cfg(test)]
#[path = "wire_test.rs"]
mod wire_test;

#[cfg(test)]
#[path = "host_execution_test.rs"]
mod host_execution_test;

#[cfg(test)]
#[path = "host_execution_project_test.rs"]
mod host_execution_project_test;

/// Package MIR artifact schema version. This is the scena manifest version
/// written by `radix-program`; ratchets as clean breaks with no compatibility
/// decoder. The nested device-program wire version
/// ([`WIRE_DEVICE_PROGRAM_VERSION`]) has its own independent ratchet.
// EligibilityScope changes the serialized intrinsic vocabulary. Old readers
// must reject the payload before interpreting the MIR program.
// Version 10 records mandatory compilation-mode identity in the toolchain.
// Version 11 preserves complete compiled device-function provenance.
// Version 12 carries the word-origin division/remainder operation tags.
// Version 13 adds the MirVectorOp::Math lane-lifted math variant.
// Version 14 adds parameterized binary float types (`FloatBits`, `SymbolicFloat`),
// `MirCollectionOp::Ldexp` / `TensorLdexp`, and `MirVectorOp::Ldexp`.
// Version 15 is the current package MIR schema before character classification.
// Version 16 adds `MirIntrinsic::CharClassification` to the serialized MIR program.
// Version 17 carries the authored thread-region mode in device function metadata.
// Version 18 adds `Type::SymbolicSigned`/`SymbolicUnsigned` and `Primitive::Signed`/`Unsigned`.
// Version 19 adds `MirIntrinsic::ShapedCompare` for internal fused whole-shape comparisons.
// Version 20 adds `MirCollectionOp::IsStrictSubset` and `MirCollectionOp::IsStrictSuperset`.
// Version 21 adds `MirCollectionOp::Fma`, `MirCollectionOp::TensorFma`, and `MirVectorOp::Fma`.
// Version 22 adds `MirIntrinsic::HostLaneLaunch`.
// Version 23 adds `BitsWidth::Width`, `Type::SymbolicBits`, and `IndexExpr::Add`/`Subtract`.
// Version 24 adds parameterized decimal types (`DecimalBits`, `SymbolicDecimal`, `Primitive::Decimal`)
// and `MirConstant::Decimal`.
// Version 25 adds shaped sign and rounding `MirMathFunction` variants (`Sign`, `Floor`, `Ceiling`, `Round`, `Truncate`).
// Version 26 lifts static integer/bits widths to `u16` (`<= 65535`) and adds `MirScalarLayout::U128`/`WideLimbs`.
// Version 27 unifies `words[N]` with `bits[32 * N]`, removes `Type::Words` / `MirAggregateKind::Words`, and adds `IndexExpr::Scale`.
// Version 28 adds static-axis indexed gather and scatter collection operations.
// Version 29 adds the internal `MirIntrinsic::TensorPermute` axis-permutation carrier.
// Version 30 records authored page-block widths in the type table snapshot.
// Version 31 adds character-indexed text search to the MIR collection vocabulary.
// Version 32 adds the serialized MirVectorOp::IntDot variant.
// Version 33 adds the text-list join collection operation.
// Version 34 records authored over-128-bit integer provenance in type snapshots.
// Version 35 records authored ordering on MIR reductions and scans.
// Version 36 adds the rational scalar layout and constant.
// Version 37 adds the typed receiver-bound text byte view.
// Version 38 adds `MirIntrinsic::WordBit` for single-word bit operations.
// Version 39 adds `MirFunction::is_arena` for function-level arena allocation scope.
// Version 40 carries the explicit virtual-space grid reduction domain and fallback.
// Version 41 adds `MirDeviceFunctionMetadata::symbol_suffix` for `@ faber kernel { suffix = "..." }`.
// Version 42 adds `MirDeviceFunctionMetadata::hidden_size_start` for compiler-owned hidden size carrier formals.
pub const PACKAGE_MIR_ARTIFACT_VERSION: u32 = 42;

/// The accepted artifact ABI/schema version of the `DeviceArtifact` packet:
/// the exact-match admission set for an artifact's declared `abi_version`.
/// It rides the coordinated artifact boundary (the host-call ABI version
/// and the device run-plan constructor ratchet move together); the nested
/// device-program wire ([`WIRE_DEVICE_PROGRAM_VERSION`]) has its own
/// exact-match ratchet and may advance independently. A deliberately
/// admitted minor-compatibility lane would be an explicit decision, never
/// a silent addition; a packet whose `abi_version` is not this value fails
/// admission with
/// [`UnsupportedArtifactAbiVersion`](crate::error::FmirImageError::ArtifactAbiVersionMismatch).
///
/// The artifact producer in the `faber` crate stamps its own copy of this
/// number; the two constants are changed together deliberately. A divergence
/// between them is a defect to record at the owning boundary, never
/// something to patch silently here.
pub const ARTIFACT_ABI_VERSION: u32 = 8;

/// The faber-owned wire/codec version of the typed device-program section
/// (the nested `v` field of [`FmirDeviceProgramSection`]). Bumped in lockstep
/// with the `DEVICE_RUN_PLAN_VERSION` constructor ratchet; bumped `3 → 4` by
/// the validation step 3R U1 clean break (F7/S8), `4 → 5` by the S5-U5b clean break
/// (the declared `RepeatingStep` step count rides the lifetime variant),
/// `5 → 6` by the validation step 5A U1 clean break (S5A-U1: every result row's
/// observation fact carries the explicit **observation cadence** —
/// `PerStep`/`EndOfRun` — so the canonical wire bytes change when the
/// readback cadence changes), `6 → 7` by the S6-C2 clean break (the
/// S6-N1-frozen recipe variants `AxisReduction`/`RowSoftmax`/
/// `LayerNormalization` gain real wire mirrors and every kernel carries the
/// typed rank-extension **broadcast fact** — both change the canonical wire
/// bytes; admission validates the carried broadcast fail-closed, A7), and
/// `7 → 8` by the council-7/council-8 clean break (CB-2/CB-3): the
/// GI3-1 shape changes become version-visible (`WireRopePlan.per_row`/`rows`
/// and the `MirUnOp::F16Round` unary variant landed inside wire-7 without a
/// ratchet — wire-7 is an **unpublished clean break**: no pre-GI3-1 wire-7
/// artifact escaped the repo, ephemeral same-revision tests only — so the
/// bump records them retroactively), and every `AxisReduction` plan +
/// reduced buffer version carries the producer-defined **reduced-resource
/// projection** (`axis_extent` + `inner_stride`) so consumers never
/// reconstruct the reduced-buffer mapping from element count), and `8 → 9`
/// by GEA3-A2f: the fixed composed matmul wire variant was carried as a
/// transitional shape; `9 → 10` (kernel-codegen) makes generic multi-child
/// programs the sole representation.
/// The current kernel-codegen clean break is `10 → 11` (S2): the batched
/// plan variants — `BatchedTiledMatMul` (U1), `BatchedRowSoftmax` (U2),
/// `BatchedTranspose` (U3) — landed as new wire enum variants inside
/// wire-10 without a ratchet; an older wire-10 consumer cannot interpret
/// them, so the bump records them. A stale wire-10 device section fails
/// nested admission before field interpretation — no compat projection.
/// The current clean break is `13 → 14` (ordered Scan plans): Scan adds its
/// three-stage workgroup/chunk/group geometry, summary layout, prefix element
/// width, and traversal direction. A stale wire-13 consumer cannot interpret
/// these stage semantics. The preceding clean break is `12 → 13` (grouped `GridReduce` shapes): a grouped
/// reduction carries its literal bucket shape so its workgroup-by-bucket
/// scratch and second-stage launch are checked from the wire facts. A stale
/// wire-12 device section fails nested admission before field interpretation.
/// The preceding clean break was `11 → 12` (the wire-shape widening): every
/// buffer version carries the producer-stamped **parameter shape vector**
/// (`shape: [dim, …]`, declaration-order literal dims) beside the flattened
/// `element_count`, so consumers never reconstruct rank or dims from the
/// count (`[4,4]` and `[16]` share one); admission rejects a carried shape
/// whose product disagrees with the count. A stale wire-11 device section
/// fails nested admission before field interpretation — no compat
/// projection.
/// The current clean break is `14 → 15` (initial buffer generations): a read
/// of the caller-initialized value carries generation 0, while writes remain
/// generations 1 and greater. A produced read also needs its carried
/// producer-to-consumer dependency; a matching writer elsewhere is not enough.
/// The current clean break is `15 → 16` (launch ownership): the device-program
/// section carries the KIR class records of the kernels whose launch KIR owns
/// (selection predicate, stages with launch, bindings and split facts, extent
/// map, scratch), one ordered class list per target. A stale wire-15 consumer
/// has no `kir` field and cannot read one.
/// The current clean break is `16 → 17` (epsilon precision): an RMS-norm plan
/// carries its epsilon as a [`WireEpsilon`] — dynamic, or a literal at the
/// program's precision (`f32` or `f64` bits) — in place of `f32` bits with
/// zero standing for dynamic. A stale wire-16 consumer reads `epsilon_bits`
/// and cannot read the new field. The current clean break is `17 → 18`
/// (count-free repeating lifetime): `RepeatingStep` is a unit variant and
/// repetition count remains consumer execution policy, not wire identity.
/// Version `18 → 19` accompanies the thread-region mode metadata carrier.
/// Version `19 → 20` narrows KIR parameter bindings and changes record scalar
/// encoding; stale class records are rejected before decoding.
/// Version `20 → 21` adds the scatter-add kernel-plan variant: a kernel plan
/// may carry typed IDs `[T]`, updates `[T, D]`, and result `[V, D]` facts,
/// which a stale wire-20 consumer cannot read. Admission checks the carried
/// facts against the bound resources, and device dispatch stays refused.
/// Version `21 → 22` adds `group_outer_axes` to the lane-grid kernel plan:
/// an authored `thread group` region states its cooperative launch
/// (one workgroup per source coordinate at the grid reduce width). A stale
/// wire-21 consumer cannot read the field and a stale wire-22 consumer
/// without the field would silently plan the group as one thread per element,
/// so admission rejects the mismatched nested version before decoding.
/// Admitted independently of the outer image version:
/// `admit_device_section` rejects a mismatched nested version before any
/// field-level interpretation, with a focused diagnostic
/// ([`UnsupportedDeviceProgramVersion`](crate::error::FmirImageError::DeviceProgramVersionMismatch)).
/// Readers without KIR support refuse class records instead of admitting them unchecked.
/// Version `22 → 23` adds static permutation materialization facts.
/// Version `23 → 24` widens KIR slab origins and fault records, and carries wide buffer facts.
/// Version `24 → 25` carries explicit whole-head lane-grid axes.
/// Version `25 → 26` carries source-free grid reductions and device result presence.
pub const WIRE_DEVICE_PROGRAM_VERSION: u32 = 26;

/// The version ratchet of the optional distributed execution section. The
/// section carries its own nested version, admitted fail-closed before any
/// field interpretation — independently of the nested device-program wire
/// version and the outer image version. The first distributed-section shape
/// is v1; that boundary left the nested device-program wire version and the
/// outer package version unchanged, and later clean breaks ratchet the three
/// versions independently.
pub const WIRE_DISTRIBUTED_SECTION_VERSION: u32 = 1;

/// Deterministic canonical bytes of the complete device program — the
/// substrate of the same-package identity hash
/// ([`device_identity_hash`]). Postcard serialization is deterministic for
/// a fixed struct shape and infallible for these scalar/string/enum fields.
///
/// # Panics
///
/// Panics if postcard serialization of the wire program fails; the field
/// shape is fixed and scalar/string/enum only, so this never happens in
/// practice.
#[must_use]
pub fn canonical_program_bytes(program: &WireDeviceProgram) -> Vec<u8> {
    postcard::to_allocvec(program).expect("wire program serialization is infallible")
}

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;
