//! Module-facing HIR representation, lowering entry points, and artifact adapters.
//!
//! Node definitions and traversal belong to `radix_hir`; AST-to-HIR construction belongs to
//! `radix_semantic::lower`. This facade exposes those contracts without adding a second lowering
//! pass. With `hir-fhir`, `serialize`, `artifact`, and `package` bridge coherent analyzed modules
//! to and from the FHIR format; schema and wire-integrity checks belong to `radix_hir_fhir`.
//!
//! Lowering consumes collected/resolved syntax and returns HIR plus `HirPresentation` and errors.
//! Keep the matching resolver, interner, type table, and later analysis side tables with the tree:
//! `DefId` identifies definitions, `HirId` identifies nodes, and neither is a portable package key.
//! Source spans survive normalization; executable top-level code becomes the optional entry of one
//! source module, not a package root. Missing entry is valid, and optional type fields have
//! distinct field-level meanings. HIR existence is not proof that typechecking or target admission
//! succeeded.
//!
//! The semantic coordinator handles lowering errors before typechecking. HIR inspection uses
//! the lowering route without the full typecheck pipeline, so inspect the producer rather than
//! treating a `HirModule` type as evidence of completed analysis. Artifact loaders return
//! structured format/reconstruction errors and do not rerun frontend analysis; codec acceptance
//! is not a substitute for semantic validity. These adapters construct in-memory data; callers
//! own file access and execution. Successful analyzed state flows through the driver to
//! [`crate::codegen`] or HIR-to-MIR lowering, not directly from an inspection tree to an emitter.

/// Reconstruct analyzed carriers from integrity-checked single-unit FHIR artifacts.
#[cfg(feature = "hir-fhir")]
pub mod artifact;
mod lower;
mod nodes;
/// Assemble and load package envelopes and device-body metadata.
#[cfg(feature = "hir-fhir")]
pub mod package;
/// Reconcile authored-form witnesses with finalized semantic HIR.
#[doc(hidden)]
pub mod presentation_witness;
/// Bridge `Resolver` state to and from the FHIR wire snapshot representation.
#[cfg(feature = "hir-fhir")]
pub mod resolver_snapshot;
/// Snapshot analyzed modules into the single-unit FHIR wire model.
#[cfg(feature = "hir-fhir")]
pub mod serialize;
/// HIR visitors and walkers re-exported from `radix_hir::visit`.
pub mod visit;

/// Resolved-AST lowering API owned by `radix_semantic::lower`.
///
/// Requires the collected resolver and matching arenas; returns pre-typecheck HIR/presentation
/// with a separate error vector. See `LowerRequest` for the input-coherence contract.
pub use lower::{LowerError, LowerRequest, lower};
/// HIR node and fact definitions owned by `radix_hir`.
///
/// These are the original representation types. Carry their matching arenas and side tables;
/// this re-export does not validate nodes or broaden the defining crate's contracts.
pub use nodes::{
    ControlTargetId, DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue, HirArgMarker, HirArrayElement,
    HirAvailability, HirBinOp, HirBlock, HirBlockEnd, HirBreakableKind, HirCallArg, HirCatch, HirConst,
    HirControlTarget, HirConversionRoute, HirConversionTarget, HirEnum, HirEnumConversionMember, HirEnumConversionRow,
    HirExpression, HirExpressionKind, HirField, HirFilum, HirFilumDirective, HirFilumMode, HirForMode, HirFunction,
    HirGuard, HirGuardClause, HirId, HirImport, HirImportItem, HirIncDec, HirIncDecOp, HirInterface,
    HirInterfaceMethod, HirItem, HirItemKind, HirLiteral, HirLocal, HirLoopGuardPolarity, HirMatchArm, HirMethod,
    HirModule, HirModuleEnd, HirNonNullKind, HirObjectField, HirObjectKey, HirOptionalChainKind, HirOwnerRef, HirParam,
    HirParamMode, HirPattern, HirPatternFamily, HirPolicyPattern, HirPresentation, HirRangeKind, HirRangeStepFact,
    HirReceiver, HirReductionOp, HirRefKind, HirScanGroupDomain, HirScanKeyDomain, HirScanTotal, HirSchema,
    HirSchemaColumn, HirShapedConversion, HirShapedConversionAssign, HirSortDirection, HirSortSource,
    HirSourceAnchorId, HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind, HirSpaceMethod,
    HirStatement, HirStatementKind, HirStatic, HirStoreKind, HirStoreSite, HirStruct, HirTestMetadata, HirTestModifier,
    HirTrivia, HirTriviaAttachment, HirTriviaOwner, HirTriviaOwnerKind, HirTypeAlias, HirTypeParam,
    HirTypeParamConstraint, HirTypeParamDomain, HirUnOp, HirVariant, HirVariantField, LibraryBinding, LibraryIdentity,
    LibraryItem, LibraryItemKind, LibraryProvider, LibraryRegistry,
};

/// HIR and presentation produced together by `radix_semantic::lower`.
///
/// This pre-typecheck pair must be kept with its resolver, type table, and interner. The separate
/// diagnostics returned by `lower` decide whether subsequent analysis may proceed.
pub use radix_hir::comparable_keys;
pub use radix_hir::{WordPolicySlot, module_word_policy_params, word_policy_params};
pub use radix_semantic::LoweredProgram;

#[cfg(test)]
mod assoc_size_projection_test;
#[cfg(all(test, feature = "hir-fhir"))]
mod carrier_annotations_test;
#[cfg(all(test, feature = "hir-fhir"))]
mod two_channel_never_calls_test;
