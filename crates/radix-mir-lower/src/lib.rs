//! Lower semantically analyzed HIR to validated, execution-shaped MIR.
//!
//! This crate owns the HIR-to-MIR transition, not parsing, typechecking, execution, or target
//! emission. `radix-semantic` supplies the analyzed input; `radix-mir` owns the MIR nodes, layouts,
//! and general validator. Module-driver routing lives in `radix-module`; package identity/arena
//! merging and revalidation live in the `mir` module of `radix-program`.
//!
//! The main entry point, [`lower::lower_analyzed_unit`], borrows an
//! `radix_semantic_core::AnalyzedModuleApplicationView` and takes [`lower::MirLoweringOptions`]. HIR,
//! resolver identities, type/symbol arenas, and semantic side tables must describe the same
//! analysis. Required types must already exist: lowering does not infer replacements. Synthesized
//! types and symbols extend lowering-owned copies, leaving the analyzed input unchanged.
//!
//! Success returns [`lower::LoweredMirUnit`]: an owned `radix_mir::ValidatedMir` program/context
//! token plus monomorphizations, closure environments, device metadata, and other linking facts.
//! Keep these facts and their arenas together; numeric IDs from independent modules are not
//! interchangeable. Retained generic templates are outside the validated executable program and
//! must be specialized and validated before execution. Validation proves MIR well-formedness,
//! not that every backend supports the result or that runtime effects will succeed.
//!
//! Specialization and shape finalization precede device-call checks in [`fragment_instantiation`]
//! and bounded rewriting in [`fragment_composition`]. The default kernel policy is device form;
//! host form skips these two passes. Both routes validate before returning a successful carrier.
//! Unsupported input, missing semantic facts, and invalid produced MIR return [`lower::MirError`]
//! values with issue names and source spans, not an accepted partial carrier. Standalone mutable
//! APIs have their own rejection contracts below. Diagnostics are returned, not rendered or
//! emitted; this crate does not read files, launch tools, or execute the lowered program.

/// Bounded in-place expansion of concrete device calls, with fresh function-local identities.
///
/// Supply specialized, shape-finalized functions and matching monomorphization, role, and
/// synthetic-device metadata. Signature and effect checks belong to [`fragment_instantiation`]
/// and must precede rewriting. Fresh IDs and expansion counts must fit `u32`; see
/// [`fragment_composition::compose_with_metadata`] for the arithmetic limits. Host calls remain
/// launch boundaries; launch definitions and, through the template-aware API, helpers referenced
/// by retained generic bodies survive pruning.
///
/// Errors after the initial cycle check can leave partial edits: reject that program, rather than
/// emitting it. An empty error vector proves only that the recognized device calls were removed.
/// This pass neither updates the borrowed side tables nor validates the result; validation must
/// follow before a transformed program can be consumed as validated MIR.
pub mod fragment_composition;
/// Read-only call-context and specialized-signature checks before device composition.
///
/// Functions, monomorphizations, finalized types/layouts, source roles, and synthetic-device
/// metadata must share one program's identities, with valid arena IDs and acyclic type aliases.
/// Optional semantic effect summaries add an effect allowlist check; absent summaries or summary
/// rows skip that check, not signature-level restrictions.
///
/// Returns structured call-site diagnostics without rewriting MIR. An empty vector is not a
/// validation token: unresolved direct callees and operand types unavailable to this checker
/// require other checks. See [`fragment_instantiation::check_with_metadata`] for the exact limits;
/// composition and general MIR validation remain separate obligations.
pub mod fragment_instantiation;
/// Analyzed-HIR lowering, specialization, shape finalization, and validation assembly.
///
/// Use [`lower::lower_analyzed_unit`] for the coherent module-to-validated-carrier boundary.
/// It accumulates body errors, stops at the first failing later phase, and returns no partial
/// carrier. The returned arenas and auxiliary linking tables belong with its validated program.
///
/// Per-function builders and post-merge generic-instantiation APIs also live here, but do not
/// themselves establish that boundary: callers must preserve identity/side-table agreement and
/// validate their completed or transformed MIR before passing it to an execution consumer.
pub mod lower;

#[cfg(test)]
mod clif_jit_test;
#[cfg(test)]
mod generator_frame_runner_test;
#[cfg(test)]
mod tacet_literal_jit_test;
