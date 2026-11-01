//! Lower analyzed HIR to execution-shaped MIR and validate the result.
//!
//! The entry point, [`lower::lower_analyzed_unit`], borrows a coherent
//! `radix_semantic::AnalyzedModuleApplicationView`: HIR, resolver identities, type and symbol
//! arenas, and the semantic side tables from the same analysis. It does not perform source
//! discovery, parsing, or typechecking. Lowering extends private copies of the type arena and
//! interner, specializes generic bodies, and finalizes shapes before device-form processing.
//!
//! [`lower::LoweredMirUnit`] owns the resulting `radix_mir::ValidatedMir` token and carries
//! monomorphizations, generic templates, closure environments, device metadata, and other facts
//! needed by package linking. Unsupported HIR, missing semantic facts, and invalid produced MIR
//! return `lower::MirError` values rather than an accepted partial program. This crate constructs
//! data and diagnostics; it does not read source files, launch tools, or execute the program.
//!
//! Device-form lowering checks specialized calls in [`fragment_instantiation`] before rewriting
//! them in [`fragment_composition`]; host-form lowering skips those passes. Their standalone
//! APIs do not themselves produce a validation token. MIR nodes and validation belong to
//! `radix-mir`; package remapping and revalidation belong to the `mir` module in `radix-program`.
//! Validated MIR then feeds the interpreter, portable image assembly, or a native backend.

/// Bounded device-call expansion, alpha-renaming, and removal of unreferenced composed helpers.
pub mod fragment_composition;
/// Specialized device-call legality and signature checks before composition.
pub mod fragment_instantiation;
/// Analyzed-HIR lowering, per-function construction, specialization, and validation assembly.
pub mod lower;
