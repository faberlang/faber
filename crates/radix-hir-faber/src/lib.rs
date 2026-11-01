//! Faber source re-emission from analyzed HIR, with optional presentation recovery.
//!
//! [`FaberCodegen`] borrows the analyzed module's type table and interner, then
//! receives borrowed HIR and its `HirPresentation` sidecar through `FaberCodegen::generate`.
//! All IDs, symbols, authored type sites, and import spellings must refer to the
//! same analysis. The emitter does not resolve names, infer types, or validate
//! that independently supplied tables agree. [`empty_presentation`] supports
//! callers without source witnesses, at the cost of trivia and authored forms.
//!
//! The result is an owned [`FaberOutput`] containing normalized source, not the
//! original bytes. [`KeywordSurface`] supplies output-locale spellings; retained
//! presentation witnesses recover selected forms erased by lowering or checking.
//! Missing names may use synthetic `def_N` spellings, and literal writers do not
//! reconstruct every source escape. Success is not a reparse or execution proof.
//!
//! Generation rejects recovery expressions and legacy context-dependent `Cede`
//! nodes before writing. Malformed authored types and unspellable runtime extents
//! record a `CodegenError`; generation returns the first recorded error instead
//! of partial output. Emission mutates generator state and in-memory text and
//! appends thread-local conversion-emission observations in `radix-codegen-shared`.
//! It reads no files, launches no tools, and does not execute embedded programs.
//!
//! [`module`] owns generation and presentation installation; [`expr`], [`stmt`],
//! and [`decl`] render source structure. The `radix-module` codegen dispatcher
//! supplies analyzed input, import spellings, and normalized presentation witnesses;
//! semantic analysis and MIR lowering remain separate phases. Optional width
//! wrapping is a later text pass, [`wrap_faber_source`], not part of generation.

// Re-emission methods keep &self for a uniform visitor surface, even when a
// particular spelling needs no per-module facts.
#![allow(clippy::unused_self)]

/// Render normalized annotation records, including raw-token annotation bodies.
pub mod annotation;
/// Render declarations and imports using analyzed names, types, and presentation.
pub mod decl;
/// Render expressions with precedence-aware grouping and authored-form recovery.
pub mod expr;
/// Spell semantic shape and capacity terms without evaluating their arithmetic.
pub mod figura;
/// Share literal payload and object-field spelling across expressions and patterns.
pub mod literal;
/// Own generator state, presentation installation, and whole-module output assembly.
pub mod module;
/// Recover printable names from definition identities; do not repeat resolution.
pub mod names;
/// Define operator spellings and the expression writer's grouping strengths.
pub mod ops;
/// Render pattern trees and match arms using the same names and literals as expressions.
pub mod pattern;
/// Render statements, block tails, control-flow sugar, and attached block trivia.
pub mod stmt;
/// Define the caller-supplied keyword, type, and intrinsic spelling interface.
pub mod surface;
/// Index presentation trivia by semantic owner and structural source anchor.
pub mod trivia;
/// Render authored type occurrences, falling back to semantic type spellings.
pub mod types;
/// Optionally wrap emitted text without splitting tokens or moving comments.
pub mod wrap;

#[cfg(test)]
mod cape_attach_emit_test;
#[cfg(test)]
mod closure_body_emit_test;
#[cfg(test)]
mod fac_omnia_emit_test;

#[cfg(test)]
mod nondum_availability_emit_test;

#[cfg(test)]
mod comma_law_test;

#[cfg(test)]
mod size_decl_emit_test;

#[cfg(test)]
mod extent_lift_emit_test;

#[cfg(test)]
mod generic_default_emit_test;

#[cfg(test)]
mod commune_emit_test;

// Test-only fixtures stay out of ordinary library builds so their support code
// does not introduce unused or dead-code lint failures.
#[cfg(test)]
mod bitnot_spacing_test;
#[cfg(test)]
mod instance_spacing_test;
#[cfg(test)]
mod intervallum_spacing_test;
#[cfg(test)]
mod radical_spacing_test;
#[cfg(test)]
mod static_field_read_test;
#[cfg(test)]
mod type_range_spacing_test;

#[cfg(test)]
mod itera_range_emit_test;

#[cfg(test)]
mod receiver_paren_test;

#[cfg(test)]
mod inferred_bracket_emit_test;

#[cfg(test)]
mod lege_lineam_emit_test;

#[cfg(test)]
mod trivia_test;

#[cfg(test)]
mod type_check_emit_test;

#[cfg(test)]
mod wrap_test;

/// Generation context, owned source result, and presentation-free fallback from [`module`].
pub use module::{FaberCodegen, FaberOutput, empty_presentation};
/// Locale spelling interface and type-family identities exposed through [`surface`].
pub use surface::{FrameFamily, KeywordSurface, TypeBindingKind};
/// Opt-in token-aware wrapping; see [`wrap`] for width and grammar restrictions.
pub use wrap::wrap_faber_source;
