//! Borrowed semantic input contract for HIR source emission.
//!
//! `CodegenAnalysis` separates the facts emitters read from the driver's carrier
//! type. HIR, definition and type identities, interned symbols, and side tables must
//! describe one coherent analysis; a traversable HIR tree alone is not proof of
//! successful typechecking. Parent dispatch in `codegen/mod.rs` applies rejection
//! gates and selects the emitter; this module neither validates nor re-analyzes data.
//!
//! Accessors normally borrow existing state. Provider lookup can allocate a boxed
//! view and hold a lock until that view is dropped. A carried failure is distinct
//! from an absent edge so consumers can fail closed without reading imports again.
//! No file I/O, process execution, or diagnostic emission is performed here.

use crate::diagnostics::Diagnostic;
use crate::hir::{DefId, HirModule, HirPresentation, LibraryRegistry};
use crate::lexer::Interner;
use crate::runtime_contract::display_tokens::DisplayTokens;
use crate::semantic::{
    FunctionFactTable, FunctionProvenanceTable, ResolvedUseIndex, Resolver, ShapeObligationTable, TypeTable,
};
use radix_hir::TensorEdgePolicyTable;
use radix_types::MirKernelBuiltin;

/// The analyzed facts one code generation run reads.
///
/// Implementors must keep every returned arena and ID-indexed table coherent for
/// the borrow's lifetime. The driver implements this for complete module analyses
/// and locked provider views. Provider views currently use empty/default values for
/// presentation, libraries, function facts, resolved uses, provenance, and GPU
/// builtins, and Latin display tokens; emptiness is not proof those analyses ran.
///
/// This is a read interface, not a successful-analysis token. In particular, a
/// provider can carry error diagnostics that its consumer must reject.
pub trait CodegenAnalysis {
    /// Interner owning all symbols in `hir` and the accompanying symbol-keyed facts.
    fn interner(&self) -> &Interner;

    /// Type arena in which every HIR and side-table `TypeId` must be interpreted.
    fn types(&self) -> &TypeTable;

    /// Source-structured HIR for this analysis, not MIR or a validation token.
    fn hir(&self) -> &HirModule;

    /// Definition and import metadata from the same resolution as `hir`.
    fn resolver(&self) -> &Resolver;

    /// Function effect, capture, and call facts keyed in this analysis's identity space.
    /// An empty provider-view table is not evidence of effect-free functions.
    fn function_facts(&self) -> &FunctionFactTable;

    /// Trivia and authored-form witnesses for the HIR returned by `hir`.
    /// A provider view may return an empty sidecar, losing authored distinctions.
    fn presentation(&self) -> &HirPresentation;

    /// Diagnostics retained from analysis, in their stored order; empty means none retained.
    /// Not restricted to warnings: provider consumers must check for errors.
    fn diagnostics(&self) -> &[Diagnostic];

    /// Library import and imported-declaration metadata, using this unit's IDs.
    /// Empty means no metadata supplied, including the default on provider views.
    fn libraries(&self) -> &LibraryRegistry;

    /// Resolved tensor edge-policy dispatch, provider, and ordering facts.
    /// These are semantic decisions, not suggestions for the emitter to re-infer.
    fn tensor_edge_policies(&self) -> &TensorEdgePolicyTable;

    /// Resolved definition/import uses; IDs refer to this HIR and resolver.
    /// Provider views currently supply an empty index.
    fn resolved_uses(&self) -> &ResolvedUseIndex;

    /// GPU builtin identities keyed by resolved `DefId`, not by source spelling.
    /// An empty slice supplies no mappings; provider views always return it.
    fn gpu_builtins(&self) -> &[(DefId, MirKernelBuiltin)];

    /// Runtime shape equalities and related guards retained at checked boundaries.
    /// Consumers must use the matching HIR/type arena rather than reconstruct shapes.
    fn shape_obligations(&self) -> &ShapeObligationTable;

    /// Borrow-provenance and last-use summaries in this analysis's identity space.
    /// Empty provider defaults do not establish that values are unaliased.
    fn provenance(&self) -> &FunctionProvenanceTable;

    /// Locale-selected tokens for runtime display, separate from reader keyword spelling.
    /// Provider views currently use the Latin token set.
    fn display_tokens(&self) -> &DisplayTokens;

    /// Look up the exact import-path spelling carried by the driver.
    ///
    /// `None` means no edge is carried, not that an import is safe to ignore.
    /// `Some(Failed { .. })` preserves discovery/analysis failure; `Some(Unit(..))`
    /// lends the provider's coherent facts and may hold its lock until dropped.
    /// The current driver recovers poisoned locks. Do not recursively acquire the
    /// same provider while retaining its view: the lock is not reentrant.
    fn provider(&self, import_path: &str) -> Option<CodegenProvider<'_>>;

    /// Owned spellings of all carried edges, including failures, for recursive walks.
    /// Empty means no edges. Ordering is unspecified; the current driver iterates
    /// a hash map. Callers needing deterministic output must order the result.
    fn provider_keys(&self) -> Vec<String>;
}

/// Lookup result for an existing provider edge, distinct from a missing edge.
///
/// The lifetime bounds any borrowed analysis or lock guard held by `Unit`. Neither
/// variant certifies target support or the absence of analysis diagnostics.
pub enum CodegenProvider<'a> {
    /// Discovery or analysis failed for this edge; a consumer must reject emission
    /// requiring that provider rather than retrying analysis or omitting it.
    Failed {
        /// Driver-supplied failure description for diagnostic context, not a stable issue code.
        message: String,
    },
    /// Boxed read view of analyzed provider state; the box owns the view, not
    /// necessarily the underlying arenas. Dropping it releases any retained guard.
    /// Consumers still check its diagnostics and required facts before emission.
    Unit(Box<dyn CodegenAnalysis + 'a>),
}
