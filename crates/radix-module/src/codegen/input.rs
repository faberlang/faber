//! Borrowed semantic input contract for HIR source emission.
//!
//! `CodegenAnalysis` separates the facts emitters read from the driver's carrier
//! type. HIR, definition and type identities, interned symbols, and side tables must
//! describe one coherent analysis; a traversable HIR tree alone is not proof of
//! successful typechecking. Parent dispatch in `codegen/mod.rs` applies rejection
//! gates and selects the emitter; this module neither validates nor re-analyzes data.
//! MIR lowering uses the separate analyzed application view, not this interface.
//!
//! Each provider has its own identity space. A provider's numeric IDs must be read
//! against that provider's arenas, never against the importing module's tables.
//! Accessors normally borrow existing state. Provider lookup can allocate a boxed
//! view and hold a lock until that view is dropped. A carried failure is distinct
//! from an absent edge so consumers can fail closed without reading imports again.
//! No file I/O, process execution, or diagnostic emission is performed here.

use crate::diagnostics::Diagnostic;
use crate::hir::{
    DefId, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirModule, HirPresentation, LibraryRegistry,
};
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
/// provider can carry error diagnostics that its consumer must reject. Empty
/// default tables cannot replace facts a target requires: adapters must either
/// establish those facts from their owning analysis or refuse the affected route.
/// The interface supplies no identity remapping, provider-cycle detection, or
/// synchronization beyond what an implementation's borrowed views retain.
pub trait CodegenAnalysis {
    /// Refuse rational in this unit or any carried provider for an unsupported route.
    /// Python checks HIR-referenced types; other routes inspect the whole arena.
    /// Implementations must handle shared and cyclic provider graphs without relocking views.
    ///
    /// # Errors
    /// Returns the route-named rational refusal when a checked unit carries rational.
    fn reject_rational_route(&self, route: &str, admitted: bool) -> Result<(), radix_codegen_shared::CodegenError>;

    /// Interner owning all symbols in `hir` and the accompanying symbol-keyed facts.
    fn interner(&self) -> &Interner;

    /// Type arena in which every HIR and side-table `TypeId` must be interpreted.
    fn types(&self) -> &TypeTable;

    /// Source-structured HIR for this analysis, not MIR or a validation token.
    fn hir(&self) -> &HirModule;

    /// Definition and import metadata from the same resolution as `hir`.
    /// Imported declarations described here use the consumer's identity space;
    /// recursively fetched provider declarations instead use the provider's own.
    fn resolver(&self) -> &Resolver;

    /// Function effect, capture, and call facts keyed in this analysis's identity space.
    /// An empty provider-view table is not evidence of effect-free functions.
    fn function_facts(&self) -> &FunctionFactTable;

    /// Trivia and authored-form witnesses for the HIR returned by `hir`.
    /// A provider view may return an empty sidecar, losing authored distinctions.
    /// Only the Faber re-emission path may read this sidecar; code-emission
    /// backends read [`Self::discard_binding_exprs`] instead of its binding
    /// witnesses.
    fn presentation(&self) -> &HirPresentation;

    /// Semantic identity of discard bindings: initializer-expression ids of
    /// authored name-hole declarations (`sit T ? ← expr`), in authored order.
    /// Emitters key only on expression identity; authored spelling, mutability,
    /// and await-form witnesses stay in the presentation sidecar. Provider
    /// views supply none, matching their empty sidecar.
    fn discard_binding_exprs(&self) -> &[HirId];

    /// Diagnostics retained from analysis, in their stored order; empty means none retained.
    /// Not restricted to warnings: provider consumers must check for errors.
    fn diagnostics(&self) -> &[Diagnostic];

    /// Library import and imported-declaration metadata, using this unit's IDs.
    /// Empty means no metadata supplied, including the default on provider views.
    fn libraries(&self) -> &LibraryRegistry;

    /// Resolved tensor edge-policy dispatch, provider, and ordering facts.
    /// These are semantic decisions, not suggestions for the emitter to re-infer.
    /// Dispatch callbacks and ordering rows use this view's definition/HIR IDs;
    /// they do not embed callback bodies or another module's arenas.
    fn tensor_edge_policies(&self) -> &TensorEdgePolicyTable;

    /// Resolved definition/import uses; IDs refer to this HIR and resolver.
    /// Provider views currently supply an empty index.
    fn resolved_uses(&self) -> &ResolvedUseIndex;

    /// GPU builtin identities keyed by resolved `DefId`, not by source spelling.
    /// An empty slice supplies no mappings; provider views always return it.
    fn gpu_builtins(&self) -> &[(DefId, MirKernelBuiltin)];

    /// Lane and backward-companion metadata from this unit, when carried.
    /// Providers currently have no lane metadata and return `None`.
    fn radix_lanes(&self) -> Option<&crate::semantic::RadixLaneMetadata> {
        None
    }

    /// Per-module structured `@ faber deprecated` table, when carried.
    fn deprecations(&self) -> Option<&radix_hir::HirDeprecationTable> {
        None
    }

    /// Settled same-module callable discipline facts (`pure` / `static`), when carried.
    fn callable_discipline(&self) -> Option<&crate::semantic::passes::callable_discipline::CallableDisciplineReport> {
        None
    }

    /// Declaring module identity for this unit when analyzed as part of a package.
    fn module_identity(&self) -> Option<&crate::file_interface::InterfaceLibraryIdentity> {
        None
    }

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
    /// The current driver may block while acquiring a provider lock and recovers
    /// poisoned locks by retaining their inner state, not by repairing analysis.
    /// Do not reacquire the same provider while retaining its view, even through a
    /// different import spelling: the lock is not reentrant. Recursive consumers
    /// must arrange termination and avoid cycles; this lookup does not track visits.
    fn provider(&self, import_path: &str) -> Option<CodegenProvider<'_>>;

    /// Owned spellings of all carried edges, including failures, for recursive walks.
    /// Keys are relative to this analysis; look each up on the same view, not on
    /// the root module. The vector owns the spellings but does not snapshot or
    /// acquire the providers themselves.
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
    /// Copying out an ID does not extend the arena's lifetime or make that ID
    /// meaningful in the importing module.
    Unit(Box<dyn CodegenAnalysis + 'a>),
}

/// Source-only namespace adapter. The transient import gives the leaf emitter
/// its normal provider binding; analysis, lints, and portable HIR never see it.
pub(super) struct DeprecatedConsoleEmission<'a> {
    base: &'a dyn CodegenAnalysis,
    hir: HirModule,
    interner: Interner,
    resolver: Resolver,
}

impl<'a> DeprecatedConsoleEmission<'a> {
    pub(super) fn new(base: &'a dyn CodegenAnalysis) -> Option<Self> {
        use crate::semantic::deprecated_io::CONSOLE;
        let def_id = base.resolver().deprecated_io_console(base.interner())?;
        let mut interner = base.interner().clone();
        let mut resolver = base.resolver().clone();
        let mut hir = base.hir().clone();
        let mut index = 0;
        let alias = loop {
            let name = format!("__faber_compat_console_{index}");
            if interner.lookup(&name).is_none() {
                break interner.intern(&name);
            }
            index += 1;
        };
        let path = interner.intern(CONSOLE);
        let module = interner.intern("console");
        resolver.rename_deprecated_io_console_for_emission(def_id, alias);
        hir.items.insert(
            0,
            HirItem {
                id: HirId(crate::semantic::passes::statics::max_hir_id(&hir) + 1),
                def_id,
                annotations: Vec::new(),
                kind: HirItemKind::Import(HirImport {
                    path,
                    visibility: crate::syntax::Visibility::Private,
                    items: vec![HirImportItem { def_id, name: module, alias: Some(alias) }],
                    selective: false,
                    target: None,
                }),
                span: Default::default(),
            },
        );
        Some(Self { base, hir, interner, resolver })
    }
}

impl CodegenAnalysis for DeprecatedConsoleEmission<'_> {
    fn reject_rational_route(&self, route: &str, admitted: bool) -> Result<(), radix_codegen_shared::CodegenError> {
        self.base.reject_rational_route(route, admitted)
    }

    fn interner(&self) -> &Interner {
        &self.interner
    }
    fn resolver(&self) -> &Resolver {
        &self.resolver
    }
    fn hir(&self) -> &HirModule {
        &self.hir
    }
    fn types(&self) -> &TypeTable {
        self.base.types()
    }
    fn function_facts(&self) -> &FunctionFactTable {
        self.base.function_facts()
    }
    fn presentation(&self) -> &HirPresentation {
        self.base.presentation()
    }
    fn discard_binding_exprs(&self) -> &[HirId] {
        self.base.discard_binding_exprs()
    }
    fn diagnostics(&self) -> &[Diagnostic] {
        self.base.diagnostics()
    }
    fn libraries(&self) -> &LibraryRegistry {
        self.base.libraries()
    }
    fn tensor_edge_policies(&self) -> &TensorEdgePolicyTable {
        self.base.tensor_edge_policies()
    }
    fn resolved_uses(&self) -> &ResolvedUseIndex {
        self.base.resolved_uses()
    }
    fn gpu_builtins(&self) -> &[(DefId, MirKernelBuiltin)] {
        self.base.gpu_builtins()
    }
    fn radix_lanes(&self) -> Option<&crate::semantic::RadixLaneMetadata> {
        self.base.radix_lanes()
    }
    fn deprecations(&self) -> Option<&radix_hir::HirDeprecationTable> {
        self.base.deprecations()
    }
    fn callable_discipline(&self) -> Option<&crate::semantic::passes::callable_discipline::CallableDisciplineReport> {
        self.base.callable_discipline()
    }
    fn module_identity(&self) -> Option<&crate::file_interface::InterfaceLibraryIdentity> {
        self.base.module_identity()
    }
    fn shape_obligations(&self) -> &ShapeObligationTable {
        self.base.shape_obligations()
    }
    fn provenance(&self) -> &FunctionProvenanceTable {
        self.base.provenance()
    }
    fn display_tokens(&self) -> &DisplayTokens {
        self.base.display_tokens()
    }
    fn provider_keys(&self) -> Vec<String> {
        self.base.provider_keys()
    }
    fn provider(&self, import_path: &str) -> Option<CodegenProvider<'_>> {
        self.base.provider(import_path)
    }
}
