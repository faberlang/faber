//! Declaration-name recovery and lexical-binding classification for HIR emitters.
//!
//! A single HIR visitor builds `DefId`-to-`Symbol` and binding-kind maps; text is
//! resolved lazily through the borrowed interner from the same analysis. Definition
//! IDs and symbols are local to that coherent input, not persistent source IDs.
//! External definitions can be registered afterward without overwriting local rows.
//! The catalog owns output display tokens, initially Latin, which the driver may
//! replace with the module's tokens before emission.
//!
//! This is not name resolution or target identifier sanitization. Missing IDs
//! return `MissingDefError`; they do not automatically emit placeholders. Callers
//! choose whether to propagate the error or use the explicit marker. Unknown
//! symbols can panic in interner lookup. Collection and registration mutate only
//! owned maps; no diagnostics, files, or processes are produced. `radix-hir::visit`
//! owns recursive traversal, while target emitters own final names and escaping.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_field, walk_item, walk_method};
use radix_hir::{
    DefId, HirField, HirImportItem, HirItem, HirItemKind, HirMethod, HirModule, HirParam,
    HirTypeParam, HirVariant,
};
use radix_lexer::{Interner, Symbol};
/// Runtime-visible localized value spellings, owned by `radix-runtime-contract`.
pub use radix_runtime_contract::display_tokens::DisplayTokens;

/// Error returned when a `DefId` is not in the name catalog.
#[derive(Debug, Clone, Copy)]
pub struct MissingDefError {
    /// The [`DefId`] that was not found.
    pub def_id: DefId,
}

impl MissingDefError {
    /// Visible marker emitted when a missing name reaches codegen output.
    ///
    /// Contains C-style comment delimiters rather than a plausible identifier.
    /// This is explicit error output for callers that choose substitution, not a
    /// valid target expression or recovery that preserves program semantics.
    pub const MARKER: &'static str = "/* unresolved_def */";
}

/// Fixed emitter prefix for parameter bindings (`p_`).
pub const PARAM_PREFIX: &str = "p_";

/// Fixed emitter prefix for local bindings (`l_`).
pub const LOCAL_PREFIX: &str = "l_";

/// Kind of lexical binding classified by the shared name catalog.
///
/// The prefix contract covers parameters and locals only. Fields, items,
/// methods, variants, type parameters, and import aliases are declarations,
/// not lexical bindings, and are not classified here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    /// Function, method, closure, or CLI parameter binding.
    Param,

    /// `fixum`/`varia` local, loop variable, pattern/destructuring binding,
    /// catch/handler binding, or coordinate/filum binding.
    Local,
}

/// Emitter spelling for one binding: kind prefix, then the original name.
///
/// The supplied name is preserved byte-for-byte after the prefix. No escaping,
/// keyword handling, or uniqueness check occurs; callers own target validity.
#[must_use]
pub fn prefixed_binding_name(kind: BindingKind, name: &str) -> String {
    let prefix = match kind {
        BindingKind::Param => PARAM_PREFIX,
        BindingKind::Local => LOCAL_PREFIX,
    };
    format!("{prefix}{name}")
}

/// [`DefId`]-to-symbol lookup shared by target emitters.
///
/// This type exists because HIR is intentionally identifier-light after
/// semantic resolution: references carry compiler IDs, and only declarations
/// retain the source symbol needed for target names. The catalog copies symbol
/// handles, not declaration text; the borrowed interner owns that text. Runtime
/// display-token strings are separately owned by the catalog.
pub struct NameCatalog<'a> {
    names: FxHashMap<DefId, Symbol>,
    bindings: FxHashMap<DefId, BindingKind>,
    interner: &'a Interner,
    display_tokens: DisplayTokens,
}

impl<'a> NameCatalog<'a> {
    /// Collect names and lexical binding kinds from one HIR module and its interner.
    ///
    /// Walks declarations, nested bodies, and entry-block definitions exposed by
    /// `HirVisitor`; this is not a separate scan of every module metadata field.
    /// Does not retain `hir` or resolve symbol text during construction. Display
    /// tokens start as Latin until replaced. The producer must provide coherent
    /// IDs and symbols; duplicate definition rows are not diagnosed.
    #[must_use]
    pub fn new(hir: &HirModule, interner: &'a Interner) -> Self {
        let collector = collect_catalog(hir);
        Self {
            names: collector.names,
            bindings: collector.bindings,
            interner,
            display_tokens: DisplayTokens::latin(),
        }
    }

    /// Borrow the installed runtime display tokens for values emitted by this catalog.
    ///
    /// These start as Latin; they are not inferred from the HIR or interner.
    #[must_use]
    pub fn display_tokens(&self) -> &DisplayTokens {
        &self.display_tokens
    }

    /// Replace the runtime display tokens, leaving names and binding kinds intact.
    ///
    /// The driver supplies tokens for the analyzed module. No locale pack is read
    /// and no consistency check with the HIR is performed here.
    pub fn set_display_tokens(&mut self, tokens: DisplayTokens) {
        self.display_tokens = tokens;
    }

    /// Shared compile-session interner for source spellings.
    #[must_use]
    pub fn interner(&self) -> &Interner {
        self.interner
    }

    /// Borrow a symbol's text from the catalog's originating interner.
    ///
    /// The caller must supply a symbol from that interner; in-range IDs from
    /// another interner can silently name unrelated text.
    ///
    /// # Panics
    ///
    /// Panics if `sym` is outside the interner's symbol range.
    #[must_use]
    pub fn resolve_symbol(&self, sym: Symbol) -> &str {
        self.interner.resolve(sym)
    }

    /// Resolve a definition ID to its source spelling.
    ///
    /// Returns `Err(MissingDefError)` when the [`DefId`] is not in the catalog.
    /// Callers decide whether to propagate it or explicitly substitute
    /// [`MissingDefError::MARKER`]. Successful text is borrowed from the interner,
    /// without lexical prefixes or target escaping.
    ///
    /// # Errors
    ///
    /// Returns [`MissingDefError`] when `def_id` was neither collected nor registered.
    ///
    /// # Panics
    ///
    /// Panics if the stored symbol is outside the supplied interner's range.
    pub fn resolve_def(&self, def_id: DefId) -> Result<&str, MissingDefError> {
        self.names
            .get(&def_id)
            .map(|sym| self.resolve_symbol(*sym))
            .ok_or(MissingDefError { def_id })
    }

    /// Whether a definition has a collected or subsequently registered name row.
    ///
    /// Does not check its binding kind, symbol validity, or target spelling.
    #[must_use]
    pub fn catalog_contains_def(&self, def_id: DefId) -> bool {
        self.names.contains_key(&def_id)
    }

    /// Classify a definition as a prefixed lexical binding.
    ///
    /// Returns `None` for items, fields, methods, variants, type parameters,
    /// import aliases, constants, uncollected IDs, and registration-only rows:
    /// only bindings classified by the HIR visitor receive a kind.
    #[must_use]
    pub fn binding_kind(&self, def_id: DefId) -> Option<BindingKind> {
        self.bindings.get(&def_id).copied()
    }

    /// Iterate collected and registered definition IDs in unspecified map order.
    ///
    /// IDs are scoped to the catalog's analysis; sort them before deterministic
    /// presentation. An empty catalog yields an empty iterator.
    pub fn registered_defs(&self) -> impl Iterator<Item = DefId> + '_ {
        self.names.keys().copied()
    }

    /// Register a DefId-to-name mapping not present in the local HIR.
    ///
    /// Used to resolve cross-file `DefIds` (types/functions imported from sibling
    /// modules) that the collector did not visit. `name` must already belong to
    /// this catalog's interner and `def_id` must share its definition namespace.
    /// The first row wins: collected and previously registered entries are kept.
    /// Registration does not classify the definition as a lexical binding.
    pub fn register_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.entry(def_id).or_insert(name);
    }
}

/// Collect all definition symbols exposed by a full HIR visitor traversal.
///
/// Includes nested and entry-block bindings exposed by the visitor, not just items.
/// Returned symbols still require the original interner. Duplicate IDs overwrite
/// earlier rows; no resolution, text lookup, or validation is performed.
#[must_use]
pub fn collect_names(hir: &HirModule) -> FxHashMap<DefId, Symbol> {
    collect_catalog(hir).names
}

/// Walk one HIR program once, recovering names and binding kinds together.
fn collect_catalog(hir: &HirModule) -> NameCollector {
    let mut collector = NameCollector::default();
    collector.visit_program(hir);
    collector
}

/// Collect symbols and classify bindings while marking nonlexical declarations.
///
/// Declaration hooks must mark their IDs before invoking walkers, because the
/// generic definition hook otherwise treats an unclassified ID as a local.
#[derive(Default)]
struct NameCollector {
    names: FxHashMap<DefId, Symbol>,
    bindings: FxHashMap<DefId, BindingKind>,

    /// Definitions introduced by items, fields, methods, variants, type
    /// parameters, and imports. They are declarations, not lexical bindings,
    /// so the `visit_def` local fallback must skip them.
    declarations: FxHashSet<DefId>,
}

impl NameCollector {
    /// Prevent the fallback definition hook from giving an item a local prefix.
    fn mark_declaration(&mut self, def_id: DefId) {
        self.declarations.insert(def_id);
    }
}

impl HirVisitor for NameCollector {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
        if !self.declarations.contains(&def_id) {
            self.bindings.entry(def_id).or_insert(BindingKind::Local);
        }
    }

    fn visit_param(&mut self, param: &HirParam) {
        // Parameter posture must be recorded explicitly rather than falling
        // through the generic local-binding hook. Defaults may add nested names.
        self.names.insert(param.def_id, param.name);
        self.bindings.insert(param.def_id, BindingKind::Param);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_item(&mut self, item: &HirItem) {
        self.mark_declaration(item.def_id);
        if let HirItemKind::Interface(interface) = &item.kind {
            // `walk_item` reports interface methods through `visit_def`
            // directly, so their declaration ids are marked here.
            for method in &interface.methods {
                self.mark_declaration(method.def_id);
            }
        }
        walk_item(self, item);
    }

    fn visit_field(&mut self, field: &HirField) {
        self.mark_declaration(field.def_id);
        walk_field(self, field);
    }

    fn visit_method(&mut self, method: &HirMethod) {
        self.mark_declaration(method.def_id);
        walk_method(self, method);
    }

    fn visit_variant(&mut self, variant: &HirVariant) {
        self.mark_declaration(variant.def_id);
        self.visit_def(variant.def_id, variant.name);
    }

    fn visit_type_param(&mut self, type_param: &HirTypeParam) {
        self.mark_declaration(type_param.def_id);
        self.visit_def(type_param.def_id, type_param.name);
    }

    fn visit_import_item(&mut self, item: &HirImportItem) {
        self.mark_declaration(item.def_id);
        self.visit_def(item.def_id, item.alias.unwrap_or(item.name));
    }
}

#[cfg(test)]
#[path = "names_test.rs"]
mod tests;
