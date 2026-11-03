//! Compare resolved definition uses with a caller-supplied emission name table.
//!
//! `resolved_use` supplies importer-local `DefId`s, even for uses with portable import identities.
//! The caller must build the set of definitions its emitter can name, using the same definition
//! namespace. This module neither builds that table nor invokes or configures a backend.
//!
//! Missing definitions become sorted IDs or analysis-phase `DEFID001` diagnostics. These helpers
//! do not reject a compilation themselves: the consumer must treat the returned diagnostics as
//! blockers. Diagnostic filenames are labels only; no files are opened and no diagnostics are
//! printed. Emission-table construction and diagnostic reporting belong to the module driver and
//! codegen layer; the reference set belongs to `ResolvedUseIndex`.
//!
//! Build both sets for the HIR that will actually be emitted, after any declaration filtering or
//! ID remapping. Include imported and resolver-only definitions that the emitter knows how to
//! name, even if they have no local HIR declaration. This check proves set inclusion, not that a
//! name is unique or that generated source resolves it. `radix-program`'s Rust emission-table
//! admission is one consumer; `resolved_use::analyze_resolved_uses` produces its reference facts.

use crate::resolved_use::ResolvedUseIndex;
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::{Diagnostic, DiagnosticArg, DiagnosticPhase};
use radix_hir::DefId;

/// Diagnostic code `DEFID001` identifying a referenced definition absent from an emission table.
pub const DEF_ID_CLOSURE_CODE: &str = "DEFID001";

/// Machine-readable `issue` argument attached to each [`DEF_ID_CLOSURE_CODE`] diagnostic.
pub const DEF_ID_CLOSURE_ISSUE: &str = "emit_def_table_missing";

/// Collect the local definition associations recorded in the resolved-use index.
///
/// For an index built by `analyze_resolved_uses`, these are non-binding uses: portable import
/// uses retain their importer-local identity, but declaring an import does not count as using it.
/// A restored index relies on its snapshot producer to preserve that convention; this function
/// copies `locals_used()` without checking record kinds or rebuilding references from HIR.
///
/// The returned owned set deduplicates uses and has no promised iteration order. An empty set
/// has no naming obligations according to this index, not proof that HIR has no references.
#[must_use]
pub fn resolved_reference_defs(uses: &ResolvedUseIndex) -> FxHashSet<DefId> {
    uses.locals_used()
}

/// Return referenced definitions absent from the caller's emission table, in numeric ID order.
///
/// Both sets must use the same analyzed unit's `DefId` namespace. Extra emission definitions are
/// harmless; an empty result proves only that `referenced` is a subset of `emit_defs`. Neither
/// input is mutated, and the contents of the underlying definitions are not validated.
#[must_use]
pub fn def_id_closure_gaps(
    referenced: &FxHashSet<DefId>,
    emit_defs: &FxHashSet<DefId>,
) -> Vec<DefId> {
    let mut missing = referenced
        .iter()
        .copied()
        .filter(|def_id| !emit_defs.contains(def_id))
        .collect::<Vec<_>>();
    // Hash iteration is not a diagnostic presentation order. Numeric sorting keeps the result
    // reproducible while retaining one entry per missing identity, regardless of use count.
    missing.sort_by_key(|def_id| def_id.0);
    missing
}

/// Construct an analysis-phase error for one definition that emission cannot name.
///
/// Always attaches `issue` and decimal `def_id` arguments. `None` and an empty `name` both omit
/// `def_name`; a nonempty name is copied into both the arguments and fallback message. `file` is
/// copied as a diagnostic label without I/O. No source span is attached and nothing is reported.
/// `def_id` and `name` are not resolved or validated here; the name is display context, never the
/// identity used to decide whether a definition is missing.
#[must_use]
pub fn missing_emit_def_diagnostic(def_id: DefId, name: Option<&str>, file: &str) -> Diagnostic {
    let id = def_id.0.to_string();
    let message = match name {
        Some(name) if !name.is_empty() => format!(
            "definition id {id} ({name}) is referenced after semantic analysis but missing from the emit def table"
        ),
        _ => format!(
            "definition id {id} is referenced after semantic analysis but missing from the emit def table"
        ),
    };
    let mut args = vec![
        DiagnosticArg::new("issue", DEF_ID_CLOSURE_ISSUE),
        DiagnosticArg::new("def_id", id),
    ];
    if let Some(name) = name.filter(|name| !name.is_empty()) {
        args.push(DiagnosticArg::new("def_name", name));
    }
    Diagnostic::error(message)
        .with_phase(DiagnosticPhase::Analysis)
        .with_code(DEF_ID_CLOSURE_CODE)
        .with_args(args)
        .with_file(file.to_owned())
}

/// Borrow a display name for a missing definition from same-unit naming metadata.
///
/// Locale-pack type-alias spellings take precedence because they need not have an imported
/// type path. Otherwise the last `::`-separated path component is returned. `None` means neither
/// map names the definition. Empty stored names or trailing path separators can yield `Some("")`;
/// `missing_emit_def_diagnostic` treats that as unnamed. A present empty alias still wins over
/// an imported path: fallback occurs only when the alias map has no entry. No path normalization,
/// locale lookup, or resolution of other local definitions is performed.
#[must_use]
pub fn emit_def_table_name<'a>(
    def_id: DefId,
    locale_pack_type_aliases: &'a FxHashMap<DefId, String>,
    imported_type_paths: &'a FxHashMap<DefId, String>,
) -> Option<&'a str> {
    locale_pack_type_aliases
        .get(&def_id)
        .map(String::as_str)
        .or_else(|| {
            imported_type_paths
                .get(&def_id)
                .and_then(|path| path.rsplit("::").next())
        })
}

/// Construct one error per missing definition, ordered by numeric `DefId`.
///
/// The sets must satisfy the namespace contract of [`def_id_closure_gaps`]. `name_of` is called
/// exactly once for each missing definition, in result order, and may return `None` for an
/// unknown name. The callback owns any lookup effects; this function only constructs diagnostics
/// labeled with `file`. An empty vector means no set difference, not proof of backend support.
/// Definitions with many references still produce one diagnostic each; absent display names do
/// not suppress an error. The returned vector is the failure surface rather than a `Result`, so
/// callers must explicitly prevent emission when it is nonempty.
#[must_use]
pub fn check_def_id_closure(
    referenced: &FxHashSet<DefId>,
    emit_defs: &FxHashSet<DefId>,
    name_of: impl Fn(DefId) -> Option<String>,
    file: &str,
) -> Vec<Diagnostic> {
    def_id_closure_gaps(referenced, emit_defs)
        .into_iter()
        .map(|def_id| {
            let name = name_of(def_id);
            missing_emit_def_diagnostic(def_id, name.as_deref(), file)
        })
        .collect()
}
