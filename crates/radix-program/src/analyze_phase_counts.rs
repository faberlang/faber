//! Opt-in thread-local counters for package analysis phases.
//!
//! When inactive (the default), every `record_*` helper performs a single
//! thread-local cell read and returns immediately with no allocation or I/O.
//! Callers opt in around a single analysis call via [`measure`].

use std::cell::Cell;

/// Counts observed during one [`measure`] scope over package analysis.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnalysisPhaseCounts {
    /// Local package modules analyzed from source (not satisfied by a portable cache unit).
    pub modules_analyzed: u64,
    /// Local package modules satisfied by a pre-decoded portable HIR unit.
    pub modules_reused_portable: u64,
    /// Local package modules skipped without running frontend semantic analysis (F2, #339).
    pub modules_skipped_frontend: u64,
    /// Local package modules lazily reloaded from verified cached HIR blobs (F6, #344).
    pub modules_reloaded_lazy: u64,
    /// Lazy body reload attempts that failed closed and fell back cleanly (F6, #344).
    pub lazy_reload_fallbacks: u64,
    /// Validated HIR S-expression decodes executed during lazy body reload (F6, #344).
    pub hir_document_decodes: u64,
    /// Distinct provider-carriage entries minted through `provider_unit_for_*`.
    pub provider_units_minted: u64,
    /// Library module interfaces analyzed from source on a library-cache miss.
    pub library_interfaces_analyzed: u64,
    /// Library module interfaces satisfied by a cached portable HIR section.
    pub library_interfaces_reused_portable: u64,
}

thread_local! {
    static ACTIVE: Cell<Option<AnalysisPhaseCounts>> = const { Cell::new(None) };
}

/// Run `f` with a fresh thread-local counter scope and return its result plus observed counts.
///
/// Any enclosing scope is suspended for the duration of `f` and restored on both normal return
/// and unwind.
#[must_use]
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, AnalysisPhaseCounts) {
    let previous = ACTIVE.replace(Some(AnalysisPhaseCounts::default()));
    struct Restore {
        previous: Option<AnalysisPhaseCounts>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.previous);
        }
    }
    let guard = Restore { previous };
    let value = f();
    let counts = ACTIVE.get().unwrap_or_default();
    drop(guard);
    (value, counts)
}

/// Whether a thread-local analysis counter scope is currently active on this thread.
#[must_use]
pub fn is_active() -> bool {
    ACTIVE.get().is_some()
}

/// Merge counts captured on a worker thread into this thread's active scope, if any.
pub fn merge(observed: AnalysisPhaseCounts) {
    bump(|counts| {
        counts.modules_analyzed += observed.modules_analyzed;
        counts.modules_reused_portable += observed.modules_reused_portable;
        counts.modules_skipped_frontend += observed.modules_skipped_frontend;
        counts.modules_reloaded_lazy += observed.modules_reloaded_lazy;
        counts.lazy_reload_fallbacks += observed.lazy_reload_fallbacks;
        counts.hir_document_decodes += observed.hir_document_decodes;
        counts.provider_units_minted += observed.provider_units_minted;
        counts.library_interfaces_analyzed += observed.library_interfaces_analyzed;
        counts.library_interfaces_reused_portable += observed.library_interfaces_reused_portable;
    });
}

fn bump(update: impl FnOnce(&mut AnalysisPhaseCounts)) {
    if let Some(mut counts) = ACTIVE.get() {
        update(&mut counts);
        ACTIVE.set(Some(counts));
    }
}

pub(crate) fn record_module_analyzed() {
    bump(|counts| counts.modules_analyzed += 1);
}

pub(crate) fn record_module_reused_portable() {
    bump(|counts| counts.modules_reused_portable += 1);
}

pub(crate) fn record_module_skipped_frontend() {
    bump(|counts| counts.modules_skipped_frontend += 1);
}

pub(crate) fn record_module_reloaded_lazy() {
    bump(|counts| counts.modules_reloaded_lazy += 1);
}

pub(crate) fn record_lazy_reload_fallback() {
    bump(|counts| counts.lazy_reload_fallbacks += 1);
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(crate) fn record_hir_document_decode() {
    bump(|counts| counts.hir_document_decodes += 1);
}

pub(crate) fn record_provider_unit_minted() {
    bump(|counts| counts.provider_units_minted += 1);
}

pub(crate) fn record_library_interface_analyzed() {
    bump(|counts| counts.library_interfaces_analyzed += 1);
}

pub(crate) fn record_library_interface_reused_portable() {
    bump(|counts| counts.library_interfaces_reused_portable += 1);
}
