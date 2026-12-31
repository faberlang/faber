//! Diagnostic projections and declared-tier extraction for `kernel_requirements`.
//!
//! Projects selected requirement failures into structured language errors,
//! projects narrowing guard candidates into performance warnings, and collects
//! per-kernel declared tiers from HIR annotations.

use super::range::{constant, contains_shape};
use super::report::{
    KernelRequirementFailure, KernelRequirementsReport, KernelValueRange, KernelWidthRequirement,
};
use crate::{NumericWidth, SemanticError, SemanticErrorKind, WarningKind};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirItemKind, HirModule, KernelTier};
use radix_lexer::{Interner, Span};

/// Diagnostic issue for a rejected integer intermediate or address range,
/// or a constant `d64` carrier overflow. `language_errors` supplies `extent`.
pub const ISSUE_WIDE_INTERMEDIATE: &str = "nucleum_wide_intermediate";
/// Diagnostic issue for an integer range lacking a usable envelope proof.
/// `language_errors` supplies `extent = "unknown"`.
pub const ISSUE_EXTENT_UNPROVEN: &str = "nucleum_extent_unproven";
/// Diagnostic issue for a rejected or unproven exact store.
/// `language_errors` supplies the destination's Faber width marker as `width`.
pub const ISSUE_TRAPPING_STORE: &str = "nucleum_trapping_store";

/// Project guarded narrowing candidates into the performance-warning family.
///
/// Only authored kernels from the original HIR and all device-region rows are
/// considered; eligible helpers promoted in the proof HIR remain silent.
/// Guards are deduplicated by source span in first-seen order. The report is
/// not mutated, and this function performs no I/O.
#[must_use]
pub fn performance_warnings(
    report: &KernelRequirementsReport,
    hir: &HirModule,
) -> Vec<SemanticError> {
    let mut warnings = Vec::new();
    let mut seen = FxHashSet::default();
    for guard in report
        .kernels
        .iter()
        .filter(|kernel| authored_kernel(hir, kernel.def_id))
        .flat_map(|kernel| &kernel.narrowing_guards)
        .chain(
            report
                .regions
                .iter()
                .flat_map(|region| &region.narrowing_guards),
        )
    {
        if !seen.insert((guard.span.start, guard.span.end)) {
            continue;
        }
        warnings.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::NarrowingAnnotationGuard,
                SemanticErrorKind::Warning(WarningKind::NarrowingAnnotationGuard),
                guard.span,
            )
            .with_arg("width", guard.declared.faber_marker())
            .with_arg("natural", guard.natural.faber_marker()),
        );
    }
    warnings
}

/// Whether the original, authored HIR declares this definition as a kernel.
fn authored_kernel(hir: &HirModule, def_id: DefId) -> bool {
    hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(function) => item.def_id == def_id && function.is_kernel,
        HirItemKind::Struct(strukt) => strukt
            .methods
            .iter()
            .any(|method| method.def_id == def_id && method.func.is_kernel),
        _ => false,
    })
}

/// Project selected requirement failures into structured semantic errors.
///
/// Reads only the first target row of each kernel, then each region. Reports
/// from `check` share the relevant failures across targets; manually assembled
/// reports must preserve that agreement. Missing first rows are skipped, and
/// a report with no projectable failures returns an empty vector.
///
/// Intermediate/range failures and unproven trapping stores are projected;
/// `StoreOutOfRange` needs a width row at the same span and is skipped without
/// one. Other failures remain capability facts. Each result is a
/// `SemanticErrorKind::LoweringError` with an `issue` and named arguments,
/// deduplicated by `(issue, span.start, span.end)` in first-seen order.
/// Different arguments at the same issue/span do not produce another error.
/// The report is not mutated, and this function performs no I/O.
#[must_use]
pub fn language_errors(report: &KernelRequirementsReport) -> Vec<SemanticError> {
    let mut errors = Vec::new();
    let mut seen: FxHashSet<(radix_diagnostics::DiagnosticId, u32, u32)> = FxHashSet::default();
    let rows = report
        .kernels
        .iter()
        .map(|kernel| kernel.target_reports.first())
        .chain(
            report
                .regions
                .iter()
                .map(|region| region.target_reports.first()),
        );
    for row in rows.flatten() {
        for failure in &row.failures {
            let Some(diagnostic) = language_failure(failure, &row.widths) else {
                continue;
            };
            if !seen.insert((diagnostic.id, diagnostic.span.start, diagnostic.span.end)) {
                continue;
            }
            let mut error = SemanticError::from_id(
                diagnostic.id,
                SemanticErrorKind::LoweringError,
                diagnostic.span,
            );
            for (name, value) in diagnostic.args {
                error = error.with_arg(name, value);
            }
            errors.push(error);
        }
    }
    errors
}

/// One language-rule diagnostic row before conversion to `SemanticError`.
struct LanguageDiagnostic {
    /// Stable diagnostic identity, also used in diagnostic deduplication.
    id: radix_diagnostics::DiagnosticId,
    /// Source byte range reported to the caller.
    span: Span,
    /// Named rendering inputs; empty means the issue requires no extra data.
    args: Vec<(&'static str, String)>,
}

/// Translate one failure into its language-rule diagnostic, or `None` for a
/// capability fact (recursion, callee verdicts, division and shift guards,
/// deferred lowering, width refusals). A `StoreOutOfRange` also needs the
/// width row its span recorded; without one it stays in the report only.
fn language_failure(
    failure: &KernelRequirementFailure,
    widths: &[KernelWidthRequirement],
) -> Option<LanguageDiagnostic> {
    match failure {
        KernelRequirementFailure::IntermediateOutOfRange { span, range } => {
            Some(LanguageDiagnostic {
                id: radix_diagnostics::DiagnosticId::KernelWideIntermediate,
                span: *span,
                args: vec![("extent", extent_label(range))],
            })
        }
        KernelRequirementFailure::UnsupportedIntegerRange { span } => Some(LanguageDiagnostic {
            id: radix_diagnostics::DiagnosticId::KernelExtentUnproven,
            span: *span,
            args: vec![("extent", "unknown".to_string())],
        }),
        KernelRequirementFailure::StoreOutOfRange { span, .. } => {
            store_width(*span, widths).map(|width| LanguageDiagnostic {
                id: radix_diagnostics::DiagnosticId::KernelTrappingStore,
                span: *span,
                args: vec![("width", width.faber_marker().to_string())],
            })
        }
        KernelRequirementFailure::RecursiveCall
        | KernelRequirementFailure::CalleeNotAdmitted { .. }
        | KernelRequirementFailure::DivideByZeroPossible { .. }
        | KernelRequirementFailure::NegativeShiftCountPossible { .. }
        | KernelRequirementFailure::SaturatingLoweringDeferred { .. }
        | KernelRequirementFailure::TensorEdgePolicyDeferred { .. }
        | KernelRequirementFailure::UnsupportedIntegerWidth { .. }
        | KernelRequirementFailure::UnsupportedFloatWidth { .. }
        | KernelRequirementFailure::CheckedStoreLoweringUnsupported { .. } => None,
    }
}

/// The carrier width recorded for a store at the same span as its range
/// failure. `StoreOutOfRange` carries only the value range, so the width comes
/// from the row the store already recorded.
fn store_width(span: Span, widths: &[KernelWidthRequirement]) -> Option<NumericWidth> {
    widths
        .iter()
        .find(|row| row.span == span)
        .map(|row| row.width)
}

/// Render the diagnostic `extent`: fully constant endpoints as `min..max`,
/// any symbolic axis or parameter as `shape`, and other unevaluable arithmetic
/// as `unknown`. The label is not a serialization of the endpoint expression.
fn extent_label(range: &KernelValueRange) -> String {
    if let (Some(minimum), Some(maximum)) = (constant(&range.minimum), constant(&range.maximum)) {
        return format!("{minimum}..{maximum}");
    }
    if contains_shape(range) {
        return "shape".to_string();
    }
    "unknown".to_string()
}

/// The declared tier of every kernel function and kernel method of a module,
/// keyed by definition. A kernel with no tier word maps to
/// [`KernelTier::Default`]. The module-artifact loader re-derives this from
/// the loaded HIR annotations, because the serialized requirement wire
/// carries no tier. Only top-level kernel functions and struct kernel methods
/// are collected; a module without them returns an empty map. `interner`
/// must resolve the symbols in the supplied HIR. No input is mutated and no
/// annotations are validated or diagnosed here.
///
/// # Panics
///
/// Panics if an annotation symbol resolved by the tier reader is out of
/// bounds for `interner`.
#[must_use]
pub fn declared_kernel_tiers(hir: &HirModule, interner: &Interner) -> FxHashMap<DefId, KernelTier> {
    let mut tiers = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => {
                tiers.insert(
                    item.def_id,
                    radix_hir::kernel_tier_of(&item.annotations, interner),
                );
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_kernel {
                        tiers.insert(
                            method.def_id,
                            radix_hir::kernel_tier_of(&method.annotations, interner),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    tiers
}
