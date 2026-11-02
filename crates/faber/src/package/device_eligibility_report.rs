//! Deterministic presentation of the device-eligibility proof stored with analyzed HIR.
//!
//! `rows` reads one `AnalyzedModule`'s HIR, matching interner, and `kernel_eligibility` side table.
//! The semantic `kernel_eligibility` pass owns inference; this module neither repeats that work
//! nor turns a positive proof into target admission. It returns owned, serializable rows, with
//! definition IDs scoped to the supplied module and byte spans copied without source adjustment.
//! Missing HIR names retain their proof identity through a `definition#<id>` display fallback.
//!
//! Dependencies and reasons are sorted and deduplicated; rows are ordered by optional source
//! start and then definition ID so hash-map iteration cannot affect a report. `cmd.rs` supplies
//! package-wide file ordering and chooses text diagnostics or JSON Lines. Projection and
//! diagnostic construction have no I/O or mutation; only `print_json` writes to standard output.
//! Reporting does not validate paths, spans, or the coherence of caller-supplied analysis data.

use radix::hir::HirItemKind;
use radix::module::AnalyzedModule;
use radix::module::diagnostics::{Diagnostic, DiagnosticPhase, Severity};
use radix::module::semantic::passes::kernel_eligibility::EligibilityReason;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Module-local callable identity paired with a human-readable, non-unique label.
///
/// `rows` preserves IDs even when a declaration cannot be found in the current HIR. Consumers
/// should use the containing row's file and this ID together, not the display name as a key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct Callable {
    /// Numeric `DefId` in the named module's analysis; not a persistent cross-build identity.
    pub id: u32,
    /// Function name, `Owner.method`, or `definition#<id>` when no declaration name is available.
    pub name: String,
}

/// Half-open source byte range copied from HIR or a stored eligibility reason.
///
/// Coordinates retain the producer's source frame; this carrier does not add frontmatter offsets,
/// convert to line/column positions, or check the range against a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(super) struct Span {
    /// Inclusive starting byte offset, not a Unicode character index.
    pub start: u32,
    /// Exclusive ending byte offset in the same source frame as `start`.
    pub end: u32,
}

/// One stored reason, preserving structured legality details or a dependency identity.
///
/// Optional fields depend on the reason variant, not whether reporting has finished. Reasons
/// without a diagnostic, location, or dependency legitimately leave those fields absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct Reason {
    /// Stable reason discriminator from `EligibilityReason::issue`, independent of rendered prose.
    pub rule: String,
    /// Diagnostic code for a legality reason; `None` for all other reason variants.
    pub code: Option<String>,
    /// Optional legality diagnostic issue; `None` also occurs when that diagnostic has no issue.
    pub issue: Option<String>,
    /// Legality diagnostic arguments ordered by name; empty for other variants. Repeated names
    /// in the stored argument list retain the last value when collected into this map.
    pub args: BTreeMap<String, String>,
    /// Stored location for legality, unsupported-subset, or unknown-call reasons; otherwise `None`.
    pub span: Option<Span>,
    /// Referenced callable for dependency or unresolved-dependency reasons; otherwise `None`.
    pub dependency: Option<Callable>,
}

/// Owned report row for one entry in the stored function-eligibility table.
///
/// The status describes the semantic proof, not backend availability or executable device support.
/// `rows` constructs canonical ordering; manually constructed rows are not normalized on output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct EligibilityRow {
    /// Display form of the caller's module path, without canonicalization or an existence check.
    pub file: String,
    /// Callable being reported; its ID is scoped to this file's analysis.
    pub callable: Callable,
    /// Stored status spelling: `proven`, `conditional`, `rejected`, or `unproven`.
    pub status: String,
    /// Canonically sorted, deduplicated reasons; an empty vector adds no explanatory detail.
    pub reasons: Vec<Reason>,
    /// Stored dependencies sorted and deduplicated by definition ID; empty means none recorded.
    pub dependencies: Vec<Callable>,
    /// Function or struct-method span, or enclosing interface span for an interface method.
    /// `None` means the current HIR name/span lookup had no declaration for this proof ID.
    pub span: Option<Span>,
}

impl EligibilityRow {
    /// Render this row as non-fatal `INFO001` advice in the analysis phase, without printing it.
    ///
    /// Carries the file, optional span, function identity, status, and comma-separated summaries
    /// as diagnostic arguments for locale rendering. A reason includes `code.issue` only when
    /// both are present; dependency labels include their IDs. Detailed reason arguments and
    /// locations remain in the structured row, not this summary. Input order is preserved.
    /// Even a `rejected` status produces informational advice rather than an error diagnostic.
    pub fn diagnostic(&self) -> Diagnostic {
        let reasons = self
            .reasons
            .iter()
            .map(|reason| match (&reason.code, &reason.issue) {
                (Some(code), Some(issue)) => format!("{}:{code}.{issue}", reason.rule),
                _ => reason.rule.clone(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        let dependencies = self
            .dependencies
            .iter()
            .map(|dependency| format!("{}#{}", dependency.name, dependency.id))
            .collect::<Vec<_>>()
            .join(", ");
        let message = format!(
            "function `{}`: device eligibility {}; reasons [{}]; dependencies [{}]",
            self.callable.name, self.status, reasons, dependencies
        );
        let mut diagnostic = Diagnostic::new(Severity::Info, message)
            .with_phase(DiagnosticPhase::Analysis)
            .with_code("INFO001")
            .with_file(self.file.clone())
            .with_arg("issue", "device_eligibility")
            .with_arg("function", self.callable.name.clone())
            .with_arg("function_id", self.callable.id.to_string())
            .with_arg("status", self.status.clone())
            .with_arg("reasons", reasons)
            .with_arg("dependencies", dependencies);
        diagnostic.span = self.span.map(|span| radix::module::lexer::Span {
            start: span.start,
            end: span.end,
        });
        diagnostic
    }
}

/// Project stored eligibility facts without performing inference, admission, or source I/O.
///
/// `analysis` must keep its HIR, interner, and proof table coherent; `path` labels those facts
/// and need not exist. Every proof-table entry produces a row, including IDs absent from HIR;
/// HIR declarations without a proof entry do not produce rows. Empty proof input returns no rows.
/// Top-level functions and struct/interface methods supply names; unresolved IDs use a fallback.
///
/// Dependencies are ordered by ID. Reasons are ordered by rule, code, issue, span, dependency ID,
/// then argument map, with exact duplicates removed. Rows sort by optional start offset (`None`
/// first), then callable ID. These choices make the result independent of stored hash/reason order.
/// All strings and vectors are owned; no semantic state is modified or diagnostics emitted.
pub(super) fn rows(analysis: &AnalyzedModule, path: &Path) -> Vec<EligibilityRow> {
    let mut names = BTreeMap::new();
    for item in &analysis.hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                names.insert(
                    item.def_id.0,
                    (
                        analysis.interner.resolve(function.name).to_owned(),
                        item.span,
                    ),
                );
            }
            HirItemKind::Struct(owner) => {
                for method in &owner.methods {
                    names.insert(
                        method.def_id.0,
                        (
                            format!(
                                "{}.{}",
                                analysis.interner.resolve(owner.name),
                                analysis.interner.resolve(method.func.name)
                            ),
                            method.span,
                        ),
                    );
                }
            }
            HirItemKind::Interface(owner) => {
                for method in &owner.methods {
                    names.insert(
                        method.def_id.0,
                        (
                            format!(
                                "{}.{}",
                                analysis.interner.resolve(owner.name),
                                analysis.interner.resolve(method.name)
                            ),
                            item.span,
                        ),
                    );
                }
            }
            _ => {}
        }
    }
    // Proof IDs can outlive the declaration forms this presentation lookup recognizes. A missing
    // name must not erase an unproven or synthesized definition from the report.
    let callable = |id: u32| Callable {
        id,
        name: names
            .get(&id)
            .map_or_else(|| format!("definition#{id}"), |(name, _)| name.clone()),
    };
    let mut rows = Vec::new();
    for (id, proof) in &analysis.kernel_eligibility.functions {
        let mut dependencies: Vec<_> = proof.dependencies.iter().map(|id| callable(id.0)).collect();
        dependencies.sort_by_key(|dependency| dependency.id);
        dependencies.dedup_by_key(|dependency| dependency.id);
        let mut reasons: Vec<_> = proof
            .reasons
            .iter()
            .map(|reason| {
                let mut row = Reason {
                    rule: reason.issue().to_owned(),
                    code: None,
                    issue: None,
                    args: BTreeMap::new(),
                    span: None,
                    dependency: None,
                };
                match reason {
                    EligibilityReason::Legality(diagnostic) => {
                        row.code = Some(diagnostic.code.clone());
                        row.issue.clone_from(&diagnostic.issue);
                        row.args = diagnostic.args.iter().cloned().collect();
                        row.span = Some(Span {
                            start: diagnostic.span.start,
                            end: diagnostic.span.end,
                        });
                    }
                    EligibilityReason::UnresolvedDependency(id)
                    | EligibilityReason::Dependency(id) => {
                        row.dependency = Some(callable(id.0));
                    }
                    EligibilityReason::OutsideSupportedSubset(span)
                    | EligibilityReason::UnknownCall(span) => {
                        row.span = Some(Span {
                            start: span.start,
                            end: span.end,
                        });
                    }
                    EligibilityReason::MissingBody
                    | EligibilityReason::MissingAnalysis
                    | EligibilityReason::Generic
                    | EligibilityReason::Recursion => {}
                }
                row
            })
            .collect();
        // The proof table and its producers need not agree on iteration order. Canonicalize the
        // complete structured reason, not rendered prose, to retain distinct diagnostic facts.
        reasons.sort_by(|a, b| {
            (
                &a.rule,
                &a.code,
                &a.issue,
                a.span,
                a.dependency.as_ref().map(|d| d.id),
                &a.args,
            )
                .cmp(&(
                    &b.rule,
                    &b.code,
                    &b.issue,
                    b.span,
                    b.dependency.as_ref().map(|d| d.id),
                    &b.args,
                ))
        });
        reasons.dedup();
        rows.push(EligibilityRow {
            file: path.display().to_string(),
            callable: callable(id.0),
            status: proof.status.as_str().to_owned(),
            reasons,
            dependencies,
            span: names.get(&id.0).map(|(_, span)| Span {
                start: span.start,
                end: span.end,
            }),
        });
    }
    rows.sort_by_key(|row| (row.span.map(|span| span.start), row.callable.id));
    rows
}

/// Write one compact JSON Lines envelope to standard output, followed by a newline.
///
/// The envelope contains `schema_version: 1`, the caller-supplied `kind`, and serialized `data`.
/// No kind-specific schema check is made. Placement descriptions retain their text type; they are
/// never parsed into purported structured placement facts. This function does not affect semantic
/// admission or deliberately change the process exit status.
///
/// # Panics
/// Panics if `data` cannot be represented as a JSON value or if writing to standard output fails.
pub(super) fn print_json(kind: &str, data: impl Serialize) {
    let value = serde_json::json!({ "schema_version": 1, "kind": kind, "data": data });
    println!("{value}");
}

#[cfg(test)]
#[path = "device_eligibility_report_test.rs"]
mod tests;
