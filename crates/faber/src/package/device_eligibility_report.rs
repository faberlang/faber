//! Stable views of stored device proof; reporting never recomputes admission.

use radix::hir::HirItemKind;
use radix::module::AnalyzedModule;
use radix::module::diagnostics::{Diagnostic, DiagnosticPhase, Severity};
use radix::module::semantic::passes::kernel_eligibility::EligibilityReason;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct Callable {
    /// Definition ids are local to the named module file.
    pub id: u32,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(super) struct Span {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct Reason {
    pub rule: String,
    pub code: Option<String>,
    pub issue: Option<String>,
    pub args: BTreeMap<String, String>,
    pub span: Option<Span>,
    pub dependency: Option<Callable>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct EligibilityRow {
    pub file: String,
    pub callable: Callable,
    pub status: String,
    pub reasons: Vec<Reason>,
    pub dependencies: Vec<Callable>,
    pub span: Option<Span>,
}

impl EligibilityRow {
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

/// Device reports are JSON Lines. Placement descriptions retain their text type;
/// they are never parsed into purported structured placement facts.
pub(super) fn print_json(kind: &str, data: impl Serialize) {
    let value = serde_json::json!({ "schema_version": 1, "kind": kind, "data": data });
    println!("{value}");
}

#[cfg(test)]
#[path = "device_eligibility_report_test.rs"]
mod tests;
