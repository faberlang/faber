//! Format 2 kernel eligibility rows: proof status, refusal reasons, and
//! structured legality diagnostics.

use radix_sexp::sexp::Sexp;
use radix_types::DefId;

use crate::artifact::{
    EligibilityDiagnosticWire, EligibilityReasonWire, EligibilityStatusWire,
    FunctionEligibilityWire,
};
use crate::{HirArtifactError, KernelEligibilityWire};

use super::record::{RecordBuilder, child, def_at, indexed};

/// Encode kernel eligibility rows when any functions are recorded.
pub(super) fn encode_kernel_eligibility(
    value: &KernelEligibilityWire,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if value.functions.is_empty() {
        return Ok(None);
    }
    let mut rows: Vec<_> = value.functions.iter().collect();
    rows.sort_by_key(|(def_id, _)| def_id.0);
    let mut record = RecordBuilder::new("kernel-eligibility", path)?;
    record.field(
        "functions",
        Sexp::List(
            rows.iter()
                .enumerate()
                .map(|(index, (def_id, function))| {
                    encode_eligibility_row(*def_id, function, &indexed(path, "functions", index))
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

fn encode_eligibility_row(
    def_id: DefId,
    function: &FunctionEligibilityWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("elig", path)?;
    record.field("def", def_at(def_id, &child(path, "def"))?);
    if !function.dependencies.is_empty() {
        record.field(
            "dependencies",
            Sexp::List(
                function
                    .dependencies
                    .iter()
                    .enumerate()
                    .map(|(index, dependency)| {
                        def_at(*dependency, &indexed(path, "dependencies", index))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if !function.reasons.is_empty() {
        record.field(
            "reasons",
            Sexp::List(
                function
                    .reasons
                    .iter()
                    .enumerate()
                    .map(|(index, reason)| encode_reason(reason, &indexed(path, "reasons", index)))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    let status = match function.status {
        EligibilityStatusWire::Proven => "proven",
        EligibilityStatusWire::Conditional => "conditional",
        EligibilityStatusWire::Rejected => "rejected",
        EligibilityStatusWire::Unproven => "unproven",
    };
    record.field("status", Sexp::Symbol(status.into()));
    record.build()
}

fn encode_reason(reason: &EligibilityReasonWire, path: &str) -> Result<Sexp, HirArtifactError> {
    Ok(match reason {
        EligibilityReasonWire::Legality(diagnostic) => crate::sexp::node(
            "legality",
            [encode_diagnostic(diagnostic, &child(path, "legality"))?],
        ),
        EligibilityReasonWire::MissingBody => crate::sexp::node("missing-body", []),
        EligibilityReasonWire::MissingAnalysis => crate::sexp::node("missing-analysis", []),
        EligibilityReasonWire::UnresolvedDependency(def_id) => {
            crate::sexp::node("unresolved", [def_at(*def_id, &child(path, "unresolved"))?])
        }
        EligibilityReasonWire::Generic => crate::sexp::node("generic", []),
        EligibilityReasonWire::OutsideSupportedSubset(span) => {
            crate::sexp::node("outside", [crate::sexp::encode_span(*span)])
        }
        EligibilityReasonWire::UnknownCall(span) => {
            crate::sexp::node("unknown-call", [crate::sexp::encode_span(*span)])
        }
        EligibilityReasonWire::Recursion => crate::sexp::node("recursion", []),
        EligibilityReasonWire::Dependency(def_id) => {
            crate::sexp::node("dependency", [def_at(*def_id, &child(path, "dependency"))?])
        }
    })
}

fn encode_diagnostic(
    diagnostic: &EligibilityDiagnosticWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("diag", path)?;
    if !diagnostic.args.is_empty() {
        record.field(
            "args",
            Sexp::List(
                diagnostic
                    .args
                    .iter()
                    .map(|(name, value)| {
                        crate::sexp::node(
                            "arg",
                            [Sexp::Str(name.clone()), Sexp::Str(value.clone())],
                        )
                    })
                    .collect::<Vec<_>>(),
            ),
        );
    }
    record.field("code", Sexp::Str(diagnostic.code.clone()));
    if let Some(issue) = &diagnostic.issue {
        record.field("issue", Sexp::Str(issue.clone()));
    }
    record.field("span", crate::sexp::encode_span(diagnostic.span));
    record.build()
}
