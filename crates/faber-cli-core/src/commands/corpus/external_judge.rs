//! Build-phase rejection judging and CPU applicability checks for external corpus lanes.

use super::super::{Case, Outcome, Verdict};
use std::process::Output;

/// Return the not-applicable reason when a case cannot run on a CPU external target.
///
/// An explicit target `NotApplicable` outcome keeps its own reason; otherwise a
/// `no_expected = "needs-device"` fixture skips CPU targets with the same reason
/// string used by `clif-jit`.
pub(super) fn not_applicable_reason_on_cpu(case: &Case) -> Option<Option<&str>> {
    if matches!(case.target.outcome, Outcome::NotApplicable) {
        Some(case.target.reason.as_deref())
    } else if case.needs_device_only {
        Some(Some("no_expected = needs-device on cpu"))
    } else {
        None
    }
}

/// Compare runtime output, or report a compile/build step without a target outcome pin.
pub(in crate::commands::corpus) fn judge_phase(
    case: &Case,
    phase: &str,
    output: &Output,
) -> Verdict {
    judge_phase_inner(case, phase, output, phase == "emit")
}

/// Judge a `faber build` step, honoring compile-time rejection oracles on failure.
pub(super) fn judge_package_build_phase(case: &Case, output: &Output) -> Verdict {
    judge_phase_inner(case, "build", output, true)
}

fn judge_phase_inner(
    case: &Case,
    phase: &str,
    output: &Output,
    judge_compile_reject: bool,
) -> Verdict {
    if phase == "run" {
        return super::judge_run_phase(case, output, &[]);
    }
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    // A case whose own oracle names this refusal still judges the token it asked for; every
    // other case was stopped before its program or expected rejection could be observed.
    if let Some((name, class)) = super::super::named_capability_refusal(&diagnostics)
        && !case
            .target
            .reject_tokens
            .iter()
            .any(|token| super::super::diagnostic_tokens_match(token, &name))
    {
        return (
            "refused",
            Some(format!("{phase} failed: {name}: {diagnostics}")),
            Some(class),
        );
    }
    if let Some(judged) = super::super::judge_reject_tokens(case, output) {
        return judged;
    }
    if output.status.success() {
        return ("pass", None, None);
    }
    if phase == "emit" {
        super::super::judge_compile_failure(case, &diagnostics)
    } else if judge_compile_reject
        && let Some(judged) = super::super::judge_compile_reject_expectation(case, &diagnostics)
    {
        judged
    } else {
        ("fail", Some(format!("{phase} failed: {diagnostics}")), None)
    }
}
