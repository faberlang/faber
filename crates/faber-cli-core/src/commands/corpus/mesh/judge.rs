//! Shared check-tier and run-tier oracle judge and JSONL serializer for the FCH1 mesh runner.

#[cfg(test)]
#[path = "judge_test.rs"]
mod judge_test;

use super::protocol::{ArtifactFile, PreJudgedOutcome, TargetJobResponse, Tier};
use crate::commands::corpus::manifest::{ExitExpectation, ResolvedOutcome, TargetContract};
use crate::commands::corpus::{
    FileOracle, RefusalClass, diagnostic_tokens_match, diagnostics_contain_token,
    named_capability_refusal, sanitizer_report, without_engine_route_lines,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaseStatus {
    Pass,
    Fail,
    Refused,
    NotApplicable,
}

impl CaseStatus {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Refused => "refused",
            Self::NotApplicable => "not-applicable",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CaseVerdict {
    pub(crate) case_id: String,
    pub(crate) target: String,
    pub(crate) tier: Tier,
    pub(crate) status: CaseStatus,
    pub(crate) phase: String,
    pub(crate) fingerprint: Option<String>,
    pub(crate) reason: Option<String>,
    pub(crate) refusal: Option<RefusalClass>,
    pub(crate) refusal_feature: Option<String>,
    pub(crate) timing_ms: u64,
}

impl CaseVerdict {
    #[must_use]
    pub(crate) fn to_json_row(&self) -> Value {
        json!({
            "schema": 1, "type": "case", "mode": "mesh", "tier": self.tier.as_str(),
            "case": self.case_id, "target": self.target, "status": self.status.as_str(),
            "phase": self.phase, "fingerprint": self.fingerprint, "reason": self.reason,
            "refusal": self.refusal.map(RefusalClass::label),
            "refusal_feature": self.refusal_feature, "timing_ms": self.timing_ms,
        })
    }
    pub(crate) fn to_jsonl_line(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.to_json_row())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TargetSummary {
    pub(crate) target: String,
    pub(crate) tier: Tier,
    pub(crate) cases: usize,
    pub(crate) passed: usize,
    pub(crate) refused_designed: usize,
    pub(crate) refused_not_yet: usize,
    pub(crate) refused_never: usize,
    pub(crate) refusal_features: BTreeMap<String, usize>,
    pub(crate) not_applicable: usize,
    pub(crate) failed: usize,
}

impl TargetSummary {
    #[must_use]
    pub(crate) fn new(target: impl Into<String>, tier: Tier) -> Self {
        Self {
            target: target.into(),
            tier,
            cases: 0,
            passed: 0,
            refused_designed: 0,
            refused_not_yet: 0,
            refused_never: 0,
            refusal_features: BTreeMap::new(),
            not_applicable: 0,
            failed: 0,
        }
    }
    pub(crate) fn record(&mut self, v: &CaseVerdict) {
        self.cases += 1;
        match v.status {
            CaseStatus::Pass => self.passed += 1,
            CaseStatus::NotApplicable => self.not_applicable += 1,
            CaseStatus::Fail => self.failed += 1,
            CaseStatus::Refused => match v.refusal.unwrap_or(RefusalClass::Never) {
                RefusalClass::Designed => self.refused_designed += 1,
                class => {
                    match class {
                        RefusalClass::NotYet => self.refused_not_yet += 1,
                        _ => self.refused_never += 1,
                    }
                    if let Some(f) = &v.refusal_feature {
                        *self.refusal_features.entry(f.clone()).or_insert(0) += 1;
                    }
                }
            },
        }
    }
    #[must_use]
    pub(crate) fn refused_total(&self) -> usize {
        self.refused_designed + self.refused_not_yet + self.refused_never
    }
    #[must_use]
    pub(crate) fn status(&self) -> &'static str {
        if self.failed != 0 {
            "fail"
        } else if self.passed == 0 && self.refused_total() == 0 {
            "no-applicable-cases"
        } else {
            "pass"
        }
    }
    #[must_use]
    pub(crate) fn to_json_row(&self) -> Value {
        json!({
            "schema": 1, "type": "summary", "mode": "mesh", "tier": self.tier.as_str(),
            "target": self.target, "cases": self.cases, "passed": self.passed,
            "refused": self.refused_total(), "refused_designed": self.refused_designed,
            "refused_not_yet": self.refused_not_yet, "refused_never": self.refused_never,
            "refusal_features": self.refusal_features, "not_applicable": self.not_applicable,
            "failed": self.failed, "status": self.status(),
        })
    }
    pub(crate) fn to_jsonl_line(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.to_json_row())
    }
}

struct Out {
    st: CaseStatus,
    ph: String,
    msg: Option<String>,
    rc: Option<RefusalClass>,
    rf: Option<String>,
}

fn ok(ph: String, msg: Option<String>) -> Out {
    Out {
        st: CaseStatus::Pass,
        ph,
        msg,
        rc: None,
        rf: None,
    }
}
fn fail(ph: String, msg: String) -> Out {
    Out {
        st: CaseStatus::Fail,
        ph,
        msg: Some(msg),
        rc: None,
        rf: None,
    }
}
fn ref_out(ph: String, rc: RefusalClass, rf: Option<String>, msg: String) -> Out {
    Out {
        st: CaseStatus::Refused,
        ph,
        msg: Some(msg),
        rc: Some(rc),
        rf,
    }
}
fn wrap(
    id: &str,
    fp: Option<&str>,
    c: &TargetContract,
    tier: Tier,
    ms: u64,
    o: Out,
) -> CaseVerdict {
    CaseVerdict {
        case_id: id.to_owned(),
        target: c.target.clone(),
        tier,
        status: o.st,
        phase: o.ph,
        fingerprint: fp.map(str::to_owned),
        reason: o.msg,
        refusal: o.rc,
        refusal_feature: o.rf,
        timing_ms: ms,
    }
}

#[must_use]
pub(crate) fn judge_pre_judged(
    id: &str,
    fp: Option<&str>,
    c: &TargetContract,
    tier: Tier,
    o: &PreJudgedOutcome,
) -> CaseVerdict {
    let out = if matches!(c.outcome, ResolvedOutcome::NotApplicable) {
        Out {
            st: CaseStatus::NotApplicable,
            ph: "discover".into(),
            msg: c.reason.clone(),
            rc: None,
            rf: None,
        }
    } else if o.phase == "not-applicable" {
        Out {
            st: CaseStatus::NotApplicable,
            ph: "not-applicable".into(),
            msg: (!o.diagnostics.is_empty()).then(|| o.diagnostics.clone()),
            rc: None,
            rf: None,
        }
    } else {
        judge_compile(
            c,
            tier,
            o.ok,
            &o.phase,
            &o.diagnostics,
            worker_class(o.refusal_class.as_deref()),
            o.refusal_feature.as_deref(),
        )
    };
    wrap(id, fp, c, tier, o.timing_ms, out)
}

#[must_use]
pub(crate) fn judge_target_response(
    id: &str,
    fp: Option<&str>,
    c: &TargetContract,
    tier: Tier,
    r: &TargetJobResponse,
) -> CaseVerdict {
    let out = if matches!(c.outcome, ResolvedOutcome::NotApplicable) {
        Out {
            st: CaseStatus::NotApplicable,
            ph: "discover".into(),
            msg: c.reason.clone(),
            rc: None,
            rf: None,
        }
    } else if tier == Tier::Check || r.phase != "run" {
        judge_compile(
            c,
            tier,
            r.ok,
            &r.phase,
            &r.diagnostics,
            worker_class(r.refusal_class.as_deref()),
            r.refusal_feature.as_deref(),
        )
    } else {
        judge_run(c, r, worker_class(r.refusal_class.as_deref()))
    };
    wrap(id, fp, c, tier, r.timing_ms, out)
}

fn judge_compile(
    c: &TargetContract,
    tier: Tier,
    is_ok: bool,
    raw_ph: &str,
    diag: &str,
    wc: Option<RefusalClass>,
    wf: Option<&str>,
) -> Out {
    let ph = if (tier == Tier::Check && is_ok && raw_ph != "emit") || raw_ph.is_empty() {
        "check"
    } else {
        raw_ph
    }
    .to_owned();
    if !c.reject_tokens.is_empty() {
        return if is_ok {
            fail(
                ph,
                "diagnostics oracle expected a rejection, but compilation succeeded".into(),
            )
        } else {
            judge_reject(c, ph, diag, wc, wf)
        };
    }
    if is_ok {
        return ok(ph, None);
    }
    if let Some(m) = compile_reject_match(c, diag) {
        return ok(ph, Some(m));
    }
    if let Some((f, rc)) = resolve_refusal(diag, wc, wf) {
        return ref_out(
            ph.clone(),
            rc,
            Some(f.clone()),
            format!("{ph} refused: {f}: {diag}"),
        );
    }
    fail(ph.clone(), format!("{ph} failed: {diag}"))
}

fn judge_reject(
    c: &TargetContract,
    ph: String,
    diag: &str,
    wc: Option<RefusalClass>,
    wf: Option<&str>,
) -> Out {
    let miss: Vec<&str> = c
        .reject_tokens
        .iter()
        .map(String::as_str)
        .filter(|t| !diagnostics_contain_token(diag, t))
        .collect();
    if miss.is_empty() {
        return c
            .stderr_contains
            .iter()
            .find(|f| !diagnostics_contain_token(diag, f))
            .map_or_else(
                || {
                    ref_out(
                        ph.clone(),
                        RefusalClass::Designed,
                        None,
                        c.reject_tokens.join(", "),
                    )
                },
                |f| fail(ph.clone(), format!("reject stderr fragment missing: {f}")),
            );
    }
    if miss.len() == c.reject_tokens.len()
        && let Some((f, rc)) = resolve_refusal(diag, wc, wf)
        && !c
            .reject_tokens
            .iter()
            .any(|t| diagnostic_tokens_match(t, &f))
    {
        return ref_out(
            ph.clone(),
            rc,
            Some(f.clone()),
            format!("{ph} refused: {f}: {diag}"),
        );
    }
    fail(
        ph,
        format!("reject diagnostic token(s) missing: {}", miss.join(", ")),
    )
}

fn judge_run(c: &TargetContract, r: &TargetJobResponse, wc: Option<RefusalClass>) -> Out {
    let ph = "run".to_owned();
    let (err, out) = (
        String::from_utf8_lossy(&r.stderr),
        String::from_utf8_lossy(&r.stdout),
    );
    let comb = if r.diagnostics.is_empty() {
        format!("{err}{out}")
    } else {
        format!("{}\n{err}{out}", r.diagnostics)
    };
    if r.exit_code.is_none()
        && !r.ok
        && let Some((f, rc)) = resolve_refusal(&comb, wc, r.refusal_feature.as_deref())
    {
        return ref_out(ph, rc, Some(f.clone()), format!("run refused: {f}: {comb}"));
    }
    if sanitizer_report(&err) {
        return fail(ph, "sanitizer report on stderr".into());
    }
    let passed = r.ok && r.exit_code == Some(0);
    if !c.reject_tokens.is_empty() {
        return if passed {
            fail(
                ph,
                "diagnostics oracle expected a rejection, but execution succeeded".into(),
            )
        } else {
            judge_reject(c, ph, &comb, wc, r.refusal_feature.as_deref())
        };
    }
    if matches!(c.outcome, ResolvedOutcome::Rejects) {
        return fail(
            ph,
            format!(
                "target {} expected rejection, got run exit {:?}",
                c.target, r.exit_code
            ),
        );
    }
    let exit_ok = match c.exit {
        ExitExpectation::Exact(w) => r.exit_code == Some(w) && (w != 0 || r.ok),
        ExitExpectation::NonZero => !passed,
    };
    if !exit_ok {
        let extra = if r.exit_code.is_none() && !r.diagnostics.is_empty() {
            format!(" ({})", r.diagnostics)
        } else {
            String::new()
        };
        return fail(
            ph,
            format!(
                "exit mismatch: expected {:?}, got {:?}{extra}",
                c.exit, r.exit_code
            ),
        );
    }
    match run_oracles(c, r, &out, &err) {
        Some(m) => fail(ph, m),
        None => ok(ph, None),
    }
}

fn run_oracles(c: &TargetContract, r: &TargetJobResponse, out: &str, err: &str) -> Option<String> {
    if let Some(m) = c
        .stdout
        .as_ref()
        .and_then(|f| f.read().stdout_mismatch(&r.stdout))
    {
        return Some(m);
    }
    if c.exit.expects_clean_exit()
        && let Some(m) = c.stderr.as_ref().and_then(|f| {
            f.read()
                .stderr_mismatch(&without_engine_route_lines(&r.stderr))
        })
    {
        return Some(m);
    }
    if c.stdout_contains.as_ref().is_some_and(|f| !out.contains(f)) {
        return Some("stdout diagnostic mismatch".into());
    }
    if c.stderr_contains
        .iter()
        .any(|f| !diagnostics_contain_token(err, f))
    {
        return Some("stderr diagnostic mismatch".into());
    }
    file_oracles(&c.files, &r.files)
}

fn file_oracles(oracles: &[FileOracle], produced: &[ArtifactFile]) -> Option<String> {
    for o in oracles {
        let Some(file) = produced
            .iter()
            .find(|f| Path::new(&f.path) == o.path.as_path())
        else {
            return Some(format!(
                "file SHA-256 mismatch for {}: expected {}, got <missing>",
                o.path.display(),
                o.sha256
            ));
        };
        let actual = handroll::sha256_hex(file.content.as_bytes());
        if actual != o.sha256 {
            return Some(format!(
                "file SHA-256 mismatch for {}: expected {}, got {actual}",
                o.path.display(),
                o.sha256
            ));
        }
    }
    None
}

fn compile_reject_match(c: &TargetContract, diag: &str) -> Option<String> {
    if !matches!(c.exit, ExitExpectation::NonZero) || c.stderr_contains.is_empty() {
        return None;
    }
    c.stderr_contains
        .iter()
        .all(|f| diagnostics_contain_token(diag, f))
        .then(|| {
            format!(
                "compile-time rejection matched the case oracle: {}",
                c.stderr_contains.join(", ")
            )
        })
}

/// Ignore worker self-reported `designed`: only the judge grants `Designed` from `reject_tokens`.
fn worker_class(raw: Option<&str>) -> Option<RefusalClass> {
    match raw? {
        "not-yet" => Some(RefusalClass::NotYet),
        "never" => Some(RefusalClass::Never),
        _ => None,
    }
}

fn resolve_refusal(
    diag: &str,
    wc: Option<RefusalClass>,
    wf: Option<&str>,
) -> Option<(String, RefusalClass)> {
    let parsed = parse_capability_refusal(diag);
    let Some(rc) = wc else {
        return parsed;
    };
    let f = wf
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| parsed.map(|(n, _)| n))
        .or_else(|| extract_feature(diag))
        .unwrap_or_else(|| rc.label().to_owned());
    Some((f, rc))
}

fn parse_capability_refusal(diag: &str) -> Option<(String, RefusalClass)> {
    if let Some(found) = named_capability_refusal(diag) {
        return Some(found);
    }
    for r in faber_cli::emitter_protocol::parse_refusals(diag).0 {
        let (issue, shape) = (
            r.issue.as_str().filter(|s| !s.is_empty()),
            r.shape.as_deref().filter(|s| !s.is_empty()),
        );
        let has = |sfx: &str| {
            issue.is_some_and(|s| s.ends_with(sfx)) || shape.is_some_and(|s| s.ends_with(sfx))
        };
        let rc = match r.category.as_str() {
            "not_yet" => RefusalClass::NotYet,
            "never" => RefusalClass::Never,
            "unsupported" => {
                if has("_not_yet") {
                    RefusalClass::NotYet
                } else {
                    RefusalClass::Never
                }
            }
            "target_refusal" => {
                if has("_not_yet") || has("_deferred") {
                    RefusalClass::NotYet
                } else {
                    RefusalClass::Never
                }
            }
            _ => continue,
        };
        return Some((issue.or(shape).unwrap_or(&r.category).to_owned(), rc));
    }
    None
}

fn extract_feature(reason: &str) -> Option<String> {
    if let Some((name, _)) = named_capability_refusal(reason) {
        return Some(name);
    }
    let trimmed = [
        "build failed: ",
        "emit failed: ",
        "run failed: ",
        "check failed: ",
    ]
    .into_iter()
    .find_map(|p| reason.strip_prefix(p))
    .unwrap_or(reason);
    let (cand, _) = trimmed.split_once(": ")?;
    (!cand.is_empty()
        && cand
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':' | ',')))
    .then(|| cand.to_owned())
}
