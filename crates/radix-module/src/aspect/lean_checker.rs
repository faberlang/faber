//! External Lean checking for recognized HIR aspect records.
//!
//! [`LeanAspectChecker`] borrows a report from `report`, selects recognized records, and builds one
//! temporary Lean project for all checker-ready records. Proof-source modules own the AIR models;
//! this file owns project assembly, process execution, outcome normalization, and trust checks.
//! Results return in recognized-record order for `coverage`'s positional join. No source HIR or
//! semantic arenas are needed after recognition, and the source program is not executed.
//!
//! A successful `lake build` is provisional: a source scan for `sorry` and a `#print axioms` audit
//! can reject it. Detected gaps fail or remain undecided, rather than becoming proofs. These scans
//! use text heuristics, not a Lean parser or a completeness check for every requested declaration;
//! arbitrary Lean source is not verified by this trust mechanism. `discerne omnia` generates only
//! `True := trivial`, relying on recognition for variant-head coverage. AIR theorems establish
//! their structural models, not target-code correctness. A batch build/audit outcome is copied to
//! every checker-ready record; unsupported records and named gate holes retain separate failures.
//!
//! Effects include `lake`/`lean` subprocesses and temporary project files under the system temp
//! root. Cleanup and killing/reaping a timed-out build are best effort. Only the `lake` wait has a
//! configured timeout; the separate Lean audit has no deadline. Public project/audit methods also
//! operate on caller-supplied paths, and the audit overwrites a deterministic sibling wrapper
//! filename. `crate::services::verify_source` owns analysis and coverage success policy.

use std::fmt::Write;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicU64;
use std::time::Duration;
use wait_timeout::ChildExt;

use super::air_mask_proof::{MASK_NEUTRALITY_PRELUDE, MaskNeutralityFamily, emit_mask_neutrality_theorem};
use super::air_purity_proof::{GATE_PURITY_PRELUDE, emit_gate_purity_theorem};
use super::air_unroll_proof::{UNROLL_PROOF_PRELUDE, emit_unroll_equivalence_theorem};
use super::verifier::{HirAspectCheckResult, HirAspectCheckStatus, HirAspectEvidence, HirAspectVerifier};
use super::{
    HirAspectBackendKind, HirAspectDetail, HirAspectKind, HirAspectRecord, HirAspectRecordKind, HirAspectReport,
};

#[cfg(test)]
#[path = "lean_checker_test.rs"]
mod tests;

/// Default `lake build` wait timeout in seconds, used by
/// `LeanAspectCheckerConfig::default`. This does not bound the later axiom audit.
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Best-effort side effects where the `Result` is intentionally ignored: a
/// cleanup or logging failure must not mask the operation's real outcome.
#[inline]
fn ignore_result<T, E>(_result: Result<T, E>) {}

/// Raw output captured from a `lake build` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LakeResult {
    /// Process exit code; `None` when the process could not be launched,
    /// had no wait result, timed out, or exited without a numeric code (for
    /// example, by signal). Inspect `timed_out` before classifying this field.
    pub exit_code: Option<i32>,
    /// Captured stdout, decoded as UTF-8; empty on launch/wait failure or
    /// timeout. Read errors are ignored and can leave a partial string.
    pub stdout: String,
    /// Captured stderr or a synthesized launch/wait/timeout message. May be
    /// empty even with `exit_code == None`, for example after a signal exit.
    pub stderr: String,
    /// Whether the build wait expired. Killing and reaping the direct child
    /// are attempted before returning; their failures are ignored.
    pub timed_out: bool,
}

// ---------------------------------------------------------------------------
// trust mechanism types
// ---------------------------------------------------------------------------

/// One axiom edge from a `#print axioms` audit: the Lean declaration
/// `declaration` transitively depends on the axiom `axiom_name`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxiomDependency {
    /// Name of the axiom (e.g. `propext`, `Classical.choice`).
    pub axiom_name: String,
    /// Lean declaration that transitively depends on this axiom.
    pub declaration: String,
}

/// Collected axiom dependencies from a `#print axioms` audit.
///
/// When `unresolved_import` is set, no allowlist decision is justified.
/// When clear, it means only that the parser or caller supplied no unresolved
/// flag: completeness for every requested declaration is not verified.
/// Consumers classify through [`LeanAspectChecker::classify_axioms`]. The
/// derived default is an empty audit with a clear flag, which classifies as
/// allowed; default construction alone is not evidence that an audit ran.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AxiomAudit {
    /// Parsed axiom-to-declaration edges in output order; duplicates remain.
    /// Empty can mean no dependencies, no extracted declarations, or failed
    /// evidence collection. Consult the flag and the audit producer's contract.
    pub dependencies: Vec<AxiomDependency>,
    /// Evidence collection detected a read/import/tool error, or no quoted
    /// declaration line was parsed. `true` prevents an allowed verdict;
    /// `false` does not independently establish a complete successful audit.
    pub unresolved_import: bool,
}

/// Verdict after checking axiom usage against the allowlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxiomVerdict {
    /// Every supplied dependency is allowlisted and the unresolved flag is
    /// clear. Also applies to an empty dependency list; not proof of audit completeness.
    Allowed,
    /// At least one axiom is not in the allowlist.
    Rejected {
        /// The offending dependencies.
        disallowed: Vec<AxiomDependency>,
    },
    /// The `#print axioms` audit could not resolve the wrapper import (or
    /// could not run at all), so no allowlist decision is possible. An
    /// unresolved import is a failure, never a silent `Allowed`.
    UnresolvedImport,
}

/// Verdict after scanning source for `sorry` tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SorryVerdict {
    /// The line scanner found no `sorry` token; not a full Lean syntax judgment.
    Clean,
    /// The `line_numbers` field lists matching 1-based source lines in ascending
    /// order, once per line. The scanner produces a nonempty list for this variant.
    Found { line_numbers: Vec<usize> },
}

/// Configuration for the Lean checker toolchain.
///
/// Bare command names (`lake`, `lean`) are resolved on `PATH` at run time;
/// multi-component paths are checked for file existence, not executability.
/// Configuration does not pin a Lean version or pass extra command arguments.
/// Relative executable paths are not canonicalized; callers must account for
/// the build working directory when supplying them. `Default` uses the bare
/// commands `lake` and `lean` and a build wait of [`DEFAULT_TIMEOUT_SECS`] seconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanAspectCheckerConfig {
    /// Path to the `lake` binary (or bare command found on `PATH`).
    pub lake_bin: PathBuf,
    /// Path to the `lean` binary (or bare command found on `PATH`).
    pub lean_bin: PathBuf,
    /// Timeout for waiting on the direct `lake build` child. On expiry,
    /// killing/reaping is attempted; descendants are not managed. Zero is
    /// permitted and is passed directly to the wait operation. This timeout
    /// does not cover pipe draining, file operations, or the separate Lean audit.
    pub timeout: Duration,
}

impl Default for LeanAspectCheckerConfig {
    fn default() -> Self {
        Self {
            lake_bin: PathBuf::from("lake"),
            lean_bin: PathBuf::from("lean"),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }
}

/// Lean proof-checker — invokes `lake build` and normalizes output into
/// backend-neutral [`HirAspectCheckResult`] values.
///
/// Holds the toolchain configuration and a project directory. Note the
/// split: [`Self::verify`](HirAspectVerifier::verify) does not build
/// `project_dir` — it generates and builds its own throwaway project under
/// the system temp root — while [`Self::run_lake_build`] builds exactly the
/// directory it is given, so callers driving an existing project use that
/// method directly. Construction performs no I/O and validates no paths.
/// The verifier trusts recognizer-produced details: mask/unroll records with
/// missing detail currently use default family/empty lanes rather than being
/// rejected. Caller-built records must therefore provide coherent details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanAspectChecker {
    /// Tool selection and the direct build-child wait limit, shared across calls.
    config: LeanAspectCheckerConfig,
    /// Caller metadata exposed by `project_dir`, not the generated-project location.
    project_dir: PathBuf,
}

impl LeanAspectChecker {
    /// Create a new checker from toolchain config and project directory
    /// (the directory exposed by [`Self::project_dir`]; see the type docs
    /// for how verify treats it). Does not create the directory, probe the
    /// toolchain, or change the process working directory.
    #[must_use]
    pub fn new(config: LeanAspectCheckerConfig, project_dir: PathBuf) -> Self {
        Self { config, project_dir }
    }

    /// Invoke `lake build` in `project_dir` with the configured timeout.
    ///
    /// Returns a [`LakeResult`] with `timed_out: true` when the process
    /// exceeds the wait timeout (killing/reaping the direct child is attempted
    /// first). Requires a readable Lake project and a usable `lake` executable;
    /// both configured tool paths pass an existence-or-bare-name precheck.
    /// Bare `lean` availability is not tested by this method.
    ///
    /// # Errors
    ///
    /// Missing explicit tool paths, spawn failures, and wait failures are
    /// carried in `exit_code: None` with stderr evidence, not returned as Rust
    /// errors. Signal exits can also lack a numeric code. Classification is
    /// the caller's job (see [`normalize_result`]); no trust audit runs here.
    ///
    /// Effects: one `lake` subprocess with piped stdout/stderr, run with
    /// `project_dir` as its working directory. Lake may modify that project's
    /// build outputs. Pipes are drained only after exit, so verbose tools can
    /// block on pipe capacity and time out even without a proof error.
    #[must_use]
    pub fn run_lake_build(&self, project_dir: &Path) -> LakeResult {
        if !self.toolchain_available() {
            return LakeResult {
                exit_code: None,
                stdout: String::new(),
                stderr: format!(
                    "lake ({}) or lean ({}) not found on PATH",
                    self.config.lake_bin.display(),
                    self.config.lean_bin.display(),
                ),
                timed_out: false,
            };
        }

        let mut child = match Command::new(&self.config.lake_bin)
            .arg("build")
            .current_dir(project_dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                return LakeResult {
                    exit_code: None,
                    stdout: String::new(),
                    stderr: format!("failed to launch lake: {error}"),
                    timed_out: false,
                };
            }
        };

        match child.wait_timeout(self.config.timeout) {
            Ok(Some(exit_status)) => {
                let exit_code = exit_status.code();
                let stdout = drain_pipe(child.stdout.take());
                let stderr = drain_pipe(child.stderr.take());
                LakeResult { exit_code, stdout, stderr, timed_out: false }
            }
            Ok(None) => {
                ignore_result(child.kill());
                ignore_result(child.wait());
                LakeResult {
                    exit_code: None,
                    stdout: String::new(),
                    stderr: format!("lake build timed out after {}s", self.config.timeout.as_secs()),
                    timed_out: true,
                }
            }
            Err(error) => LakeResult {
                exit_code: None,
                stdout: String::new(),
                stderr: format!("failed to wait for lake: {error}"),
                timed_out: false,
            },
        }
    }

    /// Borrow the directory stored at construction; `verify` does not use it
    /// as its project root and `run_lake_build` takes a separate directory.
    #[must_use]
    pub fn project_dir(&self) -> &Path {
        &self.project_dir
    }

    /// Borrow the tool paths and build timeout without probing tool availability.
    #[must_use]
    pub fn config(&self) -> &LeanAspectCheckerConfig {
        &self.config
    }

    // ------------------------------------------------------------------
    // trust mechanism
    // ------------------------------------------------------------------

    /// Audit axiom usage by invoking `lean` with `#print axioms` for each
    /// candidate declaration extracted from `module_path`.
    ///
    /// Supply UTF-8 Lean source with a matching compiled module under its
    /// parent's `.lake/build/lib` or `.lake/build/lib/lean`. The file stem is
    /// used as the import name. Extraction recognizes simple unadorned,
    /// unqualified theorem/lemma/def/example/axiom lines, not full Lean syntax;
    /// namespace context and decorated declarations are not tracked. Generated
    /// projects use declarations that fit this heuristic. A source/compiled
    /// module mismatch is not checked here.
    ///
    /// A deterministic sibling `_axiom_audit_<module>.lean` wrapper is written
    /// and later removed best effort. Existing files at that path are not
    /// preserved, so callers must reserve it and avoid concurrent audits of
    /// the same module. `LEAN_PATH` prepends both build-library directories
    /// to the inherited value; the subprocess working directory is inherited.
    ///
    /// # Errors
    ///
    /// An unreadable source returns `unresolved_import: true`. No extracted
    /// declarations returns the default empty, allowed-looking audit without
    /// running Lean; that is not evidence of complete auditing. Wrapper write failures
    /// return unresolved; removal errors are ignored. Tool/parse errors are inferred from
    /// selected output text (see [`parse_axiom_output`]), not from process
    /// status; output completeness for every requested name is not verified.
    ///
    /// Effects: reads the source, overwrites/removes the sibling wrapper, and
    /// can spawn one `lean` subprocess. Unlike the build, the audit has no timeout.
    #[must_use]
    pub fn audit_axioms(&self, module_path: &Path) -> AxiomAudit {
        let Ok(source) = std::fs::read_to_string(module_path) else {
            // Fail-closed: an unreadable module means no audit evidence at
            // all — that must not classify as Allowed.
            return AxiomAudit { dependencies: Vec::new(), unresolved_import: true };
        };

        let decls = extract_declarations(&source);
        if decls.is_empty() {
            return AxiomAudit::default();
        }

        let module_name = module_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Module");

        let mut wrapper = format!("import «{module_name}»\n\n");
        for decl in &decls {
            writeln!(wrapper, "#print axioms {decl}").ok();
        }

        let parent = module_path.parent().unwrap_or(Path::new("."));
        let wrapper_path = parent.join(format!("_axiom_audit_{module_name}.lean"));
        if std::fs::write(&wrapper_path, &wrapper).is_err() {
            return AxiomAudit { dependencies: Vec::new(), unresolved_import: true };
        }

        // Resolve the wrapper against compiled package output, not just source in
        // the inherited working directory. Include both supported library layouts;
        // LEAN_PATH uses the platform's path-list separator.
        let path_list_sep = if cfg!(windows) { ";" } else { ":" };
        let build_lib = parent.join(".lake").join("build").join("lib");
        let lean_path = format!(
            "{lib}{sep}{lib_lean}",
            lib = build_lib.display(),
            lib_lean = build_lib.join("lean").display(),
            sep = path_list_sep
        );
        let lean_path = match std::env::var("LEAN_PATH") {
            Ok(existing) if !existing.is_empty() => format!("{lean_path}{path_list_sep}{existing}"),
            _ => lean_path,
        };

        let output = self.run_lean_command_with_lean_path(&wrapper_path, &lean_path);

        ignore_result(std::fs::remove_file(&wrapper_path));

        parse_axiom_output(&output)
    }

    /// Classify an [`AxiomAudit`] against the built-in allowlist.
    ///
    /// Allowed axioms: `propext`, `Classical.choice`, `Quot.sound` — the
    /// standard logical axioms of Lean's core library. Anything else (for
    /// example `sorryAx` behind a placeholder proof) rejects.
    ///
    /// Fail-closed: an unresolved wrapper import can never classify as
    /// `Allowed`. An empty dependency list with a clear flag does classify
    /// as allowed; callers must establish evidence completeness separately.
    /// This method performs no tool invocation or further validation.
    #[must_use]
    pub fn classify_axioms(audit: &AxiomAudit) -> AxiomVerdict {
        if audit.unresolved_import {
            return AxiomVerdict::UnresolvedImport;
        }

        let allowed: &[&str] = &["propext", "Classical.choice", "Quot.sound"];

        let disallowed: Vec<AxiomDependency> = audit
            .dependencies
            .iter()
            .filter(|dep| !allowed.contains(&dep.axiom_name.as_str()))
            .cloned()
            .collect();

        if disallowed.is_empty() {
            AxiomVerdict::Allowed
        } else {
            AxiomVerdict::Rejected { disallowed }
        }
    }

    /// Scan Lean source for `sorry` tokens.
    ///
    /// Returns [`SorryVerdict::Found`] with 1-based line numbers for every
    /// line containing the whole-word token `sorry` before its first `--`
    /// marker. Empty input yields `Clean`. Matching splits on non-alphanumeric
    /// characters other than underscore, so substrings in longer words do not
    /// count. The scan is not a Lean lexer: string literals and multiline
    /// block-comment state are not understood. It can flag inert text or miss
    /// text after a comment-like marker inside a string; the axiom audit is
    /// a separate check on compiled declarations.
    #[must_use]
    pub fn scan_for_sorry(source: &str) -> SorryVerdict {
        let line_numbers: Vec<usize> = source
            .lines()
            .enumerate()
            .filter(|(_, line)| contains_sorry_token(line))
            .map(|(i, _)| i + 1)
            .collect();

        if line_numbers.is_empty() {
            SorryVerdict::Clean
        } else {
            SorryVerdict::Found { line_numbers }
        }
    }

    // Both binaries are required: the build path runs `lake`, the audit
    // path runs `lean`. A bare name is assumed reachable on PATH (a spawn
    // failure is classified later by normalize_result); an explicit path must
    // point at an existing file.
    fn toolchain_available(&self) -> bool {
        is_bare_or_found(&self.config.lake_bin) && is_bare_or_found(&self.config.lean_bin)
    }

    /// Run `lean` with an explicit `LEAN_PATH` so wrapper imports resolve
    /// against the built module. No timeout is applied. Exit status is ignored,
    /// and stderr is discarded whenever stdout is nonempty, so the returned
    /// text alone cannot establish successful completion or a complete audit.
    fn run_lean_command_with_lean_path(&self, file_path: &Path, lean_path: &str) -> String {
        if !self.toolchain_available() {
            return format!("lean ({}) not found on PATH", self.config.lean_bin.display());
        }

        match std::process::Command::new(&self.config.lean_bin)
            .arg(file_path)
            .env("LEAN_PATH", lean_path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .output()
        {
            Ok(output) => {
                let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
                let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
                if stdout.is_empty() { stderr } else { stdout }
            }
            Err(error) => {
                format!("failed to launch lean: {error}")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HirAspectVerifier implementation
// ---------------------------------------------------------------------------

impl HirAspectVerifier for LeanAspectChecker {
    /// Check recognized records in one generated project, preserving their report order.
    /// No recognized records means no filesystem or process work. A shared build
    /// or trust-check outcome is copied to all checker-ready records, not localized
    /// to individual failing theorems. Skipped/not-proven records consume no result.
    // Pipeline: split the recognized records into checkable / refused /
    // gate-hole classes, generate one Lean project for the checkable set,
    // run `lake build`, then tighten a passing build with the trust checks
    // (`sorry` scan, axiom audit). Results are re-assembled in report order
    // so each recognized record gets exactly one verdict.
    fn verify(&self, report: &HirAspectReport) -> Vec<HirAspectCheckResult> {
        let recognized: Vec<&HirAspectRecord> = report
            .records()
            .iter()
            .filter(|r| r.record_kind == HirAspectRecordKind::Recognized)
            .collect();

        if recognized.is_empty() {
            return vec![];
        }

        // No-fall-through gate: registered kinds without a proof generator
        // never reach the placeholder-theorem path. They get a deterministic
        // Failed result naming the unproven kind instead of a fabricated
        // verdict. Gate-hole records are named findings: they short-circuit
        // before any toolchain path so a gate-admitted impure form is never
        // downgraded to an ignorable failed proof.
        let (refused, gate_holes) = classify_unproven_records(&recognized);

        let checkable: Vec<&HirAspectRecord> = recognized
            .iter()
            .copied()
            .filter(|r| has_proof_content(r) && !is_gate_hole_record(r))
            .collect();

        if checkable.is_empty() {
            return merge_results(&recognized, Vec::new(), refused, gate_holes);
        }

        // Batch theorems with one copy of each prelude; a batch failure is conservative
        // for every included record because tool output is not mapped back to theorem IDs.
        let lean_source = generate_lean_source(&checkable);
        let lakefile_toml = generate_lakefile_toml();

        // A fresh project keeps generated artifacts separate from caller-owned projects.
        let temp_dir = match make_temp_project_dir() {
            Ok(dir) => dir,
            Err(error) => {
                let err_result = lean_result(HirAspectCheckStatus::Error, HirAspectEvidence(error));
                return merge_results(
                    &recognized,
                    checkable.iter().map(|_| err_result.clone()).collect(),
                    refused,
                    gate_holes,
                );
            }
        };

        // Both files must exist before invoking Lake; a partial project is cleaned up
        // and represented as an error for each checker-ready record.
        let lean_path = temp_dir.join(format!("{LAKE_PROJECT_NAME}.lean"));
        if let Err(error) = std::fs::write(&lean_path, &lean_source) {
            let err_result = lean_result(
                HirAspectCheckStatus::Error,
                HirAspectEvidence(format!("failed to write Lean source: {error}")),
            );
            ignore_result(std::fs::remove_dir_all(&temp_dir));
            return merge_results(
                &recognized,
                checkable.iter().map(|_| err_result.clone()).collect(),
                refused,
                gate_holes,
            );
        }
        if let Err(error) = std::fs::write(temp_dir.join("lakefile.toml"), &lakefile_toml) {
            let err_result = lean_result(
                HirAspectCheckStatus::Error,
                HirAspectEvidence(format!("failed to write lakefile.toml: {error}")),
            );
            ignore_result(std::fs::remove_dir_all(&temp_dir));
            return merge_results(
                &recognized,
                checkable.iter().map(|_| err_result.clone()).collect(),
                refused,
                gate_holes,
            );
        }

        // Compilation is only the first acceptance gate; normalize_result deliberately
        // does not perform the source scan or transitive axiom audit.
        let lake = self.run_lake_build(&temp_dir);
        let build_result = normalize_result(lake);

        // If lake build did not succeed, all records share the failure.
        if build_result.status != HirAspectCheckStatus::Proven {
            ignore_result(std::fs::remove_dir_all(&temp_dir));
            return merge_results(
                &recognized,
                checkable.iter().map(|_| build_result.clone()).collect(),
                refused,
                gate_holes,
            );
        }

        // Trust checks: a passing build is not yet a proof. The generated
        // source must carry no `sorry`, and its axioms must all be
        // allowlisted.
        let sorry_verdict = LeanAspectChecker::scan_for_sorry(&lean_source);
        let axiom_audit = self.audit_axioms(&lean_path);
        let axiom_verdict = LeanAspectChecker::classify_axioms(&axiom_audit);
        let final_result = combined_verdict(build_result, &axiom_verdict, &sorry_verdict);

        // Cleanup failure must not replace the proof/checker outcome already obtained.
        ignore_result(std::fs::remove_dir_all(&temp_dir));

        merge_results(
            &recognized,
            checkable.iter().map(|_| final_result.clone()).collect(),
            refused,
            gate_holes,
        )
    }
}

/// Build the deterministic no-fall-through and gate-hole results for the
/// recognized records that never reach the checker path.
fn classify_unproven_records(
    recognized: &[&HirAspectRecord],
) -> (Vec<HirAspectCheckResult>, Vec<HirAspectCheckResult>) {
    let refused: Vec<HirAspectCheckResult> = recognized
        .iter()
        .filter(|r| !has_proof_content(r) && !is_gate_hole_record(r))
        .map(|r| {
            lean_result(
                HirAspectCheckStatus::Failed,
                HirAspectEvidence(format!(
                    "aspect kind `{}` is registered without proof content; refusing placeholder proof",
                    aspect_label(r)
                )),
            )
        })
        .collect();

    let gate_holes: Vec<HirAspectCheckResult> = recognized
        .iter()
        .filter_map(|r| match &r.detail {
            HirAspectDetail::GatePurityHole { issue } => Some(issue.label()),
            _ => None,
        })
        .map(|label| {
            lean_result(
                HirAspectCheckStatus::Failed,
                HirAspectEvidence(format!(
                    "gate hole (never downgraded): {label} — the AIR purity gate admitted a form whose Line-3 model translation carries an IO/monadic effect"
                )),
            )
        })
        .collect();

    (refused, gate_holes)
}

/// Re-assemble per-record results in the original report order: checkable
/// records take their checker result, gate-hole records take their named
/// finding, and refused kinds take their deterministic no-fall-through
/// result.
fn merge_results(
    records: &[&HirAspectRecord],
    checked: Vec<HirAspectCheckResult>,
    refused: Vec<HirAspectCheckResult>,
    gate_holes: Vec<HirAspectCheckResult>,
) -> Vec<HirAspectCheckResult> {
    let mut next_checked = checked.into_iter();
    let mut next_refused = refused.into_iter();
    let mut next_gate_holes = gate_holes.into_iter();
    records
        .iter()
        .map(|record| {
            if is_gate_hole_record(record) {
                next_gate_holes
                    .next()
                    .unwrap_or_else(|| missing_result("gate-hole"))
            } else if has_proof_content(record) {
                next_checked
                    .next()
                    .unwrap_or_else(|| missing_result("checked"))
            } else {
                next_refused
                    .next()
                    .unwrap_or_else(|| missing_result("refused"))
            }
        })
        .collect()
}

/// Fail-closed result for a record whose per-class result list ran short.
/// Every record owes exactly one result of its class, so this marks an
/// internal bookkeeping fault and is never reported as proven.
fn missing_result(class: &str) -> HirAspectCheckResult {
    lean_result(
        HirAspectCheckStatus::Failed,
        HirAspectEvidence(format!(
            "internal error: no {class} result was produced for this aspect record; refusing to report it as proven"
        )),
    )
}

/// Build a backend-neutral Lean result. Only the status and evidence vary
/// across call sites; the backend is always Lean and the counterexample is empty.
fn lean_result(status: HirAspectCheckStatus, evidence: HirAspectEvidence) -> HirAspectCheckResult {
    HirAspectCheckResult { status, evidence, counterexample: Vec::new(), backend: HirAspectBackendKind::Lean }
}

/// Lake project name used for generated temp projects; also the generated
/// module file name (`FaberGenerated.lean`) and the lib root named in the
/// lakefile.
const LAKE_PROJECT_NAME: &str = "FaberGenerated";

/// Generate a minimal `lakefile.toml` for the temp project.
///
/// Use the `[[lean_lib]]` table and an explicit root matching the generated
/// module. Naming that library in `defaultTargets` ensures `lake build`
/// checks the theorem source rather than succeeding with no selected module.
#[must_use]
fn generate_lakefile_toml() -> String {
    format!(
        "name = \"{LAKE_PROJECT_NAME}\"\n\
         defaultTargets = [\"{LAKE_PROJECT_NAME}Lib\"]\n\
         \n\
         [leanOptions]\n\
         \n\
         [[lean_lib]]\n\
         name = \"{LAKE_PROJECT_NAME}Lib\"\n\
         roots = [\"{LAKE_PROJECT_NAME}\"]\n"
    )
}

/// Generate a Lean source file from recognized aspect records.
///
/// Preludes are emitted only when some record needs them. Each record
/// becomes one theorem declaration named by `theorem_label`, with real
/// proof content for the AIR aspects (from their proof modules) and the
/// established placeholder theorem for `discerne omnia` — see the
/// `DiscerneOmnia` arm below for what that placeholder does and does not
/// prove. Records that carry no structural contract appear only as
/// comments; no proof is fabricated for them.
#[must_use]
fn generate_lean_source(records: &[&HirAspectRecord]) -> String {
    let mut out = String::new();
    out.push_str("/- Auto-generated by radix LeanAspectChecker. DO NOT EDIT.\n");
    out.push_str("   This file is replaceable — do not edit manually. -/\n\n");

    if records
        .iter()
        .any(|record| record.aspect == HirAspectKind::MaskNeutrality)
    {
        out.push_str(MASK_NEUTRALITY_PRELUDE);
        out.push('\n');
    }

    if records
        .iter()
        .any(|record| record.aspect == HirAspectKind::UnrollEquivalence)
    {
        out.push_str(UNROLL_PROOF_PRELUDE);
        out.push('\n');
    }

    if records
        .iter()
        .any(|record| matches!(record.detail, HirAspectDetail::GatePurity { .. }))
    {
        out.push_str(GATE_PURITY_PRELUDE);
        out.push('\n');
    }

    for (i, record) in records.iter().enumerate() {
        let label = theorem_label(record, i);
        match record.aspect {
            HirAspectKind::MaskNeutrality => {
                // The fallback is unreachable through the collector: the
                // mask recognizer always attaches the family detail. It
                // exists so a hand-built record cannot panic the generator.
                let family = match &record.detail {
                    HirAspectDetail::MaskNeutrality { family } => *family,
                    _ => MaskNeutralityFamily::Reduce,
                };
                out.push_str(&emit_mask_neutrality_theorem(&label, family));
                out.push('\n');
            }
            HirAspectKind::UnrollEquivalence => {
                // Same as above: the recognizer always attaches lanes; the
                // empty fallback only keeps hand-built records total.
                let lanes = match &record.detail {
                    HirAspectDetail::UnrollEquivalence { lanes, .. } => lanes.clone(),
                    _ => Vec::new(),
                };
                out.push_str(&emit_unroll_equivalence_theorem(&label, &lanes));
                out.push('\n');
            }
            HirAspectKind::GatePurity => match &record.detail {
                HirAspectDetail::GatePurity { term } => {
                    out.push_str(&emit_gate_purity_theorem(&label, term));
                    out.push('\n');
                }
                // A gate-hole record never reaches this generator through
                // `verify` (it short-circuits to its named finding), and no
                // fabricated theorem may stand in for it.
                HirAspectDetail::GatePurityHole { issue } => {
                    writeln!(out, "-- gate hole {label}: {} — no proof fabricated", issue.label()).ok();
                }
                _ => {
                    writeln!(out, "-- {label}: no structural contract; no proof fabricated").ok();
                }
            },
            HirAspectKind::DiscerneOmnia => {
                // The established discerne generator: a placeholder theorem
                // proving only `True`. A passing build therefore shows that
                // the project compiled, not that the arm set is exhaustive
                // — exhaustiveness was decided at recognition time. AIR
                // kinds are admitted only through their real generators
                // above; no kind may fall through to this placeholder as
                // if it were a proof of an AIR claim.
                write!(out, "theorem {label} : True := trivial\n\n").ok();
            }
        }
    }

    out
}

/// Build a deterministic theorem label from a record's node id and index.
///
/// Assumes at most one record per aspect/node pair, as produced by this
/// collector. The obligation ordinal is not encoded: caller-built duplicates
/// can collide. Records without a node use their checker-ready-list index;
/// the `record_` prefix keeps that fallback distinct from node-derived names.
fn theorem_label(record: &HirAspectRecord, index: usize) -> String {
    match record.node_id {
        Some(node_id) => format!("aspect_{}_{}", aspect_label(record), node_id.0),
        None => format!("aspect_{}_record_{index}", aspect_label(record)),
    }
}

/// Short stable label for the aspect kind, shared by theorem names and
/// evidence text.
fn aspect_label(record: &HirAspectRecord) -> &'static str {
    match record.aspect {
        HirAspectKind::DiscerneOmnia => "discerne_omnia",
        HirAspectKind::UnrollEquivalence => "unroll_equivalence",
        HirAspectKind::MaskNeutrality => "mask_neutrality",
        HirAspectKind::GatePurity => "gate_purity",
    }
}

/// Whether a checker-ready proof generator is registered for the kind.
///
/// Only kinds with a registered generator may reach `generate_lean_source`,
/// so no kind falls through to the `True := trivial` placeholder as if it
/// were a proven obligation unless that placeholder *is* its generator.
/// `GatePurity` is admitted only with its structural term — bare registration
/// cannot become a proof. The other three kinds are admitted
/// unconditionally: their recognizers always attach the detail their
/// generators need (and the generator fallbacks keep hand-built records
/// total).
fn has_proof_content(record: &HirAspectRecord) -> bool {
    match record.aspect {
        HirAspectKind::DiscerneOmnia | HirAspectKind::MaskNeutrality | HirAspectKind::UnrollEquivalence => true,
        // GatePurity is real only with the recognized structural term; bare
        // registration cannot become a proof.
        HirAspectKind::GatePurity => matches!(record.detail, HirAspectDetail::GatePurity { .. }),
    }
}

/// Whether the record is a named gate-hole finding (see
/// `HirAspectDetail::GatePurityHole`).
fn is_gate_hole_record(record: &HirAspectRecord) -> bool {
    matches!(record.detail, HirAspectDetail::GatePurityHole { .. })
}

/// Create a unique temporary project directory under the system temp root.
///
/// Uses the process ID plus a monotonic in-process counter. `create_dir`
/// refuses an existing path, including stale output from a reused process ID;
/// there is no collision retry. Filesystem errors return human-readable text
/// because the caller turns it directly into an `Error` check result.
fn make_temp_project_dir() -> Result<std::path::PathBuf, String> {
    let base = std::env::temp_dir().join("radix-lean-checker");
    std::fs::create_dir_all(&base).map_err(|e| format!("failed to create temp base: {e}"))?;

    // Relaxed ordering suffices: only distinct counter values matter, not ordering
    // of project writes across threads. Existing directories are never adopted.
    let suffix = format!(
        "{}-{}",
        std::process::id(),
        NEXT_TEMP_INDEX.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    let dir = base.join(suffix);
    std::fs::create_dir(&dir).map_err(|e| format!("failed to create temp dir: {e}"))?;
    Ok(dir)
}

/// Monotonic counter for temp directory uniqueness within one process.
static NEXT_TEMP_INDEX: AtomicU64 = AtomicU64::new(0);

/// Map raw [`LakeResult`] into a backend-neutral [`HirAspectCheckResult`].
///
/// Classification rules:
///
/// | Condition | Status |
/// |---|---|
/// | `timed_out` | `Timeout` |
/// | `exit_code == Some(0)` | `Proven` |
/// | `exit_code == Some(nonzero)` | `Failed` |
/// | `exit_code == None` + toolchain-not-found evidence | `ToolchainMissing` |
/// | `exit_code == None` (other) | `Error` |
///
/// Timeout takes precedence even if an exit code was supplied. Evidence is
/// stdout for zero exit, stderr for timeout/nonzero exit, and stdout followed
/// by stderr with no separator when no exit code exists. Missing-tool detection
/// searches that combined text, so unfamiliar launcher messages may classify
/// as `Error` rather than `ToolchainMissing`; both remain undecided.
///
/// Always returns backend `Lean` and an empty counterexample. `Proven` here
/// means only zero build exit: callers must still apply source/axiom trust
/// checks through [`combined_verdict`]. No processes or I/O occur here.
#[must_use]
pub fn normalize_result(lake_output: LakeResult) -> HirAspectCheckResult {
    if lake_output.timed_out {
        return lean_result(HirAspectCheckStatus::Timeout, HirAspectEvidence(lake_output.stderr));
    }

    let Some(exit_code) = lake_output.exit_code else {
        // Process did not produce an exit code — launch or toolchain failure.
        let combined = [lake_output.stdout.as_str(), lake_output.stderr.as_str()].concat();
        if is_toolchain_missing_evidence(&combined) {
            return lean_result(HirAspectCheckStatus::ToolchainMissing, HirAspectEvidence(combined));
        }
        return lean_result(HirAspectCheckStatus::Error, HirAspectEvidence(combined));
    };

    match exit_code {
        0 => lean_result(HirAspectCheckStatus::Proven, HirAspectEvidence(lake_output.stdout)),
        _ => {
            // Non-zero exit — syntax error, type error, etc. The trust
            // checks below never run for a failed build; they only tighten
            // a passing one.
            lean_result(HirAspectCheckStatus::Failed, HirAspectEvidence(lake_output.stderr))
        }
    }
}

// ---------------------------------------------------------------------------
// combined verdict
// ---------------------------------------------------------------------------

/// Combine the lake build result, axiom verdict, and sorry verdict into a
/// single final [`HirAspectCheckResult`].
///
/// A theorem is `Proven` only when all of these hold:
/// 1. Lake build succeeded (already `Proven` in `lake_result`).
/// 2. No `sorry` tokens detected (`Clean`).
/// 3. Every axiom dependency is in the allowlist (`Allowed`).
///
/// If the lake build itself did not produce `Proven` the original result is
/// returned unchanged — the trust checks only tighten a passing build, so
/// their evidence never replaces the build's own failure reason. For a passing
/// build, rejection priority is `sorry`, unresolved audit, then disallowed
/// axioms. A rejection creates Lean evidence with an empty counterexample;
/// all-clean inputs preserve the original result, including its evidence.
/// Verdicts are accepted as supplied: this function does not run the checks
/// or verify that they describe the same generated source as the build.
#[must_use]
pub fn combined_verdict(
    lake_result: HirAspectCheckResult,
    axiom_verdict: &AxiomVerdict,
    sorry_verdict: &SorryVerdict,
) -> HirAspectCheckResult {
    if lake_result.status != HirAspectCheckStatus::Proven {
        return lake_result;
    }

    if let SorryVerdict::Found { line_numbers } = sorry_verdict {
        return lean_result(
            HirAspectCheckStatus::Failed,
            HirAspectEvidence(format!("sorry detected at lines: {line_numbers:?}")),
        );
    }

    if matches!(axiom_verdict, AxiomVerdict::UnresolvedImport) {
        return lean_result(
            HirAspectCheckStatus::Failed,
            HirAspectEvidence(
                "axiom audit unresolved: the #print-axioms wrapper import did not resolve; axioms are unverified"
                    .into(),
            ),
        );
    }

    if let AxiomVerdict::Rejected { disallowed } = axiom_verdict {
        let names: Vec<&str> = disallowed.iter().map(|d| d.axiom_name.as_str()).collect();
        return lean_result(
            HirAspectCheckStatus::Failed,
            HirAspectEvidence(format!("disallowed axioms: {names:?}")),
        );
    }

    lake_result
}

// ---------------------------------------------------------------------------
// axiom output parsing
// ---------------------------------------------------------------------------

/// Parse `#print axioms` output into an [`AxiomAudit`].
///
/// Handles the Lean 4 format:
///
/// ```text
/// 'declName' depends on axioms: [propext, Classical.choice]
/// 'otherDecl' does not depend on any axioms
/// ```
///
/// Preserves dependency order and duplicates. Explicit error substrings set
/// `unresolved_import` even alongside dependencies; empty or unquoted output
/// also sets it. Currently any trimmed line beginning with a quoted name
/// counts as resolution evidence, regardless of the suffix; only the exact
/// ` depends on axioms: [` suffix contributes dependencies. The expected
/// declaration set, complete closing brackets, and subprocess exit status
/// are not checked. Thus a clear flag is not a complete-audit guarantee.
#[must_use]
pub fn parse_axiom_output(output: &str) -> AxiomAudit {
    let mut dependencies = Vec::new();
    // Require some quoted declaration evidence so silent import failures cannot
    // look like clean audits. This is a coarse resolution heuristic, not a check
    // that every requested declaration produced a valid audit line.
    let mut resolved_decl_line = false;
    let unresolved_import = is_unresolved_import_evidence(output);

    for line in output.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix('\'') else {
            continue;
        };

        let Some((decl, suffix)) = rest.split_once('\'') else {
            continue;
        };
        resolved_decl_line = true;

        if let Some(axiom_part) = suffix.strip_prefix(" depends on axioms: [") {
            let axiom_part = axiom_part.trim_end_matches(']');
            for axiom in axiom_part.split(',') {
                let axiom = axiom.trim();
                if !axiom.is_empty() {
                    dependencies.push(AxiomDependency { axiom_name: axiom.to_string(), declaration: decl.to_string() });
                }
            }
        }
        // "does not depend on any axioms" → nothing to record
    }

    AxiomAudit { dependencies, unresolved_import: unresolved_import || !resolved_decl_line }
}

/// Whether `#print axioms` output carries explicit error evidence (unresolved
/// wrapper import, unknown identifier, missing toolchain) instead of parsed
/// axiom lines. Substring heuristic over lowercased output.
fn is_unresolved_import_evidence(output: &str) -> bool {
    let haystack = output.to_lowercase();
    haystack.contains("unknown import")
        || haystack.contains("unknown identifier")
        || haystack.contains("no such file")
        || haystack.contains("not found")
        || haystack.contains("error:")
}

/// Extract candidate Lean declaration names from source text.
///
/// Simple line-based heuristic: recognises `theorem`, `lemma`, `def`,
/// `example`, and `axiom` prefixes. Decorated declarations (attributes,
/// modifiers) and qualified names are missed; namespace and multiline-comment
/// state are not tracked. Missing a declaration shrinks the audit, and finding
/// no declarations makes `audit_axioms` return a default empty audit. Generated
/// theorem declarations are kept unadorned and unqualified to fit this scanner.
fn extract_declarations(source: &str) -> Vec<String> {
    let prefixes: &[&str] = &["theorem ", "lemma ", "def ", "example ", "axiom "];
    let mut names = Vec::new();

    for line in source.lines() {
        let trimmed = line.trim();
        for prefix in prefixes {
            if let Some(rest) = trimmed.strip_prefix(prefix)
                && let Some(name) = rest.split_whitespace().next()
            {
                let name = name
                    .trim_end_matches(':')
                    .trim_end_matches('(')
                    .trim_end_matches(')');
                if !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_alphanumeric() || c == '_' || c == '\'')
                {
                    names.push(name.to_string());
                }
            }
        }
    }

    names
}

/// Check whether a single source line contains a `sorry` token.
///
/// Strips inline comments (both `--` and `/--`) before scanning so that
/// commented-out `sorry` tokens are not flagged. Anything else — a `sorry`
/// inside a string literal or a multi-line block comment — can still be
/// flagged. Conversely, a `--` inside a string truncates the scan too early;
/// this helper tracks no lexical state across or within source lines.
fn contains_sorry_token(line: &str) -> bool {
    // Strip `--` line-comments.
    let without_comments = match line.find("--") {
        Some(pos) => &line[..pos],
        None => line,
    };
    // Strip block-comment-start `/--`.
    let without_comments = match without_comments.find("/--") {
        Some(pos) => &without_comments[..pos],
        None => without_comments,
    };

    // Match `sorry` as a whole word.
    without_comments
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|word| word == "sorry")
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Preflight explicit tool paths without probing executability or searching PATH.
/// Single-component names are deferred to subprocess launch for resolution.
fn is_bare_or_found(path: &Path) -> bool {
    // A bare single-component name is assumed reachable on PATH (a spawn
    // failure is classified later); anything longer must
    // name an existing file.
    if path.components().count() == 1 {
        // Bare command — assume it is reachable on PATH.
        true
    } else {
        path.is_file()
    }
}

// Substring heuristic over lowercased output: distinguishes "tool not
// installed" from other launch failures for the ToolchainMissing status.
fn is_toolchain_missing_evidence(output: &str) -> bool {
    let haystack = output.to_lowercase();
    haystack.contains("not found") || haystack.contains("no such file") || haystack.contains("cannot find")
}

// Capture remaining text after the direct child exits. Descendants can keep
// the pipe open, and no timeout applies to this read. Errors are ignored;
// any prefix already read is retained without changing the checker status.
fn drain_pipe<R: Read>(pipe: Option<R>) -> String {
    let mut output = String::new();
    if let Some(mut reader) = pipe {
        ignore_result(reader.read_to_string(&mut output));
    }
    output
}
