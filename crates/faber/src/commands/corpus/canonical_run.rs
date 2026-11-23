//! Opt-in execution of the exact formatted member that passed canonical linting.
//!
//! Clippy's artifacts are metadata, not executable evidence. Build only an explicitly running
//! member, require its bin artifact from this invocation, and reuse the Rust lane's bounded
//! execution/golden judge. Ordinary canonical cases retain their lint-only behavior.

#[cfg(test)]
#[path = "canonical_run_test.rs"]
mod test;

use super::{Job, ms, row, run_bounded};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

/// Build one lint-clean member before running it; never trust a binary left by an older run.
/// Build failures/timeouts are reported separately from runtime failures and mismatched goldens.
pub(super) fn execute(job: &Job<'_>, workspace: &Path) -> Value {
    let argv = vec![
        "cargo".to_owned(),
        "build".to_owned(),
        "--package".to_owned(),
        job.name.clone(),
        "--bin".to_owned(),
        job.name.clone(),
        "--jobs".to_owned(),
        "1".to_owned(),
        "--message-format=json".to_owned(),
        "--manifest-path".to_owned(),
        workspace.join("Cargo.toml").display().to_string(),
        "--target-dir".to_owned(),
        workspace.join("target").display().to_string(),
    ];
    let building = Instant::now();
    let built = run_bounded(
        Command::new("cargo")
            .args(&argv[1..])
            .current_dir(workspace),
        Stdio::null(),
        job.case.setup_timeout(),
    );
    let build_ms = ms(building);
    let (binary, exit, reason) = match built {
        Err(error) => (None, None, Some(error.describe("canonical Cargo build"))),
        Ok(output) if !output.status.success() => (
            None,
            output.status.code(),
            Some(format!(
                "canonical Cargo build failed: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )),
        ),
        Ok(output) => {
            let binary = executable(&output.stdout, &job.name, workspace);
            let reason = binary
                .is_none()
                .then(|| "Cargo produced no current executable for this case".to_owned());
            (binary, output.status.code(), reason)
        }
    };
    let mut value = if let Some(binary) = binary {
        run_member(job, &binary)
    } else {
        row(
            job.case,
            "fail",
            "build",
            reason,
            Some(&argv),
            exit,
            job.emit_ms,
            job.format_ms,
            job.started,
        )
    };
    value["build"] = json!({"command":{"argv":argv,"cwd":workspace},"exit":exit});
    value["timing_ms"]["build"] = json!(build_ms);
    value
}

/// Accept only the requested bin's current Cargo artifact at the explicit local debug path.
/// A surviving executable, a Clippy metadata artifact, or another member's artifact is not proof.
fn executable(messages: &[u8], name: &str, workspace: &Path) -> Option<PathBuf> {
    let expected = workspace
        .join("target/debug")
        .join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    String::from_utf8_lossy(messages)
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact"
                && message["target"]["name"] == name
                && message["target"]["kind"]
                    .as_array()
                    .is_some_and(|kinds| kinds.iter().any(|kind| kind == "bin"))
        })
        .filter_map(|message| message["executable"].as_str().map(PathBuf::from))
        .find(|path| path == &expected && path.is_file())
}

/// Run without rewriting the formatted source, comparing all supplied runtime oracles.
fn run_member(job: &Job<'_>, binary: &Path) -> Value {
    let (status, reason, refusal, exit, run_ms, compare_ms) =
        super::super::rust::run_binary(job.case, binary);
    let mut argv = vec![binary.display().to_string()];
    argv.extend(job.case.args.iter().cloned());
    let mut value = row(
        job.case,
        status,
        "run",
        reason,
        Some(&argv),
        exit,
        job.emit_ms,
        job.format_ms,
        job.started,
    );
    super::super::stamp_refusal(&mut value, refusal);
    value["timing_ms"]["run"] = json!(run_ms);
    value["timing_ms"]["compare"] = json!(compare_ms);
    value
}
