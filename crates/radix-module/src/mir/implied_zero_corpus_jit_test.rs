//! The implied-zero ruling's `corpus/behavior` cases on the clif-JIT target.
//!
//! Every case under `corpus/behavior/implied-range` and
//! `corpus/behavior/range-head-zero-bounds` runs here through the production
//! `faber run` route the corpus runner spawns, so the goldens those suites
//! carry are proven from source rather than typed: ascending implied-zero
//! loops and reductions (zero and negative bounds, nested, lockstep, Latin),
//! the explicit two-bound descending controls, the unconditional positive-step
//! traps, and the lockstep and effectful-body refusals. A trap or a refusal
//! ends the child process, so each case runs in a child of this test binary.
//! The `haskell`, `fortran`, `pascal`, `odin` and `cobol` targets are external
//! `faber-emit-*` plugins with no in-tree emitter; the clif-JIT run here is the
//! in-tree execution proof of the same analyzed ranges those plugins read.

use std::path::{Path, PathBuf};

/// Environment variable naming the case a child process runs.
const CHILD_CASE: &str = "FABER_IMPLIED_ZERO_JIT_CASE";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../")
}

/// Every `main.fab` under `dir`, to a depth of two, in path order.
fn cases_under(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() && depth > 0 {
            cases_under(&path, depth - 1, out);
        } else if path.is_file() && path.file_name().is_some_and(|name| name == "main.fab") {
            out.push(path);
        }
    }
}

fn corpus_cases() -> Vec<PathBuf> {
    let mut cases = Vec::new();
    for suite in [
        "corpus/behavior/implied-range",
        "corpus/behavior/range-head-zero-bounds",
    ] {
        cases_under(&workspace_root().join(suite), 1, &mut cases);
    }
    cases
}

fn case_text(case: &Path) -> String {
    std::fs::read_to_string(case).unwrap_or_else(|error| panic!("{}: {error}", case.display()))
}

/// The `+++ <section>` body of a case file, without the section's own header.
fn section<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let (_, rest) = text.split_once(&format!("+++ {name}\n"))?;
    Some(rest.split_once("\n+++ ").map_or(rest, |(body, _)| body))
}

/// The `+++ text stdout` golden, without its surrounding blank lines.
fn golden_stdout(text: &str) -> String {
    section(text, "text stdout")
        .unwrap_or_default()
        .trim()
        .to_owned()
}

/// Program output alone: the libtest harness adds its own progress lines.
fn program_stdout(raw: &str) -> String {
    raw.lines()
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("running ")
                && !line.starts_with("test ")
                && !line.starts_with("test result:")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Quoted strings listed in a `key = [...]` or `key = "..."` header entry.
fn quoted_values(header: &str, key: &str) -> Vec<String> {
    let mut values = Vec::new();
    for line in header.lines().map(str::trim) {
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        if name.trim() != key {
            continue;
        }
        let value = value.split('#').next().unwrap_or_default().trim();
        if let Some(list) = value.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
            values.extend(
                list.split(',')
                    .map(str::trim)
                    .filter_map(|item| {
                        item.strip_prefix('"')
                            .and_then(|item| item.strip_suffix('"'))
                    })
                    .map(str::to_owned),
            );
        } else {
            values.push(value.trim_matches('"').to_owned());
        }
    }
    values
}

/// Whether a header entry is `key = true`.
fn flag(header: &str, key: &str) -> bool {
    header.lines().map(str::trim).any(|line| {
        line.strip_prefix(key)
            .is_some_and(|rest| rest.trim() == "= true")
    })
}

#[test]
fn implied_zero_corpus_cases_run_on_clif_jit() {
    if let Ok(relative) = std::env::var(CHILD_CASE) {
        let input = workspace_root().join(&relative);
        // The production `faber run` route: the session, reader pack and library
        // imports of the case file resolve exactly as the corpus runner's child does.
        use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(crate::Target::MirClif, &input, None, None)
            .unwrap_or_else(|diagnostic| panic!("{relative} config: {diagnostic:?}"));
        package::cmd_run_clif_jit(
            &input,
            None,
            None,
            kernel,
            Some((kernel.apply(config, Some(&input)), pack)),
            DeviceChoice::Cpu.selection(),
            CpuDeviceShape::default(),
            false,
            HostRunRouting::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("{relative} returned without executing");
    }

    let cases = corpus_cases();
    assert!(cases.len() > 40, "implied-zero corpus cases discovered: {}", cases.len());
    let mut declined: Vec<String> = Vec::new();
    for case in &cases {
        let relative = case
            .strip_prefix(workspace_root())
            .unwrap_or(case)
            .to_string_lossy()
            .replace('\\', "/");
        let text = case_text(case);
        let header = section(&text, "toml").unwrap_or_default().to_owned();
        let golden = golden_stdout(&text);
        let reject_tokens = quoted_values(&header, "diagnostics");
        let stderr_fragments = quoted_values(&header, "stderr_contains");
        let exit_code = quoted_values(&header, "exit")
            .first()
            .and_then(|exit| exit.parse::<i32>().ok());
        let exit_nonzero = exit_code.is_some_and(|code| code != 0)
            || flag(&header, "exit_nonzero")
            || flag(&header, "check_only")
            || !reject_tokens.is_empty();

        let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["implied_zero_corpus_cases_run_on_clif_jit", "--nocapture"])
            .env(CHILD_CASE, &relative)
            .output()
            .unwrap_or_else(|error| panic!("{relative}: spawn the case child: {error}"));
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        // A shape the clif target declines is blocked for this target, as the
        // corpus runner reports it rather than passing it. The blocked cases are
        // pinned below: a new decline is not silently skipped.
        if !output.status.success() && stderr.contains("clif target declines") {
            declined.push(relative.clone());
            continue;
        }
        assert_eq!(program_stdout(&stdout), golden, "{relative}: stdout; stderr={stderr:?}");
        let haystack = format!("{stdout}{stderr}");
        if let Some(code) = exit_code {
            assert_eq!(output.status.code(), Some(code), "{relative}: exit status; stderr={stderr:?}");
        } else if exit_nonzero {
            assert!(!output.status.success(), "{relative} exited successfully");
        } else {
            assert!(
                output.status.success(),
                "{relative}: status {:?}; stderr={stderr:?}",
                output.status.code()
            );
        }
        for token in reject_tokens.iter().chain(stderr_fragments.iter()) {
            assert!(
                haystack.contains(token.as_str()),
                "{relative} output lacks {token:?}: {haystack:?}"
            );
        }
    }
    // The u64-max stride literal is beyond the clif target's i64 constant range.
    assert_eq!(
        declined,
        ["corpus/behavior/implied-range/large-positive-step/main.fab"],
        "cases the clif-JIT target declines"
    );
}
