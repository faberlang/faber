//! Corpus regressions for aligned range lockstep axes on the clif-JIT target.
//!
//! The equal-length examples complete with their golden stdout; their
//! unequal companions trap at entry with the equal-length diagnostic after
//! printing the bound and stride evaluations. The installed production
//! runtime ends the process on a trap, so each case runs in a child of this
//! test binary.

/// Case path under the workspace root, then the expected trap diagnostic, if any.
const CASES: &[(&str, Option<&str>)] = &[
    ("corpus/reference/concept/range-head-sugar-en/lockstep-entry-scope.fab", None),
    ("corpus/reference/concept/range-head-sugar-la/lockstep-entry-scope.fab", None),
    ("corpus/behavior/lockstep/dynamic-range-wide-bound-narrows/main.fab", None),
    (
        "corpus/behavior/lockstep/dynamic-range-wide-bound-mismatch/main.fab",
        Some("iteration sources must have equal length"),
    ),
    (
        "corpus/behavior/lockstep/entry-scope-empty-mismatch/main.fab",
        Some("iteration sources must have equal length"),
    ),
    (
        "corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab",
        Some("integer overflow"),
    ),
    (
        "corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab",
        Some("integer overflow"),
    ),
    (
        "corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab",
        Some("integer overflow"),
    ),
];

fn fixture(case: &str) -> &'static str {
    let path = format!("{}/../../{case}", env!("CARGO_MANIFEST_DIR"));
    Box::leak(
        std::fs::read_to_string(path)
            .unwrap_or_else(|_| panic!("{case} unreadable"))
            .into_boxed_str(),
    )
}

/// The case through its `+++ faber` section, with any later section cut off.
fn case_source(case: &str) -> String {
    let (prefix, body) = fixture(case)
        .split_once("+++ faber\n")
        .unwrap_or_else(|| panic!("{case} has no faber section"));
    let body = body.split_once("\n+++ ").map_or(body, |(body, _)| body);
    format!("{prefix}+++ faber\n{body}")
}

/// The `+++ text stdout` golden, without its surrounding blank lines.
fn golden_stdout(case: &str) -> String {
    let (_, rest) = fixture(case)
        .split_once("+++ text stdout\n")
        .expect("a stdout golden");
    let rest = rest.split_once("\n+++ ").map_or(rest, |(rest, _)| rest);
    rest.trim().to_owned()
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

#[test]
fn range_lockstep_corpus_cases_run_on_clif_jit() {
    const CHILD_CASE: &str = "FABER_RANGE_LOCKSTEP_CASE";
    if let Ok(index) = std::env::var(CHILD_CASE) {
        let (case, _) = CASES[index.parse::<usize>().expect("a case index")];
        faber_cli::package::register_clif_runtime();
        let session = crate::driver::Session::new(
            crate::driver::Config::default()
                .with_target(crate::codegen::Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(
                    crate::installed_clif_runtime()
                        .expect("the installed clif runtime")
                        .clone(),
                )),
        );
        let result = crate::driver::compile(
            &session,
            "lockstep.fab",
            &case_source(case),
            crate::driver::ModuleCompileRequest::default(),
        );
        assert!(result.success(), "{case} compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("{case} produced no JIT image");
        };
        let mut status = None;
        // SAFETY: the registered production host supplies the live root arena to this image.
        unsafe {
            (crate::installed_clif_host_ops()
                .expect("host ops")
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0), "{case} should complete");
        return;
    }
    for (index, (case, trap)) in CASES.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["range_lockstep_corpus_cases_run_on_clif_jit", "--nocapture"])
            .env(CHILD_CASE, index.to_string())
            .output()
            .expect("spawn the lockstep-case child");
        let stdout = program_stdout(&String::from_utf8_lossy(&output.stdout));
        assert_eq!(stdout, golden_stdout(case), "{case}: stdout");
        if let Some(diagnostic) = trap {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{case} exited successfully");
            if *diagnostic == "iteration sources must have equal length" {
                assert_eq!(output.status.code(), Some(70), "{case}: unexpected exit status");
            }
            assert!(stderr.contains(diagnostic), "{case} stderr lacks {diagnostic:?}: {stderr}");
        } else {
            assert!(output.status.success(), "{case}: {}", String::from_utf8_lossy(&output.stderr));
        }
    }
}
