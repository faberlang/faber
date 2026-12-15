//! Corpus regressions for aligned range lockstep axes on the clif-JIT target.
//!
//! The equal-length examples complete with their golden stdout; their
//! unequal companions trap at entry with the equal-length diagnostic after
//! printing the bound and stride evaluations. The installed production
//! runtime ends the process on a trap, so each case runs in a child of this
//! test binary, through the production `faber run` route the corpus runner
//! spawns, so reader-pack and `norma:console` import resolution match it.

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
        // The production `faber run` route: the session, reader pack and library
        // imports of the case file resolve exactly as the corpus runner's child does.
        use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};
        let input = std::path::PathBuf::from(format!("{}/../../{case}", env!("CARGO_MANIFEST_DIR")));
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(crate::Target::MirClif, &input, None, None)
            .unwrap_or_else(|diagnostic| panic!("{case} config: {diagnostic:?}"));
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
        panic!("{case} returned without executing");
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
