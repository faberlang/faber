//! Corpus regressions for exact-range integer overflow traps on the clif-JIT target.
//!
//! The five overflow cases must end in an integer-overflow trap; the final
//! boundary case must complete. The installed production runtime ends the
//! process on a trap, so each case runs in a child of this test binary.

/// Overflow cases followed by one in-range boundary case.
const CASES: &[&str] = &[
    "corpus/behavior/numerus-faults/runner-shifts-numerus-by-exact-width-past-range/main.fab",
    "corpus/behavior/numerus-faults/runner-traps-numerus-shift-beyond-exact-range-instead-of-masking/main.fab",
    "corpus/behavior/unsigned-integer/upper-half-left-shift-traps-past-the-range/main.fab",
    "corpus/behavior/saturating-word/a-saturating-u64-chain-past-two-to-the-64-overflows/main.fab",
    "corpus/behavior/lista/runner-sums-modular-word-u64-lista-exact-total-traps/main.fab",
    "corpus/behavior/numerus-faults/exact-integer-boundaries-remain-in-range/main.fab",
];

/// The `+++ faber` body of a case, with any later section cut off.
fn case_source(case: &str) -> String {
    let path = format!("{}/../../{case}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{case} unreadable"));
    let (prefix, body) = text
        .split_once("+++ faber\n")
        .unwrap_or_else(|| panic!("{case} has no faber section"));
    let body = body.split_once("\n+++ ").map_or(body, |(body, _)| body);
    format!("{prefix}+++ faber\n{body}")
}

#[test]
fn exact_range_overflow_corpus_cases_trap_on_clif_jit() {
    const CHILD_CASE: &str = "FABER_OVERFLOW_TRAP_CASE";
    if let Ok(index) = std::env::var(CHILD_CASE) {
        let case = CASES[index.parse::<usize>().expect("a case index")];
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
            "trap-case.fab",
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
        if index.parse::<usize>().expect("a case index") == CASES.len() - 1 {
            assert_eq!(status, Some(0), "{case} should complete");
            return;
        }
        panic!("{case} returned {status:?} instead of trapping");
    }
    for (index, case) in CASES.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["exact_range_overflow_corpus_cases_trap_on_clif_jit", "--nocapture"])
            .env(CHILD_CASE, index.to_string())
            .output()
            .expect("spawn the trap-case child");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if index == CASES.len() - 1 {
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{case}: {stderr}");
            assert!(
                stdout
                    .contains("9223372036854775808\n18446744073709551615\n18446744073709551613\n36893488147419103230"),
                "{case}: {stdout}"
            );
            continue;
        }
        assert!(
            !output.status.success(),
            "{case} exited 0: it must trap on integer overflow; stderr: {stderr}"
        );
        assert!(
            stderr.contains("integer overflow"),
            "{case} stderr lacks the integer-overflow trap line: {stderr}"
        );
    }
}
