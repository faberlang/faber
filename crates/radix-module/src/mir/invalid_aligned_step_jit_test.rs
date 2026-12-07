//! Console-linked JIT regressions for statically invalid aligned range steps.

#[test]
fn invalid_static_aligned_step_runs_with_console_package() {
    const CHILD: &str = "FABER_ALIGNED_STEP_CHILD";
    const CASES: &[&str] = &[
        "corpus/reference/concept/range-head-sugar-en/invalid-static-aligned-step.fab",
        "corpus/behavior/lockstep/static-zero-step-nested/main.fab",
        "corpus/reference/concept/range-head-sugar-en/invalid-later-dynamic-step.fab",
    ];
    if let Ok(index) = std::env::var(CHILD) {
        let dir = tempfile::tempdir().unwrap();
        let entry = dir.path().join("main.fab");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(CASES[index.parse::<usize>().unwrap()]);
        let case = std::fs::read_to_string(path).unwrap();
        let body = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .unwrap()
            .0;
        std::fs::write(&entry, body).unwrap();
        let analysis =
            faber_cli::package::config_with_locale(crate::codegen::Target::HirTypeScript, &entry, Some("en"), None)
                .unwrap();
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(analysis),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT command returned");
    }
    for (index, case) in CASES.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::invalid_aligned_step_jit_test::invalid_static_aligned_step_runs_with_console_package",
                "--nocapture",
                "--quiet",
            ])
            .env(CHILD, index.to_string())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(70), "{case}: {stdout} {stderr}");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(case);
        let fixture = std::fs::read_to_string(path).unwrap();
        let expected = fixture.split_once("+++ text stdout\n").unwrap().1;
        assert_eq!(stdout.split_once("running 1 test\n").unwrap().1, expected, "{case}");
        assert!(stderr.contains("range step must be positive"), "{case}: {stderr}");
    }
}
