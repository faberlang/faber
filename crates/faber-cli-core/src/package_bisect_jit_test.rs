//! Exercise bisect through the real host JIT and runtime with observable output.

use super::*;

// This module ships in the public tree, where `corpus/behavior` is private, so the
// cases it runs are the crate-local copies under `tests/fixtures/list-bisect-jit/`.
#[test]
fn list_bisect_executes_both_bounds_on_clif() {
    const CHILD: &str = "FABER_BISECT_JIT_CHILD";
    let cases = [
        (
            "en",
            include_str!("../../faber/tests/fixtures/list-bisect-jit/default-en/main.fab"),
            "1\n0\n4\n0\n",
        ),
        (
            "en",
            include_str!("../../faber/tests/fixtures/list-bisect-jit/position-en/main.fab"),
            "1\n3\n0\n4\n0\n4\n1\nnone\n1\n0\n0\n",
        ),
        (
            "en",
            include_str!("../../faber/tests/fixtures/list-bisect-jit/float-order-en/main.fab"),
            "1\n2\n2\n3\n4\n5\n1\n3\n",
        ),
        (
            "la",
            include_str!("../../faber/tests/fixtures/list-bisect-jit/position-la/main.fab"),
            "1\n3\n0\n4\n1\nnihil\n1\n0\n0\n",
        ),
    ];
    if let Ok(index) = std::env::var(CHILD) {
        let (locale, case, _) = cases[index.parse::<usize>().expect("case index")];
        let source = case
            .split_once("+++ faber\n")
            .and_then(|(_, body)| body.split_once("\n+++ "))
            .map(|(body, _)| body)
            .expect("Faber case body");
        let dir = tempfile::tempdir().expect("temp dir");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, source).expect("write case");
        let analysis = config_with_locale(
            radix::module::codegen::Target::HirTypeScript,
            &entry,
            Some(locale),
            None,
        )
        .expect("analysis config");
        cmd_run_clif_jit(
            &entry,
            Some(locale),
            None,
            KernelPolicy::default(),
            Some(analysis),
            radix::program::mir::DeviceSelection::Cpu,
            mir::CpuDeviceShape::default(),
            false,
            HostRunRouting::default(),
            &[],
            None,
            radix::services::DiagnosticMode::Normal,
        );
        panic!("JIT command returned without exiting");
    }
    for (index, (_, _, expected)) in cases.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "package::package_bisect_jit_test::list_bisect_executes_both_bounds_on_clif",
                "--nocapture",
                "--quiet",
            ])
            .env(CHILD, index.to_string())
            .output()
            .expect("run child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "case {index}: {stdout} {stderr}");
        let program_stdout = stdout
            .split_once("running 1 test\n")
            .expect("child test harness header")
            .1;
        assert_eq!(program_stdout, *expected, "case {index}: {stderr}");
    }
}
