//! The corpus `kernel-fused-softmax` case's stdout through the run command's
//! own clif-jit CPU device route: the case checks the fused row softmax's
//! numerical results, and this test drives the same engine path in-process,
//! so the committed stdout section and the engine cannot drift apart
//! unnoticed between corpus runs.

use super::*;

/// Run the corpus case's package on the CPU device through the run command's
/// explicit route, exactly as `faber run --target clif-jit --device cpu` does.
fn run_corpus_case() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
        .join("corpus/product/kernel-fused-softmax/src/main.fab");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let route_timing = std::cell::Cell::new(None);
    let outcome = run_clif_jit_on_device(
        &config,
        &input,
        &[],
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        Route::Explicit {
            rendering: &FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
            stats: false,
            route_timing: &route_timing,
        },
        false,
    );
    match outcome {
        DeviceJitOutcome::Ran(never) => match never {},
        DeviceJitOutcome::KernelFree => panic!("the fused softmax case is a kernel package"),
        DeviceJitOutcome::PrepareFailed(diagnostics)
        | DeviceJitOutcome::Failed(diagnostics)
        | DeviceJitOutcome::HostDeclined(diagnostics)
        | DeviceJitOutcome::Refused(diagnostics) => {
            panic!("the fused softmax case must run: {diagnostics:?}");
        }
    }
}

#[test]
fn kernel_fused_softmax_corpus_case_prints_the_committed_stdout_on_cpu() {
    const CHILD: &str = "FABER_FUSED_SOFTMAX_CPU_CHILD";
    if std::env::var(CHILD).is_ok() {
        run_corpus_case();
        return;
    }
    // The JIT runtime owns the process and prints on real stdout, so the case
    // runs in a re-executed child and its stdout is judged here.
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::kernel_fused_softmax_corpus_case_prints_the_committed_stdout_on_cpu",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run fused softmax child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "child failed with status {:?}: {stdout}\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr),
    );
    let case = include_str!("../../../../corpus/product/kernel-fused-softmax/src/main.fab");
    let expected = case
        .split("+++ text stdout")
        .nth(1)
        .and_then(|tail| tail.split("+++").next())
        .expect("stdout section");
    let lines = |text: &str| {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    // The child's stdout carries the test harness banner before the program's
    // prints; the program's own lines are exactly the case's golden lines.
    let printed: Vec<String> = lines(&stdout)
        .into_iter()
        .filter(|line| line != "running 1 test")
        .collect();
    assert_eq!(printed, lines(expected), "the case's stdout drifted");
}
