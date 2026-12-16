//! `list<b8> ↦ tensor<u32, [R, C]> via le` on the CPU JIT through Faber source: a
//! conversion-assignment into a pre-allocated tensor keeps its rank, a direct `let`
//! decodes, and a size-generic shape binds without a `device bridge tensor handle`
//! trap. The corpus case carries the program and its expected stdout.

use super::*;

const CHILD: &str = "FABER_BYTES_TENSOR_JIT_CHILD";
const CASE: &str = "conversio-assign/bytes-to-tensor-via-le-keeps-rank-and-generic-shape";

fn case_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior")
        .join(CASE)
        .join("main.fab")
}

/// Run one program on the CPU JIT over the default `faber run` route.
fn run_cpu_jit(path: &Path) {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let outcome = run_clif_jit_on_device(
        &config,
        path,
        &[],
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        Route::Default {
            debug_note: false,
            banner: crate::package::EngineBanner::Quiet,
            pre_exec_cleanup: None,
            rendering: &FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
            stats_reporter: None,
            cluster: None,
        },
        false,
    );
    match outcome {
        DeviceJitOutcome::Ran(never) => match never {},
        DeviceJitOutcome::KernelFree => panic!("{path:?} did not exercise the JIT route"),
        DeviceJitOutcome::PrepareFailed(diagnostics)
        | DeviceJitOutcome::Failed(diagnostics)
        | DeviceJitOutcome::HostDeclined(diagnostics)
        | DeviceJitOutcome::Refused(diagnostics) => panic!("{path:?}: {diagnostics:?}"),
    }
}

/// Run the case in a child test process (the accepted image owns the process) and
/// require its stdout to be the case's `+++ text stdout` section.
fn assert_case_stdout(test: &str) {
    let path = case_path();
    if let Some(path) = std::env::var_os(CHILD) {
        run_cpu_jit(Path::new(&path));
        return;
    }
    let source = std::fs::read_to_string(&path).expect("bytes-to-tensor case");
    let expected = source
        .split_once("+++ text stdout\n")
        .expect("stdout section")
        .1;
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!("{}::{test}", module_path!().split_once("::").unwrap().1),
            "--nocapture",
        ])
        .env(CHILD, &path)
        .output()
        .expect("run CPU JIT test child");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    assert!(
        output.status.success(),
        "{test}: {:?}\n{stdout}\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        stdout
            .strip_prefix("\nrunning 1 test\n")
            .unwrap_or(&stdout)
            .trim_end(),
        expected.split("\n+++").next().unwrap().trim_end(),
        "{test}"
    );
}

#[test]
fn bytes_to_tensor_via_le_keeps_rank_and_generic_shape_on_cpu_jit() {
    assert_case_stdout("bytes_to_tensor_via_le_keeps_rank_and_generic_shape_on_cpu_jit");
}
