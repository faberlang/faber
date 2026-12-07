//! Source-level CPU JIT coverage for the reference cases that previously refused.

use super::*;

const CLASS_CASE: &str = "kernel/size-generic-class-field-kernel-call.fab";
const CHILD: &str = "FABER_REFERENCE_CPU_JIT_CHILD";

fn run_reference_case(path: &Path) {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let outcome = run_clif_jit_on_device(
        &config,
        path,
        &[],
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        Route::Explicit {
            rendering: &FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
            stats: false,
            route_timing: &std::cell::Cell::new(None),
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

fn reference_path(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference")
        .join(case)
}

fn assert_child_stdout(test: &str, path: &Path, expected: &str) {
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!("{}::{test}", module_path!().split_once("::").unwrap().1),
            "--nocapture",
        ])
        .env(CHILD, path)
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
        expected.trim_end(),
        "{test}"
    );
}

fn assert_reference_output(case: &str, test: &str) {
    if let Some(path) = std::env::var_os(CHILD) {
        run_reference_case(Path::new(&path));
        return;
    }
    let path = reference_path(case);
    let source = std::fs::read_to_string(&path).expect("reference fixture");
    let expected = source
        .split_once("+++ text stdout\n")
        .expect("stdout section")
        .1;
    assert_child_stdout(test, &path, expected.split("\n+++").next().unwrap());
}

#[test]
fn projected_class_field_copy_cpu() {
    assert_reference_output(CLASS_CASE, "projected_class_field_copy_cpu");
}

#[test]
fn projected_class_field_copy_cpu_preserves_storage() {
    if let Some(path) = std::env::var_os(CHILD) {
        run_reference_case(Path::new(&path));
        return;
    }
    let source = std::fs::read_to_string(reference_path(CLASS_CASE)).expect("reference fixture");
    let (program, _) = source
        .split_once("+++ text stdout\n")
        .expect("stdout section");
    // The constructor has already bound each `out` field to its store. Reading
    // the original handles distinguishes an in-place write from replacing the field,
    // and checking every cell proves each launch covers its own extent.
    let (body, _) = program.trim_end().rsplit_once('}').expect("end of main");
    let fixture = tempfile::tempdir().expect("test fixture directory");
    let path = fixture.path().join("main.fab");
    std::fs::write(
        &path,
        format!("{body}    print store4\n    print store8\n}}\n"),
    )
    .expect("write storage probe");
    assert_child_stdout(
        "projected_class_field_copy_cpu_preserves_storage",
        &path,
        "2.0\n3.0\n[2.0, 4.0, 6.0, 8.0]\n[3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0]",
    );
}

macro_rules! reference_cpu_jit_case {
    ($test:ident, $case:literal) => {
        #[test]
        fn $test() {
            assert_reference_output($case, stringify!($test));
        }
    };
}

reference_cpu_jit_case!(
    reference_cpu_jit_outer_locals,
    "concept/reduction-outer-locals/reduction-outer-locals.fab"
);
reference_cpu_jit_case!(
    reference_cpu_jit_axis_reductions,
    "kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab"
);
reference_cpu_jit_case!(
    reference_cpu_jit_converted_binder,
    "keyword/scan/binder-conversio-scan.fab"
);
reference_cpu_jit_case!(
    reference_cpu_jit_grouped_and_descending,
    "keyword/scan/grouped-and-descending.fab"
);
reference_cpu_jit_case!(reference_cpu_jit_plain_scan, "keyword/scan/scan.fab");

reference_cpu_jit_case!(
    reference_cpu_jit_tensor_conversion,
    "operator-group/conversion/tensor.fab"
);

#[test]
fn rank_zero_and_backed_tensor_casts_cpu() {
    if let Some(path) = std::env::var_os(CHILD) {
        run_reference_case(Path::new(&path));
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/shaped-conversio/rank-zero-casts/main.fab");
    let source = std::fs::read_to_string(&path).expect("behavior fixture");
    let expected = source
        .split_once("+++ text stdout\n")
        .expect("stdout section")
        .1;
    assert_child_stdout("rank_zero_and_backed_tensor_casts_cpu", &path, expected);
}
