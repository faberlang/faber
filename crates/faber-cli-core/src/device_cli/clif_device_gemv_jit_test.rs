//! Exercise the transposed-slab corpus package through the explicit CPU JIT route.

use super::*;
use std::io::Write;

#[test]
fn clif_jit_runs_transposed_slab_gemv_on_cpu() {
    const CHILD: &str = "FABER_TRANSPOSED_SLAB_JIT_CHILD";
    const BEGIN: &str = "FABER_TRANSPOSED_SLAB_STDOUT_BEGIN\n";
    let input =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-gemv-transposed-slab");
    if std::env::var_os(CHILD).is_some() {
        print!("{BEGIN}");
        std::io::stdout().flush().expect("flush stdout marker");
        let analysis = crate::package::config_with_locale(
            radix::module::codegen::Target::MirClif,
            &input,
            None,
            None,
        )
        .expect("GEMV package configuration");
        run_if_kernel_package(
            Some(analysis),
            &input,
            &[],
            DeviceSelection::Cpu,
            CpuDeviceShape::default(),
            radix::services::DiagnosticMode::Normal,
            false,
            false,
            &std::cell::Cell::new(None),
        );
        panic!("the GEMV case must use the explicit CPU device route");
    }

    // The JIT runtime exits the process. Capture the program's real stdout apart from libtest's.
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            concat!(
                module_path!(),
                "::clif_jit_runs_transposed_slab_gemv_on_cpu"
            )
            .split_once("::")
            .expect("crate module")
            .1,
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run CPU JIT test child");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    assert!(
        output.status.success(),
        "GEMV child failed with {}:\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    let (_, program_stdout) = stdout.split_once(BEGIN).expect("program stdout marker");
    let main_fab = input.join("src/main.fab");
    let expected = radix::module::driver::stream_section_text(
        &std::fs::read_to_string(&main_fab).expect("read main.fab"),
        radix::module::driver::SectionStream::Stdout,
    )
    .expect("+++ stdout section");
    assert_eq!(program_stdout, expected);
}
