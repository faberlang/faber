//! End-to-end host-tensor clif-jit run of reverse-AD backward companions.
//!
//! The cross-package AD case prints its primal loss and three gradient lines. CLIF-JIT executes
//! the package through real stdout, so the parent test re-runs this test in a child process and
//! asserts the exact printed block, the same way the fill-row JIT test captures output.

use super::*;
use crate::package::mir::faber_mir_seams;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix::program::mir::with_interpreted_bound_package_mir_with_timing;
use std::path::Path;

fn run_case(entry: &Path, config: &Config) -> i32 {
    let mut host = radix_mir_values::BufferHost::default();
    with_interpreted_bound_package_mir_with_timing(
        config,
        entry,
        &mut host,
        &faber_mir_seams(),
        |_lowered, validated, _exit_code, _host, _| {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let mut symbols = faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let route = radix_mir_clif::capability::DeviceRoute::default();
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &route)
                    .expect("host tensor program must not be declined by CLIF-JIT");
            install_host_tensors_with_record_specs(
                validated,
                interner,
                Vec::new(),
                entry.to_path_buf(),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let status = unsafe { faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            Ok(status)
        },
    )
    .expect("cross-package AD execution")
}

fn cross_package_ad_case() -> (std::path::PathBuf, Config) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let case = root.join("corpus/product/cross-package-ad");
    let entry = case.join("src/main.fab");
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(case.join("libhome"));
    (entry, config)
}

/// Parse one printed line: a scalar, or a bracketed list of numbers.
fn printed_values(line: &str) -> Option<Vec<f64>> {
    let body = line.trim();
    if let Some(inner) = body
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    {
        return inner.split(", ").map(|cell| cell.parse().ok()).collect();
    }
    body.parse().ok().map(|value| vec![value])
}

/// The corpus case's `+++ text stdout` lines, which record the host float rule: an `f32` tensor
/// expression computes in `f64` and rounds once at its store.
fn corpus_stdout(entry: &Path) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(entry).expect("read cross-package-ad main.fab");
    let (_, block) = text
        .split_once("+++ text stdout\n")
        .expect("cross-package-ad main.fab has +++ text stdout section");
    block
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .map(|line| printed_values(line).expect("stdout oracle line parses"))
        .collect()
}

#[test]
fn clif_jit_cross_package_ad_backward_executes() {
    const CHILD: &str = "FABER_AD_COMPANION_CHILD";
    const BEGIN: &str = "FABER_AD_PROGRAM_STDOUT_BEGIN";
    const END: &str = "FABER_AD_PROGRAM_STDOUT_END";
    let (entry, config) = cross_package_ad_case();
    if std::env::var_os(CHILD).is_some() {
        use std::io::Write;
        println!("{BEGIN}");
        std::io::stdout().flush().expect("flush stdout marker");
        let status = run_case(&entry, &config);
        std::io::stdout().flush().expect("flush program stdout");
        println!("{END}");
        assert_eq!(status, 0);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::clif_jit_cross_package_ad_backward_executes",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run AD companion child");
    assert!(output.status.success(), "child run failed: {output:?}");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    let program_stdout = stdout
        .split_once(&format!("{BEGIN}\n"))
        .expect("program stdout start marker")
        .1
        .split_once(&format!("{END}\n"))
        .expect("program stdout end marker")
        .0;
    let printed: Vec<(&str, Vec<f64>)> = program_stdout
        .lines()
        .map(|line| {
            (
                line,
                printed_values(line).expect("unexpected program stdout line"),
            )
        })
        .collect();
    let expected = corpus_stdout(&entry);
    assert_eq!(printed.len(), expected.len(), "printed lines: {stdout:?}");
    // Only the two known x-gradient cells still need a tolerance.  Require exact
    // printed values everywhere else so new rounding discrepancies are caught.
    for (line_index, ((line, actual), wanted)) in printed.iter().zip(&expected).enumerate() {
        assert_eq!(actual.len(), wanted.len(), "line shape: {line:?}");
        for (cell_index, (a, w)) in actual.iter().zip(wanted).enumerate() {
            if line_index == 1 && (cell_index == 2 || cell_index == 3) {
                assert!(
                    (a - w).abs() <= 1e-6,
                    "clif-jit printed {a} against oracle {w} in line {line:?}"
                );
            } else {
                assert_eq!(a, w, "line {line_index}, cell {cell_index}: {line:?}");
            }
        }
    }
}
