//! End-to-end CLIF-JIT CPU regression test for backward-companion corpus cases.

const CASES: &[(&str, Option<&str>)] = &[
    ("corpus/behavior/ad-activation/air-tanh-tensor-neg/main.fab", None),
    ("corpus/behavior/ad-activation/air-sigmoid/main.fab", None),
    ("corpus/product/kernel-fused-mean-extents/src/main.fab", None),
    ("corpus/product/kernel-generic-backward/src/main.fab", None),
    ("corpus/behavior/ad-activation/cross-entropy-primal-companion/main.fab", None),
    (
        "corpus/behavior/ad-gelu-single-parameter-backward/indexes-one-element-gradient-tuple/main.fab",
        None,
    ),
    (
        "corpus/behavior/ad-softmax-single-parameter-backward/indexes-one-element-gradient-tuple/main.fab",
        None,
    ),
    ("corpus/behavior/cross-entropy-extreme/main.fab", None),
    (
        "corpus/behavior/cross-entropy-int/empty-batch-vjp/main.fab",
        Some("integer cross-entropy has zero total weight"),
    ),
    ("corpus/behavior/cross-entropy-int/en-weighted-ids/main.fab", None),
    ("corpus/behavior/cross-entropy-int/la-integer-ids/main.fab", None),
    (
        "corpus/behavior/device-scatter-add/scatter-add-backward-accumulates-repeated-ids/main.fab",
        None,
    ),
    (
        "corpus/behavior/device-scatter-add/scatter-add-backward-out-of-range-id-stops-the-program/main.fab",
        Some("tensor gather id 9 is out of range for table rows 4"),
    ),
    ("corpus/behavior/indexed-tensor/device-axis-one-clif/main.fab", None),
];

fn golden_stdout(case: &str) -> String {
    let path = format!("{}/../../{case}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).expect("read corpus case");
    if let Some((_, block)) = text.split_once("+++ text stdout\n") {
        block.trim_end_matches('\n').to_owned()
    } else if text.ends_with("+++ text stdout") {
        String::new()
    } else {
        panic!("missing +++ text stdout in {case}")
    }
}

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
fn backward_companion_corpus_cases_run_on_clif_jit_cpu() {
    const CHILD_CASE: &str = "FABER_BACKWARD_COMPANION_CPU_CASE";
    if let Ok(index) = std::env::var(CHILD_CASE) {
        let (case, _) = CASES[index.parse::<usize>().expect("a case index")];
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
    }
    for (index, (case, expected_stderr)) in CASES.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "--exact",
                "mir::backward_companion_cpu_jit_test::backward_companion_corpus_cases_run_on_clif_jit_cpu",
                "--nocapture",
            ])
            .env(CHILD_CASE, index.to_string())
            .env("RUST_BACKTRACE", "1")
            .output()
            .expect("spawn backward companion child");
        let stdout = program_stdout(&String::from_utf8_lossy(&output.stdout));
        let stderr = String::from_utf8_lossy(&output.stderr);
        if let Some(needle) = expected_stderr {
            assert!(!output.status.success(), "{case}: expected nonzero exit");
            assert_eq!(stdout, golden_stdout(case), "{case}: stdout mismatch\nstderr:\n{stderr}");
            assert!(
                stderr.contains(needle),
                "{case}: expected stderr containing {needle:?}, got:\n{stderr}"
            );
        } else {
            assert!(
                output.status.success(),
                "{case}: exited with {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
                output.status.code()
            );
            assert_eq!(stdout, golden_stdout(case), "{case}: stdout mismatch");
        }
    }
}
