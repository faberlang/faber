//! Source-to-device regressions for the explicit CPU JIT route.

use std::io::Write;
use std::path::Path;
use std::process::Command;

use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};

use crate::Target;
use crate::driver::{SectionStream, normalize_section_text, split_frontmatter};

const SCATTER_OUT_OF_RANGE: &str = "device-scatter-add/scatter-add-backward-out-of-range-id-stops-the-program/main.fab";

const CASES: &[&str] = &[
    "../reference/concept/reducta-pro/reducta-pro.fab",
    "../reference/concept/reducta-pro-multikey/reducta-pro-multikey.fab",
    "../reference/concept/reducta-pro-multikey-en/reducta-pro-multikey-en.fab",
    "../reference/concept/reducta-axis-rank3-en/reducta-axis-rank3-en.fab",
    "../reference/concept/reduction-outer-locals/reduction-outer-locals.fab",
    "../reference/kernel/offset-row-write.fab",
    "../reference/concept/dimension-peer/dimension-peer-kernel.fab",
    "../reference/conversio/bits/bits-byte-order-noop.fab",
    "../reference/conversio/bits/bits-tensor-bytes.fab",
    "../reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab",
    "../reference/keyword/itera/apud-range-comma-head.fab",
    "../reference/keyword/itera/filum-flattened-row.fab",
    "../reference/keyword/itera/filum-invariant-row.fab",
    "../reference/keyword/itera/filum-nested-head.fab",
    "../reference/keyword/itera/filum-nested.fab",
    "../reference/keyword/itera-filum-control-flow/filum-control-flow.fab",
    "../reference/keyword/scan/binder-conversio-scan.fab",
    "../reference/keyword/scan/grouped-and-descending.fab",
    "../reference/keyword/scan/scan.fab",
    "kernel-arg-exclusivity/read-only-overlapping-views-stay-legal-1/main.fab",
    "kernel-arg-exclusivity/read-only-overlapping-views-stay-legal-2/main.fab",
    "kernel-launch/a-list-indexed-source-and-a-local-destination-reach-one-kernel/main.fab",
    "reduction-thread/rank-two-argmax-tie-returns-the-lowest-row-major-coordinate/main.fab",
    "device-scatter-add/scatter-add-backward-accumulates-repeated-ids/main.fab",
    SCATTER_OUT_OF_RANGE,
];

#[test]
fn cpu_dispatch_corpus_cases_run_on_clif_jit() {
    const CHILD_CASE: &str = "FABER_CPU_DISPATCH_CORPUS_CASE";
    const OUTPUT_START: &str = "-- program stdout --\n";
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    if let Ok(index) = std::env::var(CHILD_CASE) {
        let input = corpus.join(CASES[index.parse::<usize>().unwrap()]);
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(Target::MirClif, &input, None, None).unwrap();
        // The explicit JIT route owns process exit. Mark the start of program output so
        // the parent checks the entire golden without libtest's announcement.
        print!("{OUTPUT_START}");
        std::io::stdout().flush().unwrap();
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
        panic!("explicit CPU JIT returned without executing {}", input.display());
    }

    for (index, case) in CASES.iter().enumerate() {
        let input = corpus.join(case);
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::cpu_dispatch_corpus_jit_test::cpu_dispatch_corpus_cases_run_on_clif_jit",
                "--nocapture",
            ])
            .env(CHILD_CASE, index.to_string())
            .current_dir(input.parent().unwrap())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        if *case == SCATTER_OUT_OF_RANGE {
            assert!(output.status.code().is_some_and(|code| code != 0), "{case}: {stderr}");
            assert!(
                stderr.contains("tensor gather id 9 is out of range for table rows 4"),
                "{case}: {stderr}"
            );
        } else {
            assert_eq!(output.status.code(), Some(0), "{case}: {stderr}");
        }
        let raw = String::from_utf8(output.stdout).unwrap();
        let (_, stdout) = raw.split_once(OUTPUT_START).expect("the JIT route started");
        let source = std::fs::read_to_string(input).unwrap();
        let split = split_frontmatter(&source).unwrap();
        if let Some(golden) = split
            .stream_sections()
            .into_iter()
            .find(|section| section.stream == SectionStream::Stdout)
        {
            assert_eq!(
                normalize_section_text(stdout),
                normalize_section_text(golden.content),
                "{case}: stdout"
            );
        }
        eprintln!("{case}: passed");
    }
}

#[test]
fn anonymous_fn_cpu() {
    const CHILD: &str = "FABER_ANONYMOUS_FN_CPU";
    const MARKER: &str = "-- anonymous fn stdout --\n";
    let input =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/anonymous-fn/failable-effect-only/main.fab");
    if std::env::var_os(CHILD).is_some() {
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(Target::MirClif, &input, None, None).unwrap();
        print!("{MARKER}");
        std::io::stdout().flush().unwrap();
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
        panic!("CPU JIT returned without executing");
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::cpu_dispatch_corpus_jit_test::anonymous_fn_cpu",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .current_dir(input.parent().unwrap())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.split_once(MARKER).expect("JIT started").1, "block\ninner\n7\n");
}
