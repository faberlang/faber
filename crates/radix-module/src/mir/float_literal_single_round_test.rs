//! prior work: end-to-end execution of lone float literals and `>= 2`-op
//! literal trees on the Cranelift JIT.

#[cfg(feature = "mir-clif")]
#[test]
fn float_literal_single_round_clif_jit() {
    use std::io::Write;
    use std::path::Path;
    use std::process::Command;

    use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};

    use crate::Target;
    use crate::driver::{SectionStream, normalize_section_text, split_frontmatter};

    const CHILD: &str = "FABER_FLOAT_SINGLE_ROUND_CHILD";
    const OUTPUT_START: &str = "-- program stdout --\n";
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/host-float-round-once/float-literal-single-round/main.fab");

    if std::env::var_os(CHILD).is_some() {
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(Target::MirClif, &input, None, None).unwrap();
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
        panic!("CLIF JIT returned without executing {}", input.display());
    }

    let source = std::fs::read_to_string(&input).expect("read behavior case");
    let split = split_frontmatter(&source).expect("split frontmatter");
    let expected = split
        .stream_sections()
        .into_iter()
        .find(|section| section.stream == SectionStream::Stdout)
        .map(|section| normalize_section_text(section.content))
        .expect("case must carry stdout section");

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::float_literal_single_round_test::float_literal_single_round_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "CLIF JIT failed: {stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = normalize_section_text(
        stdout
            .split_once(OUTPUT_START)
            .map(|(_, body)| body)
            .unwrap_or_else(|| panic!("missing output marker:\n{stdout}")),
    );
    assert_eq!(actual, expected, "CLIF JIT stdout mismatch");
}
