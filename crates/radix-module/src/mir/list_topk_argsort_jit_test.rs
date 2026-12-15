//! Exercise the combined list `argsort`/`topk` regression through the production CPU JIT.

use std::path::PathBuf;

fn fixture_sections(path: &std::path::Path) -> (String, String, String) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let (header, rest) = text
        .split_once("+++ faber\n")
        .unwrap_or_else(|| panic!("{} missing faber section", path.display()));
    let (faber, stdout) = rest
        .split_once("+++ text stdout\n")
        .unwrap_or_else(|| panic!("{} missing stdout section", path.display()));
    (header.to_owned(), faber.to_owned(), stdout.to_owned())
}

#[test]
fn list_topk_argsort_combined_fixture_runs_on_clif_jit() {
    use std::io::Write as _;

    const CHILD: &str = "FABER_LIST_TOPK_ARGSORT_JIT_CHILD";
    const STDOUT_START: &str = "--- list-topk-argsort stdout ---\n";
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let jit_fixture = root.join("list-topk-argsort-jit-en/main.fab");
    let rust_fixture = root.join("list-topk-argsort-en/main.fab");

    if let Ok(path) = std::env::var(CHILD) {
        use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};
        let input = PathBuf::from(path);
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) =
            package::config_with_locale(crate::Target::MirClif, &input, None, None).expect("locale configuration");
        print!("{STDOUT_START}");
        std::io::stdout().flush().expect("flush stdout delimiter");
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
        panic!("JIT returned without executing");
    }

    let (rust_header, rust_faber, rust_stdout) = fixture_sections(&rust_fixture);
    let (jit_header, jit_faber, jit_stdout) = fixture_sections(&jit_fixture);
    assert!(
        rust_header.contains("[build]") && rust_header.contains("target = \"rust\""),
        "Rust oracle must retain its Rust target declaration"
    );
    assert!(
        !jit_header.contains("[build]"),
        "JIT fixture must remain target-neutral so it runs on the default JIT"
    );
    assert_eq!(jit_faber, rust_faber, "JIT fixture must match the Rust oracle sequence");
    assert_eq!(jit_stdout, rust_stdout, "JIT fixture golden must match the Rust oracle");

    let expected_lines: Vec<&str> = jit_stdout.lines().collect();
    assert_eq!(
        expected_lines,
        vec![
            "[1, 3, 2, 0]",
            "[0, 2, 1, 3]",
            "[30, 20]",
            "[0, 2]",
            "[10, 10]",
            "[1, 3]",
            "[]",
            "[]",
        ]
    );

    for fixture in [&jit_fixture, &rust_fixture] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::list_topk_argsort_jit_test::list_topk_argsort_combined_fixture_runs_on_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, fixture)
            .output()
            .unwrap_or_else(|error| panic!("spawn JIT child for {}: {error}", fixture.display()));
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 JIT stdout");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{}: JIT child failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            fixture.display(),
            output.status,
        );
        let program_stdout = stdout
            .split_once(STDOUT_START)
            .unwrap_or_else(|| panic!("{}: missing stdout delimiter in {stdout:?}", fixture.display()))
            .1;
        let actual_lines: Vec<&str> = program_stdout.lines().collect();
        assert_eq!(actual_lines, expected_lines, "{} stdout mismatch", fixture.display());
    }
}
