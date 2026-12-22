//! Device-backed CLIF JIT integration tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

fn faber() -> Command {
    let mut cmd = Command::new(crate::support::faber_bin::faber_bin());
    cmd.stdin(Stdio::null());
    cmd
}

#[derive(Debug)]
struct RunOutcome {
    status: Option<i32>,
    stdout: String,
    stderr: String,
}

fn outcome(cmd: &mut Command) -> RunOutcome {
    let output = cmd.output().expect("spawn faber");
    RunOutcome {
        status: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn first_error_code(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        let (identity, _) = rest.split_once(']')?;
        Some(identity.split_once(':').map_or(identity, |(code, _)| code))
    })
}

fn golden_section_from(source: &Path) -> Option<Vec<u8>> {
    let source = fs::read_to_string(source).expect("corpus case");
    radix::module::driver::stream_section_text(
        &source,
        radix::module::driver::SectionStream::Stdout,
    )
    .map(String::into_bytes)
}

fn run_clif_jit_cpu(source: &Path) -> Output {
    faber()
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(source)
        .output()
        .expect("run faber on clif-jit/cpu")
}

#[test]
fn clif_jit_kernel_route_refuses_reference_without_a_device_session() {
    let package = root().join("corpus/device/cpu-proba-kernels");
    let result = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--device", "interpreter"])
            .arg(package),
    );
    assert_eq!(result.status, Some(64), "{result:?}");
    assert_eq!(
        first_error_code(&result.stderr),
        Some("E0470"),
        "the refusal has a stable diagnostic identity: {result:?}"
    );
}

#[test]
fn clif_jit_runs_optional_tensor_generic_class_and_param_on_cpu() {
    for (case, expected_stdout) in [
        ("optional-tensor-generic-class.fab", "5.0\n5.0\n6.0\n7.0\n"),
        ("optional-tensor-generic-param.fab", "10.0\n20.0\n"),
    ] {
        let source = root().join("corpus/reference/kernel").join(case);
        let jit = outcome(
            faber()
                .args(["run", "--target", "clif-jit", "--device", "cpu"])
                .arg(&source),
        );
        assert_eq!(jit.status, Some(0), "{case} (cpu): {jit:?}");
        assert_eq!(jit.stdout, expected_stdout, "{case} (cpu) stdout");
    }
}

#[cfg(all(target_os = "macos", feature = "mir-metal"))]
#[test]
fn clif_jit_runs_optional_tensor_generic_class_and_param_on_metal() {
    for (case, expected_stdout) in [
        ("optional-tensor-generic-class.fab", "5.0\n5.0\n6.0\n7.0\n"),
        ("optional-tensor-generic-param.fab", "10.0\n20.0\n"),
    ] {
        let source = root().join("corpus/reference/kernel").join(case);
        let jit = outcome(
            faber()
                .args(["run", "--target", "clif-jit", "--device", "metal"])
                .arg(&source),
        );
        assert_eq!(jit.status, Some(0), "{case} (metal): {jit:?}");
        assert_eq!(jit.stdout, expected_stdout, "{case} (metal) stdout");
    }
}

#[test]
fn kernel_mixed_output_backward_runs_on_clif_jit() {
    let package = root().join("corpus/product/kernel-mixed-output-backward");
    let output = run_clif_jit_cpu(&package);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "package failed: {stderr}");
    assert!(first_error_code(&stderr).is_none(), "diagnostic: {stderr}");
    assert_eq!(
        output.stdout,
        golden_section_from(&package.join("src/main.fab")).expect("stdout oracle"),
        "stderr: {stderr}"
    );
}

#[test]
fn clif_jit_lane_kernel_launch_cases_match_golden() {
    for case in [
        "inlined-throws-report-the-first-site-in-program-order",
        "inlined-data-dependent-throw",
    ] {
        let source = root()
            .join("corpus/behavior/kernel-launch")
            .join(case)
            .join("main.fab");
        let output = faber()
            .args(["run", "--target", "clif-jit"])
            .arg(&source)
            .output()
            .expect("run faber on clif-jit");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            output.stdout,
            golden_section_from(&source).expect("corpus stdout golden"),
            "{case}: clif-jit output matches its corpus golden"
        );
    }
}

#[test]
fn clif_jit_cpu_6333_regressions() {
    for case in [
        "device-programs/runtime-shaped-product-launches-through-the-cpu-kir-dispatch",
        "kernel-launch/two-whole-tensor-outputs-run-one-kernel-per-output",
    ] {
        let source = root().join("corpus/behavior").join(case).join("main.fab");
        let output = run_clif_jit_cpu(&source);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            output.stdout,
            golden_section_from(&source).expect("corpus stdout golden"),
            "{case}: clif-jit/cpu output matches its corpus golden"
        );
    }
    for (case, code, reason) in [
        (
            "generic-genus/branching-recursive-applied-fields-are-refused",
            "E0498",
            None,
        ),
        (
            "kernel-launch/reading-a-whole-tensor-output-parameter-is-refused",
            "E0478",
            Some("a subchain output parameter is write-only"),
        ),
    ] {
        let source = root().join("corpus/behavior").join(case).join("main.fab");
        let output = run_clif_jit_cpu(&source);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "{case}: must refuse, ran to exit {:?}",
            output.status.code()
        );
        assert!(output.stdout.is_empty(), "{case}: refusal precedes output");
        assert_eq!(
            first_error_code(&stderr),
            Some(code),
            "{case}: refusal names its diagnostic: {stderr}"
        );
        if let Some(reason) = reason {
            assert!(
                stderr.contains(reason),
                "{case}: expected `{reason}` in stderr: {stderr}"
            );
        }
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn run_kernel_stats_include_engine_and_cpu_worker_partition_counts() {
    let dir = tempfile::tempdir().expect("temp dir");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("create source directory");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"engine-stats\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n",
    )
    .expect("write manifest");
    fs::write(
        src.join("main.fab"),
        "@ kernel\n@ public\nfn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {\n    for from dom at [i] thread lane let e { out[[i]] ← 1.0 }\n}\nmain {\n    let tensor<f32, [4]> d ← tf32[4] {}\n    mut tensor<f32, [4]> s ← tf32[4] {}\n    for range 0 ‥ 3 let n { fill(d, mut s) }\n    print s[[0]]\n}\n",
    )
    .expect("write kernel program");
    let stats_file = dir.path().join("run-stats.json");
    let stats_path = stats_file.to_str().expect("UTF-8 stats path");
    let output = faber()
        .args([
            "run",
            "--device",
            "cpu",
            "--partitions",
            "2",
            "--stats",
            "--stats-file",
            stats_path,
        ])
        .arg(dir.path())
        .output()
        .expect("run faber");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.lines().any(|line| line == "engine: clif-jit"),
        "{stderr}"
    );
    assert!(
        stderr.lines().any(|line| line.starts_with("kernels: cpu,")),
        "{stderr}"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json = stdout
        .lines()
        .find(|line| line.starts_with("{\"kind\":\"faber-run-stats\","))
        .expect("--stats JSON line");
    let from_stdout: serde_json::Value = serde_json::from_str(json).expect("stdout JSON");
    let from_file: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats_file).expect("read --stats-file artifact"))
            .expect("stats-file JSON");
    for artifact in [&from_stdout, &from_file] {
        assert_eq!(artifact["host_engine"], "clif-jit");
        assert_eq!(artifact["kernel_engine"], "cpu");
        assert!(artifact["workers"].as_u64().unwrap_or(0) > 0);
        assert_eq!(artifact["partitions"], 2);
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn strict_jit_stats_report_metal_runtime_counters_without_per_launch_timing() {
    if faber_device_runtime::radix_device_metal::system_devices().is_empty() {
        eprintln!("no Metal device enumerated; skipping strict JIT statistics proof");
        return;
    }
    const PROGRAM: &str = r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

main {
    let tensor<f32, [4]> d ← tf32[4] {}
    mut tensor<f32, [4]> s ← tf32[4] {}
    for range 0 ‥ 3 let n {
        fill(d, mut s)
    }
    print s[[0]]
}
"#;
    let dir = tempfile::tempdir().expect("private temp directory");
    let entry = dir.path().join("main.fab");
    fs::write(&entry, PROGRAM).expect("write launch-heavy program");

    let strict = faber()
        .args(["run", "--device", "metal", "--stats"])
        .arg(dir.path())
        .output()
        .expect("run faber");
    assert!(
        strict.status.success(),
        "{}",
        String::from_utf8_lossy(&strict.stderr)
    );
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(
        !stderr.contains(radix::module::diagnostics::DiagnosticId::EngineRefused.code()),
        "strict JIT run fell back: {stderr}"
    );
    let strict_stdout = String::from_utf8_lossy(&strict.stdout);
    let marker = strict_stdout
        .find(faber_cli::run_stats::STATS_MARKER)
        .expect("--stats emits the run artifact");
    let strict_json = strict_stdout[marker + faber_cli::run_stats::STATS_MARKER.len()..]
        .trim()
        .lines()
        .next()
        .expect("stats JSON line");
    let strict_artifact: serde_json::Value =
        serde_json::from_str(strict_json).expect("JIT stats JSON");

    let file = dir.path().join("strict-stats.json");
    let file_arg = file.to_str().expect("UTF-8 stats path");
    let file_run = faber()
        .args(["run", "--device", "metal", "--stats-file", file_arg])
        .arg(dir.path())
        .output()
        .expect("run faber");
    assert!(
        file_run.status.success(),
        "{}",
        String::from_utf8_lossy(&file_run.stderr)
    );
    assert!(file.exists(), "--stats-file writes the same run artifact");
    let file_artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&file).expect("read stats file"))
            .expect("stats-file JSON");

    // `--shuffle-seed` is an interpreter-only option: without `--device interpreter` the run is
    // refused before any kernel launches, never measured on the interpreter.
    let interpreted = faber()
        .args(["run", "--device", "metal", "--shuffle-seed", "0", "--stats"])
        .arg(dir.path())
        .output()
        .expect("run faber");
    assert_eq!(interpreted.status.code(), Some(69));
    assert!(
        String::from_utf8_lossy(&interpreted.stderr).contains(&format!(
            "error[{}]",
            radix::module::diagnostics::DiagnosticId::EngineRefused.code()
        )),
        "{}",
        String::from_utf8_lossy(&interpreted.stderr)
    );

    let counters = |artifact: &serde_json::Value| {
        let runtime = &artifact["device"]["runtime"];
        let cpu_launches = runtime["cpu_launch_count"]
            .as_u64()
            .expect("CPU launch count");
        let gpu_launches = runtime["gpu_launch_count"]
            .as_u64()
            .expect("GPU launch count");
        let launches = runtime["launch_count"]
            .as_u64()
            .expect("total launch count");
        assert_eq!(launches, cpu_launches + gpu_launches);
        (
            cpu_launches,
            gpu_launches,
            launches,
            runtime["command_submit_count"]
                .as_u64()
                .expect("submit count"),
            runtime["blocking_wait_count"].as_u64().expect("wait count"),
        )
    };
    let strict_counters = counters(&strict_artifact);
    assert_eq!(strict_counters.0, 0, "Metal has no CPU dispatches");
    assert_eq!(strict_counters.1, 3, "three physical kernel launches");
    assert_eq!(strict_counters.2, 3, "total launch count is CPU plus GPU");
    assert!(
        strict_counters.3 > 0,
        "at least one command buffer was submitted"
    );
    assert!(
        strict_counters.4 > 0,
        "the host read back after device work"
    );
    assert!(
        strict_artifact["device"]["runtime"]["blocking_wait_ns"]
            .as_u64()
            .is_some()
    );
    assert_eq!(strict_counters, counters(&file_artifact));
    let timed_launches = strict_artifact["device"]["timed_launches"]
        .as_u64()
        .expect("timed launch count");
    let untimed_launches = strict_artifact["device"]["untimed_launches"]
        .as_u64()
        .expect("untimed launch count");
    assert_eq!(
        timed_launches + untimed_launches,
        strict_counters.2,
        "timing coverage classifies every physical GPU launch"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn cpu_product_stats_name_the_selected_provider_class() {
    let dir = tempfile::tempdir().expect("private temp directory");
    let entry = dir.path().join("main.fab");
    fs::write(
        &entry,
        r#"@ public
kernel multiply(tf32[128, 128] a, tf32[128, 128] b, mut tf32[128, 128] out) → void {
    out ⇇ a.matmul(b)
}
main {
    let tf32[128, 128] a ← tf32[128, 128] {}
    let tf32[128, 128] b ← tf32[128, 128] {}
    mut tf32[128, 128] out ← tf32[128, 128] {}
    multiply(a, b, mut out)
    print out[[0, 0]]
}
"#,
    )
    .expect("write product program");
    for (flags, suffix) in [
        (vec!["--device", "cpu", "--stats"], ".routine_gemm"),
        (
            vec!["--device", "cpu", "--stats", "--providers", "auto"],
            ".routine_gemm",
        ),
        (
            vec!["--device", "cpu", "--stats", "--providers", "none"],
            ".cpu_row",
        ),
        (
            vec!["--device", "cpu", "--stats", "--deterministic"],
            ".cpu_row",
        ),
    ] {
        let output = faber()
            .arg("run")
            .args(&flags)
            .arg(&entry)
            .output()
            .expect("run faber");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let json = stdout
            .lines()
            .find(|line| line.starts_with("{\"kind\":\"faber-run-stats\","))
            .expect("stats JSON line");
        let stats: serde_json::Value = serde_json::from_str(json).expect("stats JSON");
        let launches = stats["device"]["kir"]["launches"]
            .as_array()
            .expect("KIR launches");
        assert!(
            launches.iter().any(|launch| launch["class"]
                .as_str()
                .is_some_and(|name| name.ends_with(suffix))),
            "expected {suffix}: {launches:?}"
        );
        if suffix == ".cpu_row" {
            assert!(
                launches.iter().all(|launch| !launch["class"]
                    .as_str()
                    .is_some_and(|name| name.ends_with(".routine_gemm"))),
                "routine must not launch with providers disabled or deterministic: {launches:?}"
            );
        }
    }
}

#[test]
fn single_file_kernel_runs_under_selection() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("softmax.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ kernel
@ public
fn sm<size R, size C>(tensor<f32, [R, C]> x) → tensor<f32, [R, C]> {
    return x.softmax()
}

@ cli "softmax-runtime"
@ operand signed rows
@ operand signed cols
main args args {
    let signed rows ← args.rows
    let signed cols ← args.cols
    let size R ← rows
    let size C ← cols
    mut tensor<f32, [R, C]> x ← tf32[R, C] {}
    mut tensor<f32, [R, C]> y ← sm(x)
    print y[[0, 0]]
}
"#,
    )
    .expect("write single-file kernel");

    let result = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&entry)
            .args(["--", "2", "8"]),
    );
    assert_eq!(result.status, Some(0), "{result:?}");
    assert!(result.stdout.contains("0.125"), "{result:?}");
}

#[test]
fn device_mode_source_commands_admit_verified_helpers_and_refuse_host_effects() {
    let fixture = root().join("corpus/device/kernel-eligibility-spike/src/main.fab");
    let dir = tempfile::tempdir().expect("temp dir");
    let source = fs::read_to_string(&fixture).expect("fixture");
    let verified = dir.path().join("verified.fab");
    fs::write(
        &verified,
        source.replace("main {", "main {\n    print \"entered-main\""),
    )
    .expect("verified source");
    let refused = dir.path().join("host-effect.fab");
    fs::write(
        &refused,
        source
            .replace(
                "dst[i] ← affine_helper(value)",
                "dst[i] ← host_effect(value)",
            )
            .replace("main {", "main {\n    print \"entered-main\""),
    )
    .expect("host-effect source");
    for (input, expect_success) in [(&verified, true), (&refused, false)] {
        for command in ["check", "run"] {
            for mode in ["explicit", "eligible"] {
                let mut cmd = faber();
                cmd.arg(command)
                    .arg(input)
                    .arg(format!("--device-mode={mode}"))
                    .arg("--no-diagnostics");
                if command == "run" {
                    cmd.arg("--device=cpu");
                }
                let result = outcome(&mut cmd);
                assert_eq!(
                    result.status == Some(0),
                    expect_success,
                    "{command} {mode} {input:?}: {result:?}"
                );
                if expect_success {
                    if command == "run" {
                        assert!(result.stdout.contains("entered-main"), "{result:?}");
                    }
                } else {
                    assert!(
                        result.stderr.contains(
                            radix::module::diagnostics::DiagnosticId::KernelHostCall.code()
                        ) || result.stderr.contains(
                            radix::module::diagnostics::DiagnosticId::KernelHostEffect.code()
                        ) || result.stderr.contains(
                            radix::module::diagnostics::DiagnosticId::LaneIndependenceUnproven
                                .code()
                        ),
                        "{result:?}"
                    );
                    assert!(!result.stdout.contains("entered-main"), "{result:?}");
                }
            }
        }
    }
}

#[test]
fn record_tensor_lane_kernel_executes_on_cpu_via_le_and_helper_calls() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("blocks.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ public
class Block {
    let f16 scale
    let list<i8, size 4> quants
}

@ kernel
fn decode_lane(Block b, i32 k) → f32 {
    let f16 s ← b.scale
    let i8 q ← b.quants[k]
    return (s ↦ f32) * (q ↦ f32)
}

@ public
kernel sum_blocks(tensor<Block, [2]> blocks, mut tensor<f32, [2]> out) → void {
    for from blocks at [i] thread lane let b {
        mut f32 acc ← 0.0 ↦ f32
        for exclusive 4 let k {
            acc ← acc + decode_lane(b, k ↦ i32)
        }
        out[[i]] ← acc
    }
}

@ public
kernel direct_and_view_sum(tensor<Block, [2]> blocks, mut tensor<f32, [2]> out) → void {
    for from out at [i] thread lane let ? {
        let Block b ← blocks[[i]]
        let f32 first ← (blocks[[i]].scale ↦ f32) * (blocks[[i]].quants[0] ↦ f32)
        let f32 last ← (b.scale ↦ f32) * (b.quants[3] ↦ f32)
        out[[i]] ← first + last
    }
}

main {
    let list<b8> raw ← |00 3e 02 ff 03 04 00 b8 fe 04 06 fd|
    let tensor<Block, [2]> blocks ← raw ↦ tensor<Block, [2]> via le
    mut tensor<f32, [2]> out ← tf32[2] {}
    sum_blocks(blocks, mut out)
    print out[[0]]
    print out[[1]]
    direct_and_view_sum(blocks, mut out)
    print out[[0]]
    print out[[1]]
}
"#,
    )
    .expect("write record-tensor cpu lane fixture");

    let result = outcome(faber().args(["run", "--device", "cpu"]).arg(&entry));
    assert_eq!(result.status, Some(0), "CPU device run failed: {result:?}");
    let stdout: Vec<&str> = result.stdout.lines().collect();
    assert_eq!(stdout, vec!["12.0", "-2.5", "9.0", "2.5"]);

    let corpus_root = root().join("corpus/behavior/record-tensor");
    for (case, expected) in [
        ("kernel-q8-block-via-le", vec!["12.0", "-2.5"]),
        ("kernel-q8-0-32-via-le", vec!["12.0", "-2.5"]),
        ("kernel-helper-and-narrow-locals", vec!["11.0", "-33.0"]),
    ] {
        let case_path = corpus_root.join(case).join("main.fab");
        let result = outcome(faber().args(["run", "--device", "cpu"]).arg(&case_path));
        assert_eq!(
            result.status,
            Some(0),
            "CPU corpus {case} failed: {result:?}"
        );
        let stdout: Vec<&str> = result.stdout.lines().collect();
        assert_eq!(stdout, expected, "CPU corpus {case}");
    }
}

#[test]
fn record_tensor_array_index_past_capacity_faults_on_cpu() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("oob.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ public
class Block {
    let f16 scale
    let list<i8, size 4> quants
}

@ public
kernel read_oob(tensor<Block, [2]> blocks, i32 k, mut tensor<f32, [2]> out) → void {
    for from blocks at [i] thread lane let b {
        out[[i]] ← (b.scale ↦ f32) * (b.quants[k] ↦ f32)
    }
}

main {
    let list<b8> raw ← |00 3e 02 ff 03 04 00 b8 fe 04 06 fd|
    let tensor<Block, [2]> blocks ← raw ↦ tensor<Block, [2]> via le
    mut tensor<f32, [2]> out ← tf32[2] {}
    read_oob(blocks, 4 ↦ i32, mut out)
    print out[[0]]
}
"#,
    )
    .expect("write record-tensor cpu oob fixture");

    let result = outcome(faber().args(["run", "--device", "cpu"]).arg(&entry));
    assert_ne!(
        result.status,
        Some(0),
        "out-of-bounds array field read must fail on CPU device: {result:?}"
    );
}

#[test]
fn placement_execution_v1_example_runs_on_cpu_device() {
    let path =
        root().join("corpus/reference/exemplum/placement-execution-v1/placement-execution-v1.fab");
    let expected = golden_section_from(&path).unwrap_or_default();
    let output = run_clif_jit_cpu(&path);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, expected, "{output:?}");
}
