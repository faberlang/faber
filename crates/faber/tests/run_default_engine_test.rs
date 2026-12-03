//! The default engine of a plain `faber run` (no `--target`): clif-jit runs accepted host
//! programs. A compile-time decline of the host half is refused by default; only explicit
//! `--device interpreter` runs that program on the interpreter.
//!
//! The boundary pinned here:
//!
//! * a program the Cranelift lowering accepts runs on clif-jit — proven with
//!   an AIR exemplar only that lane can execute (`genus/air-struct-literal`:
//!   the runner refuses it with `TARGETLANE001`);
//! * a program the lowering declines at compile time is refused before any program code runs,
//!   with an `ENGINE001` error naming the decline; explicit `--device interpreter` runs it on the
//!   interpreter, while explicit `--target clif-jit` still reports its code-generation refusal;
//! * the fallback is decided only from the compile-time result: a program
//!   that traps on clif-jit owns its process there and is never re-run;
//! * explicit `--device interpreter` selects the MIR runner and says nothing; every other route to
//!   the interpreter (`--stats` without a kernel route, `--shuffle-seed`, a zip archive, a JIT
//!   decline) is refused with `ENGINE001` and exit status 69 before the program runs — there is
//!   no announced fallback and no switch that allows one;
//! * a program that declares kernels runs its host half on the JIT against the device session
//!   `--device`, `--threads` and `--partitions` select, byte-identical to the interpreter host;

#![cfg(all(feature = "run", feature = "mir-clif"))]

use radix::module::diagnostics::DiagnosticId;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

struct Outcome {
    stdout: Vec<u8>,
    stderr: String,
    status: Option<i32>,
}

impl std::fmt::Debug for Outcome {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "status={:?} stdout={:?} stderr={:?}",
            self.status,
            String::from_utf8_lossy(&self.stdout),
            self.stderr
        )
    }
}

fn outcome(command: &mut Command) -> Outcome {
    let output = command.output().expect("spawn faber");
    Outcome {
        stdout: output.stdout,
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        status: output.status.code(),
    }
}

const METAL_DEVICE_RECEIPT_PREFIX: &str = "device: selected backend `metal` on ";

fn metal_device_available() -> bool {
    #[cfg(all(target_os = "macos", feature = "device-runtime"))]
    {
        radix_device_metal::system_devices()
            .into_iter()
            .any(|info| radix_device_metal::SystemMetalDriver::open(info.registry_id).is_ok())
    }
    #[cfg(not(all(target_os = "macos", feature = "device-runtime")))]
    {
        false
    }
}

fn metal_route_observed(run: &Outcome, device_available: bool) -> Result<bool, &'static str> {
    if !device_available {
        return Ok(false);
    }
    if run
        .stderr
        .lines()
        .any(|line| line.starts_with(METAL_DEVICE_RECEIPT_PREFIX))
    {
        Ok(true)
    } else {
        Err("Metal is available, but the run emitted no Metal backend receipt")
    }
}

#[test]
fn a_missing_metal_receipt_is_not_evidence_that_the_device_is_unavailable() {
    let host_refusal = Outcome {
        stdout: Vec::new(),
        stderr: "error[E0051]: clif-jit host lowering refused the program".to_owned(),
        status: Some(69),
    };
    assert_eq!(
        metal_route_observed(&host_refusal, true),
        Err("Metal is available, but the run emitted no Metal backend receipt")
    );
    assert_eq!(metal_route_observed(&host_refusal, false), Ok(false));
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn with_empty_entry(source: &Path) -> (tempfile::TempDir, PathBuf) {
    let workspace = tempfile::tempdir().expect("scratch source workspace");
    let executable = workspace.path().join("entry.fab");
    let mut contents = fs::read_to_string(source).expect("read source fixture");
    contents.push_str("\nmain {}\n");
    fs::write(&executable, contents).expect("write executable source fixture");
    (workspace, executable)
}

const DECLINED_PROGRAM: &str = r#"
fn count_items(channel s) → int {
    mut int n ← 0
    for from s.receive<string>().iterator() let item {
        print item.data
        n ← n + 1
    }
    return n
}

main {
    let channel s ← call 'runtime:echo' ("salve")
    let send<value> outbound ← s.send<value>()
    outbound.sink("ping")
    outbound.finish()
    print count_items(s)
    let channel second ← call 'runtime:echo' ("vale")
    let frame<string> ∪ none first ← second.receive<string>().get()
    print first?.data
}
"#;

/// The `CODE` of the first rendered `error[CODE[:issue]]` header, or `None`
/// when stderr carries no coded error diagnostic.
fn first_error_code(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        let (identity, _) = rest.split_once(']')?;
        Some(identity.split_once(':').map_or(identity, |(code, _)| code))
    })
}

fn has_diagnostic_identity(stderr: &str, identity: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(identity))
}

/// The `E0051` host-fallback note lines of a stderr, in order.
fn host_notes(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.starts_with("info[E0051]"))
        .collect()
}

/// The `E0052` kernel-fallback note lines of a stderr, in order.
fn lane_notes(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.starts_with("info[E0052]"))
        .collect()
}

/// A program only the clif lane runs: the runner's MIR-backed lane
/// restriction refuses it, so a successful plain run proves the default
/// engine compiled and executed it in memory.
fn air_exemplar() -> PathBuf {
    root().join("corpus/reference/annotation/air-struct-literal/air-struct-literal.fab")
}

/// A refusal must not stand in for these cases' numerical results. Exercise the real JIT
/// host bridge as well as the native CPU chunk; the in-process device tests alone do not
/// cover tagged vector arguments crossing that bridge.
#[cfg(feature = "device-runtime")]
#[test]
fn vector_parameter_acceptance_cases_execute_on_the_jit_and_cpu() {
    let temporary = tempfile::tempdir().expect("stats directory");
    for (name, expected, launches) in [
        ("c4-vector-param", "40.0\n", 1),
        ("c4-byte-vector-param", "12\n14\n33\n77\n", 4),
    ] {
        let package = root().join("corpus/device").join(name);
        let stats_path = temporary.path().join(format!("{name}.json"));
        let jit = outcome(
            faber()
                .args(["run", "--target", "clif-jit", "--device", "cpu"])
                .arg(&package),
        );
        assert_eq!(jit.status, Some(0), "{name}: {jit:?}");
        assert_eq!(jit.stdout, expected.as_bytes(), "{name}");
        assert!(jit.stderr.starts_with("engine: clif-jit\n"), "{jit:?}");

        let plain = outcome(faber().args(["run", "--device", "cpu"]).arg(&package));
        let reference = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(&package),
        );
        assert_eq!(plain.status, Some(0), "{name}: {plain:?}");
        assert_eq!(reference.status, Some(0), "{name}: {reference:?}");
        assert_eq!(plain.stdout, jit.stdout, "default CPU route");
        assert_eq!(reference.stdout, jit.stdout, "reference oracle");
        assert!(plain.stderr.starts_with("engine: clif-jit\n"), "{plain:?}");

        // Stats add human device receipts to stdout, so observe them in a separate run.
        let measured = outcome(
            faber()
                .args(["run", "--device", "cpu", "--stats-file"])
                .arg(&stats_path)
                .arg(&package),
        );
        assert_eq!(measured.status, Some(0), "{name}: {measured:?}");
        let stats: serde_json::Value =
            serde_json::from_slice(&fs::read(stats_path).expect("CPU session stats"))
                .expect("stats JSON");
        assert_eq!(stats["device"]["runtime"]["cpu_launch_count"], launches);
        assert_eq!(stats["device"]["runtime"]["gpu_launch_count"], 0);
        assert_device_phase_clocks(&stats);
        let work = &stats["device"]["runtime"]["cpu_partitions"]["work"];
        assert_eq!(work["native_evaluations"], launches);
        assert_eq!(work["evaluator_invocations"], launches);
    }
}

/// Scalar aliases are transparent to the shared record layout and the host JIT. The bridge
/// must prepare the same field tags or an admitted call traps while decoding its record cell.
/// Source normalization may erase these aliases before metadata collection; the alias-preserving
/// MIR test in `clif_device_test` is the red/green regression witness for that boundary.
#[cfg(all(feature = "device-runtime", target_os = "macos"))]
const ALIASED_GENUS_PROGRAM: &str = r#"type Scale = f32
type Gain = Scale
type Bias = i32
type Count = u32

class Params {
    let Gain scale
    let Bias bias
    let Count small
}

@ public
kernel affine(tensor<f32, [4]> input, Params p, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let value {
        output[[i]] ← value * p.scale + (p.bias ↦ f32) + (p.small ↦ f32)
    }
}

main {
    let list<f32, size 4> values ← [1.0, 2.0, 4.0, 8.0]
    let tensor<f32, [4]> input ← values ↦ tensor<f32, [4]>
    let Params p ← Params { small = 250, bias = -7, scale = -1.5 }
    mut tensor<f32, [4]> output ← empty
    affine(input, p, mut output)
    print output[[0]]
    print output[[1]]
    print output[[2]]
    print output[[3]]
}
"#;

#[cfg(all(feature = "device-runtime", target_os = "macos"))]
fn alias_genus_package(directory: &Path) -> PathBuf {
    fs::create_dir(directory.join("src")).expect("alias package sources");
    fs::write(
        directory.join("faber.toml"),
        "[package]\nname = \"alias-bridge\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("alias package manifest");
    fs::write(directory.join("src/main.fab"), ALIASED_GENUS_PROGRAM)
        .expect("write alias bridge program");
    directory.to_path_buf()
}

#[cfg(all(feature = "device-runtime", target_os = "macos"))]
#[test]
fn scalar_alias_genus_fields_cross_the_jit_device_bridge() {
    let temporary = tempfile::tempdir().expect("alias bridge directory");
    let entry = alias_genus_package(temporary.path());
    let reference = outcome(faber().args(["run", "--device", "interpreter"]).arg(&entry));
    assert_eq!(reference.status, Some(0), "{reference:?}");
    assert_eq!(reference.stdout, b"241.5\n240.0\n237.0\n231.0\n");

    let result = outcome(faber().args(["run", "--device", "metal"]).arg(&entry));
    assert_eq!(result.status, Some(0), "{result:?}");
    assert_eq!(result.stdout, reference.stdout, "{result:?}");
    assert!(
        result.stderr.starts_with("engine: clif-jit\n"),
        "{result:?}"
    );
    assert!(host_notes(&result.stderr).is_empty(), "{result:?}");
    assert!(lane_notes(&result.stderr).is_empty(), "{result:?}");
    let stats_path = temporary.path().join("stats.json");
    let measured = outcome(
        faber()
            .args(["run", "--device", "metal", "--stats-file"])
            .arg(&stats_path)
            .arg(&entry),
    );
    assert_eq!(measured.status, Some(0), "{measured:?}");
    let stats: serde_json::Value =
        serde_json::from_slice(&fs::read(stats_path).expect("Metal session stats"))
            .expect("stats JSON");
    assert_eq!(stats["device"]["runtime"]["gpu_launch_count"], 1);
    assert_eq!(stats["device"]["runtime"]["cpu_launch_count"], 0);
    assert_device_phase_clocks(&stats);
}

#[cfg(feature = "device-runtime")]
fn assert_device_phase_clocks(stats: &serde_json::Value) {
    let device = &stats["device"];
    for phase in [
        "admit_ns",
        "prepare_ns",
        "image_build_ns",
        "module_compile_ns",
        "host_compile_ns",
        "execution_ns",
        "launch_plan_ns",
        "launch_submit_ns",
    ] {
        assert!(
            device[phase].as_u64().expect("measured phase") > 0,
            "{phase}: {device}"
        );
    }
    let plan = device["launch_plan_ns"].as_u64().expect("planning clock");
    let submit = device["launch_submit_ns"]
        .as_u64()
        .expect("submission clock");
    let encode = device["host_encode_ns"].as_u64().expect("encode clock");
    assert!(plan + submit <= encode, "disjoint subwindows: {device}");
    assert!(encode <= device["execution_ns"].as_u64().expect("execution clock"));
}

#[test]
fn plain_run_of_an_accepted_program_uses_clif_jit() {
    let source = air_exemplar();
    let plain = outcome(faber().arg("run").arg(&source));
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(jit.status, Some(0), "{:?}", jit.stderr);
    assert!(!jit.stdout.is_empty(), "the exemplar prints its answer");
    // Both default and explicit clif-jit use the JIT route. The runner now accepts this AIR-only
    // program too; route receipts distinguish its execution path from the JIT.
    assert_eq!(plain.status, jit.status);
    assert!(plain.stderr.starts_with("engine: clif-jit\n"), "{plain:?}");
    assert!(jit.stderr.starts_with("engine: clif-jit\n"), "{jit:?}");
    assert_eq!(plain.stdout, jit.stdout, "stdout");
    assert_eq!(plain.stderr, jit.stderr, "stderr");
    assert_eq!(runner.status, Some(0), "{:?}", runner.stderr);
    assert_eq!(runner.stdout, plain.stdout);
    assert!(runner.stderr.starts_with("engine: interpreter\n"));
    assert_eq!(plain.stdout, b"42\n");
}

/// An interpreter-only run option is refused without `--device interpreter`, naming the reason;
/// with the explicit reference device it runs on the interpreter.
#[test]
fn plain_run_with_shuffle_seed_is_refused_naming_the_interpreter_reason() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("hello.fab");
    fs::write(&source, r#"main { print "hello" }"#).expect("fixture");
    let plain = outcome(faber().args(["run", "--shuffle-seed", "0"]).arg(&source));
    assert_eq!(plain.status, Some(69), "{plain:?}");
    assert!(plain.stdout.is_empty(), "{plain:?}");
    assert!(
        has_diagnostic_identity(&plain.stderr, "error[E0051]"),
        "{}",
        plain.stderr
    );
    let reason = faber_cli::engine_route::HostFallback::ShuffleSeed;
    let diagnostic = faber_cli::engine_route::host_interpreter_diagnostic(&reason);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::EngineRefused));
    assert!(diagnostic.args.iter().any(|arg| {
        arg.name == "detail" && arg.value == "--shuffle-seed needs the interpreter"
    }));
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter", "--shuffle-seed", "0"])
            .arg(&source),
    );
    assert_eq!(runner.status, Some(0), "{runner:?}");
    assert_eq!(runner.stdout, b"hello\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !runner.stderr.contains("E0051") && !runner.stderr.contains("E0052"),
        "{}",
        runner.stderr
    );
}

/// A trap on clif-jit owns its process: the program's output appears once and
/// the exit status is the trap's own, never a second run on the runner.
#[test]
fn a_program_that_traps_on_clif_jit_is_not_rerun() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("trap.fab");
    fs::write(
        &source,
        "main {\n    let list<int> xs ← [10, 20, 30]\n    mut int n ← 9\n    print \"before\"\n    print xs[n]\n}\n",
    )
    .expect("fixture");
    let plain = outcome(faber().arg("run").arg(&source));
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(plain.status, Some(70), "{plain:?}");
    assert_eq!(plain.stdout, b"before\n", "the trap output appears once");
    assert_eq!(plain.status, jit.status);
    assert_eq!(plain.stdout, jit.stdout);
    let trap_line = |stderr: &str| {
        stderr
            .lines()
            .find(|line| line.starts_with("error:"))
            .map(str::to_owned)
    };
    assert_eq!(
        trap_line(&plain.stderr).as_deref(),
        Some("error: array index out of bounds")
    );
    assert_eq!(trap_line(&plain.stderr), trap_line(&jit.stderr));
}

/// Device runs with `interpreter` stay on the interpreter regardless of the default engine.
#[test]
fn device_reference_runs_on_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("trap.fab");
    fs::write(
        &source,
        "main {\n    let list<int> xs ← [10, 20, 30]\n    mut int n ← 9\n    print \"before\"\n    print xs[n]\n}\n",
    )
    .expect("fixture");
    let reference = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(reference.status, Some(70));
    assert_eq!(reference.stdout, b"before\n");
    assert!(
        !reference
            .stderr
            .lines()
            .any(|line| line.starts_with("warning[")),
        "the reference route prints no compile-lane warnings: {}",
        reference.stderr
    );
}

#[test]
fn kernel_free_files_and_packages_run_in_host_mode_under_explicit_devices() {
    let dir = tempfile::tempdir().expect("scratch");
    let source_text = "main {\n    print \"host path\"\n}\n";
    let file = dir.path().join("single.fab");
    fs::write(&file, source_text).expect("single-file source");

    let package = dir.path().join("package");
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("package source directory");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"kernel-free\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("package manifest");
    fs::write(source_dir.join("main.fab"), source_text).expect("package entry");

    for input in [&file, &package] {
        let reference = outcome(faber().args(["run", "--device", "interpreter"]).arg(input));
        assert_eq!(reference.status, Some(0), "reference: {}", reference.stderr);
        assert_eq!(reference.stdout, b"host path\n");
        for device in ["cpu", "metal", "cuda"] {
            let result = outcome(
                faber()
                    .args(["run", "--debug", "--device", device])
                    .arg(input),
            );
            assert_eq!(result.status, Some(0), "{device}: {}", result.stderr);
            assert_eq!(result.stdout, reference.stdout, "{device} stdout");
            assert!(
                result.stderr.contains("debug: engine: clif-jit (default)"),
                "{device} uses the default host engine without opening a device: {}",
                result.stderr
            );
        }
    }
}

/// A kernel-declaring input keeps the `auto` device route (the in-process
/// device session, whose host lane is the runner): the clif lane would run
/// the kernel-less exemplar to a silent success, so any nonzero plain run
/// proves the default engine did not take it. On a Metal host the device
/// session answers (`PKG001` no entry function); on a host with no admitted
/// device `auto` fails closed — both nonzero, never the JIT's silent 0.
// The device route and the `corpus/cuda` exemplum are device-lane surface,
// so the probe compiles out of the public cut with that lane.
#[cfg(feature = "device-runtime")]
#[test]
fn kernel_declaring_inputs_keep_the_device_route() {
    let source = root().join("corpus/reference/kernel/cuda/addita-proof.fab");
    let plain = outcome(faber().arg("run").arg(&source));
    let entryless_jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--device", "cpu"])
            .arg(&source),
    );
    assert_eq!(entryless_jit.status, Some(70), "{entryless_jit:?}");
    assert!(
        entryless_jit.stderr.contains("no entry function"),
        "{entryless_jit:?}"
    );

    // The source exemplum declares a kernel but no entry. Add an empty entry for the explicit JIT
    // route so this also proves the CPU device path accepts the whole-tensor kernel declaration.
    let (_workspace, executable) = with_empty_entry(&source);
    let jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--device", "cpu"])
            .arg(&executable),
    );
    assert_eq!(jit.status, Some(0), "{:?}", jit.stderr);
    assert!(jit.stdout.is_empty());
    assert!(lane_notes(&jit.stderr).is_empty(), "{}", jit.stderr);
    assert!(!has_diagnostic_identity(&jit.stderr, "error[E0052]"));
    assert_ne!(plain.status, Some(0), "{plain:?}");
}

/// Two input shapes the JIT serves through package preparation, as the interpreter does: an
/// `@ cli` program's options bind from the program arguments (the JIT would otherwise run them
/// with defaults), and a lone `.fab` file that imports a sibling module links through the
/// package route (the single-file clif compile resolves no file imports). Both run on the JIT,
/// where any interpreter landing would be refused, and complete with the bound values.
/// Pinned end to end by `run_integration_test.rs`
/// (`run_cli_root_*_option_executes_without_cargo_or_rust_emit`,
/// `run_import_cycle_failure_does_not_emit_rust`); this is the engine-side statement of the
/// same contracts.
#[cfg(feature = "device-runtime")]
#[test]
fn cli_options_and_file_imports_bind_on_the_jit() {
    let dir = tempfile::tempdir().expect("scratch");
    let cli = dir.path().join("tool.fab");
    fs::write(
        &cli,
        "@ cli \"tool\"\n@ option verbose long \"verbose\" type bool\nmain args args {\n  print args.verbose\n}\n",
    )
    .expect("fixture");
    let plain = outcome(faber().args(["run"]).arg(&cli).args(["--", "--verbose"]));
    assert_eq!(plain.status, Some(0), "{plain:?}");
    assert_eq!(plain.stdout, b"true\n", "the option value must bind");
    assert!(host_notes(&plain.stderr).is_empty(), "{plain:?}");

    let imported = dir.path().join("main.fab");
    fs::write(
        &imported,
        "import from \"./jobs\" jobs\n\nmain {\n    print jobs.answer()\n}\n",
    )
    .expect("entry");
    fs::write(
        dir.path().join("jobs.fab"),
        "@ public\nfn answer() → int { return 42 }\n",
    )
    .expect("sibling");
    let plain = outcome(faber().args(["run"]).arg(&imported));
    assert_eq!(plain.status, Some(0), "{plain:?}");
    assert_eq!(plain.stdout, b"42\n", "the sibling import must link");
    assert!(host_notes(&plain.stderr).is_empty(), "{plain:?}");
}

/// The `--debug` engine line names an accepted JIT run. A declined host program instead fails
/// before its output, and the same source runs quietly when the interpreter is explicitly asked
/// for with `--device interpreter`.
#[test]
fn the_engine_note_lives_behind_debug_on_stderr() {
    let dir = tempfile::tempdir().expect("scratch");
    let accepted = dir.path().join("hello.fab");
    fs::write(&accepted, "main {\n    print \"hello\"\n}\n").expect("fixture");
    let noted = outcome(faber().args(["run", "--debug"]).arg(&accepted));
    assert_eq!(noted.status, Some(0));
    assert_eq!(noted.stdout, b"hello\n");
    assert!(
        noted.stderr.contains("debug: engine: clif-jit (default)"),
        "{}",
        noted.stderr
    );

    let declined = dir.path().join("declined.fab");
    fs::write(&declined, DECLINED_PROGRAM).expect("fixture");
    for flags in [&["run"][..], &["run", "--debug"][..]] {
        let refusal = outcome(faber().args(flags).arg(&declined));
        assert_eq!(refusal.status, Some(69), "{refusal:?}");
        assert!(
            refusal.stdout.is_empty(),
            "the program never ran: {refusal:?}"
        );
        assert!(has_diagnostic_identity(&refusal.stderr, "error[E0051]"));
        assert!(
            host_notes(&refusal.stderr).is_empty(),
            "an error, not a note"
        );
    }

    let reference = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&declined),
    );
    assert_eq!(reference.status, Some(0), "{reference:?}");
    assert_eq!(reference.stdout, b"salve\n1\nvale\n");
    assert!(
        reference
            .stderr
            .lines()
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
            .all(|line| !line.contains("E0051") && !line.contains("E0052"))
    );
}

/// A package whose host JIT decline is pinned by the Sermo runtime calls.
fn declined_package(dir: &Path, manifest_extra: &str) -> PathBuf {
    let package = dir.join("declined");
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("package source directory");
    fs::write(
        package.join("faber.toml"),
        format!(
            "[package]\nname = \"declined\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n{manifest_extra}"
        ),
    )
    .expect("package manifest");
    fs::write(source_dir.join("main.fab"), DECLINED_PROGRAM).expect("package entry");
    package
}

/// `--device interpreter` is the interpreter by request: it prints no engine note, with or without
/// the other interpreter-only options.
#[test]
fn the_oracle_route_prints_no_engine_note() {
    let dir = tempfile::tempdir().expect("scratch");
    let package = declined_package(dir.path(), "");
    for extra in [&[][..], &["--stats"][..], &["--shuffle-seed", "5"][..]] {
        let result = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .args(extra)
                .arg(&package),
        );
        assert_eq!(result.status, Some(0), "{extra:?}: {result:?}");
        assert!(
            result
                .stderr
                .lines()
                // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
                .all(|line| !line.contains("E0051") && !line.contains("E0052")),
            "{extra:?}: {}",
            result.stderr
        );
    }
}

/// A source that does not compile is not an engine fallback: the interpreter route reports the
/// error and no note precedes it.
#[test]
fn a_source_error_is_reported_without_an_engine_note() {
    let dir = tempfile::tempdir().expect("scratch");
    let broken = dir.path().join("broken.fab");
    fs::write(&broken, "main {\n    print undefined_name\n}\n").expect("fixture");
    let result = outcome(faber().arg("run").arg(&broken));
    assert_eq!(result.status, Some(65), "{result:?}");
    assert!(
        result
            .stderr
            .lines()
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
            .all(|line| !line.contains("E0051") && !line.contains("E0052")),
        "{}",
        result.stderr
    );
}

/// Every route to the interpreter without `--device interpreter` is refused with its reason, exit
/// status 69 and no program output (zero interpreter fallback); a run the JIT accepts is
/// unaffected.
#[test]
fn every_interpreter_landing_is_refused_with_its_reason() {
    let dir = tempfile::tempdir().expect("scratch");
    let hello = dir.path().join("hello.fab");
    fs::write(&hello, "main {\n    print \"hello\"\n}\n").expect("fixture");
    let declined = declined_package(dir.path(), "");

    let mut cases: Vec<(&str, Outcome, &str)> = Vec::new();
    #[cfg(feature = "device-runtime")]
    cases.push((
        "jit decline",
        outcome(faber().args(["run"]).arg(&declined)),
        "clif-jit",
    ));
    cases.extend([
        (
            "stats",
            outcome(faber().args(["run", "--stats"]).arg(&declined)),
            "--stats",
        ),
        (
            "shuffle seed",
            outcome(faber().args(["run", "--shuffle-seed", "3"]).arg(&hello)),
            "--shuffle-seed",
        ),
    ]);
    for (name, result, argument) in cases {
        assert_eq!(result.status, Some(69), "{name}: {result:?}");
        assert!(result.stdout.is_empty(), "{name}: the program never ran");
        assert!(host_notes(&result.stderr).is_empty(), "{name}: no note");
        let refusal = result
            .stderr
            .lines()
            .find(|line| line.starts_with("error[E0051]"))
            .unwrap_or_else(|| panic!("{name}: the refusal line: {}", result.stderr));
        assert!(refusal.contains(argument), "{name}: {refusal}");
        assert_host_guidance(&result.stderr);
    }

    let accepted = outcome(faber().args(["run"]).arg(&hello));
    assert_eq!(accepted.status, Some(0), "{accepted:?}");
    assert_eq!(accepted.stdout, b"hello\n");
    assert!(
        accepted
            .stderr
            .lines()
            .any(|line| line == "engine: clif-jit"),
        "accepted JIT route is named: {}",
        accepted.stderr
    );
}

/// A real external-call decline must report the gap and guidance for this build.
#[test]
fn external_call_refusal_uses_available_interpreter_guidance() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("sink.fab");
    fs::write(&source, "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"hello-sink\\n\"\n}\n").expect("fixture");
    for args in [&["run"][..], &["run", "--device", "cpu"][..]] {
        let result = outcome(faber().args(args).arg(&source));
        assert_eq!(result.status, Some(69), "{args:?}: {result:?}");
        assert!(result.stdout.is_empty(), "{args:?}: {result:?}");
        assert!(
            result.stderr.starts_with("error[E0051]"),
            "{args:?}: {result:?}"
        );
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
        assert!(
            result.stderr.contains("external definition call"),
            "{args:?}: {result:?}"
        );
        assert_host_guidance(&result.stderr);
    }
}

fn assert_host_guidance(stderr: &str) {
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    if cfg!(feature = "interpreter") {
        assert!(
            stderr.contains("pass `--device interpreter` to run on the interpreter"),
            "{stderr}"
        );
    } else {
        assert!(
            stderr.contains(
                "this faber build has no interpreter; rebuild with feature `interpreter`"
            ),
            "{stderr}"
        );
        assert!(!stderr.contains("--device interpreter"), "{stderr}");
    }
}

/// Command strings and the REPL run only on the MIR interpreter, so they run only with
/// `--device interpreter`; without it they are refused before any source is evaluated.
#[test]
fn command_strings_and_the_repl_need_the_reference_device() {
    let refused = outcome(faber().args(["-c", "print 1"]));
    assert_eq!(refused.status, Some(69), "{refused:?}");
    assert!(refused.stdout.is_empty(), "{refused:?}");
    assert!(
        refused.stderr.starts_with("error[E0051]"),
        "{}",
        refused.stderr
    );
    assert_host_guidance(&refused.stderr);
    let accepted = outcome(faber().args(["--device", "interpreter", "-c", "print 1"]));
    assert_eq!(accepted.status, Some(0), "{accepted:?}");
    assert_eq!(accepted.stdout, b"1\n");

    let repl = outcome(faber().arg("repl"));
    assert_eq!(repl.status, Some(69), "{repl:?}");
    assert!(repl.stdout.is_empty(), "{repl:?}");
    let repl = outcome(faber().args(["repl", "--device", "interpreter"]));
    assert_eq!(repl.status, Some(0), "{repl:?}");
}

/// `--strict-engine` and the `[run]` manifest table are gone: there is no policy to choose.
#[test]
fn the_retired_strict_engine_switches_are_rejected() {
    let dir = tempfile::tempdir().expect("scratch");
    let hello = dir.path().join("hello.fab");
    fs::write(&hello, "main {\n    print \"hello\"\n}\n").expect("fixture");
    let flag = outcome(faber().args(["run", "--strict-engine"]).arg(&hello));
    assert_eq!(flag.status, Some(64), "{flag:?}");
    assert!(flag.stdout.is_empty(), "{flag:?}");

    let package = declined_package(dir.path(), "\n[run]\nstrict-engine = true\n");
    let manifest = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&package),
    );
    assert_ne!(manifest.status, Some(0), "{manifest:?}");
    assert!(manifest.stdout.is_empty(), "{manifest:?}");
}

/// A `wrapping<u64>` program (a SplitMix counter hash: constants above `i64::MAX`, wrapping
/// multiplication and addition, unsigned shifts, a remainder taken through the unbounded integer)
/// runs on the JIT with no fallback, and prints what the oracle prints.
#[test]
fn a_wrapping_u64_hash_runs_on_the_jit_like_the_oracle() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("hash.fab");
    fs::write(
        &source,
        r#"const wrapping<u64> GAMMA = 11400714819323198485

const wrapping<u64> MULT1 = 13787848793156543929

const wrapping<u64> MULT2 = 10723151780598845931

fn mix(wrapping<u64> z0) → wrapping<u64> {
    mut wrapping<u64> z ← z0 + GAMMA
    z ← z ⊻ z ⇒ 30
    z ← z * MULT1
    z ← z ⊻ z ⇒ 27
    z ← z * MULT2
    return z ⊻ z ⇒ 31
}

fn bucket(wrapping<u64> h, int m) → int {
    let inf r ← (h ↦ inf) % (m ↦ inf)
    return r ↦ int ⊥ 0
}

main {
    mut wrapping<u64> h ← 20261028 ↦ wrapping<u64>
    for range 0 ‥ 4 let tick {
        h ← mix(h ⊻ (tick ↦ wrapping<u64>))
        print h
        print bucket(h, 200000001)
    }
    print h ≻ GAMMA
}
"#,
    )
    .expect("fixture");
    let oracle = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    let strict = outcome(faber().args(["run"]).arg(&source));
    assert_eq!(strict.status, Some(0), "{strict:?}");
    assert_eq!(strict.stdout, oracle.stdout, "stdout");
    assert!(
        strict.stderr.lines().any(|line| line == "engine: clif-jit"),
        "accepted strict JIT route is named: {}",
        strict.stderr
    );
    assert_eq!(oracle.stdout.iter().filter(|b| **b == b'\n').count(), 9);
}

#[cfg(feature = "device-runtime")]
#[test]
fn explicit_clif_jit_kernel_route_honors_cpu_workers_and_partitions() {
    let package = root().join("corpus/device/cpu-proba-kernels");
    let oracle = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&package),
    );
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    assert_eq!(oracle.stdout, b"1001000.0\n");

    for (shape, expected) in [
        (
            &["--device", "cpu", "--threads", "3", "--partitions", "2"][..],
            "kernels: cpu, 3 workers, 2 partitions",
        ),
        (
            &["--device", "cpu", "--threads", "1", "--partitions", "2"][..],
            "kernels: cpu, 1 workers, 2 partitions",
        ),
    ] {
        let result = outcome(
            faber()
                .args(["run", "--target", "clif-jit"])
                .args(shape)
                .arg(&package),
        );
        assert_eq!(result.status, Some(0), "{shape:?}: {result:?}");
        assert_eq!(result.stdout, oracle.stdout, "{shape:?}: stdout");
        assert!(
            result.stderr.lines().any(|line| line.starts_with(expected)),
            "{shape:?}: expected worker receipt `{expected}`, got: {}",
            result.stderr
        );
    }
}

#[cfg(feature = "device-runtime")]
#[test]
fn explicit_clif_jit_refuses_reference_for_kernel_packages() {
    let package = root().join("corpus/device/cpu-proba-kernels");
    let result = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--device", "interpreter"])
            .arg(&package),
    );
    assert_eq!(result.status, Some(64), "{result:?}");
    assert!(
        result.stdout.is_empty(),
        "the kernel package never ran: {result:?}"
    );
    assert!(
        has_diagnostic_identity(&result.stderr, "error[E0470]"),
        "the unsupported route has a stable diagnostic identity: {result:?}"
    );
}

/// A program that declares kernels runs its host half on the JIT by default, on the device the
/// run selects with the worker and partition shape it asks for, and prints what the interpreted
/// host prints. The device receipt appears once.
#[cfg(feature = "device-runtime")]
#[test]
fn kernel_package_default_route_runs_its_host_on_the_jit() {
    let package = root().join("corpus/device/cpu-proba-kernels");
    let oracle = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&package),
    );
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    assert_eq!(oracle.stdout, b"1001000.0\n");
    for shape in [
        &["--device", "cpu"][..],
        &["--device", "cpu", "--threads", "3", "--partitions", "2"][..],
    ] {
        let result = outcome(faber().args(["run", "--debug"]).args(shape).arg(&package));
        assert_eq!(result.status, Some(0), "{shape:?}: {result:?}");
        assert_eq!(result.stdout, oracle.stdout, "{shape:?}: stdout");
        assert!(
            result
                .stderr
                .contains("debug: engine: clif-jit (default, device bridge)"),
            "{shape:?}: the host half ran on the JIT: {}",
            result.stderr
        );
        assert!(
            host_notes(&result.stderr).is_empty(),
            "{shape:?}: no fallback"
        );
        assert_eq!(
            result
                .stderr
                .lines()
                .filter(|line| line.starts_with("device: selected backend `cpu`"))
                .count(),
            1,
            "{shape:?}: one device receipt: {}",
            result.stderr
        );
    }
    // `--threads` still belongs to the cpu device alone.
    let misuse = outcome(
        faber()
            .args(["run", "--device", "interpreter", "--threads", "2"])
            .arg(&package),
    );
    assert_eq!(misuse.status, Some(64), "{misuse:?}");
}

/// The host half of a kernel program reads tensor extents on the JIT: `shape()` indexing and
/// the size parameters of a shape-generic function (`R * C`) go through the device bridge, and
/// `main args argv` reads the program arguments through the bridge's `processus::argv`. Both
/// print what the interpreted host prints, with no interpreter note for the host half.
#[cfg(feature = "device-runtime")]
#[test]
fn kernel_host_tensor_extents_and_argv_run_on_the_jit() {
    let dir = tempfile::tempdir().expect("scratch");
    let shapes = dir.path().join("shapes.fab");
    fs::write(
        &shapes,
        r#"@ kernel
@ public
fn scale_into(tensor<f32, [4]> input, f32 factor, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let e {
        output[[i]] ← input[[i]] * factor
    }
}

fn rows<size R, size C>(tensor<f32, [R, C]> grid) → int {
    return grid.shape()[0]
}

fn cells<size R, size C>(tensor<f32, [R, C]> grid) → int {
    return R * C
}

fn width<size R, size C>(tensor<f32, [R, C]> grid) → int {
    return C
}

main {
    mut tf32[4] input ← tf32[4] {}
    for range 0 ‥ 4 let i {
        input[[i]] ← ((i + 1) * (i + 1)) ↦ f32
    }
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
    print output[[3]]
    let tensor<f32, [2, 3]> grid ← tf32[2, 3] {}
    print rows(grid)
    print cells(grid)
    print width(grid)
}
"#,
    )
    .expect("fixture");
    let arguments = dir.path().join("arguments.fab");
    fs::write(
        &arguments,
        r#"@ kernel
@ public
fn scale_into(tensor<f32, [4]> input, f32 factor, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let e {
        output[[i]] ← input[[i]] * factor
    }
}

main args argv {
    mut tf32[4] input ← tf32[4] {}
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
    print argv.length()
    for from argv let word {
        print word
    }
}
"#,
    )
    .expect("fixture");
    for (name, source, program_args) in [
        ("shapes", &shapes, &[][..]),
        ("arguments", &arguments, &["--", "a", "bb"][..]),
    ] {
        let oracle = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(source)
                .args(program_args),
        );
        assert_eq!(oracle.status, Some(0), "{name}: {oracle:?}");
        let result = outcome(
            faber()
                .args(["run", "--debug", "--device", "cpu"])
                .arg(source)
                .args(program_args),
        );
        assert_eq!(result.status, Some(0), "{name}: {result:?}");
        assert_eq!(result.stdout, oracle.stdout, "{name}: stdout");
        assert!(
            result
                .stderr
                .contains("debug: engine: clif-jit (default, device bridge)"),
            "{name}: the host half ran on the JIT: {}",
            result.stderr
        );
        assert!(
            host_notes(&result.stderr).is_empty(),
            "{name}: no host fallback: {}",
            result.stderr
        );
    }
}

/// The counters the bridge prints under `--debug`: `(created, freed, peak)`.
#[cfg(feature = "device-runtime")]
fn bridge_tensor_counters(stderr: &str) -> (u64, u64, u64) {
    let line = stderr
        .lines()
        .find_map(|line| line.strip_prefix("debug: device bridge tensors: "))
        .unwrap_or_else(|| panic!("no bridge counters in: {stderr}"));
    let field = |name: &str| -> u64 {
        line.split(", ")
            .find_map(|part| part.strip_prefix(name))
            .and_then(|digits| digits.trim().parse().ok())
            .unwrap_or_else(|| panic!("no `{name}` in: {line}"))
    };
    (field("created "), field("freed "), field("peak "))
}

/// A host loop on the JIT frees the tensors it drops. Each pass makes a scratch tensor, hands it to
/// a kernel and reads it back, so a bridge that never released handles would register one tensor
/// per pass and make every later dispatch walk them all. The registry's peak must not follow the
/// pass count, tensors the loop keeps (in a slot, and in a list) must stay readable across every
/// collection, and the output is the interpreter's.
#[cfg(feature = "device-runtime")]
#[test]
fn a_long_host_loop_holds_a_bounded_number_of_bridge_tensors() {
    let dir = tempfile::tempdir().expect("scratch");
    let program = |passes: u32| {
        // Four tensors are kept however long the loop runs, so what the registry must hold is the
        // same at every length.
        let stride = passes / 4;
        format!(
            r#"@ kernel
@ public
fn scale_into(tensor<f32, [4]> input, f32 factor, mut tensor<f32, [4]> output) → void {{
    for from input at [i] thread lane let e {{
        output[[i]] ← input[[i]] * factor
    }}
}}

fn step(tf32[4] input, f32 factor) → tf32[4] {{
    mut tf32[4] output ← tf32[4] {{}}
    scale_into(input, factor, mut output)
    return output
}}

main {{
    mut tf32[4] input ← tf32[4] {{}}
    input[[2]] ← 4.0
    mut list<tf32[4]> kept ← empty
    mut f32 total ← 0.0
    let f32 zero ← 0.0
    for range 0 ‥ {passes} let i {{
        let tf32[4] made ← step(input, 2.0)
        total ← total + made[[2]] coalesce zero
        if i % {stride} ≡ 0 then kept.append(made)
    }}
    for from kept let held {{
        total ← total + held[[2]] coalesce zero
    }}
    print total
}}
"#
        )
    };
    let mut peaks = Vec::new();
    for passes in [1_000u32, 4_000] {
        let source = dir.path().join(format!("loop{passes}.fab"));
        fs::write(&source, program(passes)).expect("fixture");
        let oracle = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(&source),
        );
        assert_eq!(oracle.status, Some(0), "{passes}: {oracle:?}");
        let result = outcome(
            faber()
                .args(["run", "--debug", "--device", "cpu"])
                .arg(&source),
        );
        assert_eq!(result.status, Some(0), "{passes}: {result:?}");
        assert_eq!(result.stdout, oracle.stdout, "{passes}: stdout");
        assert!(
            result
                .stderr
                .contains("debug: engine: clif-jit (default, device bridge)"),
            "{passes}: the host half ran on the JIT: {}",
            result.stderr
        );
        assert!(
            host_notes(&result.stderr).is_empty(),
            "{passes}: no host fallback: {}",
            result.stderr
        );
        let (created, freed, peak) = bridge_tensor_counters(&result.stderr);
        assert!(
            created >= u64::from(passes) * 2,
            "{passes}: the loop registered its tensors: {created}"
        );
        assert!(
            freed + 200 >= created,
            "{passes}: the dropped tensors were freed, not kept: created {created}, freed {freed}"
        );
        assert!(
            peak <= 200,
            "{passes}: the registry held {peak} tensors at once"
        );
        peaks.push(peak);
    }
    assert!(
        peaks[1] <= peaks[0] + 8,
        "four times the passes held more tensors at once: {peaks:?}"
    );
}

/// A kernel fault is reported before any later host effect, on every route. The faulting launch
/// is queued, not yet read back, when the program reaches a console write (a conversation the
/// JIT host lowers natively) or a file write (a conversation it handles through its bridge); neither
/// may happen after a fault. The clean input proves each program does write.
#[cfg(feature = "device-runtime")]
#[test]
fn a_kernel_fault_is_reported_before_a_later_host_effect() {
    let dir = tempfile::tempdir().expect("scratch");
    let written = dir.path().join("effect.out");
    let program = |effect: &str, helper: &str| {
        format!(
            r#"@ kernel
@ public
fn poke(tensor<f32, [4]> src, i32 write, mut tensor<f32, [8]> dst) → void {{
    let i32 lo ← 0
    let i32 hi ← 4
    for range lo‥hi let k {{
        dst[k + write] ← src[k] * 2.0
    }}
}}

{helper}

@ cli "fault-effect"
@ operand int write
main args args {{
    let int write ← args.write
    mut tensor<f32, [4]> src ← tf32[4] {{}}
    src[[1]] ← 1.5
    mut tensor<f32, [8]> dst ← tf32[8] {{}}
    poke(src, write ↦ i32, mut dst)
    {effect}
    print "after"
}}
"#
        )
    };
    let console = dir.path().join("console.fab");
    fs::write(
        &console,
        program(
            "do {\n        say(\"effect\")\n    }\n    catch err {\n        print \"failed\"\n    }",
            "fn say(string msg) → void ⇥ value {\n    return call 'consolum:dic' (msg + \"\\n\") ↦ void\n}",
        ),
    )
    .expect("fixture");
    let file = dir.path().join("file.fab");
    fs::write(
        &file,
        program(
            &format!("put(\"{}\", \"written\")", written.display()),
            "fn put(string path, string data) → void ⇥ value {\n    return call 'solum:scribe' ([path, data]) ↦ void\n}",
        ),
    )
    .expect("fixture");

    // Console write: the JIT host lowers it, so strict mode holds.
    let clean = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&console)
            .args(["--", "0"]),
    );
    assert_eq!(clean.status, Some(0), "{clean:?}");
    assert_eq!(clean.stdout, b"effect\nafter\n", "{clean:?}");
    let faulted = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&console)
            .args(["--", "5"]),
    );
    assert_eq!(faulted.status, Some(70), "{faulted:?}");
    assert_eq!(
        faulted.stdout, b"",
        "no effect before the fault: {faulted:?}"
    );
    assert_eq!(
        faulted.stderr.matches("error[E0474]").count(),
        1,
        "{}",
        faulted.stderr
    );

    // File write: the JIT handles the operation through its host bridge.
    let clean = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&file)
            .args(["--", "0"]),
    );
    assert_eq!(clean.status, Some(0), "{clean:?}");
    assert_eq!(
        fs::read(&written).expect("the clean run writes"),
        b"written"
    );
    fs::remove_file(&written).expect("reset");
    let faulted = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&file)
            .args(["--", "5"]),
    );
    assert_eq!(faulted.status, Some(70), "{faulted:?}");
    assert_eq!(faulted.stdout, b"", "{faulted:?}");
    assert!(
        !written.exists(),
        "the file was written after the kernel fault: {faulted:?}"
    );
}

/// A byte list read as a tensor (`list<b8> ↦ tensor<E, dims> via le|be`) on the JIT host decodes
/// through the interpreter's own dense decoder: literal and run-time extents, both byte orders,
/// the dense element kinds, the `⊥` recovery and the caught and fatal length mismatch. The host
/// half runs on the JIT with no fallback and prints, fails and exits as the interpreter does.
#[cfg(feature = "device-runtime")]
#[test]
fn byte_lists_decode_to_bridge_tensors_like_the_interpreter() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("bytes.fab");
    fs::write(
        &source,
        r#"@ kernel
@ public
fn scale_into(tensor<f32, [4]> input, f32 factor, mut tensor<f32, [4]> output) → void {
    for from input at [i] thread lane let e {
        output[[i]] ← input[[i]] * factor
    }
}

fn matrix<size N, size K>(list<b8> raw, tensor<f32, [N]> rows, tensor<f32, [K]> cols) → tensor<f32, [N, K]> ⇥ string {
    let tensor<f32, [N, K]> loaded ← raw ↦ tensor<f32, [size N, size K]> via le
    print rows[[1]] + cols[[0]]
    return loaded
}

main {
    mut tf32[4] input ← tf32[4] {}
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
    let list<b8> floats ← [0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64] ↦ list<b8>
    let tensor<f32, [2, 2]> grid ← floats ↦ tensor<f32, [2, 2]> via le
    print grid[[0, 0]]
    print grid[[1, 1]]
    let tensor<f32, [4]> flat ← floats ↦ tensor<f32, [4]> via le
    print flat[[2]]
    let tensor<f32, [4]> swapped ← floats ↦ tensor<f32, [4]> via be
    print swapped[[0]]
    let list<b8> doubles ← [63, 240, 0, 0, 0, 0, 0, 0, 64, 4, 0, 0, 0, 0, 0, 0] ↦ list<b8>
    let tensor<f64, [2]> pair ← doubles ↦ tensor<f64, [2]> via be
    print pair[[0]]
    print pair[[1]]
    let list<b8> ints ← [1, 0, 0, 0, 255, 255, 255, 255] ↦ list<b8>
    let tensor<i32, [2]> signed ← ints ↦ tensor<i32, [2]> via le
    print signed[[0]]
    print signed[[1]]
    let list<b8> raw ← [7, 9, 250] ↦ list<b8>
    let tensor<u8, [3]> octets ← raw ↦ tensor<u8, [3]>
    print octets[[2]]
    let tensor<f32, [2]> rows ← tf32[2] {}
    let tensor<f32, [2]> cols ← tf32[2] {}
    let tensor<f32, [2, 2]> general ← matrix(floats, rows, cols)
    print general[[1, 0]]
    let tensor<f32, [4]> fallback ← tf32[4] {}
    let tensor<f32, [4]> short ← raw ↦ tensor<f32, [4]> via le ⊥ fallback
    print short[[0]]
    do {
        let tensor<f32, [4]> bad ← raw ↦ tensor<f32, [4]> via le
        print bad[[0]]
    }
    catch err {
        print err
    }
    print "before"
    let tensor<f32, [4]> fatal ← raw ↦ tensor<f32, [4]> via le
    print fatal[[0]]
    print "after"
}
"#,
    )
    .expect("fixture");
    let oracle = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(oracle.status, Some(65), "{oracle:?}");
    assert!(
        oracle.stdout.ends_with(b"before\n"),
        "the fatal mismatch ends the run: {oracle:?}"
    );
    let result = outcome(
        faber()
            .args(["run", "--debug", "--device", "cpu"])
            .arg(&source),
    );
    assert_eq!(result.status, oracle.status, "{result:?}");
    assert_eq!(result.stdout, oracle.stdout, "stdout");
    assert!(
        result
            .stderr
            .contains("debug: engine: clif-jit (default, device bridge)"),
        "the host half ran on the JIT: {}",
        result.stderr
    );
    assert!(
        host_notes(&result.stderr).is_empty(),
        "no host fallback: {}",
        result.stderr
    );
    let error_line = |text: &str| {
        text.lines()
            .find(|line| line.starts_with("error:"))
            .map(str::to_owned)
    };
    assert_eq!(error_line(&result.stderr), error_line(&oracle.stderr));
}

/// A tensor and a flat list convert both ways on the JIT host as the interpreter converts them:
/// `flatten` and `↦ list` copy the cells row-major (floats, integers, booleans, rank two), a list
/// that fills the literal shape builds the tensor, a bounded list pads out with its fill cell, and
/// a count mismatch is the conversion's recoverable failure, worded with both counts, caught by a
/// handler, recovered with `⊥`, or fatal. The host half runs on the JIT with no fallback.
#[cfg(feature = "device-runtime")]
#[test]
fn tensors_and_flat_lists_convert_like_the_interpreter() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("flat.fab");
    fs::write(
        &source,
        r#"@ kernel
@ public
fn poke(tensor<f32, [4]> src, i32 write, mut tensor<f32, [8]> dst) → void {
    let i32 lo ← 0
    let i32 hi ← 4
    for range lo‥hi let k {
        dst[k + write] ← src[k] * 2.0
    }
}

fn exact(list<i32> cells) → tensor<i32, [2, 2]> ⇥ string {
    let tensor<i32, [2, 2]> grid ← cells ↦ tensor<i32, [2, 2]>
    return grid
}

main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    src[[1]] ← 1.5
    src[[3]] ← 2.5
    mut tensor<f32, [8]> dst ← tf32[8] {}
    poke(src, 0 ↦ i32, mut dst)
    let list<f32> flat ← dst.flatten()
    print flat
    print flat.length()
    let list<f32> viaconv ← dst ↦ list<f32>
    print viaconv ≡ flat
    mut list<i32> cells ← empty
    cells.append(1 ↦ i32)
    cells.append(2 ↦ i32)
    cells.append(3 ↦ i32)
    cells.append(4 ↦ i32)
    do {
        let tensor<i32, [2, 2]> grid ← exact(cells)
        print grid[[1, 0]]
        let list<i32> back ← grid.flatten()
        print back
    }
    catch err {
        print err
    }
    cells.append(5 ↦ i32)
    do {
        let tensor<i32, [2, 2]> grid ← exact(cells)
        print grid[[1, 0]]
    }
    catch err {
        print err
    }
    mut list<bool> flags ← empty
    flags.append(true)
    flags.append(false)
    let tensor<bool, [2]> mask ← flags ↦ tensor<bool, [2]>
    print mask[[0]]
    print mask.flatten()
    mut list<f64> wide ← empty
    wide.append(0.5)
    wide.append(1.25)
    let tensor<f64, [2]> pair ← wide ↦ tensor<f64, [2]>
    print pair.flatten()
    mut list<f32, size 8> bounded ← empty
    bounded.append(1.0)
    bounded.append(2.0)
    let tensor<f32, [8]> padded ← bounded ↦ tensor<f32, [8]> ⊥ 9.0
    print padded.flatten()
    let tensor<f32, [4]> fallback ← tf32[4] {}
    mut list<f32> short ← empty
    short.append(1.0)
    let tensor<f32, [4]> rescued ← short ↦ tensor<f32, [4]> ⊥ fallback
    print rescued[[0]]
    print "before"
    let tensor<f32, [4]> fatal ← short ↦ tensor<f32, [4]>
    print fatal[[0]]
    print "after"
}
"#,
    )
    .expect("fixture");
    let oracle = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(oracle.status, Some(65), "{oracle:?}");
    assert!(
        oracle.stdout.ends_with(b"before\n"),
        "the fatal mismatch ends the run: {oracle:?}"
    );
    let result = outcome(faber().args(["run", "--device", "cpu"]).arg(&source));
    assert_eq!(result.status, oracle.status, "{result:?}");
    assert_eq!(result.stdout, oracle.stdout, "stdout");
    let error_line = |text: &str| {
        text.lines()
            .find(|line| line.starts_with("error:"))
            .map(str::to_owned)
    };
    assert_eq!(error_line(&result.stderr), error_line(&oracle.stderr));
    assert!(
        error_line(&oracle.stderr).is_some_and(|line| line.contains("expected 4 elements, got 1")),
        "{}",
        oracle.stderr
    );
}

/// A kernel fault reaches the program at the first thing that observes the launch's output, and
/// not before: the JIT host keeps kernel outputs on the device until the host looks, so a print
/// is such a look. The text printed before the launch is out, the text after it never is, the
/// run ends once with the packaged device diagnostic, and the exit status is the interpreter's.
#[cfg(feature = "device-runtime")]
#[test]
fn a_jit_host_kernel_fault_ends_the_run_before_the_next_print() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("fault.fab");
    fs::write(
        &source,
        r#"@ kernel
@ public
fn poke(tensor<f32, [4]> src, i32 write, mut tensor<f32, [8]> dst) → void {
    let i32 lo ← 0
    let i32 hi ← 4
    for range lo‥hi let k {
        dst[k + write] ← src[k] * 2.0
    }
}

@ cli "fault-order"
@ operand int write
main args args {
    let int write ← args.write
    mut tensor<f32, [4]> src ← tf32[4] {}
    src[[1]] ← 1.5
    mut tensor<f32, [8]> dst ← tf32[8] {}
    print "before"
    poke(src, write ↦ i32, mut dst)
    print "after"
}
"#,
    )
    .expect("fixture");

    // In range, the program prints both lines on the JIT route.
    let clean = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&source)
            .args(["--", "0"]),
    );
    assert_eq!(clean.status, Some(0), "{clean:?}");
    assert_eq!(clean.stdout, b"before\nafter\n", "{clean:?}");

    // One past the end of `dst`, the fault stops the run at the print after the launch.
    let faulted = outcome(
        faber()
            .args(["run", "--device", "cpu"])
            .arg(&source)
            .args(["--", "5"]),
    );
    assert_eq!(faulted.status, Some(70), "{faulted:?}");
    assert_eq!(
        faulted.stdout, b"before\n",
        "nothing printed after the fault"
    );
    assert_eq!(
        faulted.stderr.matches("error[E0474]").count(),
        1,
        "one packaged diagnostic: {}",
        faulted.stderr
    );
}

/// A whole-tensor `.softmax()` kernel has no native CPU lane executor (the lane compiler declines
/// the runtime call), so `--device cpu` refuses it by name with `ENGINE002` before the program
/// runs; `--device interpreter` still runs it on the interpreter, by request.
#[cfg(feature = "device-runtime")]
#[test]
fn a_softmax_kernel_on_the_cpu_device_is_refused_and_runs_on_the_reference() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("soft.fab");
    fs::write(
        &source,
        "@ kernel\n@ public\nfn soft(tensor<f32, [4]> x, mut tensor<f32, [4]> y) → void {\n    y ⇇ x.softmax()\n}\n\nmain {\n    let tensor<f32, [4]> x ← tf32[4] {}\n    mut tensor<f32, [4]> y ← tf32[4] {}\n    soft(x, mut y)\n    print y[[0]]\n}\n",
    )
    .expect("fixture");
    let refused = outcome(faber().args(["run", "--device", "cpu"]).arg(&source));
    assert_eq!(refused.status, Some(69), "{refused:?}");
    assert!(refused.stdout.is_empty(), "the program never ran");
    assert!(
        has_diagnostic_identity(&refused.stderr, "error[E0052]")
            && refused.stderr.contains("`soft`")
            && refused.stderr.contains("Collection(TensorSoftmax)"),
        "{}",
        refused.stderr
    );
    let reference = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(reference.status, Some(0), "{reference:?}");
    assert_eq!(reference.stdout, b"0.25\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !reference.stderr.contains("E0051") && !reference.stderr.contains("E0052"),
        "{}",
        reference.stderr
    );
}

/// A kernel program whose host half the JIT declines (this fixture's Sermo runtime call is not
/// supported by the JIT) is refused before the host program runs. An explicit reference route
/// still executes it quietly.
#[cfg(feature = "device-runtime")]
#[test]
fn a_declined_host_half_is_refused_unless_reference_was_requested() {
    let dir = tempfile::tempdir().expect("scratch");
    let written = dir.path().join("effect.out");
    let source = dir.path().join("declined.fab");
    fs::write(
        &source,
        format!(
            r#"import from "norma:fs" fsys

fn count_items(channel s) → int {{
    mut int n ← 0
    for from s.receive<string>().iterator() let item {{
        print item.data
        n ← n + 1
    }}
    return n
}}

@ kernel
@ public
fn poke(tensor<f32, [4]> src, i32 write, mut tensor<f32, [8]> dst) → void {{
    let i32 lo ← 0
    let i32 hi ← 4
    for range lo‥hi let k {{
        dst[k + write] ← src[k] * 2.0
    }}
}}

main {{
    mut tensor<f32, [4]> src ← tf32[4] {{}}
    src[[1]] ← 1.5
    mut tensor<f32, [8]> dst ← tf32[8] {{}}
    poke(src, 0 ↦ i32, mut dst)
    print dst[[1]]
    let channel s ← call 'runtime:echo' ("salve")
    let send<value> outbound ← s.send<value>()
    outbound.sink("ping")
    outbound.finish()
    print count_items(s)
    let channel second ← call 'runtime:echo' ("vale")
    let frame<string> ∪ none first ← second.receive<string>().get()
    print first?.data
    do {{
        fsys.write_file("{}", "written")
    }}
    catch err {{
        print "failed"
    }}
}}
"#,
            written.display()
        ),
    )
    .expect("fixture");
    let oracle = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    assert_eq!(oracle.stdout, b"3.0\nsalve\n1\nvale\n", "{oracle:?}");
    assert_eq!(fs::read(&written).expect("the oracle writes"), b"written");
    fs::remove_file(&written).expect("reset");

    let result = outcome(faber().args(["run", "--device", "cpu"]).arg(&source));
    assert_eq!(result.status, Some(69), "{result:?}");
    assert!(
        result.stdout.is_empty(),
        "the host program never ran: {result:?}"
    );
    assert!(!written.exists(), "the file write never ran");
    assert!(
        has_diagnostic_identity(&result.stderr, "error[E0051]"),
        "{result:?}"
    );
    assert!(
        result
            .stderr
            .contains("clif-jit declined the host half of this kernel program"),
        "{result:?}"
    );
    assert_host_guidance(&result.stderr);
    assert!(
        host_notes(&result.stderr).is_empty(),
        "an error, not a note"
    );
}

#[cfg(feature = "device-runtime")]
#[test]
fn cpu_lane_kernel_stats_do_not_print_debug_omissions() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("probe.fab");
    fs::write(
        &source,
        r#"+++
locale = "en"
+++
@ public
kernel probe<size F, size C>(tensor<f32, [F, C]> x, mut tensor<f32, [C, C]> out) → void {
    for from out at [i, j] thread lane let o {
        mut f32 cnt ← 0.0
        for range 0 ‥ F let t {
            if x[[t, i]] ≼ x[[t, j]] {
                cnt ← cnt + 1.0
            }
        }
        out[[i, j]] ← cnt
    }
}

main {
    let tensor<f32, [4, 3]> x ← tf32[4, 3] {}
    mut tensor<f32, [3, 3]> out ← tf32[3, 3] {}
    probe(x, mut out)
    print out[[0, 1]]
}
"#,
    )
    .expect("write lane-kernel program");

    let result = outcome(
        faber()
            .args(["run", "--device", "cpu", "--stats"])
            .arg(&source),
    );
    assert_eq!(result.status, Some(0), "{result:?}");
    assert!(
        String::from_utf8_lossy(&result.stdout)
            .lines()
            .any(|line| line == "4.0"),
        "the kernel output is 4.0: {result:?}"
    );
    assert!(
        !result.stderr.contains("DEBUG omitted"),
        "device image omissions must not leak to stderr: {result:?}"
    );
}

fn strict_cpu_kernel_run(source: &str, name: &str) -> Outcome {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join(format!("{name}.fab"));
    fs::write(&entry, source).expect("write kernel program");
    outcome(faber().args(["run", "--device", "cpu"]).arg(&entry))
}

fn assert_strict_cpu_jit_success(result: Outcome, construct: &str) {
    assert_eq!(result.status, Some(0), "{construct}: {result:?}");
    assert!(result.stdout.is_empty(), "{construct}: {result:?}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !result.stderr.contains("E0051"),
        "{construct} fell back from the strict JIT host: {result:?}"
    );
}

#[cfg(feature = "device-runtime")]
#[test]
fn strict_jit_runs_a_size_generic_allocating_helper() {
    let result = strict_cpu_kernel_run(
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

fn scratch<size N>(tensor<f32, [N]> like) → tensor<f32, [N]> {
    let tensor<f32, [N]> t ← tf32[N] {}
    return t
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> out ← scratch(dom)
    fill(dom, mut out)
    assert out[[0]] ≅ 1.0
}
"#,
        "allocating-generic",
    );
    assert_strict_cpu_jit_success(result, "size-generic allocation");
}

#[cfg(feature = "device-runtime")]
#[test]
fn strict_jit_passes_a_class_argument_to_a_size_generic_helper() {
    let result = strict_cpu_kernel_run(
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

class Scratch {
    let f32 value
}

fn read<size N>(Scratch s, tensor<f32, [N]> dom) → f32 {
    return s.value
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    fill(dom, mut out)
    let Scratch s ← Scratch { value = 3.5 }
    assert read(s, dom) ≅ 3.5
    assert out[[0]] ≅ 1.0
}
"#,
        "class-generic-argument",
    );
    assert_strict_cpu_jit_success(result, "class argument to a generic helper");
}

#[cfg(feature = "device-runtime")]
#[test]
fn strict_jit_writes_back_a_mutable_class_field_argument() {
    let result = strict_cpu_kernel_run(
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

class Scratch {
    mut tensor<f32, [4]> a
}

fn read<size N>(Scratch s, tensor<f32, [N]> dom) → f32 {
    return s.a[[0]]
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> own ← tf32[4] {}
    mut Scratch s ← Scratch { a = own }
    fill(dom, mut s.a)
    assert read(s, dom) ≅ 1.0
}
"#,
        "mutable-class-field",
    );
    assert_strict_cpu_jit_success(result, "mutable class-field argument");
}

fn assert_strict_metal_jit_matches_reference(source: &str, name: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join(format!("{name}.fab"));
    fs::write(&entry, source).expect("write kernel program");

    let reference = outcome(faber().args(["run", "--device", "interpreter"]).arg(&entry));
    assert_eq!(reference.status, Some(0), "{name} reference: {reference:?}");
    assert!(
        !reference.stdout.is_empty(),
        "{name} should expose its result on stdout"
    );

    let metal = outcome(faber().args(["run", "--device", "metal"]).arg(&entry));
    const METAL_RECEIPT: &str = "device: selected backend `metal` on ";
    if !metal
        .stderr
        .lines()
        .any(|line| line.starts_with(METAL_RECEIPT))
    {
        eprintln!("SKIP {name}: no Metal device ({})", metal.stderr.trim());
        return reference.stdout;
    }
    assert_eq!(metal.status, Some(0), "{name} Metal: {metal:?}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !metal.stderr.contains("E0051"),
        "{name} fell back from the strict JIT host: {metal:?}"
    );
    assert_eq!(
        metal.stdout, reference.stdout,
        "{name}: Metal output differs from --device interpreter"
    );
    reference.stdout
}

#[test]
fn strict_jit_metal_matches_reference_for_size_generic_allocating_helper() {
    assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

fn scratch<size N>(tensor<f32, [N]> like) → tensor<f32, [N]> {
    let tensor<f32, [N]> t ← tf32[N] {}
    return t
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> out ← scratch(dom)
    fill(dom, mut out)
    assert out[[0]] ≅ 1.0
    print out[[0]]
}
"#,
        "strict_jit_metal_matches_reference_allocating_generic",
    );
}

#[test]
fn strict_jit_metal_matches_reference_for_class_argument_to_generic_helper() {
    assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

class Scratch {
    let f32 value
}

fn read<size N>(Scratch s, tensor<f32, [N]> dom) → f32 {
    return s.value
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    fill(dom, mut out)
    let Scratch s ← Scratch { value = 3.5 }
    assert read(s, dom) ≅ 3.5
    assert out[[0]] ≅ 1.0
    print read(s, dom)
    print out[[0]]
}
"#,
        "strict_jit_metal_matches_reference_class_generic_argument",
    );
}

#[test]
fn strict_jit_metal_matches_reference_for_mutable_class_field_argument() {
    assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

class Scratch {
    mut tensor<f32, [4]> a
}

fn read<size N>(Scratch s, tensor<f32, [N]> dom) → f32 {
    return s.a[[0]]
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> own ← tf32[4] {}
    mut Scratch s ← Scratch { a = own }
    fill(dom, mut s.a)
    assert read(s, dom) ≅ 1.0
    print read(s, dom)
}
"#,
        "strict_jit_metal_matches_reference_mutable_class_field",
    );
}

/// A lane kernel whose tensors are all `mut` outputs takes its lane domain from the first one,
/// as a one-`mut` in-place kernel does, so it dispatches on the device instead of failing ABI
/// synthesis for want of a read-only input.
#[cfg(feature = "device-runtime")]
#[test]
fn a_lane_kernel_with_only_mut_tensors_runs_on_the_device() {
    let dir = tempfile::tempdir().expect("scratch");
    let program = dir.path().join("fill.fab");
    fs::write(
        &program,
        "@ public\nkernel fill<size C>(mut tensor<f32, [C, 4]> kc, mut tensor<f32, [C, 4]> vc) → void {\n    for from kc at [c, j] thread lane let old {\n        kc[[c, j]] ← ((c * 7 + j * 3) % 11 ↦ f32) * 0.0625\n        vc[[c, j]] ← ((c * 3 + j * 5) % 17 ↦ f32) * 0.0625\n    }\n}\n\nmain {\n    mut tensor<f32, [8, 4]> kc ← tensor<f32, [8, 4]> {}\n    mut tensor<f32, [8, 4]> vc ← tensor<f32, [8, 4]> {}\n    fill(mut kc, mut vc)\n    print kc[[1, 1]]\n    print vc[[7, 3]]\n}\n",
    )
    .expect("fixture");
    let run = outcome(faber().args(["run", "--device", "cpu"]).arg(&program));
    assert_eq!(run.status, Some(0), "{run:?}");
    // kc[1, 1] = (7 + 3) % 11 / 16; vc[7, 3] = (21 + 15) % 17 / 16.
    assert_eq!(run.stdout, b"0.625\n0.125\n", "{run:?}");
}

/// When the device session declines a kernel the host calls, the strict refusal names the
/// kernel and carries the session's reason, not an anonymous `shader function` gap.
#[cfg(feature = "device-runtime")]
#[test]
fn a_declined_kernel_is_named_in_the_strict_refusal() {
    let dir = tempfile::tempdir().expect("scratch");
    let program = dir.path().join("declined.fab");
    fs::write(
        &program,
        "@ public\nkernel good(tensor<f32, [4]> a, mut tensor<f32, [4]> b) → void {\n    for from a at [i] thread lane let v {\n        b[[i]] ← v + 1.0\n    }\n}\n\n@ public\nkernel bad(tensor<f32, [4]> a, mut tensor<f32, [4]> b, mut tensor<f32, [4]> c) → void {\n    b ⇇ a + a\n    c ⇇ b + a\n}\n\nmain {\n    let tensor<f32, [4]> a ← tensor<f32, [4]> {}\n    mut tensor<f32, [4]> b ← tensor<f32, [4]> {}\n    mut tensor<f32, [4]> c ← tensor<f32, [4]> {}\n    good(a, mut b)\n    bad(a, mut b, mut c)\n    print b[[0]]\n}\n",
    )
    .expect("fixture");
    let refusal = outcome(faber().args(["run", "--device", "cpu"]).arg(&program));
    assert_eq!(refusal.status, Some(69), "{refusal:?}");
    assert!(
        refusal.stdout.is_empty(),
        "the program never ran: {refusal:?}"
    );
    assert_eq!(first_error_code(&refusal.stderr), Some("E0051"));
    assert!(
        has_diagnostic_identity(&refusal.stderr, "error[E0051]"),
        "{refusal:?}"
    );
    assert!(
        refusal.stderr.contains("kernel `bad`"),
        "the actual refusal names the declined kernel: {refusal:?}"
    );
    assert!(
        refusal.stderr.contains("reads its output parameter"),
        "the actual refusal preserves the write-only output decline reason: {refusal:?}"
    );
}

/// A generic kernel whose body writes with `⇇` and lives in another module of the package is
/// instantiated from its template at package level. The template takes the device form in its own
/// unit, so the `⇇` is the output-buffer store the matmul recipe writes rather than a host copy
/// that no device recipe accepts, and the imported GEMV runs on Metal like a local one.
#[test]
fn an_imported_generic_glyph_kernel_runs_on_metal() {
    let dir = tempfile::tempdir().expect("scratch");
    let package = dir.path();
    fs::create_dir_all(package.join("src")).expect("source directory");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"glyph-import\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    fs::write(
        package.join("src/ops.fab"),
        "@ kernel\n@ public\nfn gemv<size N, size K>(tensor<f32, [N, K]> gmw, tensor<f32, [K]> gmx, mut tensor<f32, [N]> gmy) → void {\n    gmy ⇇ gmw ⋅ gmx\n}\n\n@ kernel\n@ public\nfn fill2<size N, size K>(mut tensor<f32, [N, K]> w) → void {\n    for from w at [r, c] thread lane let old {\n        w[[r, c]] ← ((r * 7 + c * 3) % 11 ↦ f32) * 0.25 - 1.25\n    }\n}\n\n@ kernel\n@ public\nfn fill1<size K>(mut tensor<f32, [K]> x) → void {\n    for from x at [c] thread lane let old {\n        x[[c]] ← ((c * 5 + 1) % 13 ↦ f32) * 0.125 - 0.75\n    }\n}\n",
    )
    .expect("module");
    fs::write(
        package.join("src/main.fab"),
        "import from \"./ops\" ops\n\nmain {\n    mut tensor<f32, [6, 5]> w ← tf32[6, 5] {}\n    mut tensor<f32, [5]> x ← tf32[5] {}\n    mut tensor<f32, [6]> y ← tf32[6] {}\n    ops.fill2(mut w)\n    ops.fill1(mut x)\n    ops.gemv(w, x, mut y)\n    for range 0 ‥ 6 let i {\n        print y[[i]] * 32.0\n    }\n}\n",
    )
    .expect("entry");

    let reference = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(package),
    );
    assert_eq!(reference.status, Some(0), "reference: {reference:?}");
    // y[r] * 32 = sum over c of ((7r + 3c) mod 11 - 5) * ((5c + 1) mod 13 - 6), exact.
    assert_eq!(
        reference.stdout, b"10.0\n-19.0\n40.0\n-44.0\n-18.0\n41.0\n",
        "{reference:?}"
    );

    let metal = outcome(faber().args(["run", "--device", "metal"]).arg(package));
    let route_observed = metal_route_observed(&metal, metal_device_available())
        .unwrap_or_else(|reason| panic!("{reason}: {metal:?}"));
    if !route_observed {
        eprintln!("SKIP: no Metal device ({})", metal.stderr.trim());
        return;
    }
    assert_eq!(metal.status, Some(0), "Metal: {metal:?}");
    assert_eq!(metal.stdout, reference.stdout, "{metal:?}");
}

/// A matrix × vector product runs on Metal for any K and any row count: K below one four-wide
/// load per invocation, K with a remainder past the four-wide loop (`K % 4` of 1, 2 and 3), and
/// rows that end inside a workgroup's tile, at literal and run-time shapes. The values are exact
/// small dyadics, so any summation order gives the reference interpreter's bits.
#[test]
fn a_matrix_vector_product_covers_every_k_remainder_on_metal() {
    let source = format!(
        r#"{PROJECTION_FILLS}
@ kernel
@ public
fn gemv<size N, size K>(tensor<f32, [N, K]> gmw, tensor<f32, [K]> gmx, mut tensor<f32, [N]> gmy) → void {{
    gmy ⇇ gmw ⋅ gmx
}}

fn checksum<size N>(tensor<f32, [N]> y) → f64 {{
    mut f64 total ← 0.0
    for range 0 ‥ N let r {{
        total ← total + (y[[r]] ↦ f64) * 32.0 * ((r + 1) ↦ f64)
    }}
    return total
}}

main {{
    mut tensor<f32, [13, 7]> w1 ← tf32[13, 7] {{}}
    mut tensor<f32, [7]> x1 ← tf32[7] {{}}
    mut tensor<f32, [13]> y1 ← tf32[13] {{}}
    fill2(mut w1)
    fill1(mut x1)
    gemv(w1, x1, mut y1)
    print checksum(y1)
    mut tensor<f32, [20, 130]> w2 ← tf32[20, 130] {{}}
    mut tensor<f32, [130]> x2 ← tf32[130] {{}}
    mut tensor<f32, [20]> y2 ← tf32[20] {{}}
    fill2(mut w2)
    fill1(mut x2)
    gemv(w2, x2, mut y2)
    print checksum(y2)
    mut tensor<f32, [9, 1029]> w3 ← tf32[9, 1029] {{}}
    mut tensor<f32, [1029]> x3 ← tf32[1029] {{}}
    mut tensor<f32, [9]> y3 ← tf32[9] {{}}
    fill2(mut w3)
    fill1(mut x3)
    gemv(w3, x3, mut y3)
    print checksum(y3)
    let int rows ← 11
    let int width ← 263
    let size R ← rows
    let size K ← width
    mut tensor<f32, [size R, size K]> w4 ← tf32[size R, size K] {{}}
    mut tensor<f32, [size K]> x4 ← tf32[size K] {{}}
    mut tensor<f32, [size R]> y4 ← tf32[size R] {{}}
    fill2(mut w4)
    fill1(mut x4)
    gemv(w4, x4, mut y4)
    print checksum(y4)
}}
"#
    );
    let stdout = assert_strict_metal_jit_matches_reference(&source, "gemv_k_remainders");
    assert_eq!(String::from_utf8_lossy(&stdout).lines().count(), 4);
}

/// A kernel's run-time checks run on Metal: a range stepping by a run-time value, and a
/// conversion without a `⊥` default in a `⇥ string` kernel, whose failure the launching host
/// catches with the same text as the reference.
#[test]
fn kernel_run_time_checks_pass_like_the_reference_on_metal() {
    let stdout = assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill(mut tensor<f32, [8]> f, f32 scale) → void {
    for from f at [i] thread lane let old {
        f[[i]] ← (i ↦ f32) * scale
    }
}

@ kernel
@ public
fn strided(tensor<f32, [8]> x, mut tensor<f32, [8]> o, i32 s) → void {
    for from x at [i] thread lane let v {
        mut f32 acc ← 0.0
        for range 0 ‥ 8 step s let j {
            acc ← acc + x[[j]]
        }
        o[[i]] ← acc + v
    }
}

@ kernel
@ public
fn floor_all(tensor<f32, [8]> x, mut tensor<i32, [8]> oi) → void ⇥ string {
    for from x at [i] thread lane let v {
        oi[[i]] ← v ↦ i32 via floor
    }
}

main {
    mut tensor<f32, [8]> x ← tf32[8] {}
    mut tensor<f32, [8]> o ← tf32[8] {}
    mut tensor<i32, [8]> oi ← ti32[8] {}
    fill(mut x, 1.0)
    strided(x, mut o, 3)
    print o[[2]]
    fill(mut x, 0.75)
    floor_all(x, mut oi)
    print oi[[5]]
    fill(mut x, 1.0e10)
    do {
        floor_all(x, mut oi)
        print "converted"
    } catch err {
        print err
    }
}
"#,
        "kernel_run_time_checks",
    );
    // 0 + 3 + 6 plus lane 2's own 2; floor(5 * 0.75); lane 1's 1e10 does not fit `i32`.
    assert_eq!(
        String::from_utf8_lossy(&stdout),
        "11.0\n3\nfloat to integer conversion out of range\n"
    );
}

/// A failed kernel run-time check traps on Metal with its site's text: a store of a negative
/// value into a `u32` cell, and a range step that is not positive. The reference traps too.
#[test]
fn kernel_run_time_check_failures_trap_on_metal() {
    let cases = [
        (
            "store_trap",
            r#"@ kernel
@ public
fn fill(mut tensor<i32, [8]> f, i32 base) → void {
    for from f at [i] thread lane let old {
        f[[i]] ← base
    }
}

@ kernel
@ public
fn narrow(tensor<i32, [8]> xi, mut tensor<u32, [8]> ou) → void {
    for from xi at [i] thread lane let v {
        ou[[i]] ← v
    }
}

main {
    mut tensor<i32, [8]> xi ← ti32[8] {}
    mut tensor<u32, [8]> ou ← tensor<u32, [8]> {}
    fill(mut xi, -3)
    narrow(xi, mut ou)
    print ou[[0]]
}
"#,
            "a value does not fit in `u32`",
        ),
        (
            "step_trap",
            r#"@ kernel
@ public
fn strided(tensor<f32, [8]> x, mut tensor<f32, [8]> o, i32 s) → void {
    for from x at [i] thread lane let v {
        mut f32 acc ← 0.0
        for range 0 ‥ 8 step s let j {
            acc ← acc + x[[j]]
        }
        o[[i]] ← acc
    }
}

main {
    let tensor<f32, [8]> x ← tf32[8] {}
    mut tensor<f32, [8]> o ← tf32[8] {}
    strided(x, mut o, 0)
    print o[[0]]
}
"#,
            "range step must be positive",
        ),
    ];
    for (name, source, text) in cases {
        let dir = tempfile::tempdir().expect("scratch");
        let entry = dir.path().join(format!("{name}.fab"));
        fs::write(&entry, source).expect("write kernel program");
        let reference = outcome(faber().args(["run", "--device", "interpreter"]).arg(&entry));
        assert_ne!(reference.status, Some(0), "{name} reference: {reference:?}");
        let metal = outcome(faber().args(["run", "--device", "metal"]).arg(&entry));
        if !metal
            .stderr
            .lines()
            .any(|line| line.starts_with("device: selected backend `metal` on "))
        {
            eprintln!("SKIP {name}: no Metal device ({})", metal.stderr.trim());
            continue;
        }
        assert_eq!(metal.status, reference.status, "{name} Metal: {metal:?}");
        assert!(metal.stdout.is_empty(), "{name} Metal printed: {metal:?}");
        assert!(metal.stderr.contains(text), "{name} Metal: {metal:?}");
    }
}

/// Grouped `max`, `min` and `sum` run on Metal as whole-grid reductions, written without a
/// `thread lane` term, over enough elements to span many workgroups, with `f32` and `i32` terms
/// and an empty bucket that takes its `coalesce` value. Every value is a small dyadic, so Metal
/// matches the reference interpreter to the bit.
#[test]
fn grouped_extremum_and_bodiless_reductions_run_on_metal() {
    let stdout = assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fillw(mut tensor<f32, [5000]> w) → void {
    for from w at [i] thread lane let old {
        w[[i]] ← ((i * 37 + 11) % 101 ↦ f32) * 0.25 - 12.5
    }
}

@ kernel
@ public
fn fillv(mut tensor<i32, [5000]> v) → void {
    for from v at [i] thread lane let old {
        v[[i]] ← (i * 53 + 7) % 997 - 500
    }
}

@ kernel
@ public
fn fillk(mut tensor<i32, [5000]> k) → void {
    for from k at [i] thread lane let old {
        k[[i]] ← (i * 13) % 7
    }
}

@ kernel
@ public
fn top(tensor<f32, [5000]> w, tensor<i32, [5000]> kk) → tensor<f32, [8]> {
    return reduce via max from w at [i] per [kk[i]] coalesce each -99.0
}

@ kernel
@ public
fn bottom(tensor<f32, [5000]> w, tensor<i32, [5000]> kk) → tensor<f32, [8]> {
    return reduce via min from w at [i] per [kk[i]] coalesce each 99.0
}

@ kernel
@ public
fn itop(tensor<i32, [5000]> v, tensor<i32, [5000]> kk) → tensor<i32, [8]> {
    return reduce via max from v at [i] per [kk[i]] coalesce each 0
}

@ kernel
@ public
fn total(tensor<f32, [5000]> w, tensor<i32, [5000]> kk) → tensor<f32, [8]> {
    return reduce via sum from w at [i] per [kk[i]]
}

main {
    mut tensor<f32, [5000]> w ← tf32[5000] {}
    mut tensor<i32, [5000]> v ← ti32[5000] {}
    mut tensor<i32, [5000]> kk ← ti32[5000] {}
    fillw(mut w)
    fillv(mut v)
    fillk(mut kk)
    let tensor<f32, [8]> a ← top(w, kk)
    let tensor<f32, [8]> b ← bottom(w, kk)
    let tensor<i32, [8]> c ← itop(v, kk)
    let tensor<f32, [8]> d ← total(w, kk)
    for range 0 ‥ 8 let g {
        print "§ § § § §"(g, a[[g]], b[[g]], c[[g]], d[[g]])
    }
}
"#,
        "grouped_extremum_reductions",
    );
    let lines: Vec<String> = String::from_utf8_lossy(&stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(lines.len(), 8);
    assert_eq!(
        lines[7], "7 -99.0 99.0 0 0.0",
        "bucket 7 is empty: {lines:?}"
    );
}

/// `out ⇇ reduce … per …` and `out ⇇ x.softmax()` in a kernel write straight into the `mut`
/// output's storage on Metal, as their `return` forms write a fresh output.
#[test]
fn copy_into_forms_of_grouped_reductions_and_softmax_run_on_metal() {
    let grouped = assert_strict_metal_jit_matches_reference(
        r#"# `out ⇇ reduce … per …` in a kernel is the same whole-grid reduction as
# `return reduce … per …`: the device writes the buckets straight into the
# `mut` output's storage.
@ kernel
@ public
fn fillw(mut tensor<f32, [12]> w) → void {
    for from w at [i] thread lane let old {
        w[[i]] ← ((i * 7 + 3) % 11 ↦ f32) * 0.5
    }
}

@ kernel
@ public
fn largest(tensor<f32, [12]> w, mut tensor<f32, [4]> out) → void {
    out ⇇ reduce via max from w at [i] per [i % 3] coalesce each -1.0
}

@ kernel
@ public
fn totals(tensor<f32, [12]> w, mut tensor<f32, [4]> out) → void {
    out ⇇ reduce via sum from w at [i] per [i % 3]
}

main {
    mut tensor<f32, [12]> w ← tf32[12] {}
    mut tensor<f32, [4]> hi ← tf32[4] {}
    mut tensor<f32, [4]> sums ← tf32[4] {}
    fillw(mut w)
    largest(w, mut hi)
    totals(w, mut sums)
    for range 0 ‥ 4 let g {
        print "§ § §"(g, hi[[g]], sums[[g]])
    }
}

"#,
        "grouped_copy_into",
    );
    assert_eq!(
        String::from_utf8_lossy(&grouped),
        "0 1.5 3.0\n1 5.0 17.0\n2 3.0 9.0\n3 -1.0 0.0\n"
    );
    let softmax = assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size R, size C>(mut tensor<f32, [R, C]> f) → void {
    for from f at [r, c] thread lane let old {
        f[[r, c]] ← ((r * 7 + c * 3) % 11 ↦ f32) * 0.25 - 1.0
    }
}

@ kernel
@ public
fn soft<size R, size C>(tensor<f32, [R, C]> s, mut tensor<f32, [R, C]> p) → void {
    p ⇇ s.softmax()
}

fn check<size R, size C>(tensor<f32, [R, C]> s, tensor<f32, [R, C]> p) → int {
    mut int bad ← 0
    for range 0 ‥ R let r {
        mut f64 m ← -1.0e30
        for range 0 ‥ C let c {
            let f64 v ← s[[r, c]] ↦ f64
            if v ≻ m {
                m ← v
            }
        }
        mut f64 total ← 0.0
        for range 0 ‥ C let c {
            total ← total + ((s[[r, c]] ↦ f64) - m).exp()
        }
        for range 0 ‥ C let c {
            let f64 want ← ((s[[r, c]] ↦ f64) - m).exp() / total
            if ((p[[r, c]] ↦ f64) - want).abs() ≻ 0.000001 {
                bad ← bad + 1
            }
        }
    }
    return bad
}

main {
    mut tensor<f32, [4, 40]> s1 ← tf32[4, 40] {}
    mut tensor<f32, [4, 40]> p1 ← tf32[4, 40] {}
    fill(mut s1)
    soft(s1, mut p1)
    print check(s1, p1)
    for range 0 ‥ 2 let k {
        let int width ← 64 + k * 1984
        let size C ← width
        mut tensor<f32, [3, size C]> s2 ← tf32[3, size C] {}
        mut tensor<f32, [3, size C]> p2 ← tf32[3, size C] {}
        fill(mut s2)
        soft(s2, mut p2)
        print check(s2, p2)
    }
}
"#,
        "softmax_copy_into",
    );
    // Elements further than 1e-6 from an f64 softmax: width 40, then run-time 64 and 2048.
    assert_eq!(String::from_utf8_lossy(&softmax), "0\n0\n0\n");
}

/// Run `source` on the reference interpreter and on the CPU device (no interpreter fallback),
/// requiring the native CPU route to print exactly what the reference prints.
fn assert_strict_cpu_matches_reference(source: &str, name: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join(format!("{name}.fab"));
    fs::write(&entry, source).expect("write kernel program");
    let reference = outcome(faber().args(["run", "--device", "interpreter"]).arg(&entry));
    assert_eq!(reference.status, Some(0), "{name} reference: {reference:?}");
    let cpu = outcome(faber().args(["run", "--device", "cpu"]).arg(&entry));
    assert_eq!(cpu.status, Some(0), "{name} strict CPU: {cpu:?}");
    assert_eq!(
        cpu.stdout, reference.stdout,
        "{name}: the CPU device differs from the reference"
    );
    reference.stdout
}

/// Grouped reductions run natively on the CPU device (no interpreter fallback): `max`, `min`
/// (f32 and i32) and `sum`, returned or copied into a `mut` output, with and without a
/// `thread lane` term, with keys read from a tensor or computed, and an empty bucket that takes
/// its `coalesce` value. A float sum bucket is the exact sum rounded once, the grouped
/// reduction's law on every device: 1e16 + 1 - 1e16 (in f32 terms) is 1, where a running sum
/// gives 0. The reference interpreter's host form folds that bucket with a running f32 sum, so
/// the exact case is checked by value rather than against it (both are within the kernel
/// tolerance of exact math).
#[test]
fn grouped_reductions_run_natively_on_the_strict_cpu_device() {
    assert_strict_cpu_matches_reference(
        r#"@ kernel
@ public
fn fillw(mut tensor<f32, [5000]> w) → void {
    for from w at [i] thread lane let old {
        w[[i]] ← ((i * 37 + 11) % 101 ↦ f32) * 0.25 - 12.5
    }
}

@ kernel
@ public
fn fillv(mut tensor<i32, [5000]> v) → void {
    for from v at [i] thread lane let old {
        v[[i]] ← (i * 53 + 7) % 997 - 500
    }
}

@ kernel
@ public
fn fillk(mut tensor<i32, [5000]> k) → void {
    for from k at [i] thread lane let old {
        k[[i]] ← (i * 13) % 7
    }
}

@ kernel
@ public
fn top(tensor<f32, [5000]> w, tensor<i32, [5000]> kk) → tensor<f32, [8]> {
    return reduce via max from w at [i] per [kk[i]] coalesce each -99.0
}

@ kernel
@ public
fn bottom(tensor<f32, [5000]> w, tensor<i32, [5000]> kk) → tensor<f32, [8]> {
    return reduce via min from w at [i] per [kk[i]] coalesce each 99.0
}

@ kernel
@ public
fn itop(tensor<i32, [5000]> v, tensor<i32, [5000]> kk) → tensor<i32, [8]> {
    return reduce via max from v at [i] per [kk[i]] coalesce each 0
}

@ kernel
@ public
fn total(tensor<f32, [5000]> w, tensor<i32, [5000]> kk) → tensor<f32, [8]> {
    return reduce via sum from w at [i] per [kk[i]]
}

main {
    mut tensor<f32, [5000]> w ← tf32[5000] {}
    mut tensor<i32, [5000]> v ← ti32[5000] {}
    mut tensor<i32, [5000]> kk ← ti32[5000] {}
    fillw(mut w)
    fillv(mut v)
    fillk(mut kk)
    let tensor<f32, [8]> a ← top(w, kk)
    let tensor<f32, [8]> b ← bottom(w, kk)
    let tensor<i32, [8]> c ← itop(v, kk)
    let tensor<f32, [8]> d ← total(w, kk)
    for range 0 ‥ 8 let g {
        print "§ § § § §"(g, a[[g]], b[[g]], c[[g]], d[[g]])
    }
}
"#,
        "grouped_stress_cpu",
    );
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join("grouped_exact_cpu.fab");
    fs::write(
        &entry,
        r#"@ kernel
@ public
fn fill(mut tensor<f32, [6]> w) → void {
    for from w at [i] thread lane let old {
        if i ≡ 0 {
            w[[i]] ← 1.0e16
        } elif i ≡ 1 {
            w[[i]] ← 1.0
        } elif i ≡ 2 {
            w[[i]] ← -1.0e16
        } else {
            w[[i]] ← (i ↦ f32) * 0.5
        }
    }
}

@ kernel
@ public
fn halves(tensor<f32, [6]> w, mut tensor<f32, [2]> out) → void {
    out ⇇ reduce via sum from w at [i] per [i / 3] thread lane let value { return value }
}

@ kernel
@ public
fn widest(tensor<f32, [6]> w) → tensor<f32, [3]> {
    return reduce via max from w at [i] per [i % 2] coalesce each -7.0
}

main {
    mut tensor<f32, [6]> w ← tf32[6] {}
    mut tensor<f32, [2]> h ← tf32[2] {}
    fill(mut w)
    halves(w, mut h)
    let tensor<f32, [3]> m ← widest(w)
    print "§ §"(h[[0]], h[[1]])
    print "§ § §"(m[[0]], m[[1]], m[[2]])
}
"#,
    )
    .expect("write kernel program");
    let cpu = outcome(faber().args(["run", "--device", "cpu"]).arg(&entry));
    assert_eq!(cpu.status, Some(0), "strict CPU: {cpu:?}");
    let stdout = cpu.stdout;
    let lines: Vec<String> = String::from_utf8_lossy(&stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        lines[0], "1.0 6.0",
        "the first bucket's exact sum is 1: {lines:?}"
    );
    assert!(lines[1].ends_with(" -7.0"), "bucket 2 is empty: {lines:?}");
}

/// A native CPU kernel reads a negative `i32` cell as its signed value (the cell load
/// sign-extends; it used to zero-extend, reading -5 as 4294967291).
#[test]
fn the_cpu_device_reads_negative_i32_cells_as_signed() {
    let stdout = assert_strict_cpu_matches_reference(
        r#"@ kernel
@ public
fn fillv(mut tensor<i32, [4]> v, i32 base) → void {
    for from v at [i] thread lane let old {
        v[[i]] ← base
    }
}

@ kernel
@ public
fn half(tensor<i32, [4]> v, mut tensor<f32, [4]> o) → void {
    for from v at [i] thread lane let x {
        o[[i]] ← (x ↦ f32) * 0.5
    }
}

main {
    mut tensor<i32, [4]> v ← ti32[4] {}
    mut tensor<f32, [4]> o ← tf32[4] {}
    fillv(mut v, -5)
    half(v, mut o)
    print o[[3]]
}
"#,
        "negative_i32_cpu",
    );
    assert_eq!(String::from_utf8_lossy(&stdout), "-2.5\n");
}

/// The fills shared by the fused-projection programs: exact small dyadic values, so Metal and
/// the reference interpreter agree to the bit under any summation order.
const PROJECTION_FILLS: &str = r#"@ kernel
@ public
fn fill2<size N, size K>(mut tensor<f32, [N, K]> w) → void {
    for from w at [r, c] thread lane let old {
        w[[r, c]] ← ((r * 7 + c * 3) % 11 ↦ f32) * 0.25 - 1.25
    }
}

@ kernel
@ public
fn fill1<size K>(mut tensor<f32, [K]> x) → void {
    for from x at [c] thread lane let old {
        x[[c]] ← ((c * 5 + 1) % 13 ↦ f32) * 0.125 - 0.75
    }
}
"#;

/// The host half shared by the fused-projection programs; `CALL` is the projection call.
const PROJECTION_MAIN: &str = r#"main {
    mut tensor<f32, [96, 64]> wq ← tf32[96, 64] {}
    mut tensor<f32, [32, 64]> wk ← tf32[32, 64] {}
    mut tensor<f32, [32, 64]> wv ← tf32[32, 64] {}
    mut tensor<f32, [64]> x ← tf32[64] {}
    mut tensor<f32, [96]> q ← tf32[96] {}
    mut tensor<f32, [32]> k ← tf32[32] {}
    mut tensor<f32, [32]> v ← tf32[32] {}
    fill2(mut wq)
    fill2(mut wk)
    fill2(mut wv)
    fill1(mut x)
    CALL
    print q[[5]] * 32.0
    print k[[7]] * 32.0
    print v[[31]] * 32.0
}
"#;

/// One kernel writing three outputs with three `⇇ ⋅` statements decomposes into one subchain
/// per product, each storing its own output parameter, and runs on Metal like three kernels.
#[test]
fn a_kernel_with_several_glyph_outputs_runs_on_metal() {
    let source = format!(
        "{PROJECTION_FILLS}\n@ kernel\n@ public\nfn qkv(tensor<f32, [96, 64]> wq, tensor<f32, [32, 64]> wk, tensor<f32, [32, 64]> wv, tensor<f32, [64]> x, mut tensor<f32, [96]> q, mut tensor<f32, [32]> k, mut tensor<f32, [32]> v) → void {{\n    q ⇇ wq ⋅ x\n    k ⇇ wk ⋅ x\n    v ⇇ wv ⋅ x\n}}\n\n{}",
        PROJECTION_MAIN.replace("CALL", "qkv(wq, wk, wv, x, mut q, mut k, mut v)")
    );
    assert_strict_metal_jit_matches_reference(&source, "several_glyph_outputs");
}

/// A kernel calling a glyph-GEMV kernel three times composes the calls into its own body;
/// read-only arguments alias the caller's tensors, so every product reads the caller's buffers.
#[test]
fn a_kernel_calling_glyph_kernels_runs_on_metal() {
    let source = format!(
        "{PROJECTION_FILLS}\n@ kernel\n@ public\nfn gemv<size N, size K>(tensor<f32, [N, K]> gmw, tensor<f32, [K]> gmx, mut tensor<f32, [N]> gmy) → void {{\n    gmy ⇇ gmw ⋅ gmx\n}}\n\n@ kernel\n@ public\nfn qkv(tensor<f32, [96, 64]> wq, tensor<f32, [32, 64]> wk, tensor<f32, [32, 64]> wv, tensor<f32, [64]> x, mut tensor<f32, [96]> q, mut tensor<f32, [32]> k, mut tensor<f32, [32]> v) → void {{\n    gemv(wq, x, mut q)\n    gemv(wk, x, mut k)\n    gemv(wv, x, mut v)\n}}\n\n{}",
        PROJECTION_MAIN.replace("CALL", "qkv(wq, wk, wv, x, mut q, mut k, mut v)")
    );
    assert_strict_metal_jit_matches_reference(&source, "kernel_calling_glyph_kernels");
}

/// A kernel loop with a positive literal step needs no run-time step check, so it lowers with
/// no panic path and runs on the device; the checker models its binder with the unit-step
/// bounds, since a stepped range visits a subset of them.
#[test]
fn a_kernel_range_with_a_literal_step_runs_on_metal() {
    assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size N>(mut tensor<f32, [N]> fx, f32 fxv) → void {
    for from fx at [j] thread lane let old {
        fx[[j]] ← fxv
    }
}

@ kernel
@ public
fn from_lane(tensor<f32, [96]> x, mut tensor<f32, [8]> o) → void {
    for from o at [p] thread lane let e {
        mut f32 acc ← 0.0
        for range p ‥ 96 step 8 let k {
            acc ← acc + x[[k]] * (k ↦ f32)
        }
        o[[p]] ← acc
    }
}

@ kernel
@ public
fn from_zero(tensor<f32, [96]> x, mut tensor<f32, [8]> o) → void {
    for from o at [p] thread lane let e {
        mut f32 acc ← 0.0
        for range 0 ‥ 96 step 8 let k {
            acc ← acc + x[[k]] * (k ↦ f32)
        }
        o[[p]] ← acc
    }
}

main {
    mut tensor<f32, [96]> x ← tf32[96] {}
    mut tensor<f32, [8]> a ← tf32[8] {}
    mut tensor<f32, [8]> b ← tf32[8] {}
    fill(mut x, 0.5)
    from_lane(x, mut a)
    from_zero(x, mut b)
    print a[[0]]
    print a[[7]]
    print b[[3]]
}
"#,
        "kernel_range_literal_step",
    );
}

/// A kernel range whose bounds prove it ascends (a `size` generic end, or an end an enclosing
/// guard holds at or above the start) walks one direction with no per-step sign test, and runs
/// on the device with the same results as the reference. An immutable copy of a guarded binding
/// keeps its floor. A guard too weak to prove the direction (`count ≽ -4` for a start of 0), or a
/// mutable copy changed after the guard, keeps the walk that can count down, which they must here.
#[test]
fn kernel_ranges_with_proven_direction_run_on_metal() {
    let stdout = assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size N>(mut tensor<f32, [N]> fx, f32 fxv) → void {
    for from fx at [j] thread lane let old {
        fx[[j]] ← fxv
    }
}

@ kernel
@ public
fn sized<size Q>(tensor<f32, [Q]> e, mut tensor<f32, [4]> o) → void {
    for from o at [p] thread lane let old {
        mut f32 acc ← 0.0
        for range 0 ‥ Q let q {
            acc ← acc + e[[q]] * (q ↦ f32)
        }
        o[[p]] ← acc + (p ↦ f32)
    }
}

@ kernel
@ public
fn guarded_up(mut tensor<f32, [4]> o, i32 count) → void {
    for from o at [p] thread lane let old {
        mut f32 acc ← 0.0
        if count ≽ 0 {
            for range 0 ‥ count let k {
                acc ← acc + (k ↦ f32)
            }
        }
        o[[p]] ← acc + (p ↦ f32)
    }
}

@ kernel
@ public
fn guarded_weak(mut tensor<f32, [4]> o, i32 count) → void {
    for from o at [p] thread lane let old {
        mut f32 acc ← 0.0
        if count ≽ -4 {
            for range 0 ‥ count let k {
                acc ← acc + (k ↦ f32)
            }
        }
        o[[p]] ← acc + (p ↦ f32)
    }
}

@ kernel
@ public
fn guarded_copy(mut tensor<f32, [4]> o, i32 count, i32 floor) → void {
    for from o at [p] thread lane let old {
        mut f32 acc ← 0.0
        if count ≽ 0 {
            let i32 m ← count
            for range 0 ‥ m let k {
                acc ← acc + (k ↦ f32)
            }
        }
        if count ≽ -4 {
            let i32 w ← count
            for range 0 ‥ w let k {
                acc ← acc + 100.0 * (k ↦ f32)
            }
        }
        if count ≽ 0 {
            mut i32 v ← count
            v ← floor
            for range 0 ‥ v let k {
                acc ← acc + 10000.0 * (k ↦ f32)
            }
        }
        o[[p]] ← acc + (p ↦ f32)
    }
}

main {
    mut tensor<f32, [12]> e ← tf32[12] {}
    mut tensor<f32, [4]> f ← tf32[4] {}
    mut tensor<f32, [4]> g ← tf32[4] {}
    mut tensor<f32, [4]> a ← tf32[4] {}
    mut tensor<f32, [4]> b ← tf32[4] {}
    mut tensor<f32, [4]> c ← tf32[4] {}
    mut tensor<f32, [4]> d ← tf32[4] {}
    fill(mut e, 0.5)
    sized(e, mut a)
    guarded_up(mut b, 5)
    guarded_up(mut c, 0)
    guarded_weak(mut d, -3)
    guarded_copy(mut f, 4, -6)
    guarded_copy(mut g, -3, 0)
    print a[[1]]
    print b[[2]]
    print c[[3]]
    print d[[0]]
    print f[[1]]
    print g[[2]]
}
"#,
        "kernel_range_proven_direction",
    );
    // 0.5 · (0 + … + 11) + 1, (0 + … + 4) + 2, 0 + 3, (0 - 1 - 2) + 0; then for count 4 (the
    // mutable copy is set to -6): 6 + 100 · 6 + 10000 · (0 - 1 - … - 5) + 1, and for count -3
    // only the weak guard runs: 100 · (0 - 1 - 2) + 2.
    let values: Vec<f64> = String::from_utf8_lossy(&stdout)
        .lines()
        .map(|line| line.trim().parse().expect("a printed number"))
        .collect();
    assert_eq!(values, [34.0, 12.0, 3.0, -3.0, -149_393.0, -298.0]);
}

/// A kernel generic over `size Q` and instantiated at a literal shape reads `Q` as that literal
/// on the device, not from a run-time extent buffer. Each instance keeps its own size: the same
/// kernel at two literal sizes and at a size known only at run time (`let size`) gives each its
/// own sum.
#[test]
fn a_size_generic_kernel_sees_each_instance_s_own_size_on_metal() {
    let stdout = assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn fill<size N>(mut tensor<f32, [N]> fx, f32 fxv) → void {
    for from fx at [j] thread lane let old {
        fx[[j]] ← fxv
    }
}

@ kernel
@ public
fn sized<size Q>(tensor<f32, [Q]> e, mut tensor<f32, [4]> o) → void {
    for from o at [p] thread lane let old {
        mut f32 acc ← 0.0
        for range 0 ‥ Q let q {
            acc ← acc + e[[q]]
        }
        o[[p]] ← acc + 1000.0 * (Q ↦ f32) + (p ↦ f32)
    }
}

main {
    mut tensor<f32, [12]> e12 ← tf32[12] {}
    mut tensor<f32, [5]> e5 ← tf32[5] {}
    let int width ← 7
    let size W ← width
    mut tensor<f32, [size W]> ew ← tf32[size W] {}
    mut tensor<f32, [4]> a ← tf32[4] {}
    mut tensor<f32, [4]> b ← tf32[4] {}
    mut tensor<f32, [4]> c ← tf32[4] {}
    fill(mut e12, 0.5)
    fill(mut e5, 0.5)
    fill(mut ew, 0.5)
    sized(e12, mut a)
    sized(e5, mut b)
    sized(ew, mut c)
    print a[[1]]
    print b[[2]]
    print c[[3]]
}
"#,
        "size_generic_instances",
    );
    // 0.5 · Q + 1000 · Q + p for Q = 12, 5 and 7.
    let values: Vec<f64> = String::from_utf8_lossy(&stdout)
        .lines()
        .map(|line| line.trim().parse().expect("a printed number"))
        .collect();
    assert_eq!(values, [12_007.0, 5_004.5, 7_006.5]);
}

/// Narrow integer arithmetic whose exact value leaves its type is carried in 64 bits on Metal,
/// as the host carries it, and only the store applies the cell's width (numeric model: math
/// happens in the ether): `x * 3 - x * 2` and `(x + y) / 2` over `i32` near 2^31, a 48-bit masked
/// `u32` product divided back into range, an `i32` shifted past its width and divided back, and a
/// product stored into a `wrapping<i32>` cell, which reduces it. Metal matches the reference.
#[test]
fn narrow_integer_arithmetic_is_carried_in_64_bits_on_metal() {
    let stdout = assert_strict_metal_jit_matches_reference(
        r#"@ kernel
@ public
fn triple(tensor<i32, [6]> v, mut tensor<i32, [6]> o) → void {
    for from v at [i] thread lane let x {
        o[[i]] ← x * 3 - x * 2
    }
}

@ kernel
@ public
fn midpoint(tensor<i32, [6]> a, tensor<i32, [6]> b, mut tensor<i32, [6]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← (x + b[[i]]) / 2
    }
}

@ kernel
@ public
fn masked(tensor<u32, [6]> a, tensor<u32, [6]> b, mut tensor<u32, [6]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← ((x ∧ 16777215) * (b[[i]] ∧ 16777215)) / 1048576
    }
}

@ kernel
@ public
fn shifted(tensor<i32, [6]> a, mut tensor<i32, [6]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← (x ⇐ 4) / 32
    }
}

@ kernel
@ public
fn wrap_store(tensor<i32, [6]> a, mut tensor<wrapping<i32>, [6]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← (x * 4) ↦ wrapping<i32>
    }
}

main {
    mut tensor<i32, [6]> v ← ti32[6] {}
    mut tensor<i32, [6]> w ← ti32[6] {}
    mut tensor<u32, [6]> ua ← tu32[6] {}
    mut tensor<u32, [6]> ub ← tu32[6] {}
    mut tensor<i32, [6]> s ← ti32[6] {}
    for range 0 ‥ 6 let i {
        v[[i]] ← 2000000000 - (i ↦ i32) * 100000000
        w[[i]] ← 1900000000 + (i ↦ i32)
        ua[[i]] ← 16000000 + (i ↦ u32)
        ub[[i]] ← 15000000 + (i ↦ u32) * 7
        s[[i]] ← 2000000000 - (i ↦ i32) * 1000
    }
    mut tensor<i32, [6]> o1 ← ti32[6] {}
    mut tensor<i32, [6]> o2 ← ti32[6] {}
    mut tensor<u32, [6]> o4 ← tu32[6] {}
    mut tensor<i32, [6]> o5 ← ti32[6] {}
    mut tensor<wrapping<i32>, [6]> o6 ← tensor<wrapping<i32>, [6]> {}
    triple(v, mut o1)
    midpoint(v, w, mut o2)
    masked(ua, ub, mut o4)
    shifted(s, mut o5)
    wrap_store(v, mut o6)
    for range 0 ‥ 6 let i {
        print o1[[i]], o2[[i]], o4[[i]], o5[[i]], o6[[i]]
    }
}
"#,
        "narrow_integer_carrier",
    );
    assert_eq!(
        String::from_utf8_lossy(&stdout).lines().next(),
        Some("2000000000 1950000000 228881835 1000000000 -589934592")
    );
}

/// A carried value that does not fit its `i32` cell traps at the store on Metal, through the
/// store's fault site, naming the cell's width, the stored slot and the first failing lane.
#[test]
fn a_carried_value_that_does_not_fit_its_cell_traps_on_metal() {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join("narrow_store_trap.fab");
    fs::write(
        &entry,
        r#"@ kernel
@ public
fn triple(tensor<i32, [4]> v, mut tensor<i32, [4]> o) → void {
    for from v at [i] thread lane let x {
        o[[i]] ← x * 3
    }
}

main {
    mut tensor<i32, [4]> v ← ti32[4] {}
    mut tensor<i32, [4]> o ← ti32[4] {}
    for range 0 ‥ 4 let i {
        v[[i]] ← (i ↦ i32) * 300000000
    }
    triple(v, mut o)
    print o[[0]]
}
"#,
    )
    .expect("write kernel program");
    let metal = outcome(faber().args(["run", "--device", "metal"]).arg(&entry));
    if !metal
        .stderr
        .lines()
        .any(|line| line.starts_with("device: selected backend `metal` on "))
    {
        eprintln!(
            "SKIP narrow_store_trap: no Metal device ({})",
            metal.stderr.trim()
        );
        return;
    }
    assert_ne!(metal.status, Some(0), "{metal:?}");
    assert!(metal.stdout.is_empty(), "{metal:?}");
    assert!(
        metal
            .stderr
            .contains("a value does not fit in `i32` (assignment to `o`)")
            && metal.stderr.contains("lane 3"),
        "{metal:?}"
    );
}

/// `(left + right) / 2 ≺ left` over `wrapping<i32>` is exact on Metal: 2·10^9 + 2·10^9 is carried,
/// halved back to 2·10^9, and is not less than itself. A wrapping word reduces only at a store
/// (ruling 2026-10-28; numeric model). The CPU device agrees; the reference interpreter
/// currently wraps the sum per operation and answers `1` for the first lane, a known defect against that
/// ruling, so this test pins Metal's answer instead of comparing with it.
#[test]
fn a_wrapping_intermediate_is_exact_on_metal() {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join("wrapping_exact.fab");
    fs::write(
        &entry,
        r#"@ kernel
@ public
fn half(wrapping<i32> left, wrapping<i32> right) → bool {
    return (left + right) / 2 ≺ left
}

@ kernel
@ public
fn apply(tensor<wrapping<i32>, [2]> c, mut tensor<i32, [2]> o) → void {
    for from c at [i] thread lane let x {
        if half(x, x) {
            o[[i]] ← 1
        } else {
            o[[i]] ← 0
        }
    }
}

main {
    mut tensor<wrapping<i32>, [2]> c ← tensor<wrapping<i32>, [2]> {}
    c[[0]] ← 2000000000
    c[[1]] ← 5
    mut tensor<i32, [2]> o ← ti32[2] {}
    apply(c, mut o)
    print o[[0]], o[[1]]
}
"#,
    )
    .expect("write kernel program");
    let metal = outcome(faber().args(["run", "--device", "metal"]).arg(&entry));
    if !metal
        .stderr
        .lines()
        .any(|line| line.starts_with("device: selected backend `metal` on "))
    {
        eprintln!(
            "SKIP wrapping_exact: no Metal device ({})",
            metal.stderr.trim()
        );
        return;
    }
    assert_eq!(metal.status, Some(0), "{metal:?}");
    assert_eq!(String::from_utf8_lossy(&metal.stdout), "0 0\n", "{metal:?}");
}

/// Softmax, RMSNorm and LayerNorm at literal shapes run on the device and match an f64 host
/// oracle within the kernel tolerance, at widths no SIMD group divides (40), that SIMD groups
/// divide (96), and that the 128-lane workgroup divides (384, 2048); and with one SIMD group per
/// row, for a wide row no SIMD group divides (3 x 2049) and for many wide rows (1024 x 1024). A
/// literal shape takes the same bodies a run-time width gets, and a literal RMSNorm takes the
/// one-workgroup-per-row launch. Each line prints the out-of-tolerance counts for the returned
/// softmax, the softmax copied into a `mut` output, RMSNorm and LayerNorm.
#[test]
fn literal_shaped_row_ops_run_on_metal() {
    let source = r#"@ kernel
@ public
fn fill<size R, size C>(mut tensor<f32, [R, C]> f) → void {
    for from f at [h, c] thread lane let old {
        f[[h, c]] ← (((h * 7 + c * 3) % 11) ↦ f32) * 0.25 - 1.0
    }
}

@ kernel
@ public
fn weights<size C>(mut tensor<f32, [C]> w, mut tensor<f32, [C]> b) → void {
    for from w at [c] thread lane let old {
        w[[c]] ← ((c % 5) ↦ f32) * 0.25 + 0.5
        b[[c]] ← ((c % 3) ↦ f32) * 0.125 - 0.125
    }
}

@ kernel
@ public
fn rows<size R, size C>(tensor<f32, [R, C]> s) → tensor<f32, [R, C]> {
    return s.softmax()
}

@ kernel
@ public
fn rows_into<size R, size C>(tensor<f32, [R, C]> s, mut tensor<f32, [R, C]> o) → void {
    o ⇇ s.softmax()
}

@ kernel
@ public
fn rms<size R, size C>(tensor<f32, [R, C]> s, tensor<f32, [C]> w) → tensor<f32, [R, C]> {
    return s.rms_norm(axis 1, 0.00001, w)
}

@ kernel
@ public
fn lay<size R, size C>(tensor<f32, [R, C]> s, tensor<f32, [C]> w, tensor<f32, [C]> b) → tensor<f32, [R, C]> {
    return s.layer_norm(axis 1, 0.00001, w, b)
}

fn score(int h, int c) → f64 {
    return (((h * 7 + c * 3) % 11) ↦ f64) * 0.25 - 1.0
}

fn outside(f64 got, f64 want) → int {
    if (got - want).abs() ≻ 0.00001 + 0.0001 * want.abs() {
        return 1
    }
    return 0
}

fn check_softmax<size R, size C>(int rows, int width, tensor<f32, [R, C]> p) → int {
    mut int bad ← 0
    for range 0 ‥ rows let h {
        mut f64 m ← score(h, 0)
        for range 0 ‥ width let c {
            if score(h, c) ≻ m {
                m ← score(h, c)
            }
        }
        mut f64 total ← 0.0
        for range 0 ‥ width let c {
            total ← total + (score(h, c) - m).exp()
        }
        for range 0 ‥ width let c {
            bad ← bad + outside(p[[h, c]] ↦ f64, (score(h, c) - m).exp() / total)
        }
    }
    return bad
}

fn check_rms<size R, size C>(int rows, int width, tensor<f32, [R, C]> y) → int {
    mut int bad ← 0
    for range 0 ‥ rows let h {
        mut f64 sq ← 0.0
        for range 0 ‥ width let c {
            sq ← sq + score(h, c) * score(h, c)
        }
        let f64 scale ← 1.0 / (sq / (width ↦ f64) + 0.00001).sqrt()
        for range 0 ‥ width let c {
            let f64 w ← ((c % 5) ↦ f64) * 0.25 + 0.5
            bad ← bad + outside(y[[h, c]] ↦ f64, score(h, c) * scale * w)
        }
    }
    return bad
}

fn check_layer<size R, size C>(int rows, int width, tensor<f32, [R, C]> y) → int {
    mut int bad ← 0
    for range 0 ‥ rows let h {
        mut f64 sum ← 0.0
        for range 0 ‥ width let c {
            sum ← sum + score(h, c)
        }
        let f64 mean ← sum / (width ↦ f64)
        mut f64 var ← 0.0
        for range 0 ‥ width let c {
            var ← var + (score(h, c) - mean) * (score(h, c) - mean)
        }
        let f64 scale ← 1.0 / (var / (width ↦ f64) + 0.00001).sqrt()
        for range 0 ‥ width let c {
            let f64 w ← ((c % 5) ↦ f64) * 0.25 + 0.5
            let f64 b ← ((c % 3) ↦ f64) * 0.125 - 0.125
            bad ← bad + outside(y[[h, c]] ↦ f64, (score(h, c) - mean) * scale * w + b)
        }
    }
    return bad
}

main {
    mut tensor<f32, [3, 40]> s40 ← tf32[3, 40] {}
    mut tensor<f32, [3, 40]> o40 ← tf32[3, 40] {}
    mut tensor<f32, [40]> w40 ← tf32[40] {}
    mut tensor<f32, [40]> b40 ← tf32[40] {}
    fill(mut s40)
    weights(mut w40, mut b40)
    rows_into(s40, mut o40)
    print check_softmax(3, 40, rows(s40)), check_softmax(3, 40, o40), check_rms(3, 40, rms(s40, w40)), check_layer(3, 40, lay(s40, w40, b40))

    mut tensor<f32, [3, 96]> s96 ← tf32[3, 96] {}
    mut tensor<f32, [3, 96]> o96 ← tf32[3, 96] {}
    mut tensor<f32, [96]> w96 ← tf32[96] {}
    mut tensor<f32, [96]> b96 ← tf32[96] {}
    fill(mut s96)
    weights(mut w96, mut b96)
    rows_into(s96, mut o96)
    print check_softmax(3, 96, rows(s96)), check_softmax(3, 96, o96), check_rms(3, 96, rms(s96, w96)), check_layer(3, 96, lay(s96, w96, b96))

    mut tensor<f32, [2, 384]> s384 ← tf32[2, 384] {}
    mut tensor<f32, [2, 384]> o384 ← tf32[2, 384] {}
    mut tensor<f32, [384]> w384 ← tf32[384] {}
    mut tensor<f32, [384]> b384 ← tf32[384] {}
    fill(mut s384)
    weights(mut w384, mut b384)
    rows_into(s384, mut o384)
    print check_softmax(2, 384, rows(s384)), check_softmax(2, 384, o384), check_rms(2, 384, rms(s384, w384)), check_layer(2, 384, lay(s384, w384, b384))

    mut tensor<f32, [15, 2048]> s2k ← tf32[15, 2048] {}
    mut tensor<f32, [15, 2048]> o2k ← tf32[15, 2048] {}
    mut tensor<f32, [2048]> w2k ← tf32[2048] {}
    mut tensor<f32, [2048]> b2k ← tf32[2048] {}
    fill(mut s2k)
    weights(mut w2k, mut b2k)
    rows_into(s2k, mut o2k)
    print check_softmax(15, 2048, rows(s2k)), check_softmax(15, 2048, o2k), check_rms(15, 2048, rms(s2k, w2k)), check_layer(15, 2048, lay(s2k, w2k, b2k))
    mut tensor<f32, [3, 2049]> s2049 ← tf32[3, 2049] {}
    mut tensor<f32, [3, 2049]> o2049 ← tf32[3, 2049] {}
    mut tensor<f32, [2049]> w2049 ← tf32[2049] {}
    mut tensor<f32, [2049]> b2049 ← tf32[2049] {}
    fill(mut s2049)
    weights(mut w2049, mut b2049)
    rows_into(s2049, mut o2049)
    print check_softmax(3, 2049, rows(s2049)), check_softmax(3, 2049, o2049), check_rms(3, 2049, rms(s2049, w2049)), check_layer(3, 2049, lay(s2049, w2049, b2049))

    mut tensor<f32, [1024, 1024]> s1k ← tf32[1024, 1024] {}
    mut tensor<f32, [1024, 1024]> o1k ← tf32[1024, 1024] {}
    mut tensor<f32, [1024]> w1k ← tf32[1024] {}
    mut tensor<f32, [1024]> b1k ← tf32[1024] {}
    fill(mut s1k)
    weights(mut w1k, mut b1k)
    rows_into(s1k, mut o1k)
    print check_softmax(1024, 1024, rows(s1k)), check_softmax(1024, 1024, o1k), check_rms(1024, 1024, rms(s1k, w1k)), check_layer(1024, 1024, lay(s1k, w1k, b1k))
}
"#;
    let stdout = assert_strict_metal_jit_matches_reference(source, "literal_row_ops");
    assert_eq!(String::from_utf8_lossy(&stdout), "0 0 0 0\n".repeat(6));
}

/// A row softmax over a tensor whose shape is known only at run time (`let size`) runs on the
/// device: its fresh result takes the source's run-time shape. The host checks every probability
/// against an f64 softmax within the kernel tolerance, at widths that are not multiples of the
/// 32-lane SIMD group (each invocation walks its row), that are (a SIMD group reduces its row), and
/// that are multiples of the 128-lane workgroup (the workgroup's SIMD groups share one row's
/// statistics through threadgroup memory; 384 and 2048 span several workgroups per row).
#[test]
fn a_run_time_shaped_row_softmax_runs_on_metal() {
    let source = r#"@ kernel
@ public
fn fill<size C>(mut tensor<f32, [3, C]> f) → void {
    for from f at [h, c] thread lane let old {
        f[[h, c]] ← (((h * 7 + c * 3) % 11) ↦ f32) * 0.25 - 1.0
    }
}

@ kernel
@ public
fn rows<size C>(tensor<f32, [3, C]> s) → tensor<f32, [3, C]> {
    return s.softmax()
}

fn score(int h, int c) → f64 {
    return (((h * 7 + c * 3) % 11) ↦ f64) * 0.25 - 1.0
}

fn check(int width) → int {
    let size C ← width
    mut tensor<f32, [3, size C]> s ← tf32[3, size C] {}
    fill(mut s)
    let tensor<f32, [3, size C]> p ← rows(s)
    mut int bad ← 0
    for range 0 ‥ 3 let h {
        mut f64 m ← score(h, 0)
        for range 0 ‥ width let c {
            if score(h, c) ≻ m {
                m ← score(h, c)
            }
        }
        mut f64 total ← 0.0
        for range 0 ‥ width let c {
            total ← total + (score(h, c) - m).exp()
        }
        for range 0 ‥ width let c {
            let f64 want ← (score(h, c) - m).exp() / total
            let f64 got ← p[[h, c]] ↦ f64
            if (got - want).abs() ≻ 0.00001 + 0.0001 * want.abs() {
                bad ← bad + 1
            }
        }
    }
    return bad
}

main {
    print check(40)
    print check(64)
    print check(96)
    print check(1000)
    print check(128)
    print check(384)
    print check(2048)
}
"#;
    let stdout = assert_strict_metal_jit_matches_reference(source, "runtime_row_softmax");
    assert_eq!(String::from_utf8_lossy(&stdout), "0\n0\n0\n0\n0\n0\n0\n");
}

/// A reverse-mode backward companion takes a unit residual, `(params…, residual, upstream)`,
/// and the host passes `nil()` for it; the companion returns its gradients as a tuple. The
/// corpus package keeps one tuple live while repeated calls create fresh gradient tuples, forcing
/// the registry to collect before the original tuple is extracted. The strict JIT host must carry
/// the unit argument to the device call and retain the tuple's tensors across collecting calls.
/// It must still print the interpreter host's gradients.
#[test]
fn strict_jit_metal_matches_reference_for_a_backward_companion_call() {
    let package = root().join("corpus/product/kernel-generic-backward");
    let reference = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&package),
    );
    assert_eq!(reference.status, Some(0), "reference: {reference:?}");
    assert_eq!(
        String::from_utf8_lossy(&reference.stdout),
        "27.5\n0.625\n0.5\n0.0625\n10.5\n0.375\n0.375\n0.125\n"
    );
    let metal = outcome(
        faber()
            .args(["run", "--debug", "--device", "metal"])
            .arg(&package),
    );
    if !metal
        .stderr
        .lines()
        .any(|line| line.starts_with("device: selected backend `metal` on "))
    {
        eprintln!(
            "SKIP backward companion: no Metal device ({})",
            metal.stderr.trim()
        );
        return;
    }
    assert_eq!(metal.status, Some(0), "Metal: {metal:?}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !metal.stderr.contains("E0051"),
        "the backward companion fell back from the strict JIT host: {metal:?}"
    );
    assert_eq!(
        metal.stdout, reference.stdout,
        "Metal gradients differ from --device interpreter"
    );
    let freed = metal
        .stderr
        .lines()
        .find(|line| line.starts_with("debug: device bridge tensors: "))
        .and_then(|line| line.split(", ").nth(1))
        .and_then(|field| field.strip_prefix("freed "))
        .and_then(|count| count.parse::<usize>().ok())
        .expect("the debug receipt reports freed tensor handles");
    assert!(freed > 0, "gradient tuples must be collectible: {metal:?}");
}

/// Exercise the public route, not just the interpreted/fake-session statistics seam.
#[cfg(feature = "device-runtime")]
#[test]
fn rocket_nozzle_cold_start_stats_cover_reference_cpu_and_metal() {
    let directory = tempfile::tempdir().expect("stats directory");
    let package = root().join("corpus/device/a1-rungs");
    for device in ["interpreter", "cpu", "metal"] {
        if device == "metal" && !metal_device_available() {
            eprintln!("SKIP rocket cold-start Metal: no Metal device");
            continue;
        }
        let stats_path = directory.path().join(format!("{device}.json"));
        let result = outcome(
            faber()
                .args(["run", "--device", device, "--stats-file"])
                .arg(&stats_path)
                .arg(&package),
        );
        assert_eq!(result.status, Some(0), "{device}: {result:?}");
        assert!(
            String::from_utf8_lossy(&result.stdout).contains("residual_add_outside_tolerance 0")
        );
        let stats: serde_json::Value =
            serde_json::from_slice(&fs::read(stats_path).expect("cold-start stats file"))
                .expect("cold-start stats JSON");
        let cold = &stats["cold_start"];
        assert_eq!(
            cold["session_reuse"], false,
            "every route opens a fresh session"
        );
        // No leg here is CUDA, so the driver-load window is zero everywhere.
        assert_eq!(
            cold["cuda_driver_module_load_ns"], 0,
            "no CUDA driver load on {device}"
        );
        let ns = |field: &str| {
            cold[field]
                .as_u64()
                .unwrap_or_else(|| panic!("missing {field}: {cold}"))
        };
        assert!(ns("package_analysis_ns") > 0);
        assert!(ns("mir_lowering_ns") > 0);
        if device == "interpreter" {
            assert_eq!(stats["host_engine"], "interpreter");
            assert_eq!(ns("host_compile_ns"), 0);
            for field in [
                "image_build_ns",
                "image_kernel_count",
                "image_build_ns_per_kernel",
                "metal_library_compile_ns",
                "metal_pipeline_compile_ns",
                "module_compile_ns",
                "cuda_driver_module_load_ns",
                "model_upload_ns",
                "model_bytes_uploaded",
            ] {
                assert_eq!(ns(field), 0, "reference has no device image: {field}");
            }
            assert!(
                cold["image_kernel_construction_ns"]
                    .as_object()
                    .expect("kernel rows")
                    .is_empty()
            );
        } else {
            assert_eq!(stats["host_engine"], "clif-jit");
            assert!(ns("host_compile_ns") > 0);
            let count = ns("image_kernel_count");
            assert!(count > 1, "the q1D image contains multiple kernels");
            assert_eq!(
                ns("image_build_ns_per_kernel"),
                ns("image_build_ns") / count
            );
            let rows = cold["image_kernel_construction_ns"]
                .as_object()
                .expect("kernel rows");
            assert!(rows.len() > 1);
            let total: u64 = rows
                .values()
                .map(|value| value.as_u64().expect("kernel ns"))
                .sum();
            assert!(
                total > 0 && total < ns("image_build_ns"),
                "shared image work stays outside kernel windows"
            );
            if device == "metal" {
                assert_eq!(ns("emission_ns"), 0, "the Metal image runs no emitter");
                assert_eq!(
                    ns("metal_library_compile_ns"),
                    0,
                    "KIR-only Metal images compile no artifact library"
                );
                assert_eq!(
                    ns("metal_pipeline_compile_ns"),
                    0,
                    "KIR-only Metal images compile pipelines on first selection"
                );
                assert!(ns("module_compile_ns") > 0);
            } else {
                assert!(ns("emission_ns") > 0);
                assert_eq!(ns("metal_library_compile_ns"), 0);
                assert_eq!(ns("metal_pipeline_compile_ns"), 0);
            }
        }
    }
}

#[cfg(feature = "device-runtime")]
#[test]
fn strict_jit_flattens_qkv_weights_read_only_class_bundle() {
    let result = strict_cpu_kernel_run(
        r#"class QkvWeights {
    let tensor<f32, [4]> q
    let tensor<f32, [4]> k
    let tensor<f32, [4]> v
}

@ public
kernel combine_qkv(QkvWeights weights, mut tensor<f32, [4]> dst) → void {
    for from weights.q at [i] thread lane let qv {
        dst[[i]] ← qv * 100.0 + weights.k[[i]] * 10.0 + weights.v[[i]]
    }
}

main {
    let tensor<f32, [4]> q ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tensor<f32, [4]> k ← [5.0, 6.0, 7.0, 8.0] ↦ tensor<f32, [4]>
    let tensor<f32, [4]> v ← [9.0, 1.0, 2.0, 3.0] ↦ tensor<f32, [4]>
    let QkvWeights weights ← QkvWeights { q = q, k = k, v = v }
    mut tensor<f32, [4]> dst ← tf32[4] {}
    combine_qkv(weights, mut dst)
    assert dst[[0]] ≅ 159.0
    assert dst[[1]] ≅ 261.0
    assert dst[[2]] ≅ 372.0
    assert dst[[3]] ≅ 483.0
}
"#,
        "qkv-weights-bundle",
    );
    assert_strict_cpu_jit_success(result, "QkvWeights read-only class bundle");
}

#[cfg(feature = "device-runtime")]
#[test]
fn strict_jit_flattens_mut_slot_view_class_bundle_and_refuses_overlapping_backing() {
    let ok = strict_cpu_kernel_run(
        r#"class SlotView {
    let tensor<f32, [4]> src
    mut tensor<f32, [4]> dst
    let f32 bias
}

@ public
kernel accum_view(mut SlotView view) → void {
    for from view.dst at [i] thread lane let cur {
        view.dst[[i]] ← cur + view.src[[i]] + view.bias
    }
}

main {
    let tensor<f32, [4]> src ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> dst ← [10.0, 20.0, 30.0, 40.0] ↦ tensor<f32, [4]>
    mut SlotView view ← SlotView { src = src, dst = dst, bias = 0.5 }
    accum_view(mut view)
    assert view.dst[[0]] ≅ 11.5
    assert view.dst[[1]] ≅ 22.5
    assert view.dst[[2]] ≅ 33.5
    assert view.dst[[3]] ≅ 44.5
    assert dst[[0]] ≅ 11.5
}
"#,
        "mut-slot-view-bundle",
    );
    assert_strict_cpu_jit_success(ok, "mut SlotView class bundle");

    let overlap = strict_cpu_kernel_run(
        r#"class SlotView {
    let tensor<f32, [4]> src
    mut tensor<f32, [4]> dst
    let f32 bias
}

@ public
kernel accum_view(mut SlotView view) → void {
    for from view.dst at [i] thread lane let cur {
        view.dst[[i]] ← cur + view.src[[i]] + view.bias
    }
}

main {
    mut tensor<f32, [4]> shared ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut SlotView view ← SlotView { src = shared, dst = shared, bias = 1.0 }
    accum_view(mut view)
}
"#,
        "mut-slot-view-overlap",
    );
    assert!(
        !overlap.status.is_some_and(|code| code == 0),
        "overlapping SlotView tensor fields must fail closed: {overlap:?}"
    );
    assert!(
        overlap.stderr.contains("overlaps"),
        "overlap failure should enforce record-field disjointness: {overlap:?}"
    );
}

#[cfg(feature = "device-runtime")]
#[test]
fn strict_jit_flattens_vector_bearing_config_class_and_strips_dead_fields() {
    let result = strict_cpu_kernel_run(
        r#"class LayerCfg {
    let vector<f32, size 4> gain
    let f32 eps
    let bool unused_flag
    let tensor<f32, [2, 2]> unused_buf
}

@ public
kernel apply_cfg(LayerCfg cfg, tensor<f32, [4]> x, mut tensor<f32, [4]> dst) → void {
    for from x at [i] thread lane let v {
        let f32 scale ← cfg.gain.dot([1.0, 1.0, 1.0, 1.0] ↦ vector<f32, size 4>)
        dst[[i]] ← v * scale + cfg.eps
    }
}

main {
    let tensor<f32, [2, 2]> unused_buf ← tf32[2, 2] {}
    let LayerCfg cfg ← LayerCfg {
        gain = [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>,
        eps = 0.25,
        unused_flag = true,
        unused_buf = unused_buf
    }
    let tensor<f32, [4]> x ← [2.0, 4.0, 6.0, 8.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> dst ← tf32[4] {}
    apply_cfg(cfg, x, mut dst)
    assert dst[[0]] ≅ 20.25
    assert dst[[1]] ≅ 40.25
    assert dst[[2]] ≅ 60.25
    assert dst[[3]] ≅ 80.25
}
"#,
        "vector-config-dead-fields",
    );
    assert_strict_cpu_jit_success(result, "vector-bearing config class with dead fields");
}
