//! The default engine of a plain `faber run` (no `--target`): the clif-jit
//! lane first, falling back to the runner on any compile-time decline
//! (operator ruling 2026-10-29).
//!
//! The boundary pinned here:
//!
//! * a program the Cranelift lowering accepts runs on clif-jit — proven with
//!   an AIR exemplar only that lane can execute (`genus/air-struct-literal`:
//!   the runner refuses it with `TARGETLANE001`);
//! * a program the lowering declines at compile time (the named capability
//!   refusals) falls back to the runner, byte-identical to
//!   `--device reference` on stdout, stderr and exit status, while the explicit
//!   `--target clif-jit` still refuses it;
//! * the fallback is decided only from the compile-time result: a program
//!   that traps on clif-jit owns its process there and is never re-run;
//! * explicit `--device reference` selects the MIR runner and says nothing; every other landing
//!   on the interpreter is announced by exactly one `ENGINE001` line before the program runs, and
//!   `--strict-engine` (or `[run] strict-engine`) refuses it with exit status 69;
//! * a program that declares kernels runs its host half on the JIT against the device session
//!   `--device`, `--threads` and `--partitions` select, byte-identical to the interpreter host;

#![cfg(all(feature = "runner", feature = "mir-clif"))]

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

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The `CODE` of the first rendered `error[CODE[:issue]]` header, or `None`
/// when stderr carries no coded error diagnostic.
fn first_error_code(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        let (identity, _) = rest.split_once(']')?;
        Some(identity.split_once(':').map_or(identity, |(code, _)| code))
    })
}

/// The `ENGINE001` host-fallback note lines of a stderr, in order.
fn host_notes(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.starts_with("info[ENGINE001]"))
        .collect()
}

/// The `ENGINE002` kernel-fallback note lines of a stderr, in order.
fn lane_notes(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.starts_with("info[ENGINE002]"))
        .collect()
}

/// A stderr without its engine notes, to compare a fallback run against the oracle run.
fn without_engine_notes(stderr: &str) -> String {
    stderr
        .lines()
        .filter(|line| !line.starts_with("info[ENGINE00"))
        .map(|line| format!("{line}\n"))
        .collect()
}

/// A program only the clif lane runs: the runner's MIR-backed lane
/// restriction refuses it, so a successful plain run proves the default
/// engine compiled and executed it in memory.
fn air_exemplar() -> PathBuf {
    root().join("corpus/reference/annotation/air-struct-literal/air-struct-literal.fab")
}

#[test]
fn plain_run_of_an_accepted_program_uses_clif_jit() {
    let source = air_exemplar();
    let plain = outcome(faber().arg("run").arg(&source));
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    let runner = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
    assert_eq!(jit.status, Some(0), "{:?}", jit.stderr);
    assert!(!jit.stdout.is_empty(), "the exemplar prints its answer");
    // The plain route is the JIT lane, byte for byte.
    assert_eq!(plain.status, jit.status);
    assert_eq!(plain.stdout, jit.stdout, "stdout");
    assert_eq!(plain.stderr, jit.stderr, "stderr");
    // ... and not the runner, which refuses this program by name.
    assert_eq!(runner.status, Some(65), "{:?}", runner.stderr);
    assert!(runner.stderr.contains("TARGETLANE001"));
    assert_eq!(plain.stdout, b"42\n");
}

/// A program the Cranelift lowering declines at compile time: the plain run
/// executes on the runner and is byte-identical to `--device reference`, while
/// the explicit `--target clif-jit` keeps refusing it by name. Fixtures are
/// the regression set of `clif_jit_parity_regression_test.rs`: one corpus
/// exemplar and two small sources.
#[test]
fn plain_run_of_a_refused_program_falls_back_to_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let mut sources = vec![(
        "corpus/call-defaults".to_owned(),
        root().join("corpus/reference/keyword/sponte/call-defaults.fab"),
    )];
    for (name, text) in [
        (
            "omitted",
            "fn pag(int p optional coalesce 1) → int { return p }\nmain {\n    print \"before\"\n    print pag()\n}\n",
        ),
        (
            "mut_union",
            "class Circ { mut int r = 1 }\nclass Sq { mut int s = 10 }\ntype Figura = Circ ∪ Sq\nfn bump(mut Figura u) → void {}\nmain {\n    print \"before\"\n    mut Circ c ← Circ {}\n    bump(mut c)\n}\n",
        ),
    ] {
        let path = dir.path().join(format!("{name}.fab"));
        fs::write(&path, text).expect("fixture");
        sources.push((name.to_owned(), path));
    }
    for (name, source) in sources {
        let plain = outcome(faber().arg("run").arg(&source));
        let runner = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
        let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
        // The fallback is the runner route, byte for byte, plus its one announcement.
        assert_eq!(plain.status, runner.status, "{name}: exit status");
        assert_eq!(plain.stdout, runner.stdout, "{name}: stdout");
        assert_eq!(
            host_notes(&plain.stderr).len(),
            1,
            "{name}: one engine note: {}",
            plain.stderr
        );
        assert!(
            host_notes(&plain.stderr)[0].contains("clif-jit declined"),
            "{name}: the note names the decline: {}",
            plain.stderr
        );
        assert_eq!(
            without_engine_notes(&plain.stderr),
            runner.stderr,
            "{name}: stderr"
        );
        assert!(
            host_notes(&runner.stderr).is_empty(),
            "{name}: the oracle route is silent"
        );
        assert_eq!(
            plain.status,
            Some(0),
            "{name}: the runner runs it: {plain:?}"
        );
        // The explicit target never falls back.
        assert_eq!(jit.status, Some(65), "{name}: refusal status");
        assert!(jit.stdout.is_empty(), "{name}: refusal precedes execution");
        assert_eq!(
            first_error_code(&jit.stderr),
            Some("CODEGEN001"),
            "{name}: the compile-lane decline: {}",
            jit.stderr
        );
    }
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

/// Device runs with `reference` stay on the interpreter regardless of the default engine.
#[test]
fn device_reference_runs_on_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = dir.path().join("trap.fab");
    fs::write(
        &source,
        "main {\n    let list<int> xs ← [10, 20, 30]\n    mut int n ← 9\n    print \"before\"\n    print xs[n]\n}\n",
    )
    .expect("fixture");
    let reference = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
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
        let reference = outcome(faber().args(["run", "--device", "reference"]).arg(input));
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
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(jit.status, Some(0), "{:?}", jit.stderr);
    assert!(jit.stdout.is_empty());
    assert_ne!(plain.status, Some(0), "{plain:?}");
}

/// Two input shapes whose semantics only the interpreted route serves today
/// keep the runner under the default engine: an `@ cli` program's option
/// values bind through package CLI planning (the clif lanes would run them
/// with defaults), and a lone `.fab` file that imports a sibling module links
/// through the package route (the single-file clif compile resolves no file
/// imports). Pinned end to end by `run_integration_test.rs`
/// (`run_cli_root_*_option_executes_without_cargo_or_rust_emit`,
/// `run_import_cycle_failure_does_not_emit_rust`); this is the engine-side
/// statement of the same contracts.
#[test]
fn cli_options_and_file_imports_bind_on_the_interpreted_route() {
    let dir = tempfile::tempdir().expect("scratch");
    let cli = dir.path().join("tool.fab");
    fs::write(
        &cli,
        "@ cli \"tool\"\n@ option verbose long \"verbose\" type bool\nmain args args {\n  print args.verbose\n}\n",
    )
    .expect("fixture");
    let plain = outcome(faber().arg("run").arg(&cli).args(["--", "--verbose"]));
    assert_eq!(plain.status, Some(0), "{plain:?}");
    assert_eq!(plain.stdout, b"true\n", "the option value must bind");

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
    let plain = outcome(faber().arg("run").arg(&imported));
    assert_eq!(plain.status, Some(0), "{plain:?}");
    assert_eq!(plain.stdout, b"42\n", "the sibling import must link");
}

/// The `--debug` engine line names an accepted JIT run, and every note is stderr-only: stdout
/// stays the program's own on both sides of the decision.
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

    let refused = dir.path().join("omitted.fab");
    fs::write(
        &refused,
        "fn pag(int p optional coalesce 1) → int { return p }\nmain {\n    print pag()\n}\n",
    )
    .expect("fixture");
    // A decline no longer needs `--debug`: the interpreter fallback is announced on every run.
    for flags in [&["run"][..], &["run", "--debug"][..]] {
        let noted = outcome(faber().args(flags).arg(&refused));
        assert_eq!(noted.status, Some(0));
        assert_eq!(noted.stdout, b"1\n");
        assert_eq!(host_notes(&noted.stderr).len(), 1, "{}", noted.stderr);
    }
}

/// A package directory holding one entry that the JIT declines (`optional` parameter omission).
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
    fs::write(
        source_dir.join("main.fab"),
        "fn pag(int p optional coalesce 1) \u{2192} int { return p }\nmain {\n    print \"before\"\n    print pag()\n}\n",
    )
    .expect("package entry");
    package
}

/// Every reason a run lands on the interpreter is announced by exactly one `ENGINE001` line
/// naming it, ahead of the program's own output, and the program still runs.
#[test]
fn every_interpreter_landing_is_announced_once_with_its_reason() {
    let dir = tempfile::tempdir().expect("scratch");
    let hello = dir.path().join("hello.fab");
    fs::write(&hello, "main {\n    print \"hello\"\n}\n").expect("fixture");
    let declined = dir.path().join("omitted.fab");
    fs::write(
        &declined,
        "fn pag(int p optional coalesce 1) \u{2192} int { return p }\nmain {\n    print pag()\n}\n",
    )
    .expect("fixture");
    let cli = dir.path().join("tool.fab");
    fs::write(
        &cli,
        "@ cli \"tool\"\n@ option verbose long \"verbose\" type bool\nmain args args {\n  print args.verbose\n}\n",
    )
    .expect("fixture");
    let imported = dir.path().join("imported.fab");
    fs::write(
        &imported,
        "import from \"./jobs\" jobs\n\nmain {\n    print jobs.answer()\n}\n",
    )
    .expect("fixture");
    fs::write(
        dir.path().join("jobs.fab"),
        "@ public\nfn answer() \u{2192} int { return 42 }\n",
    )
    .expect("sibling");
    let package = declined_package(dir.path(), "");

    let cases: Vec<(&str, Outcome, &str, &[u8])> = vec![
        (
            "jit decline",
            outcome(faber().arg("run").arg(&declined)),
            "clif-jit declined",
            b"1\n",
        ),
        (
            "stats",
            outcome(faber().args(["run", "--stats"]).arg(&package)),
            "--stats and --stats-file need the interpreter",
            b"before\n1\n",
        ),
        (
            "shuffle seed",
            outcome(faber().args(["run", "--shuffle-seed", "3"]).arg(&hello)),
            "--shuffle-seed needs the interpreter",
            b"hello\n",
        ),
        (
            "cli entry",
            outcome(faber().arg("run").arg(&cli).args(["--", "--verbose"])),
            "CLI entry options are not bound by the JIT yet",
            b"true\n",
        ),
        (
            "sibling import",
            outcome(faber().arg("run").arg(&imported)),
            "sibling imports",
            b"42\n",
        ),
    ];
    for (name, result, reason, stdout) in cases {
        assert_eq!(result.status, Some(0), "{name}: {result:?}");
        let notes = host_notes(&result.stderr);
        assert_eq!(
            notes.len(),
            1,
            "{name}: exactly one note: {}",
            result.stderr
        );
        assert!(notes[0].contains(reason), "{name}: {}", notes[0]);
        assert!(
            notes[0].contains("running on the MIR interpreter (slow)"),
            "{name}: {}",
            notes[0]
        );
        // `--stats` appends its artifact to the program's own output.
        assert!(result.stdout.starts_with(stdout), "{name}: {result:?}");
        assert!(
            !String::from_utf8_lossy(&result.stdout).contains("ENGINE"),
            "{name}: the note never reaches stdout"
        );
    }
}

/// `--device reference` is the interpreter by request: it prints no engine note, with or without
/// the other interpreter-only options.
#[test]
fn the_oracle_route_prints_no_engine_note() {
    let dir = tempfile::tempdir().expect("scratch");
    let package = declined_package(dir.path(), "");
    for extra in [&[][..], &["--stats"][..], &["--shuffle-seed", "5"][..]] {
        let result = outcome(
            faber()
                .args(["run", "--device", "reference"])
                .args(extra)
                .arg(&package),
        );
        assert_eq!(result.status, Some(0), "{extra:?}: {result:?}");
        assert!(
            result.stderr.lines().all(|line| !line.contains("ENGINE00")),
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
        result.stderr.lines().all(|line| !line.contains("ENGINE00")),
        "{}",
        result.stderr
    );
}

/// Strict engine mode turns each announced fallback into a refusal with the same reason, exit
/// status 69 and no program output; a run the JIT accepts is unaffected.
#[test]
fn strict_engine_refuses_every_fallback_with_its_reason() {
    let dir = tempfile::tempdir().expect("scratch");
    let hello = dir.path().join("hello.fab");
    fs::write(&hello, "main {\n    print \"hello\"\n}\n").expect("fixture");
    let declined = declined_package(dir.path(), "");
    let manifest_strict = dir.path().join("manifest");
    fs::create_dir_all(&manifest_strict).expect("manifest dir");
    let manifest_strict = declined_package(&manifest_strict, "\n[run]\nstrict-engine = true\n");

    let cases: Vec<(&str, Outcome, &str)> = vec![
        (
            "jit decline",
            outcome(faber().args(["run", "--strict-engine"]).arg(&declined)),
            "clif-jit declined",
        ),
        (
            "stats",
            outcome(
                faber()
                    .args(["run", "--strict-engine", "--stats"])
                    .arg(&declined),
            ),
            "--stats and --stats-file need the interpreter",
        ),
        (
            "shuffle seed",
            outcome(
                faber()
                    .args(["run", "--strict-engine", "--shuffle-seed", "3"])
                    .arg(&hello),
            ),
            "--shuffle-seed needs the interpreter",
        ),
        (
            "manifest key",
            outcome(faber().arg("run").arg(&manifest_strict)),
            "clif-jit declined",
        ),
    ];
    for (name, result, reason) in cases {
        assert_eq!(result.status, Some(69), "{name}: {result:?}");
        assert!(result.stdout.is_empty(), "{name}: the program never ran");
        assert!(host_notes(&result.stderr).is_empty(), "{name}: no note");
        let refusal = result
            .stderr
            .lines()
            .find(|line| line.starts_with("error[ENGINE001:refused]"))
            .unwrap_or_else(|| panic!("{name}: the refusal line: {}", result.stderr));
        assert!(refusal.contains(reason), "{name}: {refusal}");
    }

    let accepted = outcome(faber().args(["run", "--strict-engine"]).arg(&hello));
    assert_eq!(accepted.status, Some(0), "{accepted:?}");
    assert_eq!(accepted.stdout, b"hello\n");
    assert!(accepted.stderr.is_empty(), "{}", accepted.stderr);
}

/// The manifest key rejects anything but a boolean, like every other manifest key.
#[test]
fn the_strict_engine_manifest_key_must_be_a_boolean() {
    let dir = tempfile::tempdir().expect("scratch");
    let package = declined_package(dir.path(), "\n[run]\nstrict-engine = \"yes\"\n");
    let result = outcome(faber().arg("run").arg(&package));
    assert_ne!(result.status, Some(0), "{result:?}");
    assert!(result.stdout.is_empty(), "{result:?}");
}

/// A program that declares kernels runs its host half on the JIT by default, on the device the
/// run selects with the worker and partition shape it asks for, and prints what the interpreted
/// host prints. The device receipt appears once.
#[cfg(feature = "device-runtime")]
#[test]
fn kernel_package_default_route_runs_its_host_on_the_jit() {
    let package = root().join("corpus/acceptance/cpu-proba-kernels");
    let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&package));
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
            .args(["run", "--device", "reference", "--threads", "2"])
            .arg(&package),
    );
    assert_eq!(misuse.status, Some(64), "{misuse:?}");
}

/// A kernel program whose host half the JIT declines runs on the interpreter against the same
/// device, announced once, with each kernel the native compiler declines named once. Strict mode
/// refuses the kernel first. Stdout matches the interpreted route's.
#[cfg(feature = "device-runtime")]
#[test]
fn kernel_program_fallbacks_are_announced_per_kernel_and_once() {
    let package = root().join("corpus/simulations/swarm-decimal/smoke");
    let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&package));
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    assert!(host_notes(&oracle.stderr).is_empty() && lane_notes(&oracle.stderr).is_empty());

    let result = outcome(
        faber()
            .args(["run", "--device", "cpu", "--threads", "2"])
            .arg(&package),
    );
    assert_eq!(result.status, Some(0), "{result:?}");
    assert_eq!(result.stdout, oracle.stdout, "stdout");
    let host = host_notes(&result.stderr);
    assert_eq!(host.len(), 1, "one host note: {}", result.stderr);
    assert!(
        host[0].contains("clif-jit declined the host half of this kernel program"),
        "{}",
        host[0]
    );
    let lanes = lane_notes(&result.stderr);
    assert_eq!(
        lanes.len(),
        1,
        "one note per declined kernel: {}",
        result.stderr
    );
    assert!(lanes[0].contains("kernel `scale_into`"), "{}", lanes[0]);
    assert_eq!(
        result
            .stderr
            .lines()
            .filter(|line| line.starts_with("device: selected backend `cpu`"))
            .count(),
        1,
        "one device receipt even though the JIT attempt preceded the interpreter: {}",
        result.stderr
    );

    let strict = outcome(
        faber()
            .args([
                "run",
                "--strict-engine",
                "--device",
                "cpu",
                "--threads",
                "2",
            ])
            .arg(&package),
    );
    assert_eq!(strict.status, Some(69), "{strict:?}");
    assert!(strict.stdout.is_empty(), "the program never ran");
    assert!(
        strict.stderr.contains("error[ENGINE002:refused]")
            && strict.stderr.contains("kernel `scale_into`"),
        "{}",
        strict.stderr
    );
}
