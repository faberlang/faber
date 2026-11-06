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

fn has_diagnostic_identity(stderr: &str, identity: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(identity))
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

/// Two input shapes the JIT serves through package preparation, as the interpreter does: an
/// `@ cli` program's options bind from the program arguments (the JIT would otherwise run them
/// with defaults), and a lone `.fab` file that imports a sibling module links through the
/// package route (the single-file clif compile resolves no file imports). Both run on the JIT:
/// strict engine mode, which refuses any interpreter landing, completes with the bound values.
/// Pinned end to end by `run_integration_test.rs`
/// (`run_cli_root_*_option_executes_without_cargo_or_rust_emit`,
/// `run_import_cycle_failure_does_not_emit_rust`); this is the engine-side statement of the
/// same contracts.
#[test]
fn cli_options_and_file_imports_bind_on_the_jit() {
    let dir = tempfile::tempdir().expect("scratch");
    let cli = dir.path().join("tool.fab");
    fs::write(
        &cli,
        "@ cli \"tool\"\n@ option verbose long \"verbose\" type bool\nmain args args {\n  print args.verbose\n}\n",
    )
    .expect("fixture");
    let plain = outcome(
        faber()
            .args(["run", "--strict-engine"])
            .arg(&cli)
            .args(["--", "--verbose"]),
    );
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
    let plain = outcome(faber().args(["run", "--strict-engine"]).arg(&imported));
    assert_eq!(plain.status, Some(0), "{plain:?}");
    assert_eq!(plain.stdout, b"42\n", "the sibling import must link");
    assert!(host_notes(&plain.stderr).is_empty(), "{plain:?}");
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
    let package = declined_package(dir.path(), "");

    let cases: Vec<(&str, Outcome, &str, &[u8])> = vec![
        (
            "jit decline",
            outcome(faber().arg("run").arg(&declined)),
            "clif-jit",
            b"1\n",
        ),
        (
            "stats",
            outcome(faber().args(["run", "--stats"]).arg(&package)),
            "--stats",
            b"before\n1\n",
        ),
        (
            "shuffle seed",
            outcome(faber().args(["run", "--shuffle-seed", "3"]).arg(&hello)),
            "--shuffle-seed",
            b"hello\n",
        ),
    ];
    for (name, result, argument, stdout) in cases {
        assert_eq!(result.status, Some(0), "{name}: {result:?}");
        let notes = host_notes(&result.stderr);
        assert_eq!(
            notes.len(),
            1,
            "{name}: exactly one note: {}",
            result.stderr
        );
        assert!(
            notes[0].starts_with("info[ENGINE001]"),
            "{name}: {}",
            notes[0]
        );
        assert!(notes[0].contains(argument), "{name}: {}", notes[0]);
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
            "clif-jit",
        ),
        (
            "stats",
            outcome(
                faber()
                    .args(["run", "--strict-engine", "--stats"])
                    .arg(&declined),
            ),
            "--stats",
        ),
        (
            "shuffle seed",
            outcome(
                faber()
                    .args(["run", "--strict-engine", "--shuffle-seed", "3"])
                    .arg(&hello),
            ),
            "--shuffle-seed",
        ),
        (
            "manifest key",
            outcome(faber().arg("run").arg(&manifest_strict)),
            "clif-jit",
        ),
    ];
    for (name, result, argument) in cases {
        assert_eq!(result.status, Some(69), "{name}: {result:?}");
        assert!(result.stdout.is_empty(), "{name}: the program never ran");
        assert!(host_notes(&result.stderr).is_empty(), "{name}: no note");
        let refusal = result
            .stderr
            .lines()
            .find(|line| line.starts_with("error[ENGINE001:refused]"))
            .unwrap_or_else(|| panic!("{name}: the refusal line: {}", result.stderr));
        assert!(refusal.contains(argument), "{name}: {refusal}");
    }

    let accepted = outcome(faber().args(["run", "--strict-engine"]).arg(&hello));
    assert_eq!(accepted.status, Some(0), "{accepted:?}");
    assert_eq!(accepted.stdout, b"hello\n");
    assert!(accepted.stderr.is_empty(), "{}", accepted.stderr);
}

/// A `wrapping<u64>` program (a SplitMix counter hash: constants above `i64::MAX`, wrapping
/// multiplication and addition, unsigned shifts, a remainder taken through the unbounded integer)
/// runs on the JIT with no fallback under the strict engine, and prints what the oracle prints.
#[test]
fn a_wrapping_u64_hash_runs_strict_on_the_jit_like_the_oracle() {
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
    let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    let strict = outcome(faber().args(["run", "--strict-engine"]).arg(&source));
    assert_eq!(strict.status, Some(0), "{strict:?}");
    assert_eq!(strict.stdout, oracle.stdout, "stdout");
    assert!(strict.stderr.is_empty(), "{}", strict.stderr);
    assert_eq!(oracle.stdout.iter().filter(|b| **b == b'\n').count(), 9);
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
        r#"@ public
kernel scale_into(tf32[4] input, f32 factor, mut tf32[4] output) → void {
    output ⇇ input * factor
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
        r#"@ public
kernel scale_into(tf32[4] input, f32 factor, mut tf32[4] output) → void {
    output ⇇ input * factor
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
                .args(["run", "--device", "reference"])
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
            r#"@ public
kernel scale_into(tf32[4] input, f32 factor, mut tf32[4] output) → void {{
    output ⇇ input * factor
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
        let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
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
/// JIT host lowers natively) or a file write (a conversation it declines, so the interpreter runs
/// it); neither may happen. The clean input proves each program does write.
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
            "fn say(string msg) → void ⇥ value {\n    return call 'consolum:scribe' (msg) ↦ void\n}",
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
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&console)
            .args(["--", "0"]),
    );
    assert_eq!(clean.status, Some(0), "{clean:?}");
    assert_eq!(clean.stdout, b"effect\nafter\n", "{clean:?}");
    let faulted = outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&console)
            .args(["--", "5"]),
    );
    assert_eq!(faulted.status, Some(70), "{faulted:?}");
    assert_eq!(
        faulted.stdout, b"",
        "no effect before the fault: {faulted:?}"
    );
    assert_eq!(
        faulted
            .stderr
            .matches("error[PKG001:E_DEVICE_KERNEL_FAULT]")
            .count(),
        1,
        "{}",
        faulted.stderr
    );

    // File write: the default engine runs it, the interpreter or the JIT.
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

/// A byte list read as a tensor (`list<b8> ↦ tensor<E, dims> via Le|Be`) on the JIT host decodes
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
        r#"@ public
kernel scale_into(tf32[4] input, f32 factor, mut tf32[4] output) → void {
    output ⇇ input * factor
}

fn matrix<size N, size K>(list<b8> raw, tensor<f32, [N]> rows, tensor<f32, [K]> cols) → tensor<f32, [N, K]> ⇥ string {
    let tensor<f32, [N, K]> loaded ← raw ↦ tensor<f32, [size N, size K]> via Le
    print rows[[1]] + cols[[0]]
    return loaded
}

main {
    mut tf32[4] input ← tf32[4] {}
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
    let list<b8> floats ← [0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64] ↦ list<b8>
    let tensor<f32, [2, 2]> grid ← floats ↦ tensor<f32, [2, 2]> via Le
    print grid[[0, 0]]
    print grid[[1, 1]]
    let tensor<f32, [4]> flat ← floats ↦ tensor<f32, [4]> via Le
    print flat[[2]]
    let tensor<f32, [4]> swapped ← floats ↦ tensor<f32, [4]> via Be
    print swapped[[0]]
    let list<b8> doubles ← [63, 240, 0, 0, 0, 0, 0, 0, 64, 4, 0, 0, 0, 0, 0, 0] ↦ list<b8>
    let tensor<f64, [2]> pair ← doubles ↦ tensor<f64, [2]> via Be
    print pair[[0]]
    print pair[[1]]
    let list<b8> ints ← [1, 0, 0, 0, 255, 255, 255, 255] ↦ list<b8>
    let tensor<i32, [2]> signed ← ints ↦ tensor<i32, [2]> via Le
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
    let tensor<f32, [4]> short ← raw ↦ tensor<f32, [4]> via Le ⊥ fallback
    print short[[0]]
    do {
        let tensor<f32, [4]> bad ← raw ↦ tensor<f32, [4]> via Le
        print bad[[0]]
    }
    catch err {
        print err
    }
    print "before"
    let tensor<f32, [4]> fatal ← raw ↦ tensor<f32, [4]> via Le
    print fatal[[0]]
    print "after"
}
"#,
    )
    .expect("fixture");
    let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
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
    let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
    assert_eq!(oracle.status, Some(65), "{oracle:?}");
    assert!(
        oracle.stdout.ends_with(b"before\n"),
        "the fatal mismatch ends the run: {oracle:?}"
    );
    let result = outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&source),
    );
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
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&source)
            .args(["--", "0"]),
    );
    assert_eq!(clean.status, Some(0), "{clean:?}");
    assert_eq!(clean.stdout, b"before\nafter\n", "{clean:?}");

    // One past the end of `dst`, the fault stops the run at the print after the launch.
    let faulted = outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&source)
            .args(["--", "5"]),
    );
    assert_eq!(faulted.status, Some(70), "{faulted:?}");
    assert_eq!(
        faulted.stdout, b"before\n",
        "nothing printed after the fault"
    );
    assert_eq!(
        faulted
            .stderr
            .matches("error[PKG001:E_DEVICE_KERNEL_FAULT]")
            .count(),
        1,
        "one packaged diagnostic: {}",
        faulted.stderr
    );
}

/// A kernel program whose host half runs on the JIT but whose kernel the native compiler declines
/// announces that kernel once and no host fallback, and its output is the interpreted route's.
/// Strict mode refuses the kernel first.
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
    assert!(
        host_notes(&result.stderr).is_empty(),
        "the host half runs on the JIT: {}",
        result.stderr
    );
    let lanes = lane_notes(&result.stderr);
    assert_eq!(
        lanes.len(),
        1,
        "one note per declined kernel: {}",
        result.stderr
    );
    assert!(lanes[0].contains("scale_into"), "{}", lanes[0]);
    assert_eq!(
        result
            .stderr
            .lines()
            .filter(|line| line.starts_with("device: selected backend `cpu`"))
            .count(),
        1,
        "one device receipt: {}",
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
        has_diagnostic_identity(&strict.stderr, "error[ENGINE002:refused]")
            && strict.stderr.contains("scale_into"),
        "{}",
        strict.stderr
    );
}

/// A kernel program whose host half the JIT declines (a file write is an interpreter-only
/// conversation) runs on the interpreter against the same device, announced once, with the kernel
/// still compiled natively. Stdout and the file written match the interpreted route's, and strict
/// mode refuses the host half by name before anything runs.
#[cfg(feature = "device-runtime")]
#[test]
fn a_declined_host_half_runs_on_the_interpreter_against_the_same_device() {
    let dir = tempfile::tempdir().expect("scratch");
    let written = dir.path().join("effect.out");
    let source = dir.path().join("declined.fab");
    fs::write(
        &source,
        format!(
            r#"import from "norma:fs" fsys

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
    let oracle = outcome(faber().args(["run", "--device", "reference"]).arg(&source));
    assert_eq!(oracle.status, Some(0), "{oracle:?}");
    assert_eq!(oracle.stdout, b"3.0\n", "{oracle:?}");
    assert_eq!(fs::read(&written).expect("the oracle writes"), b"written");
    fs::remove_file(&written).expect("reset");

    let result = outcome(faber().args(["run", "--device", "cpu"]).arg(&source));
    assert_eq!(result.status, Some(0), "{result:?}");
    assert_eq!(result.stdout, oracle.stdout, "stdout");
    assert_eq!(fs::read(&written).expect("the run writes"), b"written");
    fs::remove_file(&written).expect("reset");
    let host = host_notes(&result.stderr);
    assert_eq!(host.len(), 1, "one host note: {}", result.stderr);
    assert!(
        host[0].contains("clif-jit declined the host half of this kernel program"),
        "{}",
        host[0]
    );
    assert!(
        lane_notes(&result.stderr).is_empty(),
        "the kernel compiles natively: {}",
        result.stderr
    );

    let strict = outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&source),
    );
    assert_eq!(strict.status, Some(69), "{strict:?}");
    assert!(strict.stdout.is_empty(), "the program never ran");
    assert!(!written.exists(), "nothing ran before the refusal");
    assert!(
        strict
            .stderr
            .lines()
            .any(|line| line.starts_with("error[ENGINE001:refused]")),
        "{}",
        strict.stderr
    );
}

fn strict_cpu_kernel_run(source: &str, name: &str) -> Outcome {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join(format!("{name}.fab"));
    fs::write(&entry, source).expect("write kernel program");
    outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "cpu"])
            .arg(&entry),
    )
}

fn assert_strict_cpu_jit_success(result: Outcome, construct: &str) {
    assert_eq!(result.status, Some(0), "{construct}: {result:?}");
    assert!(result.stdout.is_empty(), "{construct}: {result:?}");
    assert!(
        !result.stderr.contains("ENGINE001"),
        "{construct} fell back from the strict JIT host: {result:?}"
    );
}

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

fn assert_strict_metal_jit_matches_reference(source: &str, name: &str) {
    let dir = tempfile::tempdir().expect("scratch");
    let entry = dir.path().join(format!("{name}.fab"));
    fs::write(&entry, source).expect("write kernel program");

    let reference = outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "reference"])
            .arg(&entry),
    );
    assert_eq!(reference.status, Some(0), "{name} reference: {reference:?}");
    assert!(
        !reference.stdout.is_empty(),
        "{name} should expose its result on stdout"
    );

    let metal = outcome(
        faber()
            .args(["run", "--strict-engine", "--device", "metal"])
            .arg(&entry),
    );
    const METAL_RECEIPT: &str = "device: selected backend `metal` on ";
    if !metal
        .stderr
        .lines()
        .any(|line| line.starts_with(METAL_RECEIPT))
    {
        eprintln!("SKIP {name}: no Metal device ({})", metal.stderr.trim());
        return;
    }
    assert_eq!(metal.status, Some(0), "{name} Metal: {metal:?}");
    assert!(
        !metal.stderr.contains("ENGINE001"),
        "{name} fell back from the strict JIT host: {metal:?}"
    );
    assert_eq!(
        metal.stdout, reference.stdout,
        "{name}: Metal output differs from --device reference"
    );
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
