#![cfg(feature = "private-tests")]
#![cfg(all(feature = "mir-clif", unix))]

//! Fatal write behavior through the real imported Norma console sink.

use std::path::Path;

use radix_module::driver::Config;
use radix_module::{ClifEngine, Output, Target};

/// A `⇇` through the imported `console.out` constant whose host write fails
/// terminates the host: nothing after the failed write runs. The child runs the
/// JIT image with file descriptor 1 pointing at a pipe without a reader, so the
/// stdout sink write fails; a following stderr sink write marks survival.
#[test]
fn deprecated_io_rewrite_failing_console_sink_write_terminates_host() {
    assert_failed_write(false);
}

#[test]
fn deprecated_io_rewrite_failing_keyword_write_terminates_host() {
    assert_failed_write(true);
}

fn assert_failed_write(rewritten: bool) {
    const CHILD: &str = "FABER_DEPRECATED_IO_FATAL_WRITE_CHILD";
    const READY: &str = "-- deprecated-io fatal write: entering JIT image --";
    const SURVIVED: &str = "-- deprecated-io fatal write: host survived --\n";
    const AFTER: &str = "post\n";
    if let Some(entry) = std::env::var_os(CHILD) {
        faber_cli::package::register_clif_runtime();
        let library_home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_library_home(library_home)
            .with_clif_engine(ClifEngine::Jit(
                radix_module::installed_clif_runtime()
                    .expect("runtime symbols")
                    .clone(),
            ));
        let seams = faber_cli::package::mir::faber_mir_seams();
        let result = if rewritten {
            radix_program_mir::emit::compile_file_clif(&config, Path::new(&entry), &seams, Some(&[]))
        } else {
            radix_program_mir::emit::compile_package_clif(&config, Path::new(&entry), &seams)
        };
        assert!(result.success(), "compile: {:?}", result.diagnostics);
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("no JIT image");
        };
        let mut status = None;
        // SAFETY: the production host supplies the live arena expected by the JIT image.
        // File descriptor 1 becomes a pipe with no reader before the image runs,
        // so its first stdout write fails; the saved duplicate restores it after.
        unsafe {
            let saved = libc::dup(1);
            assert!(saved >= 0, "dup stdout");
            let mut fds = [0i32; 2];
            assert_eq!(libc::pipe(fds.as_mut_ptr()), 0, "pipe");
            libc::close(fds[0]);
            let mut out = std::io::stdout();
            let _ = std::io::Write::flush(&mut out);
            assert_eq!(libc::dup2(fds[1], 1), 1, "dup2 broken pipe onto stdout");
            (radix_module::installed_clif_host_ops()
                .expect("host ops")
                .run_with_arena)(Vec::new(), &mut |arena| {
                let incipit = output.program.incipit();
                // Stdout is broken by design. Stderr is unbuffered and --nocapture
                // keeps this marker visible even if the image terminates the child.
                eprintln!("{READY}");
                status = Some(incipit(arena.cast_mut()));
            });
            libc::dup2(saved, 1);
            libc::close(saved);
            libc::close(fds[1]);
        }
        print!("{SURVIVED}");
        eprint!("{SURVIVED}");
        assert_eq!(status, Some(0));
        return;
    }

    let source = if rewritten {
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    write \"ante\"\n    warn \"post\"\n}\n"
    } else {
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "import from \"norma:console\"\n\n",
            "main {\n",
            "    console.out ⇇ \"§\\n\"(\"ante\")\n",
            "    console.err ⇇ \"§\\n\"(\"post\")\n",
            "}\n",
        )
    };
    let dir = tempfile::tempdir().expect("temporary source directory");
    let entry = dir.path().join("fatal-write.fab");
    std::fs::write(&entry, source).expect("write test source");
    let test = if rewritten {
        "deprecated_io_test::deprecated_io_rewrite_failing_keyword_write_terminates_host"
    } else {
        "deprecated_io_test::deprecated_io_rewrite_failing_console_sink_write_terminates_host"
    };
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, &entry)
        .output()
        .expect("run fatal-write case");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        stderr.lines().any(|line| line == READY),
        "child did not reach JIT entry: status {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    assert!(
        !stdout.contains(SURVIVED) && !stderr.contains(SURVIVED) && !stderr.contains(AFTER),
        "host kept running after a failed console sink write: status {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    assert!(
        !output.status.success(),
        "host exited cleanly after a failed console sink write: {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
}

/// Compare host bytes without rendering any compiler diagnostics into stderr.
#[test]
fn deprecated_io_rewrite_manifestless_bytes() {
    const CHILD: &str = "FABER_DEPRECATED_IO_BYTES_CHILD";
    const START: &str = "-- stdout start --\n";
    const END: &str = "-- stdout end --\n";
    const GROUPING: &str = include_str!("../../../corpus/behavior/deprecated-io/print-grouping/main.fab");
    let (grouping, expected) = GROUPING.split_once("+++ text stdout\n").unwrap();
    if let Some(path) = std::env::var_os(CHILD) {
        faber_cli::package::register_clif_runtime();
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_library_home(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native"))
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone()));
        let result = radix_program_mir::emit::compile_file_clif(
            &config,
            Path::new(&path),
            &faber_cli::package::mir::faber_mir_seams(),
            Some(&[]),
        );
        assert!(result.success(), "{:?}", result.diagnostics);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diag| diag.diagnostic_id() == Some(radix_module::diagnostics::DiagnosticId::IoFormDeprecated))
        );
        let Some(Output::ClifJit(image)) = result.output else {
            panic!("expected image")
        };
        print!("{START}");
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
        let mut status = None;
        // SAFETY: the runtime owns the live arena provided to the image.
        unsafe {
            (radix_module::installed_clif_host_ops()
                .unwrap()
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((image.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0));
        print!("{END}");
        return;
    }
    const WRITE: &str = include_str!("../../../corpus/behavior/deprecated-io/write/main.fab");
    const READ_LINE: &str = include_str!("../../../corpus/behavior/deprecated-io/read-line/main.fab");
    const COLLECTIONS: &str = include_str!("../../../corpus/behavior/deprecated-io/print-collections/main.fab");
    const LEADING: &str = include_str!("../../../corpus/behavior/deprecated-io/print-literal-arguments/main.fab");
    let (write, write_stdout) = WRITE.split_once("+++ text stdout\n").unwrap();
    let (read, read_stdout) = READ_LINE.split_once("+++ text stdout\n").unwrap();
    let (collections, collections_stdout) = COLLECTIONS.split_once("+++ text stdout\n").unwrap();
    let (leading, leading_stdout) = LEADING.split_once("+++ text stdout\n").unwrap();
    for (source, stdout, stderr, input) in [
        (grouping, expected, "", ""),
        (write, write_stdout, "", ""),
        (read, read_stdout, "", "one\ntwo\n"),
        (collections, collections_stdout, "", ""),
        (leading, leading_stdout, "", ""),
        (
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn first() → signed { write \"a\"\n return 1 }\nfn second() → signed { write \"b\"\n return 2 }\nmain {\n let _ line ← read line\n print line\n print true, first(), second()\n warn 42, 73\n debug 62, 91\n}\n",
            "one\nabtrue 1 2\n",
            "42 73\n62 91\n",
            "one\n",
        ),
        (include_str!("fixtures/deprecated-io-standalone.fab"), "verum falsum\n!", "", ""),
    ] {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("standalone.fab");
        std::fs::write(&path, source).unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "deprecated_io_test::deprecated_io_rewrite_manifestless_bytes",
                "--nocapture",
            ])
            .env(CHILD, &path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        let actual = String::from_utf8(output.stdout).unwrap();
        assert!(output.status.success(), "{actual}\n{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(
            actual
                .split_once(START)
                .unwrap()
                .1
                .split_once(END)
                .unwrap()
                .0
                .as_bytes(),
            stdout.as_bytes()
        );
        assert_eq!(output.stderr, stderr.as_bytes());
    }
}
