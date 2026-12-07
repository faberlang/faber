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
    const CHILD: &str = "FABER_DEPRECATED_IO_FATAL_WRITE_CHILD";
    const READY: &str = "-- deprecated-io fatal write: entering JIT image --";
    const SURVIVED: &str = "-- deprecated-io fatal write: host survived --\n";
    const AFTER: &str = "post\n";
    if let Some(entry) = std::env::var_os(CHILD) {
        faber_cli::package::register_clif_runtime();
        let library_home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib");
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_library_home(library_home)
            .with_clif_engine(ClifEngine::Jit(
                radix_module::installed_clif_runtime()
                    .expect("runtime symbols")
                    .clone(),
            ));
        // Use package linking to supply the real imported console sink implementations.
        let result = radix_program::emit::compile_package_clif(
            &config,
            Path::new(&entry),
            &faber_cli::package::mir::faber_mir_seams(),
        );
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

    let source = concat!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
        "import from \"norma:console\"\n\n",
        "main {\n",
        "    console.out ⇇ \"§\\n\"(\"ante\")\n",
        "    console.err ⇇ \"§\\n\"(\"post\")\n",
        "}\n",
    );
    let dir = tempfile::tempdir().expect("temporary source directory");
    let entry = dir.path().join("fatal-write.fab");
    std::fs::write(&entry, source).expect("write test source");
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "deprecated_io_test::deprecated_io_rewrite_failing_console_sink_write_terminates_host",
            "--nocapture",
        ])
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
