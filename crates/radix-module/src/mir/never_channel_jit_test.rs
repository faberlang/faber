//! Driver-to-native execution of the two-channel `never` corpus case.
//!
//! `→ never ⇥ E` calls have no success storage on clif-jit: the caught edge
//! hands the error to the handler, a propagating caller re-raises it on its own
//! channel, a caught `⊥` fallback is the only normal value, and a `→ never`
//! diverger traps instead of returning. The MIR and emitter tests pin the
//! shapes; this one runs the image on the CPU JIT and compares the corpus
//! stdout oracle.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

const CHILD_CASE: &str = "FABER_TEST_NEVER_JIT_CASE";
const STDOUT_START: &str = "--- corpus stdout ---\n";
const STDOUT_END: &str = "--- end corpus stdout ---\n";

fn corpus_case() -> String {
    let path = format!(
        "{}/../../corpus/behavior/never/two-channel-calls/main.fab",
        env!("CARGO_MANIFEST_DIR")
    );
    let case = std::fs::read_to_string(&path).expect("the two-channel corpus case is readable");
    // The bare module compiler resolves no `norma:` import, so each written
    // value is printed instead; every call stays live and the oracle is the same.
    case.lines()
        .filter(|line| !line.contains("norma:console"))
        .map(|line| match line.trim_start().strip_prefix("console.out ⇇ \"§\\n\"( ") {
            Some(rest) => format!(
                "{}print {}",
                &line[..line.len() - line.trim_start().len()],
                rest.strip_suffix(')').unwrap_or(rest)
            ),
            None => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The case without its `main`: every helper stays as the corpus declares it.
fn helpers(source: &str) -> &str {
    let start = source
        .find("fn hard_stop()")
        .expect("the case declares its hard diverger");
    let end = source.find("\nmain {").expect("the case declares a main");
    &source[start..end]
}

fn run_child(test: &str, case: &str) -> std::process::Output {
    std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD_CASE, case)
        .output()
        .unwrap_or_else(|err| panic!("{case}: could not spawn JIT child: {err}"))
}

fn jit_image(source: &str, case: &str) -> crate::Output {
    faber_cli::package::register_clif_runtime();
    let runtime = crate::installed_clif_runtime().expect("linked CLIF runtime");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(runtime.clone())),
    );
    let result = crate::driver::compile(&session, "corpus.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{case} declined to compile: {:?}", result.diagnostics);
    result
        .output
        .unwrap_or_else(|| panic!("{case} produced no JIT image"))
}

/// SAFETY: the arena and imports come from the same linked runtime, and the
/// image is live throughout the call.
unsafe fn run(output: &crate::Output) -> i32 {
    let crate::Output::ClifJit(image) = output else {
        panic!("expected a clif-jit image");
    };
    let host = crate::installed_clif_host_ops().expect("linked CLIF host operations");
    let mut status = None;
    unsafe {
        (host.run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    status.expect("the image returns an exit status")
}

/// The corpus case prints its oracle on clif-jit: the bottom calls route their
/// errors and the fallbacks are the only normal values.
#[test]
fn never_two_channel_calls_execute_clif_jit() {
    const TEST: &str = "mir::never_channel_jit_test::never_two_channel_calls_execute_clif_jit";
    let source = corpus_case();
    assert!(source.contains("print nested(true)"), "{source}");
    if std::env::var_os(CHILD_CASE).is_none() {
        // A production runtime trap exits the process, so each image runs in a
        // child that reports this case alone.
        let output = run_child(TEST, "two-channel-calls");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 JIT output");
        assert!(
            output.status.success(),
            "JIT child failed ({}):\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        let fixture = corpus_case();
        let (_, oracle) = fixture
            .split_once("+++ text stdout\n")
            .expect("the case has a stdout oracle");
        let actual = stdout
            .split_once(STDOUT_START)
            .and_then(|(_, rest)| rest.rsplit_once(STDOUT_END))
            .unwrap_or_else(|| panic!("missing JIT output delimiters: {stdout:?}"))
            .0;
        assert_eq!(actual, format!("{}\n", oracle.trim_end()));
        return;
    }
    let output = jit_image(&source, "two-channel-calls");
    print!("{STDOUT_START}");
    let status = unsafe { run(&output) };
    print!("{STDOUT_END}");
    assert_eq!(status, 0, "two-channel-calls failed");
}

/// A `→ never` diverger reached on clif-jit aborts with its message and a
/// failing status: no success register or slot is read as its result, and the
/// statements after the call never run.
#[test]
fn never_divergence_traps_on_clif_jit() {
    const TEST: &str = "mir::never_channel_jit_test::never_divergence_traps_on_clif_jit";
    let source = corpus_case();
    let diverging = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}\nmain {{\n    hard_stop()\n}}\n",
        helpers(&source)
    );
    if std::env::var_os(CHILD_CASE).is_none() {
        let output = run_child(TEST, "diverging-main");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "a `→ never` call must not return normally: {stdout}");
        assert!(
            stderr.contains("abort: unexpected hard stop"),
            "the abort carries the panic message: {stderr}"
        );
        assert!(
            !stdout.contains(STDOUT_END),
            "no statement after the diverging call runs: {stdout}"
        );
        return;
    }
    let output = jit_image(&diverging, "diverging-main");
    print!("{STDOUT_START}");
    let status = unsafe { run(&output) };
    print!("{STDOUT_END}");
    panic!("a `→ never` call returned {status} instead of aborting");
}
