//! Source-compilation and output assertions shared by the C target's Rust tests.
//!
//! These helpers pass source through `radix_module::driver::compile` with the C
//! target and development locale root. Callers supply a source name and complete
//! source, or use `inline` to add English frontmatter. Success helpers
//! return generated C; rejection helpers require no output and inspect structured
//! diagnostic facts rather than localized prose. Failed expectations panic.
//!
//! Reader-pack loading and build-time input evaluation belong to the module driver;
//! the supplied filename is not loaded as the source. Each compilation creates its
//! own session. These helpers do not write generated files, launch a C compiler, or
//! execute the generated program: pinned text proves emitted shape only. `emitted`
//! additionally normalizes interned text literals for assertions, losing pool/header
//! evidence. Use `program` for translation-unit snapshots that must retain it.

use crate::error::UNSUPPORTED_ISSUE;
use radix_module::codegen::Target;
use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{CompileResult, Output};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_C_PROGRAM: AtomicUsize = AtomicUsize::new(0);

/// Assert that a shaped operation is refused by the C emitter under one of the
/// shared lift issue identities, and return its operator label.
pub(crate) fn rejected_shaped_lift(name: &str, source: &str, expected_issue: &str) -> String {
    let result = compile_c(name, source);
    assert!(result.output.is_none(), "{name} must not emit a program");
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == Some("CODEGEN001"))
        .unwrap_or_else(|| panic!("expected CODEGEN001, got {:?}", result.diagnostics));
    let arg = |wanted: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == wanted)
            .map_or_else(
                || panic!("missing diagnostic arg {wanted}"),
                |arg| arg.value.as_str(),
            )
    };
    assert_eq!(
        arg("issue"),
        radix_codegen_shared::not_yet_issue(expected_issue),
        "a shaped lift is a gap"
    );
    assert_eq!(arg("target"), "HirC");
    arg("op").to_owned()
}

/// Compile complete source under the C target, retaining output and all diagnostics.
///
/// `name` identifies the source in diagnostics and supplies the root for build-time
/// embeds; it does not load that path as source or discover sibling imports. The
/// driver's reader-pack loading and build-time evaluation still apply, so this is
/// not an isolated parser probe. The default request installs no caller-resolved
/// package identities or provider facts. Earlier front-end failures are returned
/// unchanged, not asserted to be C rejections; all diagnostics remain in the result.
pub(crate) fn compile_c(name: &str, source: &str) -> CompileResult {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    compile(&session, name, source, ModuleCompileRequest::default())
}

/// Extract the C translation unit from a complete-source compilation.
///
/// This checks the output variant, not the absence of warnings or other diagnostics.
///
/// # Panics
/// Panics if compilation produces no output or output for another target.
pub(crate) fn program(name: &str, source: &str) -> String {
    let result = compile_c(name, source);
    match result.output {
        Some(Output::C(out)) => out.code,
        _ => panic!("expected a C program for {name}: {:?}", result.diagnostics),
    }
}

/// Return the `construct` argument of the first `CODEGEN001` diagnostic.
///
/// Requires absent output and the C leaf's `issue` and `target` facts. An earlier
/// semantic failure does not satisfy this assertion. Diagnostic arguments, not
/// rendered wording, identify a rejection independently of the message locale.
/// Only the first matching diagnostic is inspected; this does not assert that it
/// is the sole diagnostic or that later errors have the same rejection identity.
///
/// # Panics
/// Panics if output exists, the diagnostic or a required argument is missing, or
/// the issue/target does not identify the C leaf's unsupported-construct error.
pub(crate) fn rejected_construct(name: &str, source: &str) -> String {
    let result = compile_c(name, source);
    assert!(result.output.is_none(), "{name} must not emit a program");
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == Some("CODEGEN001"))
        .unwrap_or_else(|| panic!("expected CODEGEN001, got {:?}", result.diagnostics));
    let arg = |wanted: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == wanted)
            .map_or_else(
                || panic!("missing diagnostic arg {wanted}"),
                |arg| arg.value.clone(),
            )
    };
    // The leaf's own refusals carry either the permanent identity or its gap
    // twin; a shared gate's issue would match neither.
    let issue = arg("issue");
    assert!(
        issue == UNSUPPORTED_ISSUE
            || issue == radix_codegen_shared::not_yet_issue(UNSUPPORTED_ISSUE),
        "not the C leaf's refusal family: {issue}"
    );
    assert_eq!(arg("target"), "c");
    arg("construct")
}

/// Wrap a source body in English frontmatter and append a trailing newline.
///
/// `body` must not already contain frontmatter; it is not parsed or escaped here.
pub(crate) fn inline(body: &str) -> String {
    format!("+++ toml\nlocale = \"en\"\n+++ faber\n{body}\n")
}

/// Compile an English source body and normalize literal references in its C output.
///
/// Use `program` instead when literal pooling or static metadata is under test.
/// The result retains C escape spelling, not decoded UTF-8, and is intended only
/// for textual assertions: normalization removes runtime text headers, so the
/// returned string must not be treated as executable C with equivalent text values.
///
/// # Panics
/// Panics under the same missing/wrong-output conditions as `program`.
pub(crate) fn emitted(body: &str) -> String {
    deliteralize(&program("case.fab", &inline(body)))
}

/// Compile the source through the C emitter, build its generated C, and return stdout.
/// `CC` selects the compiler; otherwise the host `cc` command is used. The generated
/// executable and source are isolated in a process-unique temporary directory.
///
/// # Panics
/// Panics when Faber compilation, native compilation, execution, or UTF-8 decoding fails.
pub(crate) fn run_c(body: &str) -> String {
    run_c_with_worker_count(body, radix_codegen_shared::HostWorkerCount::RuntimeDefault)
}

/// Compile and run the C route with a pinned worker count, returning stdout.
pub(crate) fn run_c_with_worker_count(
    body: &str,
    workers: radix_codegen_shared::HostWorkerCount,
) -> String {
    let code = crate::with_host_worker_count(program("run-c.fab", &inline(body)), workers);
    run_c_code(&code)
}

/// Compile and run a host lane loop with the runtime's test-only exact chunk override.
pub(crate) fn run_c_with_exact_host_chunks(
    body: &str,
    workers: radix_codegen_shared::HostWorkerCount,
    chunks: usize,
) -> String {
    let code =
        crate::with_host_worker_count(program("run-c-host-lane.fab", &inline(body)), workers);
    run_c_code(&format!(
        "#define FABER_LANE_TEST_EXACT_CHUNKS {chunks}\n{code}"
    ))
}

/// Compile and execute an already emitted C program (also used for runtime-only regression tests).
pub(crate) fn run_c_code(code: &str) -> String {
    let run = run_c_output(code);
    assert!(
        run.status.success(),
        "generated C program failed with {}:\n{}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).expect("generated C stdout is UTF-8")
}

/// Compile and execute a C program expected to fail, returning its stderr.
pub(crate) fn run_c_failure(body: &str) -> String {
    let code = program("run-c-failure.fab", &inline(body));
    let run = run_c_output(&code);
    assert!(
        !run.status.success(),
        "generated C program unexpectedly succeeded with stdout: {}",
        String::from_utf8_lossy(&run.stdout)
    );
    String::from_utf8(run.stderr).expect("generated C stderr is UTF-8")
}

/// Compile and execute a C program expected to fail, returning its exit code
/// and stderr so a test can pin the runner's sysexits class.
pub(crate) fn run_c_failure_status(body: &str) -> (i32, String) {
    let code = program("run-c-failure-status.fab", &inline(body));
    let run = run_c_output(&code);
    assert!(
        !run.status.success(),
        "generated C program unexpectedly succeeded with stdout: {}",
        String::from_utf8_lossy(&run.stdout)
    );
    (
        run.status.code().unwrap_or(-1),
        String::from_utf8(run.stderr).expect("generated C stderr is UTF-8"),
    )
}

/// Compile and execute generated C, retaining the process status and streams for assertions.
pub(crate) fn run_c_output(code: &str) -> std::process::Output {
    run_c_output_with(code, &[])
}

/// Compile and execute generated C with extra compiler flags.
///
/// `flags` precede the source so a strict `-Werror` build treats the generated
/// diagnostics the same way the nightly `edge-c` target does.
///
/// # Panics
/// Panics when compilation fails or the executable cannot be spawned.
pub(crate) fn run_c_output_with(code: &str, flags: &[&str]) -> std::process::Output {
    let sequence = NEXT_C_PROGRAM.fetch_add(1, Ordering::Relaxed);
    let directory =
        std::env::temp_dir().join(format!("radix-hir-c-{}-{sequence}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("create generated-C test directory");
    let source = directory.join("main.c");
    let executable = directory.join("main");
    std::fs::write(&source, code).expect("write generated C source");
    let runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = Command::new(compiler)
        .arg("-std=gnu11")
        .arg("-pthread")
        .args(flags)
        .arg("-I")
        .arg(runtime)
        .arg(&source)
        .arg("-lm")
        .arg("-o")
        .arg(&executable)
        .output()
        .expect("run C compiler for generated program");
    assert!(
        build.status.success(),
        "generated C compilation failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(executable)
        .output()
        .expect("run generated C program");
    let _ = std::fs::remove_dir_all(directory);
    run
}

/// Compile generated C to an object file without linking or running it.
///
/// A function-only translation unit (no `main`) is the shape a corpus
/// `check_only` row emits, so linking would fail for a reason unrelated to the
/// row. `-c` still requires the whole translation unit to be valid C.
///
/// # Panics
/// Panics when the host C compiler rejects the generated source.
pub(crate) fn build_c_object(code: &str) {
    let sequence = NEXT_C_PROGRAM.fetch_add(1, Ordering::Relaxed);
    let directory =
        std::env::temp_dir().join(format!("radix-hir-c-{}-{sequence}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("create generated-C test directory");
    let source = directory.join("main.c");
    let object = directory.join("main.o");
    std::fs::write(&source, code).expect("write generated C source");
    let runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = Command::new(compiler)
        .arg("-std=gnu11")
        .arg("-pthread")
        .arg("-I")
        .arg(runtime)
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&object)
        .output()
        .expect("run C compiler for generated program");
    let _ = std::fs::remove_dir_all(directory);
    assert!(
        build.status.success(),
        "generated C compilation failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
}

/// Remove recognized literal statics and substitute their quoted C source at uses.
///
/// This is a textual normalizer for the emitter's current declaration spelling, not
/// a C parser or a semantics-preserving transformation for arbitrary C. It assumes
/// literal contents contain neither `, ` nor `);`, the delimiters used below.
/// Only recognized literal declarations are removed. Replacements are global,
/// including inside quoted text or comments, so fixtures must avoid literal contents
/// that look like pool references. Tests can compare shape without depending on pool
/// indices; they cannot use this to prove the runtime text-header contract. The input
/// is borrowed and a separate owned string is returned, leaving the actual generated
/// C untouched.
fn deliteralize(code: &str) -> String {
    let mut out = code.to_owned();
    for line in code.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("FABER_TEXT_LITERAL(") else {
            continue;
        };
        let Some(close) = rest.find(");") else {
            continue;
        };
        let mut parts = rest[..close].splitn(3, ", ");
        let name = parts.next().unwrap_or_default();
        let source = parts.next().unwrap_or_default();
        out = out
            .replace(&format!("{name}.s"), source)
            .replace(&format!("{trimmed}\n"), "");
    }
    out
}

/// Return the named C rejection for an English source body without frontmatter.
///
/// # Panics
/// Panics when the assertions documented by `rejected_construct` are not satisfied.
pub(crate) fn rejected(body: &str) -> String {
    rejected_construct("case.fab", &inline(body))
}
