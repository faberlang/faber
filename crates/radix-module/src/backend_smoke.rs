//! Opt-in host-tool checks for already emitted source, LLVM IR, and WebAssembly.
//!
//! Callers own source analysis, HIR/MIR lowering, emission, and semantic assertions.
//! These helpers only ask an external tool to accept the artifact; they do not prove
//! runtime behavior or replace the compiler's rejection tests. The module is available
//! to tests or with `test-support`; host-tool checks belong in `scripta/smoke-ci`, not
//! ordinary correctness suites that must work without those tools. Availability
//! predicates execute their probes and return false on launch failure or nonzero
//! status, without logging a skip; only the Python probe enforces a version floor.
//!
//! Inputs are complete emitted artifacts plus trusted, filename-safe labels. Labels
//! identify temporary projects and trace lines, not compiler module identities. Most
//! checks return normally with a traced skip when their tool or required runtime is
//! absent; a normal return therefore does not establish that a check ran. Available
//! tools rejecting an artifact cause assertion panics, except the bare-`rustc` library
//! helper, which returns the process output for its caller to inspect. Executable Rust
//! compilation has no skip path and returns a persistent binary path without running it.
//!
//! Effects include temporary files under the Cargo-managed test root, persistent shared
//! Cargo build artifacts, subprocesses, and stderr. Tool probes execute version commands;
//! Rust runtime builds and WAT checks can launch additional processes. Cargo may access
//! its caches or the network, and no process timeout is installed here. Runtime lookup
//! and temp-root policy live in `crate::test_support`.
//!
//! Trace appends to the managed Cargo temporary root are best-effort, independent of checkout paths.
//! Traces record skips and completed checks, but the library helper logs completion before its
//! caller checks the status; inspect that returned status rather than treating the trace as proof.

use crate::codegen::Target;
use crate::test_support::test_temp_dir;
use radix_codegen_shared::runtime_api::{self, GEN_BLOCK_ON, GEN_BLOCK_ON_TOKIO};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Shared build directory beneath `test_support::cargo_managed_temp_root`.
/// Normally `<target-dir>/tmp/smoke-target`, but the managed root can be overridden;
/// cleanup coverage follows that helper's policy, with no system-temp fallback here.
fn smoke_cargo_target_dir() -> PathBuf {
    crate::test_support::cargo_managed_temp_root().join("smoke-target")
}

/// Own a temporary project under the managed root; cleanup on drop is best-effort.
/// Supply a filename-safe label: it becomes part of the directory prefix without
/// sanitization. Crash leftovers remain identifiable for the shared stale sweep.
fn smoke_temp_dir(label: &str) -> tempfile::TempDir {
    test_temp_dir(&format!("smoke-{label}"))
}

/// Locate the trace under Cargo's managed temporary root, following its override policy.
/// The fixed path lets captures collect all helpers' evidence in one place.
fn smoke_trace_path() -> PathBuf {
    crate::test_support::cargo_managed_temp_root().join("smoke-trace.logl")
}

/// Echo evidence to stderr and append it without making trace I/O a test failure.
/// Concurrent callers share this file; there is no log-level locking or error report.
fn trace_smoke_line(line: &str) {
    eprintln!("{line}");
    let path = smoke_trace_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok();
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        writeln!(file, "{line}").ok();
    }
}

/// Treat fixture I/O failure as a broken harness rather than unavailable tooling.
/// Context is included in the panic so it remains distinct from artifact rejection.
fn io_ok<T>(result: io::Result<T>, ctx: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{ctx}: {err}"),
    }
}

/// Require a successful process launch, but leave exit-status policy to the caller.
/// A launch failure after availability probing is a harness failure, not a late skip.
fn command_ok(result: io::Result<Output>, ctx: &str) -> Output {
    match result {
        Ok(output) => output,
        Err(err) => panic!("{ctx}: {err}"),
    }
}

/// Probe PATH resolution, execution permission, and successful startup together.
/// Launch errors and nonzero status both mean unavailable; no diagnostic is printed.
/// This does not certify target compatibility or a minimum version unless args do so.
fn command_available(command: &str, args: &[&str]) -> bool {
    Command::new(command)
        .args(args)
        .output()
        .is_ok_and(|output| output.status.success())
}

/// Whether `rustc` answers `--version` on this host.
#[must_use]
pub fn rustc_available() -> bool {
    command_available("rustc", &["--version"])
}

/// Whether `cargo` answers `--version` on this host.
#[must_use]
pub fn cargo_available() -> bool {
    command_available("cargo", &["--version"])
}

/// Whether the Go toolchain answers `go version` on this host.
#[must_use]
pub fn go_available() -> bool {
    command_available("go", &["version"])
}

/// Whether `wasm-tools` answers `--version` on this host.
#[must_use]
pub fn wasm_tools_available() -> bool {
    command_available("wasm-tools", &["--version"])
}

/// Whether `llvm-as` answers `--version` on this host.
#[must_use]
pub fn llvm_as_available() -> bool {
    command_available("llvm-as", &["--version"])
}

/// Whether `tsc --version` succeeds, or otherwise `deno --version` succeeds.
/// Deno is not probed after a successful `tsc` probe; neither version is constrained.
#[must_use]
pub fn ts_typechecker_available() -> bool {
    command_available("tsc", &["--version"]) || command_available("deno", &["--version"])
}

/// Whether `swiftc` answers `--version` on this host.
#[must_use]
pub fn swiftc_available() -> bool {
    command_available("swiftc", &["--version"])
}

/// Whether `python3` ≽ 3.12 is on this host (the floor the emitted-Python
/// smoke parse assumes).
#[must_use]
pub fn python3_available() -> bool {
    command_available(
        "python3",
        &[
            "-c",
            "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)",
        ],
    )
}

/// Conservatively detect async dependencies from emitted text, not a Rust parse.
/// Comments and string literals can also trigger this scan; false positives only
/// enlarge the temporary manifest. Failed runtime-spelling lookups are ignored.
fn generated_rust_needs_tokio(code: &str) -> bool {
    // Query generated block-on spellings from the runtime table rather than duplicating
    // names here, so renaming an emitted helper does not silently omit its dependency.
    code.contains("tokio::")
        || [GEN_BLOCK_ON, GEN_BLOCK_ON_TOKIO]
            .iter()
            .filter_map(|row| runtime_api::spell(Target::HirRust, row).ok())
            .any(|spelled| code.contains(&spelled))
}

/// Build dependency entries from a trusted runtime path and the emitted-text scan.
/// Paths are interpolated without TOML escaping; callers must supply a usable path.
fn render_smoke_cargo_dependencies(code: &str, runtime: &Path) -> String {
    // The runtime crate is a path dependency of every smoke project; the
    // `tokio` feature/dependency is added only when the emitted text needs
    // it, so sync-only smoke projects stay small.
    let needs_tokio = generated_rust_needs_tokio(code);
    // The `tokio` feature of the runtime crate carries `block_on_tokio`.
    let faber_features = if needs_tokio { ", features = [\"tokio\"]" } else { "" };
    let mut deps = format!("faber = {{ path = \"{}\"{faber_features} }}\n", runtime.display());
    if needs_tokio {
        deps.push_str("tokio = { version = \"1\", features = [\"rt\", \"net\", \"time\"] }\n");
    }
    deps
}

/// Write a one-binary Cargo project and return its manifest path; I/O errors panic.
/// The empty workspace table isolates it from the enclosing repository workspace.
/// Package names and runtime paths must already be suitable for TOML interpolation.
fn write_rust_cargo_project(project_dir: &Path, package_name: &str, code: &str, runtime: &Path) -> PathBuf {
    io_ok(fs::create_dir_all(project_dir.join("src")), "create cargo src dir");
    io_ok(fs::write(project_dir.join("src/main.rs"), code), "write generated rust");
    let manifest = format!(
        r#"[package]
name = "{package_name}"
version = "0.1.0"
edition = "2021"

[[bin]]
name = "{package_name}"
path = "src/main.rs"

[workspace]

[dependencies]
{deps}"#,
        deps = render_smoke_cargo_dependencies(code, runtime)
    );
    let manifest_path = project_dir.join("Cargo.toml");
    io_ok(fs::write(&manifest_path, manifest), "write Cargo.toml");
    manifest_path
}

/// Exact strict/no-output TypeScript check; Deno fallback does not use these flags.
/// Changing these options changes the acceptance claim made by a successful check.
const TSC_SMOKE_ARGS: &[&str] = &["--strict", "--noEmit", "--target", "ES2022", "--module", "commonjs"];

/// Record a completed check; callers remain responsible for validating its status.
/// In particular, the bare-`rustc` helper returns a possibly unsuccessful output.
fn log_smoke_passed(label: &str, tool: &str) {
    trace_smoke_line(&format!("smoke passed: {label} via {tool}"));
}

/// Name the unavailable prerequisite and the acceptance check that did not run.
fn log_smoke_skip(tool: &str, label: &str, action: &str) {
    trace_smoke_line(&format!("{tool} not found on PATH; skipping smoke {action} for {label}"));
}

/// Build and cache the runtime `(rlib, dependency-directory)` paths for bare `rustc`.
/// The process-local cache retains both success and a no-Cargo `None`; later changes
/// to PATH or runtime configuration do not retry a cached skip. Prefer the configured
/// runtime crate, otherwise use `test_support::runtime_dir("rust")`.
///
/// Builds persist under the managed smoke target directory. Missing runtime directories,
/// build/launch failures, and a missing rlib panic; only unavailable Cargo returns `None`.
fn faber_runtime_rlib() -> Option<(PathBuf, PathBuf)> {
    static RLIB: std::sync::OnceLock<Option<(PathBuf, PathBuf)>> = std::sync::OnceLock::new();
    RLIB.get_or_init(|| {
        if !cargo_available() {
            log_smoke_skip("cargo", "faber runtime rlib", "build");
            return None;
        }
        let runtime =
            crate::test_support::faber_runtime_crate_path().unwrap_or_else(|| crate::test_support::runtime_dir("rust"));
        let target_dir = smoke_cargo_target_dir().join("faber-runtime");
        let output = command_ok(
            Command::new("cargo")
                .args(["build", "--manifest-path"])
                .arg(runtime.join("Cargo.toml"))
                .arg("--target-dir")
                .arg(&target_dir)
                .output(),
            "build faber runtime rlib",
        );
        assert!(
            output.status.success(),
            "faber runtime rlib build failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let profile = target_dir.join("debug");
        let rlib = profile.join("libfaber.rlib");
        assert!(rlib.is_file(), "faber runtime rlib missing at {}", rlib.display());
        Some((rlib, profile.join("deps")))
    })
    .clone()
}

/// Compile complete Rust library text with `rustc --edition=2021 --crate-type=lib`.
///
/// Links the runtime rlib and its dependency directory explicitly, without editing
/// `code`. Builds that runtime once per process if needed. `Some(Output)` means the
/// compiler ran, not that it accepted the library: callers must check `status` and
/// any diagnostic expectations themselves. The completion trace is also emitted for
/// nonzero compiler status. The temporary library is removed when this call returns.
///
/// `None` is a traced skip for unavailable `rustc` or the cached no-Cargo runtime
/// lookup. Unlike the Cargo project helper, an unset runtime override falls back
/// to the support runtime directory rather than skipping.
///
/// # Panics
///
/// Panics on temporary-root or fixture I/O failure, a process launch error after
/// probing, a missing runtime directory, or runtime build/missing-rlib failure.
/// Rejection of `code` itself is returned in `Output`, not asserted here.
#[must_use]
pub fn rustc_typecheck_emitted_rust_lib(code: &str, label: &str) -> Option<Output> {
    if !rustc_available() {
        log_smoke_skip("rustc", label, "rustc lib typecheck");
        return None;
    }
    let Some((rlib, deps)) = faber_runtime_rlib() else {
        trace_smoke_line(&format!(
            "faber runtime rlib unavailable; skipping smoke rustc lib typecheck for {label}"
        ));
        return None;
    };
    let dir = smoke_temp_dir(label);
    let source_path = dir.path().join("lib.rs");
    io_ok(fs::write(&source_path, code), "write emitted rust");
    let output = command_ok(
        Command::new("rustc")
            .arg("--edition=2021")
            .arg("--crate-type=lib")
            .arg(&source_path)
            .arg("-o")
            .arg(dir.path().join("lib.rlib"))
            // The emitted text references `faber::…` unqualified, so the lib
            // check links the runtime crate explicitly — never by editing the
            // emitted text.
            .arg("--extern")
            .arg(format!("faber={}", rlib.display()))
            .arg("-L")
            .arg(format!("dependency={}", deps.display()))
            .output(),
        "execute rustc",
    );
    log_smoke_passed(label, "rustc lib");
    Some(output)
}

/// Resolve the Go runtime directory, honoring the shared support-root override.
/// Emitted Go imports it as `faber/rt`; a missing runtime directory is a panic.
fn go_runtime_dir() -> PathBuf {
    crate::test_support::runtime_dir("go")
}

/// Redirect the smoke module's runtime requirement to a trusted local directory.
/// This avoids fetching that module, not arbitrary dependencies in supplied code.
/// The path is written verbatim rather than Go-module quoted or escaped.
fn go_mod_content(runtime: &Path) -> String {
    format!(
        "module smoke\n\ngo 1.22\n\nrequire faber/rt v0.0.0\n\nreplace faber/rt => {}\n",
        runtime.display()
    )
}

/// Appends a deterministic syntax-breaking trailer to a real emitted artifact.
///
/// Returns a new string without changing the original. Rust and LLVM helper
/// regression tests use this deliberately invalid trailer as a negative control.
/// Guard the test with the helper's prerequisites first: a missing tool can skip
/// without inspecting even mangled text. This is not a general-language validator.
#[must_use]
pub fn mangle_emitted_text(code: &str) -> String {
    format!("{code}\n/*smoke-regression-guard*/ __BROKEN_SYNTAX__((!!!")
}

/// Family A entry point: structural validation of full HIR-emitted source text.
///
/// Supports only Rust, Go, TypeScript, Swift, and Python; other targets panic,
/// including other HIR targets. The caller must supply complete text for the
/// selected target: this function neither emits it nor verifies its provenance.
/// The selected helper owns its temporary files, tool probes, and skip policy.
///
/// # Panics
///
/// Panics for an unsupported target or any delegated harness/tool rejection.
/// Missing optional prerequisites return normally with a traced skip instead.
pub fn assert_hir_emitted_smoke(target: Target, code: &str, label: &str) {
    match target {
        Target::HirRust => assert_emitted_rust_typechecks(code, label),
        Target::HirGo => assert_emitted_go_compiles(code, label),
        Target::HirTypeScript => assert_emitted_ts_typechecks(code, label),
        Target::HirSwift => assert_emitted_swift_typechecks(code, label),
        Target::HirPython => assert_emitted_python_parses(code, label),
        other => {
            panic!("assert_hir_emitted_smoke called with non-Family-A target {other:?}; use MIR smoke helpers instead")
        }
    }
}

/// Type-checks emitted Rust via a mini-Cargo project when `cargo` is on PATH.
///
/// Skips (traced) when `cargo` is absent or the configured runtime crate
/// cannot be located through `FABER_RUST_RUNTIME_CRATE`. The configured
/// directory must contain a `Cargo.toml`; its identity is checked only by Cargo.
/// Supply complete binary-crate source and a filename-safe label. The temporary
/// project is removed on return, but shared Cargo artifacts remain. No generated
/// program is executed; Cargo may resolve or download dependencies.
///
/// # Panics
///
/// Panics on temporary-root/fixture I/O failure, launch failure after probing,
/// or unsuccessful `cargo check`, including runtime/dependency build failure.
/// An unavailable Cargo or unlocated runtime takes the skip path before fixture I/O.
pub fn assert_emitted_rust_typechecks(code: &str, label: &str) {
    if !cargo_available() {
        log_smoke_skip("cargo", label, "typecheck");
        return;
    }
    let Some(runtime) = crate::test_support::faber_runtime_crate_path() else {
        log_smoke_skip(
            "Faber Rust runtime",
            label,
            &format!(
                "typecheck (set {} to the runtime/rust package)",
                crate::test_support::FABER_RUNTIME_CRATE_ENV
            ),
        );
        return;
    };

    let dir = smoke_temp_dir(label);
    let package_name = format!("smoke_{}", label.replace(|c: char| !c.is_ascii_alphanumeric(), "_"));
    let manifest_path = write_rust_cargo_project(dir.path(), &package_name, code, &runtime);
    let target_dir = smoke_cargo_target_dir();
    io_ok(fs::create_dir_all(&target_dir), "create smoke cargo target dir");

    let output = command_ok(
        Command::new("cargo")
            .arg("check")
            .arg("--manifest-path")
            .arg(&manifest_path)
            .arg("--target-dir")
            .arg(&target_dir)
            .output(),
        "execute cargo check",
    );
    assert!(
        output.status.success(),
        "cargo smoke typecheck failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "cargo check");
}

/// Builds emitted Rust as an executable via a mini-Cargo project and returns
/// the binary path.
///
/// Requires Cargo because callers need a runnable binary; it cannot skip. A valid
/// `FABER_RUST_RUNTIME_CRATE` override takes precedence. Otherwise this checkout's
/// `runtime/rust` package is used.
///
/// Supply complete binary-crate source and a filename-safe, collision-resistant label.
/// Non-ASCII-alphanumeric label characters become underscores in the package and binary
/// name; different labels can therefore select the same output path. The returned binary
/// survives temporary-project cleanup in the shared target dir, but a later build with the
/// same sanitized name can overwrite it. This call never runs the binary; Cargo may access
/// the network while building dependencies.
///
/// # Panics
///
/// Panics when `cargo` is missing, runtime resolution or the build fails, or no binary
/// appears. Managed-root/fixture I/O errors and process launch failures also panic.
#[must_use]
pub fn compile_emitted_rust_binary(code: &str, label: &str) -> PathBuf {
    compile_emitted_rust_binary_profile(code, label, false)
}

/// Builds emitted Rust with the Cargo release profile and returns the binary path.
///
/// The same mini-Cargo project and runtime lookup as [`compile_emitted_rust_binary`],
/// with `--release` passed to Cargo and the binary read from `target/release/`.
///
/// # Panics
///
/// Panics when `cargo` is missing, runtime resolution or the build fails, or no binary
/// appears. Managed-root/fixture I/O errors and process launch failures also panic.
#[must_use]
pub fn compile_emitted_rust_binary_release(code: &str, label: &str) -> PathBuf {
    compile_emitted_rust_binary_profile(code, label, true)
}

fn compile_emitted_rust_binary_profile(code: &str, label: &str, release: bool) -> PathBuf {
    assert!(
        cargo_available(),
        "cargo not found on PATH; required for executable Rust smoke {label}"
    );
    let runtime =
        crate::test_support::faber_runtime_crate_path().unwrap_or_else(|| crate::test_support::runtime_dir("rust"));

    // Temp project source is cleaned up when `dir` drops. Compiled artifacts
    // land in the shared smoke target dir so the returned binary path survives.
    let dir = smoke_temp_dir(label);
    let package_name = format!("smoke_{}", label.replace(|c: char| !c.is_ascii_alphanumeric(), "_"));
    let manifest_path = write_rust_cargo_project(dir.path(), &package_name, code, &runtime);
    let target_dir = smoke_cargo_target_dir();
    io_ok(fs::create_dir_all(&target_dir), "create smoke cargo target dir");

    let mut build = Command::new("cargo");
    build
        .arg("build")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg("--target-dir")
        .arg(&target_dir);
    if release {
        build.arg("--release");
    }
    let output = command_ok(build.output(), "execute cargo build");
    assert!(
        output.status.success(),
        "cargo smoke executable build failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "cargo build");

    let binary = target_dir
        .join(if release { "release" } else { "debug" })
        .join(format!("{package_name}{}", std::env::consts::EXE_SUFFIX));
    assert!(
        binary.exists(),
        "cargo build did not produce expected binary {}",
        binary.display()
    );
    binary
}

/// Build complete emitted Go source in a temporary module when `go version` succeeds.
///
/// Resolves the local Go runtime through `test_support::runtime_dir` and redirects
/// `faber/rt` to it. `go build` discards the executable via `/dev/null`; the program
/// is not run. Repository stamping is disabled with a per-process `GOFLAGS` override.
/// Acceptance covers this host build only, not other platforms or runtime behavior.
///
/// # Panics
///
/// Panics on managed-root/fixture I/O failure, a missing runtime directory, process
/// launch failure, or an unsuccessful build; unavailable Go returns a traced skip.
pub fn assert_emitted_go_compiles(code: &str, label: &str) {
    if !go_available() {
        log_smoke_skip("go", label, "compile");
        return;
    }

    let dir = smoke_temp_dir(label);
    let runtime = go_runtime_dir();
    io_ok(fs::write(dir.path().join("go.mod"), go_mod_content(&runtime)), "write go.mod");
    io_ok(fs::write(dir.path().join("main.go"), code), "write generated go");

    let output = command_ok(
        Command::new("go")
            // Generated smoke modules are temporary and have no VCS identity.
            // Disable Go's repository stamping so detached/worktree runs stay hermetic.
            .env("GOFLAGS", "-buildvcs=false")
            .args(["build", "-o", "/dev/null", "."])
            .current_dir(dir.path())
            .output(),
        "execute go build",
    );
    assert!(
        output.status.success(),
        "go smoke compile failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "go build");
}

/// Type-checks emitted TypeScript with pinned flags when `tsc` or `deno` is
/// on PATH.
///
/// Prefers `tsc --strict --noEmit` (the pinned flag set above); falls back
/// to `deno check` when only Deno is installed. The two checkers do not apply
/// identical policies. Supply a complete source module; successful return only
/// proves acceptance when a tool actually ran. Neither path executes the program.
///
/// # Panics
///
/// Panics when a typechecker is present and rejects the artifact, or on a
/// harness I/O error; skips (traced) when neither tool is present.
pub fn assert_emitted_ts_typechecks(code: &str, label: &str) {
    if !ts_typechecker_available() {
        log_smoke_skip("tsc/deno", label, "typecheck");
        return;
    }

    let dir = smoke_temp_dir(label);
    let source = dir.path().join("main.ts");
    io_ok(fs::write(&source, code), "write generated typescript");

    let (tool, output) = if command_available("tsc", &["--version"]) {
        let mut command = Command::new("tsc");
        command
            .args(TSC_SMOKE_ARGS)
            .arg("main.ts")
            .current_dir(dir.path());
        ("tsc --strict --noEmit", command_ok(command.output(), "execute tsc"))
    } else {
        (
            "deno check",
            command_ok(
                Command::new("deno")
                    .args(["check", "main.ts"])
                    .current_dir(dir.path())
                    .output(),
                "execute deno check",
            ),
        )
    };
    assert!(
        output.status.success(),
        "TypeScript smoke typecheck failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, tool);
}

/// Type-check complete emitted Swift source with `swiftc -typecheck` when available.
/// No executable is built or run; the temporary source is removed on return.
///
/// # Panics
///
/// Panics when `swiftc` is present and rejects the artifact, or on a
/// harness I/O error; skips (traced) when `swiftc` is absent.
pub fn assert_emitted_swift_typechecks(code: &str, label: &str) {
    if !swiftc_available() {
        log_smoke_skip("swiftc", label, "compile");
        return;
    }

    let dir = smoke_temp_dir(label);
    let source = dir.path().join("main.swift");
    io_ok(fs::write(&source, code), "write generated swift");

    let output = command_ok(
        Command::new("swiftc")
            .args(["-typecheck", &source.to_string_lossy()])
            .output(),
        "execute swiftc -typecheck",
    );
    assert!(
        output.status.success(),
        "Swift smoke typecheck failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "swiftc");
}

/// Parses and compiles emitted Python with `python3` ≽ 3.12 when it is on
/// PATH.
///
/// Runs `ast.parse` plus `compile` in one interpreter call: the first
/// proves the text parses, the second that it compiles to bytecode. Neither
/// evaluates it or resolves its runtime imports; no `.pyc` artifact is written.
///
/// # Panics
///
/// Panics when `python3` is present and rejects the artifact, or on a
/// harness I/O error or non-UTF-8 temporary path; skips (traced) when a suitable
/// `python3` is absent. Temporary-root failures and launch errors also panic.
pub fn assert_emitted_python_parses(code: &str, label: &str) {
    if !python3_available() {
        log_smoke_skip("python3>=3.12", label, "parse");
        return;
    }

    let dir = smoke_temp_dir(label);
    let source = dir.path().join("main.py");
    io_ok(fs::write(&source, code), "write generated python");

    let output = command_ok(
        Command::new("python3")
            .args([
                "-c",
                "import ast, pathlib, sys; p = pathlib.Path(sys.argv[1]); s = p.read_text(encoding='utf-8'); ast.parse(s); compile(s, str(p), 'exec')",
                source.to_str().expect("temp python path is utf-8"),
            ])
            .output(),
        "execute python3 ast.parse/compile",
    );
    assert!(
        output.status.success(),
        "Python smoke parse failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "python3 ast.parse");
}

/// Validate a complete binary WebAssembly module with `wasm-tools validate`.
///
/// Writes `bytes` unchanged to a temporary file; it does not emit, instantiate,
/// or execute the module. No MIR validation token is consumed by this host check.
///
/// # Panics
///
/// Panics when `wasm-tools` is present and rejects the bytes, or on a
/// harness I/O error; skips (traced) when the tool is absent.
pub fn assert_mir_wasm_smoke(bytes: &[u8], label: &str) {
    if !wasm_tools_available() {
        log_smoke_skip("wasm-tools", label, "validate");
        return;
    }

    let dir = smoke_temp_dir(label);
    let wasm_file = dir.path().join("module.wasm");
    io_ok(fs::write(&wasm_file, bytes), "write wasm bytes");

    let output = command_ok(
        Command::new("wasm-tools")
            .args(["validate", &wasm_file.to_string_lossy()])
            .output(),
        "execute wasm-tools validate",
    );
    assert!(
        output.status.success(),
        "wasm-tools validate failed for {label}:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "wasm-tools validate");
}

/// Family B entry point: round-trips WAT through `wasm-tools parse` then
/// validates the binary output.
///
/// The round-trip proves the emitted text is accepted by the WAT grammar
/// and re-validates as a binary module, so a text-emitter drift that still
/// happens to look like Wasm to a lenient reader still fails. The parsed binary
/// is temporary, and no module is instantiated. Parsing and validation each probe
/// tool availability; the successful validation trace comes from the binary helper,
/// rather than a second text-round-trip completion line.
///
/// # Panics
///
/// Panics when `wasm-tools` is present and either step fails, or on a
/// harness I/O error; skips (traced) when the tool is absent.
pub fn assert_mir_wasm_text_smoke(wat: &str, label: &str) {
    if !wasm_tools_available() {
        log_smoke_skip("wasm-tools", label, "text round-trip");
        return;
    }

    let dir = smoke_temp_dir(label);
    let wat_file = dir.path().join("module.wat");
    let wasm_file = dir.path().join("module.wasm");
    io_ok(fs::write(&wat_file, wat), "write wat");

    let parse = command_ok(
        Command::new("wasm-tools")
            .args(["parse", &wat_file.to_string_lossy(), "-o", &wasm_file.to_string_lossy()])
            .output(),
        "execute wasm-tools parse",
    );
    assert!(
        parse.status.success(),
        "wasm-tools parse failed for {label}:\n{}",
        String::from_utf8_lossy(&parse.stderr)
    );

    let bytes = io_ok(fs::read(&wasm_file), "read parsed wasm");
    assert_mir_wasm_smoke(&bytes, label);
}

/// Family B entry point: assembles LLVM IR with `llvm-as` when available.
///
/// Opt-in only: ordinary suites must assert emitted text instead of calling
/// this. The remaining callers are the ignored manual verifier proof and the
/// `./scripta/smoke-ci` lane, where a missing tool skips with a traced line.
/// Supply a complete LLVM module: assembly to `/dev/null` checks this host's
/// assembler acceptance, not linking, target execution, or language semantics.
///
/// # Panics
///
/// Panics when `llvm-as` is present and rejects the IR, or on a harness
/// I/O error; skips (traced) when the tool is absent.
pub fn assert_mir_llvm_smoke(ll: &str, label: &str) {
    if !llvm_as_available() {
        log_smoke_skip("llvm-as", label, "assemble");
        return;
    }

    let dir = smoke_temp_dir(label);
    let ll_file = dir.path().join("module.ll");
    io_ok(fs::write(&ll_file, ll), "write llvm ir");

    let output = command_ok(
        Command::new("llvm-as")
            .args([&ll_file.to_string_lossy(), "-o", "/dev/null"])
            .output(),
        "execute llvm-as",
    );
    assert!(
        output.status.success(),
        "llvm-as smoke failed for {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    log_smoke_passed(label, "llvm-as");
}

#[cfg(test)]
#[cfg(feature = "hir-rust")]
#[path = "backend_smoke_test.rs"]
mod tests;
