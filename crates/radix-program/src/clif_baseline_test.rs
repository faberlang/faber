//! Source-level CLIF object and in-process CPU JIT baselines for tree shaking (T01).
//!
//! Covers seven checked-in fixtures under `tests/fixtures/clif-baseline/`:
//! 1. `empty/main.fab` — empty entry
//! 2. `arithmetic/main.fab` — pure arithmetic entry exiting `42`
//! 3. `unused-norma-import/main.fab` — unused `norma:console` import (asserts `W0012`)
//! 4. `console-output/main.fab` — `console.out` sink output
//! 5. `shared-module/{dead_service,live_service}.fab` — non-console shared-module pair
//! 6. `shared-module-console/{dead_service,live_service}.fab` — console-active shared-module pair
//! 7. `invalid-unused-body/main.fab` — invalid unused body diagnostic control
//!
//! Compilation and object inspection stay strictly in-process (zero subprocesses, zero external
//! tools). In-process CPU CLIF JIT execution redirects fd 1 and fd 2 to temporary files under a
//! process-wide mutex so captured runtime output is asserted without spawning child processes.
//!
//! For the separate linked AOT retention measurement (which spawns `cc`, `nm`, and `size` via
//! the toolchain harness), see `docs/design/clif-tree-shaking-baseline.md`.

#[path = "clif_baseline_object_test.rs"]
mod object_summary;

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use object_summary::{ObjectSummary, contains_literal, parse_object};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;

use crate::emit::compile_package_clif_with_arguments;
use crate::mir::{PACKAGE_MIR_SYNTHETIC_DEF_BASE, with_interpreted_lowered_package_mir};

const SERVICE_LITERAL: &str = "CLIF_TREE_SHAKE_SERVICE_LITERAL_V1";
const CONSOLE_SERVICE_LITERAL: &str = "CLIF_TREE_SHAKE_CONSOLE_SERVICE_LITERAL_V1";
const CONSOLE_OUTPUT: &str = "clif-baseline-console\n";
const CONSOLE_ENTRY_OUTPUT: &str = "console-entry\n";

/// Serializes in-process fd 1/2 redirection and CLIF runtime global state.
static JIT_IO_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug)]
struct MirBodyCounts {
    total: usize,
    local: usize,
    library: usize,
    function_names: Vec<String>,
}

#[derive(Debug)]
struct FixtureEvidence {
    name: &'static str,
    object: ObjectSummary,
    object_bytes: Vec<u8>,
    mir: MirBodyCounts,
    diagnostics: Vec<Diagnostic>,
}

#[derive(Debug)]
struct JitOutcome {
    status: Option<i32>,
    stdout: String,
    stderr: String,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture_path(rel: &str) -> PathBuf {
    repo_root()
        .join("crates/radix-program/tests/fixtures/clif-baseline")
        .join(rel)
}

fn clif_object_config() -> Config {
    Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(repo_root().join("native"))
}

fn is_sermo_symbol(name: &str) -> bool {
    name.contains("__faber_clif_v1_sermo_") || name.contains("__faber_clif_v1_conversation_")
}

fn is_console_feature_symbol(name: &str) -> bool {
    is_sermo_symbol(name)
        || name.contains("consolum")
        || name.contains("console")
        || name.contains("__faber_clif_v1_emit")
}

fn compile_object_evidence(name: &'static str, rel: &str) -> FixtureEvidence {
    let config = clif_object_config();
    let entry = fixture_path(rel);
    let seams = crate::test_support::test_mir_seams();

    let mir = with_interpreted_lowered_package_mir(&config, &entry, &seams, |lowered| {
        let functions = &lowered.validated.program().functions;
        let library = functions
            .iter()
            .filter(|f| {
                f.source
                    .is_some_and(|src| src.0 >= PACKAGE_MIR_SYNTHETIC_DEF_BASE)
            })
            .count();
        let function_names = functions
            .iter()
            .filter_map(|f| f.name)
            .map(|sym| lowered.interner.resolve(sym).to_owned())
            .collect();
        MirBodyCounts {
            total: functions.len(),
            local: functions.len().saturating_sub(library),
            library,
            function_names,
        }
    })
    .unwrap_or_else(|diags| panic!("{name}: MIR lowering failed: {diags:?}"));

    let result = compile_package_clif_with_arguments(&config, &entry, &seams, &[]);
    let Some(radix_module::Output::ClifObject(object)) = result.output else {
        panic!(
            "{name}: CLIF object compile failed: {:?}",
            result.diagnostics
        );
    };
    let summary =
        parse_object(&object.bytes).unwrap_or_else(|err| panic!("{name}: parse object: {err}"));

    FixtureEvidence {
        name,
        object: summary,
        object_bytes: object.bytes,
        mir,
        diagnostics: result.diagnostics,
    }
}

fn print_evidence(ev: &FixtureEvidence, literal: Option<&str>) {
    let sermo_undef = ev.object.matching_undefined(is_sermo_symbol);
    let literal_present = literal.map(|needle| contains_literal(&ev.object_bytes, needle));
    let mut section_list: Vec<String> = ev
        .object
        .sections
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    section_list.sort();
    println!(
        "baseline fixture={} format={} bytes={} code_bytes={} defined={} undefined={} \
         emitted_fns={} sermo_undef={} mir_total={} mir_local={} mir_library={} literal={:?} \
         sections=[{}] fns={:?}",
        ev.name,
        ev.object.format,
        ev.object.total_bytes,
        ev.object.code_bytes(),
        ev.object.defined_symbols.len(),
        ev.object.undefined_symbols.len(),
        ev.object.emitted_fn_count(),
        sermo_undef.len(),
        ev.mir.total,
        ev.mir.local,
        ev.mir.library,
        literal_present,
        section_list.join(","),
        ev.mir.function_names,
    );
    if !sermo_undef.is_empty() {
        println!("  sermo_undef_symbols={sermo_undef:?}");
    }
    println!(
        "  defined_symbols={:?}\n  undefined_symbols={:?}",
        ev.object.defined_symbols, ev.object.undefined_symbols
    );
}

#[cfg(unix)]
struct FdRedirectGuard {
    saved_stdout: i32,
    saved_stderr: i32,
}

#[cfg(unix)]
impl Drop for FdRedirectGuard {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn dup2(oldfd: i32, newfd: i32) -> i32;
            fn close(fd: i32) -> i32;
        }
        // SAFETY: saved descriptors were created by `dup(1)`/`dup(2)` in `run_jit_in_process`.
        unsafe {
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            if self.saved_stdout >= 0 {
                let _ = dup2(self.saved_stdout, 1);
                let _ = close(self.saved_stdout);
            }
            if self.saved_stderr >= 0 {
                let _ = dup2(self.saved_stderr, 2);
                let _ = close(self.saved_stderr);
            }
        }
    }
}

#[cfg(unix)]
fn read_temp_file(file: &mut std::fs::File) -> String {
    file.seek(SeekFrom::Start(0)).expect("seek capture file");
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).expect("read capture file");
    String::from_utf8_lossy(&buf).into_owned()
}

#[cfg(unix)]
fn run_jit_in_process(entry: &Path) -> JitOutcome {
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn dup(oldfd: i32) -> i32;
        fn dup2(oldfd: i32, newfd: i32) -> i32;
    }

    let _guard = JIT_IO_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    faber_cli::package::register_clif_runtime();
    let runtime = radix_module::installed_clif_runtime()
        .expect("linked CLIF runtime must be installed")
        .clone();
    let host_ops =
        radix_module::installed_clif_host_ops().expect("linked CLIF host ops must be installed");
    let config = clif_object_config().with_clif_engine(radix_module::ClifEngine::Jit(runtime));
    let seams = crate::test_support::test_mir_seams();
    let compiled = compile_package_clif_with_arguments(&config, entry, &seams, &[]);
    let Some(radix_module::Output::ClifJit(image)) = compiled.output else {
        panic!(
            "CLIF JIT compile failed for {}: {:?}",
            entry.display(),
            compiled.diagnostics
        );
    };

    let mut stdout_file = tempfile::tempfile().expect("create stdout capture file");
    let mut stderr_file = tempfile::tempfile().expect("create stderr capture file");
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();

    let mut status = None;
    {
        // SAFETY: serialized by `JIT_IO_LOCK`; descriptors remain valid until guard drop.
        let saved_stdout = unsafe { dup(1) };
        let saved_stderr = unsafe { dup(2) };
        assert!(saved_stdout >= 0 && saved_stderr >= 0, "dup stdout/stderr");
        let _restore = FdRedirectGuard {
            saved_stdout,
            saved_stderr,
        };
        unsafe {
            assert_eq!(dup2(stdout_file.as_raw_fd(), 1), 1, "redirect stdout");
            assert_eq!(dup2(stderr_file.as_raw_fd(), 2), 2, "redirect stderr");
            (host_ops.run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((image.program.incipit())(arena.cast_mut()));
            });
        }
    }

    JitOutcome {
        status,
        stdout: read_temp_file(&mut stdout_file),
        stderr: read_temp_file(&mut stderr_file),
    }
}

#[test]
fn clif_object_baseline_fixtures() {
    let empty = compile_object_evidence("empty", "empty/main.fab");
    let arithmetic = compile_object_evidence("arithmetic", "arithmetic/main.fab");
    let unused_import =
        compile_object_evidence("unused-norma-import", "unused-norma-import/main.fab");
    let console = compile_object_evidence("console-output", "console-output/main.fab");
    let shared_dead = compile_object_evidence(
        "shared-module/dead_service",
        "shared-module/dead_service.fab",
    );
    let shared_live = compile_object_evidence(
        "shared-module/live_service",
        "shared-module/live_service.fab",
    );
    let shared_console_dead = compile_object_evidence(
        "shared-module-console/dead_service",
        "shared-module-console/dead_service.fab",
    );
    let shared_console_live = compile_object_evidence(
        "shared-module-console/live_service",
        "shared-module-console/live_service.fab",
    );

    print_evidence(&empty, None);
    print_evidence(&arithmetic, None);
    print_evidence(&unused_import, None);
    print_evidence(&console, Some(CONSOLE_OUTPUT.trim_end()));
    print_evidence(&shared_dead, Some(SERVICE_LITERAL));
    print_evidence(&shared_live, Some(SERVICE_LITERAL));
    print_evidence(&shared_console_dead, Some(CONSOLE_SERVICE_LITERAL));
    print_evidence(&shared_console_live, Some(CONSOLE_SERVICE_LITERAL));

    // Unused-import warning control (W0012).
    assert!(
        unused_import
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::WarnUnusedImport002)),
        "expected W0012 WarnUnusedImport002 for unused norma:console import, got {:?}",
        unused_import.diagnostics
    );
    assert!(
        !unused_import.diagnostics.iter().any(Diagnostic::is_error),
        "unused import must stay a warning: {:?}",
        unused_import.diagnostics
    );

    // Unused Norma import must contribute no console/sermo undefined references.
    assert!(
        !empty.object.has_undefined(is_console_feature_symbol),
        "empty entry unexpectedly references console/sermo: {:?}",
        empty.object.matching_undefined(is_console_feature_symbol)
    );
    assert!(
        !arithmetic.object.has_undefined(is_console_feature_symbol),
        "arithmetic entry unexpectedly references console/sermo: {:?}",
        arithmetic
            .object
            .matching_undefined(is_console_feature_symbol)
    );
    assert!(
        !unused_import
            .object
            .has_undefined(is_console_feature_symbol),
        "unused norma:console import must contribute no console/sermo refs: {:?}",
        unused_import
            .object
            .matching_undefined(is_console_feature_symbol)
    );
    assert_eq!(
        unused_import.mir.library, empty.mir.library,
        "unused norma:console import must not retain extra library MIR bodies"
    );
    assert_eq!(
        unused_import.object.emitted_fn_count(),
        empty.object.emitted_fn_count(),
        "unused norma:console import must not emit extra CLIF function bodies"
    );

    // Reachable console output restores sermo references and literal payload.
    assert!(
        console.object.has_undefined(is_sermo_symbol),
        "console output entry must reference sermo symbols"
    );
    assert!(
        contains_literal(&console.object_bytes, CONSOLE_OUTPUT.trim_end()),
        "console output object must carry its output literal"
    );
    assert!(
        console.mir.total > empty.mir.total,
        "console output must retain more MIR bodies than empty entry"
    );
    assert!(
        console.object.emitted_fn_count() > empty.object.emitted_fn_count(),
        "console output must emit more CLIF function bodies than empty entry"
    );

    // Non-console shared-module pair: dead sibling carries no literal or sermo refs;
    // reachable call restores both. Note: at this baseline, MIR library pruning seeds from all
    // participating HIR bodies, so `mir.total` may tie until upstream MIR pruning tightens.
    assert!(
        !shared_dead.object.has_undefined(is_console_feature_symbol),
        "shared-module dead_service must not reference console/sermo: {:?}",
        shared_dead
            .object
            .matching_undefined(is_console_feature_symbol)
    );
    assert!(
        !contains_literal(&shared_dead.object_bytes, SERVICE_LITERAL),
        "shared-module dead_service must not embed dead service literal"
    );
    assert!(
        shared_live.object.has_undefined(is_sermo_symbol),
        "shared-module live_service must reference sermo symbols"
    );
    assert!(
        contains_literal(&shared_live.object_bytes, SERVICE_LITERAL),
        "shared-module live_service must embed live service literal"
    );
    assert!(
        shared_live.mir.total >= shared_dead.mir.total,
        "shared-module live_service must retain at least as many MIR bodies as dead_service"
    );
    assert!(
        shared_live.object.emitted_fn_count() > shared_dead.object.emitted_fn_count(),
        "shared-module live_service must emit more CLIF function bodies than dead_service"
    );
    assert!(
        shared_live.object.code_bytes() > shared_dead.object.code_bytes(),
        "shared-module live_service must emit more code bytes than dead_service"
    );

    // Console-active shared-module pair: sermo dispatcher is live in both entries,
    // yet dead_service omits the dead helper's unique literal and body; live_service restores them.
    assert!(
        shared_console_dead.object.has_undefined(is_sermo_symbol),
        "console variant dead_service must already reference sermo symbols"
    );
    assert!(
        shared_console_live.object.has_undefined(is_sermo_symbol),
        "console variant live_service must reference sermo symbols"
    );
    assert!(
        !contains_literal(&shared_console_dead.object_bytes, CONSOLE_SERVICE_LITERAL),
        "console variant dead_service must not embed dead service literal"
    );
    assert!(
        contains_literal(&shared_console_live.object_bytes, CONSOLE_SERVICE_LITERAL),
        "console variant live_service must embed live service literal"
    );
    assert!(
        shared_console_live.mir.total >= shared_console_dead.mir.total,
        "console variant live_service must retain at least as many MIR bodies as dead_service"
    );
    assert!(
        shared_console_live.object.emitted_fn_count()
            > shared_console_dead.object.emitted_fn_count(),
        "console variant live_service must emit more CLIF function bodies than dead_service"
    );
    assert!(
        shared_console_live.object.code_bytes() > shared_console_dead.object.code_bytes(),
        "console variant live_service must emit more code bytes than dead_service"
    );
}

#[test]
fn clif_invalid_unused_body_reports_diagnostics() {
    let config = clif_object_config();
    let entry = fixture_path("invalid-unused-body/main.fab");
    let result = compile_package_clif_with_arguments(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        &[],
    );
    assert!(
        result.output.is_none(),
        "invalid unused body must fail compilation"
    );
    assert!(
        result.diagnostics.iter().any(Diagnostic::is_error),
        "expected error diagnostic for invalid unused body, got {:?}",
        result.diagnostics
    );
    println!(
        "baseline fixture=invalid-unused-body rejected_diagnostics={:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.is_error()))
            .collect::<Vec<_>>()
    );
}

#[cfg(unix)]
#[test]
fn clif_jit_baseline_fixtures_in_process() {
    let cases = [
        ("empty", "empty/main.fab", Some(0), ""),
        ("arithmetic", "arithmetic/main.fab", Some(42), ""),
        (
            "unused-norma-import",
            "unused-norma-import/main.fab",
            Some(0),
            "",
        ),
        (
            "console-output",
            "console-output/main.fab",
            Some(0),
            CONSOLE_OUTPUT,
        ),
        (
            "shared-module/dead_service",
            "shared-module/dead_service.fab",
            Some(41),
            "",
        ),
        (
            "shared-module/live_service",
            "shared-module/live_service.fab",
            Some(42),
            "CLIF_TREE_SHAKE_SERVICE_LITERAL_V1\n",
        ),
        (
            "shared-module-console/dead_service",
            "shared-module-console/dead_service.fab",
            Some(41),
            CONSOLE_ENTRY_OUTPUT,
        ),
        (
            "shared-module-console/live_service",
            "shared-module-console/live_service.fab",
            Some(42),
            "console-entry\nCLIF_TREE_SHAKE_CONSOLE_SERVICE_LITERAL_V1\n",
        ),
    ];

    for (name, rel, expected_status, expected_stdout) in cases {
        let outcome = run_jit_in_process(&fixture_path(rel));
        println!(
            "jit fixture={name} status={:?} stdout={:?} stderr={:?}",
            outcome.status, outcome.stdout, outcome.stderr
        );
        assert_eq!(outcome.status, expected_status, "{name}: exit status");
        assert_eq!(outcome.stdout, expected_stdout, "{name}: stdout");
        assert!(outcome.stderr.is_empty(), "{name}: stderr not empty");
    }
}
