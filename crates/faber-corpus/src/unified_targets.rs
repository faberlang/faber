//! Target qualification, emission, linking, isolated JIT execution, and oracle judging for the
//! opt-in unified multi-target corpus coordinator (`faber corpus --unified`).
//!
//! Keeps backend-specific evidence, diagnostic codes, and target declines intact without forcing
//! an alternate backend. Direct Mach-O ISA loading is gated to macOS arm64; other platforms
//! cleanly refuse or link through the production `clif_build` archive path when available.
//! In-process CLIF JIT execution forks only when the current process is verified single-threaded
//! (avoiding UB in multithreaded test runners or worker pools).

use super::isolation::{self, ResourceLimits};
use super::manifest::{ExitExpectation, ResolvedOutcome, TargetContract};
use super::{
    RefusalClass, compare_file_oracles, diagnostic_tokens_match, diagnostics_contain_token,
    named_capability_refusal, sanitizer_report, without_engine_route_lines,
};
use faber_cli_core::emitter_protocol::faber_emitter_api::{self, EmitterRequest};
use faber_cli_core::package;
use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, render_expanded_diagnostics};
use radix::module::driver::AnalyzedModule;
use radix::program::analyze::AnalyzedProgram;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Default four-target cohort executed by `faber corpus --unified`.
pub(super) const DEFAULT_UNIFIED_TARGETS: &[&str] = &["isa", "clif-jit", "c", "go"];

/// Outcome of a target-local emission or preparation step before execution.
#[derive(Clone, Debug)]
pub(super) enum TargetPrep {
    /// An ISA image executed by the same monitored isolation machinery as linked programs.
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mir-clif"))]
    IsolatedIsa {
        run: isolation::IsolatedRun,
        output_dir: Option<PathBuf>,
    },
    /// Runnable executable staged inside the target's private directory, ready for `ResidentSupervisor`.
    Runnable {
        program: PathBuf,
        args: Vec<String>,
        env: Vec<(String, String)>,
        output_dir: Option<PathBuf>,
    },
    /// Already executed in an isolated fork-safe child (single-threaded CLIF JIT mode).
    Completed {
        exit_code: Option<i32>,
        signal: Option<i32>,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        output_dir: Option<PathBuf>,
        overflow_reports: Vec<String>,
        timed_out: bool,
        elapsed_ms: f64,
    },
    /// Target legitimately declined this input; never redirected to another backend.
    Refused {
        phase: &'static str,
        class: RefusalClass,
        diagnostics: String,
    },
    /// Target encountered an unexpected error (tool/emit/build/lowering failure).
    Failed {
        phase: &'static str,
        diagnostics: String,
    },
}

/// Outcome of emitting source or object bytes from an already-analyzed IR artifact.
#[derive(Clone, Debug)]
pub(super) enum EmitBytesOutcome {
    Bytes(Vec<u8>),
    Refused {
        class: RefusalClass,
        diagnostics: String,
    },
    Unavailable(String),
    Failed(String),
}

/// Injectable backend seam used by `unified::run_manifest`.
///
/// Production uses [`ProductionBackends`]. Tests may override individual hooks while keeping the
/// real `radix-program` frontend analysis, `#2994` view qualification, `#2995` localized generic
/// policy qualification, shared MIR lowering, `ResidentSupervisor`, and `isolation` intact.
pub(super) trait BackendHooks {
    fn emit_external_hir(
        &self,
        target: &str,
        entry_path: &Path,
        unit: &AnalyzedModule,
        config: &radix::module::driver::Config,
        widen_host_floats: bool,
        setup_timeout: Duration,
        limits: &ResourceLimits,
    ) -> EmitBytesOutcome;

    fn build_external(
        &self,
        target: &str,
        source_bytes: &[u8],
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
    ) -> TargetPrep;

    fn build_external_preflight(
        &self,
        target: &str,
        source_bytes: &[u8],
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
        _preflight: Option<&mut super::static_preflight::Preflight>,
    ) -> TargetPrep {
        self.build_external(target, source_bytes, contract, work_dir, limits)
    }

    fn emit_isa_object(
        &self,
        validated: &radix_mir::ValidatedMir<'_>,
        setup_timeout: Duration,
        limits: &ResourceLimits,
    ) -> (EmitBytesOutcome, bool);

    fn prepare_isa_runnable(
        &self,
        object_bytes: &[u8],
        has_main_entry: bool,
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
    ) -> TargetPrep;

    fn prepare_clif_jit(
        &self,
        entry_path: &Path,
        lowered: &radix::module::mir::LoweredMirUnit<'_>,
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
        device: &str,
    ) -> TargetPrep;
}

/// Default production backend implementation driving registered emitters, discovered plugins,
/// `clif_build`, `clang`/`go`, and `radix_mir_clif`.
#[derive(Default)]
pub(super) struct ProductionBackends;

impl BackendHooks for ProductionBackends {
    fn emit_external_hir(
        &self,
        target: &str,
        entry_path: &Path,
        unit: &AnalyzedModule,
        config: &radix::module::driver::Config,
        widen_host_floats: bool,
        setup_timeout: Duration,
        limits: &ResourceLimits,
    ) -> EmitBytesOutcome {
        let entry_str = entry_path.display().to_string();
        if let Some(emitter) = faber_emitter_api::get(target) {
            let artifact = match radix::services::prepare_portable_hir_package_artifact(
                &entry_str,
                unit,
                config,
                widen_host_floats,
            ) {
                Ok(artifact) => artifact,
                Err(diagnostics) => return classify_diagnostics_emit_error(&diagnostics),
            };
            return match emitter.execute(EmitterRequest::emit_sealed_ir(&artifact)) {
                Ok(payload) => EmitBytesOutcome::Bytes(payload.bytes),
                Err(error) => {
                    let text = String::from_utf8_lossy(&error.to_stderr_bytes()).into_owned();
                    classify_text_emit_error(&text)
                }
            };
        }
        let Ok(plugin_path) = faber_cli_core::emitter_protocol::discover(target) else {
            return EmitBytesOutcome::Unavailable(format!(
                "{target} emitter unavailable: no in-process emitter registered and no `faber-emit-{target}` plugin found"
            ));
        };
        let document = match radix::services::prepare_portable_hir_package_document(
            &entry_str,
            unit,
            config,
            widen_host_floats,
        ) {
            Ok(doc) => doc,
            Err(diagnostics) => return classify_diagnostics_emit_error(&diagnostics),
        };
        invoke_external_plugin(
            &plugin_path,
            target,
            document.text.as_bytes(),
            &[],
            setup_timeout,
            limits,
        )
    }

    fn build_external(
        &self,
        target: &str,
        source_bytes: &[u8],
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
    ) -> TargetPrep {
        match target {
            "c" => build_c_executable(source_bytes, contract, work_dir, limits, None),
            "go" => build_go_executable(source_bytes, contract, work_dir, limits, None),
            other => TargetPrep::Refused {
                phase: "build",
                class: RefusalClass::Never,
                diagnostics: format!("unsupported external unified target `{other}`"),
            },
        }
    }

    fn build_external_preflight(
        &self,
        target: &str,
        source_bytes: &[u8],
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
        preflight: Option<&mut super::static_preflight::Preflight>,
    ) -> TargetPrep {
        match target {
            "c" => build_c_executable(source_bytes, contract, work_dir, limits, preflight),
            "go" => build_go_executable(source_bytes, contract, work_dir, limits, preflight),
            _ => self.build_external(target, source_bytes, contract, work_dir, limits),
        }
    }

    fn emit_isa_object(
        &self,
        validated: &radix_mir::ValidatedMir<'_>,
        setup_timeout: Duration,
        limits: &ResourceLimits,
    ) -> (EmitBytesOutcome, bool) {
        #[cfg(not(feature = "lir"))]
        {
            let _unused = (validated, setup_timeout, limits);
            return (
                EmitBytesOutcome::Unavailable(
                    "isa emitter unavailable: built without `lir` feature".to_owned(),
                ),
                false,
            );
        }
        #[cfg(feature = "lir")]
        {
            let program = match radix::services::lower_validated_mir_to_lir_program_with_options(
                validated, None, true,
            ) {
                Ok(program) => program,
                Err(errors) => {
                    let text = errors.join("\n");
                    return (classify_text_emit_error(&text), false);
                }
            };
            let has_main_entry = program
                .entries
                .iter()
                .any(|entry| entry.kind == radix_lir::EntryKind::Main);
            if let Some(emitter) = faber_emitter_api::get("isa") {
                let mut request = EmitterRequest::emit_sealed_ir(&program);
                request.options.opt = Some(faber_emitter_api::OptMode::None);
                let outcome = match emitter.execute(request) {
                    Ok(payload) => EmitBytesOutcome::Bytes(payload.bytes),
                    Err(error) => {
                        let text = String::from_utf8_lossy(&error.to_stderr_bytes()).into_owned();
                        classify_text_emit_error(&text)
                    }
                };
                return (outcome, has_main_entry);
            }
            let Ok(plugin_path) = faber_cli_core::emitter_protocol::discover("isa") else {
                return (
                    EmitBytesOutcome::Unavailable(
                        "isa emitter unavailable: no in-process emitter registered and no `faber-emit-isa` plugin found"
                            .to_owned(),
                    ),
                    has_main_entry,
                );
            };
            let encoded = radix_lir::sexp::encode_canonical(&program);
            let document = format!("+++ sexp lir\n{}\n", encoded.to_string_pretty());
            let mut extra_args = vec!["--opt".to_owned(), "none".to_owned()];
            if let Ok(triple) = package::clif_build::host_isa_target_triple() {
                extra_args.push("--arch".to_owned());
                extra_args.push(triple);
            }
            (
                invoke_external_plugin(
                    &plugin_path,
                    "isa",
                    document.as_bytes(),
                    &extra_args,
                    setup_timeout,
                    limits,
                ),
                has_main_entry,
            )
        }
    }

    fn prepare_isa_runnable(
        &self,
        object_bytes: &[u8],
        has_main_entry: bool,
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
    ) -> TargetPrep {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mir-clif"))]
        if has_main_entry && contract.reject_tokens.is_empty() && is_single_threaded() {
            if let Some(entry) = super::resident_isa::prepare(object_bytes) {
                let output_dir = match prepare_file_output_dir(contract, work_dir) {
                    Ok(dir) => dir,
                    Err(diagnostics) => {
                        return TargetPrep::Failed {
                            phase: "setup",
                            diagnostics,
                        };
                    }
                };
                let args = contract.resolve_args(output_dir.as_deref());
                let mut run_limits = limits.clone();
                run_limits.wall_timeout = contract.run_timeout;
                let key = isolation::JobKey::new("resident-isa", "isa", 0);
                if is_single_threaded() {
                    return match isolation::run_isolated_fork(work_dir, &key, &run_limits, || {
                        // SAFETY: entry belongs to the inherited validated image and the child
                        // exits before the worker can evict that image.
                        unsafe { faber_package::faber_rt_clif::run_program(args, entry) }
                    }) {
                        Ok(run) => TargetPrep::IsolatedIsa { run, output_dir },
                        Err(error) => TargetPrep::Failed {
                            phase: "run",
                            diagnostics: format!("resident ISA isolation: {error}"),
                        },
                    };
                }
            }
        }
        let _unused_limits = limits;
        prepare_isa_executable(object_bytes, has_main_entry, contract, work_dir)
    }

    fn prepare_clif_jit(
        &self,
        entry_path: &Path,
        lowered: &radix::module::mir::LoweredMirUnit<'_>,
        contract: &TargetContract,
        work_dir: &Path,
        limits: &ResourceLimits,
        device: &str,
    ) -> TargetPrep {
        prepare_clif_jit_inner(
            entry_path, lowered, contract, work_dir, limits, device, None,
        )
    }
}

/// Check well-formed slice-view lowering requirements across every node in `graph` for `target`.
///
/// Preserves the owning module path, diagnostic code, and source span without forcing any
/// alternate backend.
pub(super) fn view_refusals_for_graph(
    graph: &AnalyzedProgram,
    target: Target,
) -> Result<(), (RefusalClass, String)> {
    let mut lines = Vec::new();
    let mut class = RefusalClass::Never;
    for node in graph.nodes.values() {
        let views = node.analysis.view_requirements();
        for (id, span) in views.refusals(target) {
            if let Some(id_class) = RefusalClass::from_diagnostic_id(id) {
                class = id_class;
            }
            lines.push(format!(
                "{} {} {}:{}..{}",
                target.as_str(),
                id.code(),
                node.path.display(),
                span.start,
                span.end
            ));
        }
    }
    if lines.is_empty() {
        Ok(())
    } else {
        Err((class, lines.join("\n")))
    }
}

/// Check rational-route eligibility across every node in `graph` for an external source target.
pub(super) fn rational_refusals_for_graph(
    graph: &AnalyzedProgram,
    target: &str,
) -> Result<(), (RefusalClass, String)> {
    use radix::module::codegen::input::CodegenAnalysis;
    for node in graph.nodes.values() {
        if let Err(error) = node.analysis.reject_rational_route(target, false) {
            let diagnostic = Diagnostic::codegen_error(&error.message).with_args(error.args);
            let text = render_expanded_diagnostics(&[diagnostic]);
            let class =
                named_capability_refusal(&text).map_or(RefusalClass::Never, |(_, class)| class);
            return Err((class, text));
        }
    }
    Ok(())
}

/// Whether this host supports direct macOS ARM64 Mach-O ISA loading.
pub(super) const fn direct_macho_isa_supported() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

/// Return `true` only when the current process is verified single-threaded and safe to `fork()`.
pub(super) fn is_single_threaded() -> bool {
    #[cfg(target_os = "macos")]
    {
        let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::uninit();
        let bytes = std::mem::size_of::<libc::proc_taskinfo>() as i32;
        // SAFETY: `proc_pidinfo` initializes `info` only when returning the full struct size.
        let got = unsafe {
            libc::proc_pidinfo(
                std::process::id() as i32,
                libc::PROC_PIDTASKINFO,
                0,
                info.as_mut_ptr().cast(),
                bytes,
            )
        };
        if got == bytes {
            // SAFETY: full struct size was returned above.
            let info = unsafe { info.assume_init() };
            return info.pti_threadnum == 1;
        }
        false
    }
    #[cfg(target_os = "linux")]
    {
        let Ok(status) = fs::read_to_string("/proc/self/status") else {
            return false;
        };
        status.lines().find_map(|line| {
            line.strip_prefix("Threads:")
                .and_then(|rest| rest.trim().parse::<u32>().ok())
        }) == Some(1)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        false
    }
}

fn classify_diagnostics_emit_error(diagnostics: &[Diagnostic]) -> EmitBytesOutcome {
    let text = render_expanded_diagnostics(diagnostics);
    classify_text_emit_error(&text)
}

pub(super) fn classify_text_emit_error(text: &str) -> EmitBytesOutcome {
    if let Some((_, class)) = parse_capability_refusal(text) {
        EmitBytesOutcome::Refused {
            class,
            diagnostics: text.to_owned(),
        }
    } else {
        EmitBytesOutcome::Failed(text.to_owned())
    }
}

/// Recognize a capability refusal from either protocol-1 JSON refusal lines emitted in-process
/// by `faber_emitter_api` / external plugins or rendered diagnostic text.
///
/// Protocol-1 JSON lines are checked before named diagnostic tokens so an `error[E1765]` wrapper
/// prefix added for reject-token matching never overrides a structured `never`/`unsupported`
/// refusal category or hides its issue feature.
pub(super) fn parse_capability_refusal(text: &str) -> Option<(String, RefusalClass)> {
    let (refusals, _) = faber_cli_core::emitter_protocol::parse_refusals(text);
    for refusal in refusals {
        let issue = refusal.issue.as_str().filter(|s| !s.is_empty());
        let shape = refusal.shape.as_deref().filter(|s| !s.is_empty());
        let Some(class) = map_refusal_category(&refusal.category, issue, shape) else {
            continue;
        };
        let name = issue
            .or(shape)
            .unwrap_or(refusal.category.as_str())
            .to_owned();
        return Some((name, class));
    }
    named_capability_refusal(text)
}

/// Map a protocol-1 refusal category and optional issue/shape tags onto a corpus [`RefusalClass`].
///
/// Mirrors `plugin_capability_refusal` in `corpus.rs`: only capability refusal categories
/// (`not_yet`, `never`, `unsupported`, `target_refusal`) qualify; usage/build/codec/internal
/// categories remain real failures.
fn map_refusal_category(
    category: &str,
    issue: Option<&str>,
    shape: Option<&str>,
) -> Option<RefusalClass> {
    let any_tag = |pred: &dyn Fn(&str) -> bool| issue.is_some_and(pred) || shape.is_some_and(pred);
    match category {
        "not_yet" => Some(RefusalClass::NotYet),
        "never" => Some(RefusalClass::Never),
        "unsupported" => Some(if any_tag(&|s| s.ends_with("_not_yet")) {
            RefusalClass::NotYet
        } else {
            RefusalClass::Never
        }),
        "target_refusal" => Some(
            if any_tag(&|s| s.ends_with("_not_yet") || s.ends_with("_deferred")) {
                RefusalClass::NotYet
            } else {
                RefusalClass::Never
            },
        ),
        _ => None,
    }
}

/// Invoke an external `faber-emit-<target>` plugin with concurrent bounded stdout/stderr
/// draining, background stdin writing (preventing pipe deadlocks), and a wall-clock deadline.
pub(super) fn invoke_external_plugin(
    plugin_path: &Path,
    target: &str,
    stdin_bytes: &[u8],
    extra_args: &[String],
    timeout: Duration,
    limits: &ResourceLimits,
) -> EmitBytesOutcome {
    let mut command = Command::new(plugin_path);
    command.arg("emit").args(extra_args);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return EmitBytesOutcome::Failed(format!(
                "failed to spawn faber-emit-{target} ({}): {error}",
                plugin_path.display()
            ));
        }
    };
    let pid = child.id();
    let drain = super::stream_drain::StreamPairDrain::spawn(
        child.stdout.take(),
        child.stderr.take(),
        limits.max_stdout_bytes,
        limits.max_stderr_bytes,
    );
    let writer = child.stdin.take().map(|mut stdin| {
        let payload = stdin_bytes.to_vec();
        std::thread::spawn(move || {
            // Ignore BrokenPipe if the plugin closes stdin early or fails before reading EOF.
            let _written = stdin.write_all(&payload);
        })
    });

    let deadline = std::time::Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {}
            Err(error) => {
                let _killed = isolation::kill_process_group(pid);
                drop(child.wait());
                drop(drain.finish(std::time::Instant::now() + Duration::from_millis(500)));
                if let Some(handle) = writer {
                    drop(handle);
                }
                return EmitBytesOutcome::Failed(format!(
                    "failed waiting for faber-emit-{target}: {error}"
                ));
            }
        }
        if std::time::Instant::now() >= deadline {
            timed_out = true;
            let _killed = isolation::kill_process_group(pid);
            let status = child.wait().ok();
            break status;
        }
        std::thread::sleep(Duration::from_millis(5));
    };

    let capture = drain.finish(std::time::Instant::now() + Duration::from_millis(500));
    if let Some(handle) = writer {
        drop(handle);
    }
    if timed_out {
        return EmitBytesOutcome::Failed(format!(
            "faber-emit-{target} timed out after {}ms",
            timeout.as_millis()
        ));
    }
    let overflows = capture.overflow_reports();
    if !overflows.is_empty() {
        return EmitBytesOutcome::Failed(format!(
            "faber-emit-{target} stream overflow: {}",
            overflows.join("; ")
        ));
    }
    if !capture.is_clean_eof() {
        return EmitBytesOutcome::Failed(format!(
            "faber-emit-{target} output pipes did not reach clean EOF before drain deadline"
        ));
    }
    if status.is_some_and(|s| s.success()) {
        return EmitBytesOutcome::Bytes(capture.stdout.bytes);
    }
    let stderr = String::from_utf8_lossy(&capture.stderr.bytes).into_owned();
    if let Some((_, class)) = parse_capability_refusal(&stderr) {
        EmitBytesOutcome::Refused {
            class,
            diagnostics: stderr,
        }
    } else {
        EmitBytesOutcome::Failed(format!("faber-emit-{target} failed ({status:?}): {stderr}"))
    }
}

fn resolve_c_compiler() -> Option<PathBuf> {
    if let Some(cc) = std::env::var_os("CC").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(&cc);
        return Some(if path.components().count() == 1 {
            find_on_path(&path.to_string_lossy()).unwrap_or(path)
        } else {
            path
        });
    }
    for candidate in ["clang", "cc", "gcc"] {
        if let Some(path) = find_on_path(candidate) {
            return Some(path);
        }
    }
    None
}

fn resolve_c_runtime_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("FABER_C_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(dir);
        if path.is_dir() {
            return Some(path);
        }
    }
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("emitters-rs/c/runtime/c");
    if checkout.is_dir() {
        return Some(checkout.canonicalize().unwrap_or(checkout));
    }
    None
}

fn resolve_go_runtime_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("FABER_GO_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(dir);
        if path.is_dir() {
            return Some(path.canonicalize().unwrap_or(path));
        }
    }
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("emitters-rs/go/runtime");
    if checkout.is_dir() {
        return Some(checkout.canonicalize().unwrap_or(checkout));
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cwd_checkout = cwd.join("emitters-rs/go/runtime");
        if cwd_checkout.is_dir() {
            return Some(cwd_checkout.canonicalize().unwrap_or(cwd_checkout));
        }
    }
    None
}

pub(super) fn resolve_unified_go_runtime() -> Option<PathBuf> {
    if std::env::var_os("FABER_GO_RUNTIME_DIR").is_none_or(|v| v.is_empty()) {
        faber_cli_core::runtime_cache::provider()
            .and_then(|p| (p.go)())
            .or_else(resolve_go_runtime_dir)
    } else {
        resolve_go_runtime_dir()
    }
}

pub(super) fn format_go_mod(runtime_dir: Option<&Path>) -> String {
    let mut out = String::from("module unifiedcase\n\ngo 1.22\n");
    if let Some(rt_dir) = runtime_dir {
        let raw = rt_dir.display().to_string();
        #[cfg(windows)]
        let normalized = raw.strip_prefix(r"\\?\").unwrap_or(&raw).replace('\\', "/");
        #[cfg(not(windows))]
        let normalized = raw;
        let escaped = if normalized.contains(|c: char| c.is_whitespace() || c == '"') {
            format!(
                "\"{}\"",
                normalized.replace('\\', "\\\\").replace('"', "\\\"")
            )
        } else {
            normalized
        };
        out.push_str(&format!(
            "\nrequire faber/rt v0.0.0\nreplace faber/rt => {escaped}\n"
        ));
    }
    out
}

fn find_on_path(program: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if candidate
                    .metadata()
                    .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
                {
                    return Some(candidate);
                }
            }
            #[cfg(not(unix))]
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Allocate a distinct file-oracle output directory per target so concurrent targets never race
/// on shared fixture paths.
pub(super) fn prepare_file_output_dir(
    contract: &TargetContract,
    work_dir: &Path,
) -> Result<Option<PathBuf>, String> {
    if contract.files.is_empty() {
        return Ok(None);
    }
    let target_seg: String = contract
        .target
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let digest = handroll::sha256_hex(contract.target.as_bytes());
    let output_dir = work_dir
        .join("files")
        .join(format!("{target_seg}-{}", &digest[..8]));
    fs::create_dir_all(&output_dir).map_err(|error| {
        format!(
            "cannot create file-oracle dir {}: {error}",
            output_dir.display()
        )
    })?;
    for oracle in &contract.files {
        if let Some(parent) = oracle.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(output_dir.join(parent)).map_err(|error| {
                format!(
                    "cannot create file-oracle parent {}: {error}",
                    output_dir.join(parent).display()
                )
            })?;
        }
    }
    Ok(Some(output_dir))
}

fn build_c_executable(
    source_bytes: &[u8],
    contract: &TargetContract,
    work_dir: &Path,
    limits: &ResourceLimits,
    preflight: Option<&mut super::static_preflight::Preflight>,
) -> TargetPrep {
    let Some(cc) = resolve_c_compiler() else {
        return TargetPrep::Refused {
            phase: "build",
            class: RefusalClass::Never,
            diagnostics: "c runtime unavailable: no C compiler (clang/cc/gcc) found on PATH"
                .to_owned(),
        };
    };
    let cached = if std::env::var_os("FABER_C_RUNTIME_DIR").is_none_or(|v| v.is_empty()) {
        let mut cache_limits = limits.clone();
        cache_limits.wall_timeout = contract.setup_timeout;
        cache_limits.max_file_bytes = None;
        cache_limits.preserve_cwd = true;
        let key = isolation::JobKey::new("build-cache", "c", 0);
        faber_cli_core::runtime_cache::provider()
            .and_then(|p| {
                (p.c)(&cc, &mut |cmd| {
                    isolation::run_isolated(work_dir, &key, &cache_limits, cmd)
                        .ok()
                        .map(|run| {
                            (
                                matches!(run.outcome, isolation::RunOutcome::Exited { code: 0 }),
                                run.stdout,
                                run.stderr,
                            )
                        })
                })
            })
            .map(|(dir, header)| {
                let dir = fs::canonicalize(&dir).unwrap_or(dir);
                let header = header.map(|path| fs::canonicalize(&path).unwrap_or(path));
                (dir, header)
            })
    } else {
        None
    };
    let runtime_dir = cached
        .as_ref()
        .map(|(dir, _)| dir.clone())
        .or_else(resolve_c_runtime_dir);
    let Some(runtime_dir) = runtime_dir else {
        return TargetPrep::Refused {
            phase: "build",
            class: RefusalClass::Never,
            diagnostics: "c runtime unavailable: missing C runtime header directory (set FABER_C_RUNTIME_DIR or run from checkout)"
                .to_owned(),
        };
    };
    let build_dir = work_dir.join("build-c");
    if let Err(error) = fs::create_dir_all(&build_dir) {
        return TargetPrep::Failed {
            phase: "build",
            diagnostics: format!("cannot create c build dir {}: {error}", build_dir.display()),
        };
    }
    let src_path = build_dir.join("main.c");
    let exe_path = build_dir.join(if cfg!(windows) { "main.exe" } else { "main" });
    if let Err(error) = fs::write(&src_path, source_bytes) {
        return TargetPrep::Failed {
            phase: "build",
            diagnostics: format!("cannot write {}: {error}", src_path.display()),
        };
    }
    let mut build_limits = limits.clone();
    build_limits.wall_timeout = contract.setup_timeout;
    // Compilation legitimately writes object files and binaries larger than the 4 MiB runtime cap.
    build_limits.max_file_bytes = None;
    let key = isolation::JobKey::new("build", "c", 0);
    let pch = cached
        .as_ref()
        .and_then(|(_, pch)| pch.as_deref())
        .filter(|_| {
            source_bytes
                .windows(b"#include \"faber.h\"".len())
                .any(|w| w == b"#include \"faber.h\"")
        });
    if let Some(preflight) = preflight {
        if let Some(diagnostics) = preflight.check_c(
            &cc,
            &runtime_dir,
            pch,
            source_bytes,
            contract,
            work_dir,
            limits,
        ) {
            return TargetPrep::Failed {
                phase: "build",
                diagnostics,
            };
        }
        preflight.note_fallback("c");
    }
    let run_compile = |include_dir: &Path, pch: Option<&Path>| {
        let mut command = Command::new(&cc);
        command
            .arg("-O0")
            .arg("-pthread")
            .arg("-I")
            .arg(include_dir);
        if let Some(header) = pch {
            command.arg("-include").arg(header);
        }
        command.arg(&src_path).arg("-lm").arg("-o").arg(&exe_path);
        isolation::run_isolated(work_dir, &key, &build_limits, &mut command)
    };
    let first = run_compile(&runtime_dir, pch);
    let result = match first {
        Ok(ref run)
            if pch.is_some()
                && matches!(run.outcome, isolation::RunOutcome::Exited { code } if code != 0) =>
        {
            // GCC can implicitly load a .gch adjacent to an included header even
            // without -include. Retry from a private header-only copy instead.
            let fallback_dir = build_dir.join("include-no-pch");
            let copied = fs::create_dir_all(&fallback_dir).and_then(|()| {
                for entry in fs::read_dir(&runtime_dir)? {
                    let entry = entry?;
                    let path = entry.path();
                    if entry.file_type()?.is_file()
                        && matches!(
                            path.extension().and_then(|ext| ext.to_str()),
                            Some("h" | "inc")
                        )
                    {
                        fs::copy(&path, fallback_dir.join(entry.file_name()))?;
                    }
                }
                Ok(())
            });
            let retry = if copied.is_ok() {
                Some(run_compile(&fallback_dir, None))
            } else {
                None
            };
            if matches!(&retry, Some(Ok(run)) if matches!(run.outcome, isolation::RunOutcome::Exited { code: 0 }))
            {
                if let Some(provider) = faber_cli_core::runtime_cache::provider() {
                    (provider.invalidate_c)(&cc, &runtime_dir);
                }
            }
            // When fallback also fails, report its diagnostics: these are the
            // errors from compiling without the rejected PCH.
            retry.unwrap_or(first)
        }
        _ => first,
    };
    match result {
        Ok(run) if matches!(run.outcome, isolation::RunOutcome::Exited { code: 0 }) => {
            let output_dir = match prepare_file_output_dir(contract, work_dir) {
                Ok(dir) => dir,
                Err(diagnostics) => {
                    return TargetPrep::Failed {
                        phase: "setup",
                        diagnostics,
                    };
                }
            };
            let args = contract.resolve_args(output_dir.as_deref());
            TargetPrep::Runnable {
                program: exe_path,
                args,
                env: Vec::new(),
                output_dir,
            }
        }
        Ok(run) => {
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&run.stderr),
                String::from_utf8_lossy(&run.stdout)
            );
            TargetPrep::Failed {
                phase: "build",
                diagnostics: format!("c build failed ({:?}): {combined}", run.outcome),
            }
        }
        Err(error) => TargetPrep::Failed {
            phase: "build",
            diagnostics: format!("c build isolation error: {error}"),
        },
    }
}

fn build_go_executable(
    source_bytes: &[u8],
    contract: &TargetContract,
    work_dir: &Path,
    limits: &ResourceLimits,
    preflight: Option<&mut super::static_preflight::Preflight>,
) -> TargetPrep {
    let Some(go_bin) = find_on_path("go") else {
        return TargetPrep::Refused {
            phase: "build",
            class: RefusalClass::Never,
            diagnostics: "go runtime unavailable: required executable `go` was not found on PATH"
                .to_owned(),
        };
    };
    let src_text = String::from_utf8_lossy(source_bytes);
    let imports_rt = src_text.contains("\"faber/rt\"") || src_text.contains("\"faber/rt/");
    let runtime_dir = resolve_unified_go_runtime();
    if imports_rt && runtime_dir.is_none() {
        return TargetPrep::Refused {
            phase: "build",
            class: RefusalClass::Never,
            diagnostics: "go runtime unavailable: missing Go runtime directory (set FABER_GO_RUNTIME_DIR or run from checkout)"
                .to_owned(),
        };
    }
    let final_src = if src_text.contains("func main()") {
        src_text.into_owned()
    } else {
        format!("{src_text}\nfunc main() {{}}\n")
    };
    let build_dir = work_dir.join("build-go");
    if let Err(error) = fs::create_dir_all(&build_dir) {
        return TargetPrep::Failed {
            phase: "build",
            diagnostics: format!(
                "cannot create go build dir {}: {error}",
                build_dir.display()
            ),
        };
    }
    let src_path = build_dir.join("main.go");
    let mod_path = build_dir.join("go.mod");
    let exe_name = if cfg!(windows) { "main.exe" } else { "main" };
    let exe_path = build_dir.join(exe_name);
    let go_mod = format_go_mod(runtime_dir.as_deref());
    if let Err(error) = fs::write(&src_path, final_src.as_bytes())
        .and_then(|()| fs::write(&mod_path, go_mod.as_bytes()))
    {
        return TargetPrep::Failed {
            phase: "build",
            diagnostics: format!("cannot stage go sources: {error}"),
        };
    }
    if let Some(preflight) = preflight {
        if let Some(diagnostics) = preflight.check_go(
            &go_bin,
            runtime_dir.as_deref(),
            &final_src,
            contract,
            work_dir,
            &build_dir,
            limits,
        ) {
            return TargetPrep::Failed {
                phase: "build",
                diagnostics,
            };
        }
        preflight.note_fallback("go");
    }
    let mut command = Command::new(go_bin);
    command
        .env("GOFLAGS", "-buildvcs=false")
        .arg("build")
        .arg("-o")
        .arg(exe_name)
        .arg(".")
        .current_dir(&build_dir);
    let mut build_limits = limits.clone();
    build_limits.wall_timeout = contract.setup_timeout;
    build_limits.max_file_bytes = None;
    build_limits.preserve_cwd = true;
    let key = isolation::JobKey::new("build", "go", 0);
    match isolation::run_isolated(work_dir, &key, &build_limits, &mut command) {
        Ok(run) if matches!(run.outcome, isolation::RunOutcome::Exited { code: 0 }) => {
            let output_dir = match prepare_file_output_dir(contract, work_dir) {
                Ok(dir) => dir,
                Err(diagnostics) => {
                    return TargetPrep::Failed {
                        phase: "setup",
                        diagnostics,
                    };
                }
            };
            let args = contract.resolve_args(output_dir.as_deref());
            TargetPrep::Runnable {
                program: exe_path,
                args,
                env: Vec::new(),
                output_dir,
            }
        }
        Ok(run) => {
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&run.stderr),
                String::from_utf8_lossy(&run.stdout)
            );
            TargetPrep::Failed {
                phase: "build",
                diagnostics: format!("go build failed ({:?}): {combined}", run.outcome),
            }
        }
        Err(error) => TargetPrep::Failed {
            phase: "build",
            diagnostics: format!("go build isolation error: {error}"),
        },
    }
}

fn prepare_isa_executable(
    object_bytes: &[u8],
    has_main_entry: bool,
    contract: &TargetContract,
    work_dir: &Path,
) -> TargetPrep {
    if !package::clif_build::has_embedded_runtime() {
        let detail = if direct_macho_isa_supported() {
            "isa execution unavailable: embedded CLIF runtime archive is not present in this build"
        } else {
            "isa direct Mach-O loading is macOS arm64-only and no embedded CLIF runtime archive is present"
        };
        return TargetPrep::Refused {
            phase: "load",
            class: RefusalClass::Never,
            diagnostics: detail.to_owned(),
        };
    }
    let triple = match package::clif_build::host_isa_target_triple() {
        Ok(triple) => triple,
        Err(diag) => {
            return TargetPrep::Refused {
                phase: "load",
                class: RefusalClass::Never,
                diagnostics: render_expanded_diagnostics(&[diag]),
            };
        }
    };
    let out_dir = work_dir.join("build-isa");
    let exe_path = match package::clif_build::link_isa_executable_with_entry(
        object_bytes,
        &out_dir,
        "main",
        &triple,
        has_main_entry,
    ) {
        Ok(path) => path,
        Err(diag) => {
            let text = render_expanded_diagnostics(&[diag]);
            return if let Some((_, class)) = named_capability_refusal(&text) {
                TargetPrep::Refused {
                    phase: "link",
                    class,
                    diagnostics: text,
                }
            } else {
                TargetPrep::Failed {
                    phase: "link",
                    diagnostics: text,
                }
            };
        }
    };
    let output_dir = match prepare_file_output_dir(contract, work_dir) {
        Ok(dir) => dir,
        Err(diagnostics) => {
            return TargetPrep::Failed {
                phase: "setup",
                diagnostics,
            };
        }
    };
    let args = contract.resolve_args(output_dir.as_deref());
    TargetPrep::Runnable {
        program: exe_path,
        args,
        env: Vec::new(),
        output_dir,
    }
}

#[cfg(feature = "mir-clif")]
fn prepare_clif_jit_inner(
    entry_path: &Path,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    contract: &TargetContract,
    work_dir: &Path,
    limits: &ResourceLimits,
    device: &str,
    child_args: Option<(Vec<String>, &mut Option<fs::File>)>,
) -> TargetPrep {
    let validated = &lowered.validated;
    let Some(interner) = validated.validation().interner.as_interner() else {
        return TargetPrep::Failed {
            phase: "jit",
            diagnostics: "clif-jit missing interner on validated MIR".to_owned(),
        };
    };

    #[cfg(all(feature = "run", feature = "device-runtime"))]
    let (has_kernels, has_tensors) = (
        package::host_bridge::has_reachable_kernels(validated, lowered),
        package::host_bridge::has_host_tensors(validated),
    );
    #[cfg(not(all(feature = "run", feature = "device-runtime")))]
    let (has_kernels, has_tensors) = (false, false);

    #[cfg(all(feature = "run", feature = "device-runtime"))]
    if has_kernels && device != "cpu" {
        return TargetPrep::Refused {
            phase: "jit",
            class: RefusalClass::Never,
            diagnostics: format!(
                "unified clif-jit kernel dispatch supports cpu device in this coordinator (requested `{device}`)"
            ),
        };
    }

    // Kernel session creation starts persistent threads, so it must occur only after
    // the single-threaded coordinator has forked. The child inherits validated MIR.
    #[cfg(unix)]
    if has_kernels && child_args.is_none() && is_single_threaded() {
        let output_dir = match prepare_file_output_dir(contract, work_dir) {
            Ok(dir) => dir,
            Err(diagnostics) => {
                return TargetPrep::Failed {
                    phase: "setup",
                    diagnostics,
                };
            }
        };
        let args = contract.resolve_args(output_dir.as_deref());
        return run_clif_jit_fork_isolated(
            args,
            output_dir,
            work_dir,
            contract.run_timeout,
            limits,
            |args, status| {
                prepare_clif_jit_inner(
                    entry_path,
                    lowered,
                    contract,
                    work_dir,
                    limits,
                    device,
                    Some((args, status)),
                )
            },
        );
    }
    if has_kernels && child_args.is_none() {
        return TargetPrep::Refused {
            phase: "run",
            class: RefusalClass::Never,
            diagnostics: "clif-jit in-process execution requires a single-threaded process for safe fork isolation".to_owned(),
        };
    }

    // Always compile `clif-jit` through the Cranelift JIT (`emit_jit` / `emit_jit_with_device`),
    // never substituting linked object code for the requested JIT backend comparison.
    package::register_clif_runtime();
    let mut symbols = package::clif_runtime_symbols();
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    let (jit_result, capability_provider) = if has_kernels {
        use faber_device_cli::{clif_device as dev, mir_session as session};
        let cpu = match dev::open_case_cpu_session(
            entry_path,
            std::num::NonZeroU32::new(1),
            std::num::NonZeroU32::MIN,
            false,
            false,
        ) {
            Ok(cpu) => cpu,
            Err(msg) => {
                return TargetPrep::Failed {
                    phase: "jit",
                    diagnostics: msg,
                };
            }
        };
        let sess = match session::session_dispatcher(entry_path, cpu, lowered, validated) {
            Ok(sess) => sess,
            Err(diagnostics) => {
                let text = render_expanded_diagnostics(&diagnostics);
                return TargetPrep::Refused {
                    phase: "jit",
                    class: named_capability_refusal(&text)
                        .map_or(RefusalClass::Never, |(_, class)| class),
                    diagnostics: text,
                };
            }
        };
        let capability_provider = sess.capability_provider.clone();
        let route = {
            let d = sess.dispatcher.borrow();
            radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: d.dispatch_targets().into_iter().collect(),
                declined: d.declined().into_iter().collect(),
                prelaunch_checks: d.prelaunch_checks_map().into_iter().collect(),
                counted_functions: Default::default(),
            }
        };
        symbols.extend(dev::bridge_symbols());
        let specs = package::host_bridge::build_dispatch_value_specs(
            validated,
            interner,
            &route.dispatch_targets,
        );
        dev::device_test_hooks::install_resident_probe(&sess, entry_path, specs);
        (
            radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &route),
            capability_provider,
        )
    } else if has_tensors {
        symbols.extend(package::host_bridge::host_tensor_bridge_symbols());
        package::host_bridge::install_host_tensors_with_record_specs(
            validated,
            interner,
            Vec::new(),
            entry_path.to_path_buf(),
            package::FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        (
            radix_mir_clif::emit_jit_with_device(
                validated,
                interner,
                &symbols,
                &radix_mir_clif::capability::DeviceRoute::default(),
            ),
            None,
        )
    } else {
        (
            radix_mir_clif::emit_jit(validated, interner, &symbols),
            None,
        )
    };
    #[cfg(not(all(feature = "run", feature = "device-runtime")))]
    let (jit_result, capability_provider): (
        _,
        Option<faber_leaf::machine_capability::CapabilityProvider>,
    ) = {
        let _unused = (entry_path, device);
        (
            radix_mir_clif::emit_jit(validated, interner, &symbols),
            None,
        )
    };

    let program = match jit_result {
        Ok(program) => program,
        Err(error) => {
            let text = format!("{error:?}");
            return TargetPrep::Refused {
                phase: "jit",
                class: named_capability_refusal(&text)
                    .map_or(RefusalClass::Never, |(_, class)| class),
                diagnostics: text,
            };
        }
    };

    #[cfg(unix)]
    if let Some((args, status)) = child_args {
        return run_clif_jit_child(args, program.incipit(), capability_provider, status);
    }

    #[cfg(unix)]
    {
        if is_single_threaded() {
            let output_dir = match prepare_file_output_dir(contract, work_dir) {
                Ok(dir) => dir,
                Err(diagnostics) => {
                    return TargetPrep::Failed {
                        phase: "setup",
                        diagnostics,
                    };
                }
            };
            let args = contract.resolve_args(output_dir.as_deref());
            return run_clif_jit_fork_isolated(
                args,
                output_dir,
                work_dir,
                contract.run_timeout,
                limits,
                |args, status| {
                    run_clif_jit_child(args, program.incipit(), capability_provider, status)
                },
            );
        }
    }

    let _unused = (contract, work_dir, limits, program, capability_provider);
    TargetPrep::Refused {
        phase: "run",
        class: RefusalClass::Never,
        diagnostics: "clif-jit in-process execution requires a single-threaded process for safe fork isolation"
            .to_owned(),
    }
}

#[cfg(all(unix, feature = "mir-clif"))]
fn run_clif_jit_child(
    args: Vec<String>,
    incipit: faber_package::faber_rt_clif::Incipit,
    capability_provider: Option<faber_leaf::machine_capability::CapabilityProvider>,
    status: &mut Option<fs::File>,
) -> TargetPrep {
    let Some(mut pipe) = status.take() else {
        return TargetPrep::Failed {
            phase: "setup",
            diagnostics: "missing child status pipe".to_owned(),
        };
    };
    if let Err(error) = pipe.write_all(b"running") {
        return TargetPrep::Failed {
            phase: "setup",
            diagnostics: format!("cannot mark child running: {error}"),
        };
    }
    // User code must never inherit a writable handle to its preparation status.
    drop(pipe);
    // SAFETY: `incipit` belongs to the JIT program, which remains alive during execution;
    // `run_program_with_capability_provider` installs the optional provider after startup reset
    // and restores or clears it on both normal return and unwind.
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        faber_package::faber_rt_clif::run_program_with_capability_provider(
            args,
            None,
            capability_provider,
            incipit,
        )
    }))
    .unwrap_or(70);
    TargetPrep::Completed {
        exit_code: Some(status),
        signal: None,
        stdout: Vec::new(),
        stderr: Vec::new(),
        output_dir: None,
        overflow_reports: Vec::new(),
        timed_out: false,
        elapsed_ms: 0.0,
    }
}

#[cfg(not(feature = "mir-clif"))]
fn prepare_clif_jit_inner(
    _entry_path: &Path,
    _lowered: &radix::module::mir::LoweredMirUnit<'_>,
    _contract: &TargetContract,
    _work_dir: &Path,
    _limits: &ResourceLimits,
    _device: &str,
    _child_args: Option<(Vec<String>, &mut Option<fs::File>)>,
) -> TargetPrep {
    TargetPrep::Refused {
        phase: "jit",
        class: RefusalClass::Never,
        diagnostics: "clif-jit unavailable: built without `mir-clif` feature".to_owned(),
    }
}

#[cfg(all(unix, feature = "mir-clif"))]
fn run_clif_jit_fork_isolated(
    args: Vec<String>,
    output_dir: Option<PathBuf>,
    work_dir: &Path,
    timeout: Duration,
    limits: &ResourceLimits,
    run: impl FnOnce(Vec<String>, &mut Option<fs::File>) -> TargetPrep,
) -> TargetPrep {
    use std::os::fd::{AsRawFd, FromRawFd};
    let started = std::time::Instant::now();
    let out_path = work_dir.join("clif-jit.out");
    let err_path = work_dir.join("clif-jit.err");
    let tmp_dir = work_dir.join("clif-jit.tmp");
    if let Err(error) = fs::create_dir_all(&tmp_dir) {
        return TargetPrep::Failed {
            phase: "setup",
            diagnostics: format!("cannot create clif-jit tmp dir: {error}"),
        };
    }
    let (Ok(out_file), Ok(err_file)) = (fs::File::create(&out_path), fs::File::create(&err_path))
    else {
        return TargetPrep::Failed {
            phase: "setup",
            diagnostics: "cannot create clif-jit capture files".to_owned(),
        };
    };
    let mut descriptors = [0; 2];
    // SAFETY: `descriptors` has room for both pipe descriptors.
    if unsafe { libc::pipe(descriptors.as_mut_ptr()) } != 0 {
        return TargetPrep::Failed {
            phase: "setup",
            diagnostics: format!(
                "cannot create child status pipe: {}",
                std::io::Error::last_os_error()
            ),
        };
    }
    // SAFETY: successful pipe creation returns two uniquely owned descriptors.
    let (mut status_reader, status_writer) = unsafe {
        (
            fs::File::from_raw_fd(descriptors[0]),
            fs::File::from_raw_fd(descriptors[1]),
        )
    };
    // Only the parent reads; nonblocking draining keeps a large refusal from stalling the child.
    let flags = unsafe { libc::fcntl(status_reader.as_raw_fd(), libc::F_GETFL) };
    if flags < 0
        || unsafe {
            libc::fcntl(
                status_reader.as_raw_fd(),
                libc::F_SETFL,
                flags | libc::O_NONBLOCK,
            )
        } < 0
    {
        return TargetPrep::Failed {
            phase: "setup",
            diagnostics: format!(
                "cannot configure child status pipe: {}",
                std::io::Error::last_os_error()
            ),
        };
    }
    let canonical_tmp = fs::canonicalize(&tmp_dir).unwrap_or(tmp_dir);
    let max_fsize = limits.max_file_bytes;

    // SAFETY: caller verified `is_single_threaded()` immediately prior to `fork()`.
    // Child exits with `_exit` without unwinding the parent.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return TargetPrep::Failed {
            phase: "run",
            diagnostics: format!("fork failed: {}", std::io::Error::last_os_error()),
        };
    }
    if pid == 0 {
        super::fork_control::close_in_child();
        drop(status_reader);
        let mut status_writer = Some(status_writer);
        // SAFETY: fresh forked child of a single-threaded parent.
        unsafe {
            if libc::setpgid(0, 0) != 0
                || libc::dup2(out_file.as_raw_fd(), 1) < 0
                || libc::dup2(err_file.as_raw_fd(), 2) < 0
            {
                write_clif_child_status(&mut status_writer, &serde_json::json!({"kind": "failed", "phase": "setup", "diagnostics": "cannot initialize child process"}).to_string());
                libc::_exit(125);
            }
            if let Some(limit_bytes) = max_fsize {
                let lim = libc::rlimit {
                    rlim_cur: limit_bytes,
                    rlim_max: limit_bytes,
                };
                let _rlimit = libc::setrlimit(libc::RLIMIT_FSIZE, &lim);
            }
            std::env::set_var("TMPDIR", &canonical_tmp);
            std::env::set_var("TMP", &canonical_tmp);
            std::env::set_var("TEMP", &canonical_tmp);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(args, &mut status_writer)
            }));
            let status = match outcome {
                Ok(TargetPrep::Completed {
                    exit_code: Some(code),
                    ..
                }) => code,
                Ok(TargetPrep::Failed { phase, diagnostics }) => {
                    let payload = serde_json::json!({"kind": "failed", "phase": phase, "diagnostics": diagnostics});
                    write_clif_child_status(&mut status_writer, &payload.to_string());
                    125
                }
                Ok(TargetPrep::Refused {
                    phase,
                    class,
                    diagnostics,
                }) => {
                    let class = class.label();
                    let payload = serde_json::json!({"kind": "refused", "phase": phase, "class": class, "diagnostics": diagnostics});
                    write_clif_child_status(&mut status_writer, &payload.to_string());
                    125
                }
                _ => {
                    write_clif_child_status(&mut status_writer, &serde_json::json!({"kind": "failed", "phase": "jit", "diagnostics": "child preparation panicked or returned an invalid outcome"}).to_string());
                    125
                }
            };
            let _flushed_out = std::io::stdout().flush();
            let _flushed_err = std::io::stderr().flush();
            libc::_exit(status);
        }
    }

    drop(status_writer);
    let mut status_bytes = Vec::new();
    let mut status_overflow = false;
    let mut status_error = None;
    let deadline = started + timeout;
    let mut status: libc::c_int = 0;
    let mut timed_out = false;
    let mut signal = None;
    let mut exit_code = None;
    loop {
        drain_clif_child_status(
            &mut status_reader,
            &mut status_bytes,
            &mut status_overflow,
            &mut status_error,
        );
        // SAFETY: polling our own child PID.
        let done = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if done == pid {
            if libc::WIFEXITED(status) {
                exit_code = Some(libc::WEXITSTATUS(status));
            } else if libc::WIFSIGNALED(status) {
                signal = Some(libc::WTERMSIG(status));
            }
            break;
        }
        if done < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            break;
        }
        if std::time::Instant::now() >= deadline {
            timed_out = true;
            let _killed = isolation::kill_process_group(pid as u32);
            // SAFETY: reap signaled child.
            unsafe {
                let _reaped = libc::waitpid(pid, &mut status, 0);
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    drain_clif_child_status(
        &mut status_reader,
        &mut status_bytes,
        &mut status_overflow,
        &mut status_error,
    );
    if !timed_out {
        if status_overflow {
            return TargetPrep::Failed {
                phase: "setup",
                diagnostics: "clif-jit child status exceeds limit".to_owned(),
            };
        }
        if let Some(error) = status_error {
            return TargetPrep::Failed {
                phase: "setup",
                diagnostics: format!("cannot read clif-jit child status: {error}"),
            };
        }
        if let Some(prep) = decode_clif_child_status(&status_bytes) {
            return prep;
        }
    }

    let (stdout, stdout_overflow) =
        read_capped_with_overflow(&out_path, limits.max_stdout_bytes, "stdout");
    let (stderr, stderr_overflow) =
        read_capped_with_overflow(&err_path, limits.max_stderr_bytes, "stderr");
    let mut overflow_reports = Vec::new();
    if let Some(msg) = stdout_overflow {
        overflow_reports.push(msg);
    }
    if let Some(msg) = stderr_overflow {
        overflow_reports.push(msg);
    }
    TargetPrep::Completed {
        exit_code,
        signal,
        stdout,
        stderr,
        output_dir,
        overflow_reports,
        timed_out,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(all(unix, feature = "mir-clif"))]
const CLIF_CHILD_STATUS_LIMIT: usize = 1024 * 1024;

#[cfg(all(unix, feature = "mir-clif"))]
fn write_clif_child_status(status: &mut Option<fs::File>, message: &str) {
    if let Some(mut pipe) = status.take() {
        let bytes = message.as_bytes();
        let _written = pipe.write_all(&bytes[..bytes.len().min(CLIF_CHILD_STATUS_LIMIT + 1)]);
    }
}

#[cfg(all(unix, feature = "mir-clif"))]
fn drain_clif_child_status(
    reader: &mut fs::File,
    bytes: &mut Vec<u8>,
    overflow: &mut bool,
    error: &mut Option<std::io::Error>,
) {
    use std::io::Read;
    let mut chunk = [0_u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => return,
            Ok(count) => {
                let keep = count.min(CLIF_CHILD_STATUS_LIMIT.saturating_sub(bytes.len()));
                bytes.extend_from_slice(&chunk[..keep]);
                *overflow |= keep < count;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => return,
            Err(err) => {
                *error = Some(err);
                return;
            }
        }
    }
}

/// A running status identifies a program, even if its exit code is 125. Child
/// preparation failures travel separately so a user exit cannot impersonate one.
#[cfg(all(unix, feature = "mir-clif"))]
fn decode_clif_child_status(bytes: &[u8]) -> Option<TargetPrep> {
    if bytes == b"running" {
        return None;
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return Some(TargetPrep::Failed {
            phase: "setup",
            diagnostics: "invalid clif-jit child status".to_owned(),
        });
    };
    let phase = match value["phase"].as_str() {
        Some("setup") => "setup",
        Some("run") => "run",
        _ => "jit",
    };
    let diagnostics = value["diagnostics"]
        .as_str()
        .unwrap_or("invalid child status")
        .to_owned();
    if value["kind"] == "refused" {
        let class = match value["class"].as_str() {
            Some("designed") => RefusalClass::Designed,
            Some("not-yet") => RefusalClass::NotYet,
            _ => RefusalClass::Never,
        };
        return Some(TargetPrep::Refused {
            phase,
            class,
            diagnostics,
        });
    }
    Some(TargetPrep::Failed { phase, diagnostics })
}

#[cfg(all(test, unix, feature = "mir-clif"))]
#[path = "unified_targets_test.rs"]
mod unified_targets_test;

/// Read up to `limit` bytes from `path`, returning an explicit overflow diagnostic if the file
/// contains additional bytes beyond `limit`.
#[cfg(any(all(unix, feature = "mir-clif"), test))]
pub(super) fn read_capped_with_overflow(
    path: &Path,
    limit: usize,
    stream_name: &str,
) -> (Vec<u8>, Option<String>) {
    use std::io::Read;
    let Ok(mut file) = fs::File::open(path) else {
        return (Vec::new(), None);
    };
    let total_len = file.metadata().map(|m| m.len()).ok();
    let mut buf = Vec::new();
    let _read = (&mut file).take(limit as u64).read_to_end(&mut buf);
    let mut probe = [0_u8; 1];
    let has_extra = file.read(&mut probe).ok().is_some_and(|n| n > 0);
    let overflow = if has_extra || total_len.is_some_and(|len| len > limit as u64) {
        let total = total_len.unwrap_or((buf.len() as u64).saturating_add(1));
        let discarded = total.saturating_sub(buf.len() as u64).max(1);
        super::stream_drain::format_overflow(stream_name, buf.len(), discarded, true, limit)
    } else {
        None
    };
    (buf, overflow)
}

/// Judge compile/qualify/emit diagnostics against a target's own contract.
///
/// Honors `contract.reject_tokens` (expected diagnostic oracle) before classifying named
/// capability refusals so target declines stay exact and never redirect to another backend.
pub(super) fn judge_diagnostics_against_contract(
    contract: &TargetContract,
    diagnostics: &str,
    default_class: Option<RefusalClass>,
    phase: &'static str,
) -> (
    &'static str,
    Option<RefusalClass>,
    Option<String>,
    &'static str,
) {
    if !contract.reject_tokens.is_empty() {
        let missing: Vec<&str> = contract
            .reject_tokens
            .iter()
            .map(String::as_str)
            .filter(|token| !diagnostics_contain_token(diagnostics, token))
            .collect();
        if missing.is_empty() {
            if !contract.stderr_contains.iter().all(|frag| {
                diagnostics_contain_token(diagnostics, frag) || diagnostics.contains(frag)
            }) {
                return (
                    "fail",
                    None,
                    Some("reject stderr_contains mismatch".to_owned()),
                    phase,
                );
            }
            return ("refused", Some(RefusalClass::Designed), None, phase);
        }
        let any_reject_matched = missing.len() < contract.reject_tokens.len();
        if !any_reject_matched {
            if let Some((name, class)) = parse_capability_refusal(diagnostics)
                && !contract
                    .reject_tokens
                    .iter()
                    .any(|token| diagnostic_tokens_match(token, &name))
            {
                return (
                    "refused",
                    Some(class),
                    Some(format!("{phase} refused: {name}: {diagnostics}")),
                    phase,
                );
            }
            if let Some(class) = default_class {
                return ("refused", Some(class), Some(diagnostics.to_owned()), phase);
            }
        }
        return (
            "fail",
            None,
            Some(format!(
                "reject diagnostic token(s) missing: {}",
                missing.join(", ")
            )),
            phase,
        );
    }
    if let Some((name, class)) = parse_capability_refusal(diagnostics) {
        return (
            "refused",
            Some(class),
            Some(format!("{phase} refused: {name}: {diagnostics}")),
            phase,
        );
    }
    if let Some(class) = default_class {
        return ("refused", Some(class), Some(diagnostics.to_owned()), phase);
    }
    ("fail", None, Some(diagnostics.to_owned()), phase)
}

/// Judge a completed target process execution against its own [`TargetContract`].
pub(super) fn judge_run_against_contract(
    contract: &TargetContract,
    exit_code: Option<i32>,
    signal: Option<i32>,
    stdout: &[u8],
    stderr: &[u8],
    output_dir: Option<&Path>,
    overflow_reports: &[String],
) -> (&'static str, Option<RefusalClass>, Option<String>) {
    if !overflow_reports.is_empty() {
        return ("fail", None, Some(overflow_reports.join("; ")));
    }
    let stderr_text = String::from_utf8_lossy(stderr);
    if sanitizer_report(&stderr_text) {
        return ("fail", None, Some("sanitizer report on stderr".to_owned()));
    }
    let combined = format!("{stderr_text}{}", String::from_utf8_lossy(stdout));
    let succeeded = exit_code == Some(0) && signal.is_none();

    if !contract.reject_tokens.is_empty() {
        if succeeded {
            return (
                "fail",
                None,
                Some("diagnostics oracle expected a rejection, but execution succeeded".to_owned()),
            );
        }
        let missing: Vec<&str> = contract
            .reject_tokens
            .iter()
            .map(String::as_str)
            .filter(|token| !diagnostics_contain_token(&combined, token))
            .collect();
        if missing.is_empty() {
            return ("refused", Some(RefusalClass::Designed), None);
        }
        return (
            "fail",
            None,
            Some(format!(
                "reject diagnostic token(s) missing: {}",
                missing.join(", ")
            )),
        );
    }

    if matches!(contract.outcome, ResolvedOutcome::Rejects) {
        return (
            "fail",
            None,
            Some(format!(
                "target {} expected rejection, got run exit {:?}",
                contract.target, exit_code
            )),
        );
    }

    let exit_ok = match contract.exit {
        ExitExpectation::Exact(want) => signal.is_none() && exit_code == Some(want),
        ExitExpectation::NonZero => !succeeded,
    };
    if !exit_ok {
        return (
            "fail",
            None,
            Some(format!(
                "exit mismatch: expected {:?}, got code={exit_code:?} signal={signal:?}",
                contract.exit
            )),
        );
    }
    if let Some(fixture) = &contract.stdout
        && let Some(reason) = fixture.read().stdout_mismatch(stdout)
    {
        return ("fail", None, Some(reason));
    }
    if contract.exit.expects_clean_exit() {
        let filtered_stderr = without_engine_route_lines(stderr);
        if let Some(fixture) = &contract.stderr
            && let Some(reason) = fixture.read().stderr_mismatch(&filtered_stderr)
        {
            return ("fail", None, Some(reason));
        }
    }
    if let Some(fragment) = &contract.stdout_contains
        && !String::from_utf8_lossy(stdout).contains(fragment)
    {
        return ("fail", None, Some("stdout diagnostic mismatch".to_owned()));
    }
    if contract
        .stderr_contains
        .iter()
        .any(|fragment| !diagnostics_contain_token(&stderr_text, fragment))
    {
        return ("fail", None, Some("stderr diagnostic mismatch".to_owned()));
    }
    if let Some(dir) = output_dir
        && let Some(reason) = compare_file_oracles(&contract.files, dir)
    {
        return ("fail", None, Some(reason));
    }
    ("pass", None, None)
}
