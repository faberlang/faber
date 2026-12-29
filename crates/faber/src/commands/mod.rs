//! CLI dispatch, source-inspection adapters, and shared process policy for `faber`.
//!
//! `cli` supplies clap-validated argument records. This module selects single-source versus
//! package routes, checks command/feature restrictions, and adapts arguments to compiler services
//! or neighbouring command modules. Package discovery/build policy lives in `faber_cli::package`;
//! parsing, semantic analysis, HIR/MIR construction, and target emission live behind `radix`.
//! Inspection text and diagnostics arrive as service results, not independently assembled IR or
//! side tables. HIR inspection is lowering-only; MIR inspection uses analyzed source.
//!
//! Dispatch configures process-wide library lookup before invoking a handler. The `-c` evaluation
//! shortcut in `run` bypasses that dispatch setup and delegates directly to the evaluator. Target
//! identity, compiled-in availability, and artifact versus in-memory routes are separate checks;
//! selecting a target alone does not prove build, package, or execution support.
//!
//! Handlers print to standard streams and may read/write files, launch tools, or run user code.
//! Failures normally print diagnostics and terminate with `faber_cli::exit_status` classification;
//! source inspections may print partial text before a failure exit. `run` returns only on normal
//! completion, not a reusable compilation result. Source emission continues in `emit`, rewriting
//! in `format`/`convert`, and execution in the feature-gated `run` module.

mod abi;
pub(crate) mod agent;
pub(super) mod cache;
mod cache_doctor;
mod check_air;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "check_air_test.rs"]
mod check_air_test;
#[cfg(feature = "hir-fhir")]
mod check_ir_cache;
mod check_library;
#[cfg(test)]
#[path = "check_library_test.rs"]
mod check_library_test;
#[cfg(test)]
#[path = "check_perf_lints_test.rs"]
mod check_perf_lints_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "check_test.rs"]
mod check_test;
mod convert;
pub(super) mod corpus;
mod cost;
#[cfg(test)]
#[path = "cost_test.rs"]
mod cost_test;
pub(crate) mod device_plugin;
#[cfg(test)]
#[path = "device_plugin_test.rs"]
mod device_plugin_test;
pub(crate) mod doc;
mod doctor;
#[cfg(test)]
#[path = "doctor_test.rs"]
mod doctor_test;
mod emit;
mod emit_air;
mod emit_hir;
#[cfg(test)]
#[path = "emit_kir_test.rs"]
mod emit_kir_test;
mod emit_lir;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "emit_test.rs"]
mod emit_test;
mod emitter_files;
#[cfg(any(feature = "hir-fhir", feature = "run"))]
mod emitter_package;
pub(crate) mod emitter_plugin;
mod experimental_bfab;
mod explain;
pub(crate) mod format;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "format_blank_lines_test.rs"]
mod format_blank_lines_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "format_corpus_test.rs"]
mod format_corpus_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "format_header_blank_lines_test.rs"]
mod format_header_blank_lines_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "format_legacy_header_test.rs"]
mod format_legacy_header_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "format_member_blank_lines_test.rs"]
mod format_member_blank_lines_test;
mod format_sections;
/// Shared formatting fixtures and assertions, compiled only for binary tests with HIR emission.
#[cfg(all(test, feature = "hir-faber"))]
#[path = "format_test.rs"]
pub(crate) mod format_test;
/// CLI-spawning test helpers remain available to other tests when HIR emission is disabled.
#[cfg(all(test, not(feature = "hir-faber")))]
#[path = "format_test_support_test.rs"]
pub(crate) mod format_test;
/// Inspect the compile-time host kernel manifest without constructing an execution runtime.
pub mod host;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "import_clause_format_test.rs"]
mod import_clause_format_test;
/// Package scaffolding without invoking compiler phases.
pub(crate) mod init;
#[cfg(test)]
#[path = "init_test.rs"]
mod init_test;
#[cfg(all(feature = "mir-clif", feature = "hir-fhir"))]
mod ir_cache_clif;
#[cfg(feature = "hir-fhir")]
mod ir_cache_comptime;
mod ir_cache_driver;
mod ir_cache_llvm_fragments;
#[cfg(test)]
#[path = "ir_cache_llvm_fragments_test.rs"]
mod ir_cache_llvm_fragments_test;
#[cfg(feature = "hir-fhir")]
mod ir_cache_output;
#[cfg(all(test, feature = "hir-fhir"))]
#[path = "ir_cache_output_test.rs"]
mod ir_cache_output_test;
mod ir_cache_transport;
#[cfg(test)]
#[path = "ir_cache_transport_test.rs"]
mod ir_cache_transport_test;
#[cfg(feature = "hir-fhir")]
mod ir_cache_wasm_fragments;
#[cfg(all(test, feature = "hir-fhir"))]
#[path = "ir_cache_wasm_fragments_test.rs"]
mod ir_cache_wasm_fragments_test;
mod ir_export;
pub(crate) mod ir_view;
pub(crate) mod library_links;
#[cfg(test)]
#[path = "locale_lanes_test.rs"]
mod locale_lanes_test;
pub(crate) mod lsp;
pub(crate) mod mcp;
#[cfg(test)]
#[path = "mcp_test.rs"]
mod mcp_test;
mod migrate;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "mir_dump_test.rs"]
mod mir_dump_test;
mod model;
mod perf;
mod phase_counts;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "regex_literal_format_test.rs"]
mod regex_literal_format_test;
#[cfg(feature = "run")]
mod run;
#[cfg(feature = "run")]
pub(crate) use faber_cli::run_stats;
#[cfg(all(feature = "run", feature = "hir-faber", test))]
#[path = "run_stats_test.rs"]
mod run_stats_test;
mod shell;
mod shell_interactive;
#[cfg(test)]
#[path = "shell_interactive_test.rs"]
mod shell_interactive_test;
#[cfg(test)]
#[path = "shell_test.rs"]
mod shell_test;
pub(crate) mod skills;
mod source;
/// Display target capabilities reported by the current binary.
pub(crate) mod targets;
#[cfg(feature = "run")]
pub(crate) mod test;
#[cfg(all(feature = "run", feature = "hir-fhir"))]
mod test_ir_cache;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "type_range_format_test.rs"]
mod type_range_format_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "typed_zero_format_test.rs"]
mod typed_zero_format_test;
/// Release lookup, installation, version listing, and removal commands.
pub(crate) mod update;
mod update_progress;
#[cfg(test)]
#[path = "update_progress_test.rs"]
mod update_progress_test;
#[cfg(test)]
#[path = "update_test.rs"]
mod update_test;
pub(crate) mod version;
#[cfg(test)]
#[path = "version_test.rs"]
mod version_test;

use crate::cli::Command;
use faber_cli::exit_status;
use faber_cli::input_shape::{
    check_locale_without_package_error, locale_without_package_error,
    verify_input_is_package_shaped,
};
use faber_cli::package;
use radix::services::{BuildCommand, CheckCommand, DiagnosticMode, EmitCommand};

use check_library::cmd_check_library;
use convert::cmd_convert;
use corpus::cmd_corpus;
use cost::cmd_cost;
use doc::cmd_doc;
use doctor::cmd_doctor;
use explain::cmd_explain;
use format::cmd_format;
use host::cmd_host;
use init::cmd_init;
use model::cmd_model;
use perf::cmd_perf;
#[cfg(feature = "run")]
use run::cmd_run;
use source::read_source;
use targets::cmd_targets;
#[cfg(feature = "run")]
use test::cmd_test;
use update::{cmd_uninstall, cmd_update, cmd_versions};

/// Install library lookup policy after a command has admitted the input that will use it.
///
/// Materializing the embedded fallback writes the complete runtime cache table, so this helper is
/// deliberately called from admitted command paths rather than before dispatch. The command owns
/// the policy decision; commands that do not need standalone import lookup pass `false`.
fn configure_embedded_library_fallback_if_needed(needed: bool) {
    if needed {
        faber_cli::library::configure_embedded_library_home_if_unset();
    }
}

/// Usage refusal for a package request that reaches the single-file check adapter.
/// Includes the `error:` prefix because the caller prints the message verbatim.
pub(crate) const PACKAGE_CHECK_MESSAGE: &str =
    "error: package checking is owned by the `faber` tool; rerun with `faber check --package`";

/// Report a command whose execution support is absent and terminate with `UNAVAILABLE`.
#[cfg(not(feature = "run"))]
fn exit_runner_feature_unavailable(command: &str) -> ! {
    eprintln!("error: {command} requires the run feature; rebuild with feature `run`");
    exit_status::exit_unavailable();
}

/// Report a command that executes on the MIR interpreter in a build without it and terminate
/// with `UNAVAILABLE`.
fn exit_interpreter_feature_unavailable(command: &str) -> ! {
    eprintln!("error: {command}: the MIR interpreter is no longer available");
    exit_status::exit_unavailable();
}

/// `faber check --air --json` machine rows (schema version 2).
///
/// One JSON object per report row, one row per line. `schema_version` distinguishes the machine
/// contract from the human-readable table. Version 2 splits the admissible verdict into census tier
/// labels without changing the remaining keys. `check_air` computes the report first; serialization
/// then visits that slice in order. A later write failure can leave an already-written row prefix.
mod air_json {
    use super::check_air::AirRow;
    use serde::Serialize;

    /// Version placed in every advisory AIR JSON row; currently the census-tier verdict schema.
    pub(super) const AIR_SCHEMA_VERSION: u32 = 2;

    /// Borrowed serialization view of one advisory function row, not a semantic-analysis result.
    #[derive(Serialize)]
    pub(super) struct AirRowJson<'a> {
        /// Machine schema discriminator repeated on each independently readable line.
        schema_version: u32,
        /// Function display name supplied by the advisory report.
        name: &'a str,
        /// Census-tier label derived from both verdict and annotation state.
        verdict: &'a str,
        /// Whether the function already carries its AIR annotation.
        annotated: bool,
        /// Rejection evidence in report order; empty when there are no reported blockers.
        reasons: Vec<AirReasonJson<'a>>,
        /// Explanatory report note; `None` is serialized as JSON null, not omitted.
        note: Option<&'a str>,
    }

    /// One blocker with its report-provided rule identifier and source attribution.
    #[derive(Serialize)]
    pub(super) struct AirReasonJson<'a> {
        /// Stable report rule identifier rather than localized prose.
        rule: &'a str,
        /// Source byte range copied without conversion to line/column coordinates.
        span: AirSpanJson,
        /// True when the reason is attributed through a callee rather than the row's own body.
        via_callee: bool,
    }

    /// Half-open source byte span of the offending construct, relative to the report's source.
    /// This adapter trusts the producer's offsets and does not revalidate their bounds.
    #[derive(Serialize)]
    pub(super) struct AirSpanJson {
        /// Inclusive byte offset, not a character index or line number.
        start: u32,
        /// Exclusive byte offset; equal to `start` for an empty range.
        end: u32,
    }

    /// Write one newline-terminated JSON object per row, preserving row and reason order.
    /// An empty slice writes nothing; this does not add a header or an aggregate array.
    ///
    /// # Errors
    ///
    /// Returns serialization failures as `io::Error` and propagates sink failures. Output is not
    /// atomic: earlier rows, or part of the current line, may already have reached `out`.
    pub(super) fn render_json_rows(
        out: &mut dyn std::io::Write,
        rows: &[AirRow],
    ) -> std::io::Result<()> {
        for row in rows {
            let view = AirRowJson {
                schema_version: AIR_SCHEMA_VERSION,
                name: &row.name,
                verdict: row.verdict.census_label(row.annotated),
                annotated: row.annotated,
                reasons: row
                    .reasons
                    .iter()
                    .map(|reason| AirReasonJson {
                        rule: &reason.rule,
                        span: AirSpanJson {
                            start: reason.start,
                            end: reason.end,
                        },
                        via_callee: reason.via_callee,
                    })
                    .collect(),
                note: row.note.as_deref(),
            };
            let json = serde_json::to_string(&view).map_err(std::io::Error::other)?;
            writeln!(out, "{json}")?;
        }
        Ok(())
    }
}

/// Select the compact normal renderer for `--no-diagnostics`, not silence diagnostics entirely.
fn diagnostic_mode(no_diagnostics: bool) -> DiagnosticMode {
    if no_diagnostics {
        DiagnosticMode::Normal
    } else {
        DiagnosticMode::Diagnostics
    }
}

/// Validate every `--allow`, `--warn`, and `--deny` selector against known groups and
/// the compiler's diagnostic catalog (rejecting unknown names and legacy `:issue` slugs).
///
/// Empty inputs are accepted. The first unknown selector is printed to stderr and exits with `USAGE`.
pub(super) fn validate_diagnostic_args(diagnostics: &crate::cli::DiagnosticsArgs) {
    validate_diagnostic_selectors("--allow", &diagnostics.allow);
    validate_diagnostic_selectors("--warn", &diagnostics.warn);
    validate_diagnostic_selectors("--deny", &diagnostics.deny);
}

fn validate_diagnostic_selectors(flag: &str, selectors: &[String]) {
    for selector in selectors {
        if !radix::module::is_known_diagnostic_selector(selector) {
            eprintln!("error: unknown diagnostic code or group '{selector}' passed to {flag}");
            exit_status::exit_usage();
        }
    }
}

/// Render a failed input read as a structured I/O diagnostic and exit with its classified status.
///
/// `path` is absolutized for diagnostic context; `err` need not be a missing-file error. Ordinary
/// source reads classify as `NO_INPUT`, but a manifest path can classify as `CONFIG`. Path facts
/// remain structured so the plain renderer does not duplicate the location.
pub(super) fn eprint_io_error(path: &std::path::Path, err: &std::io::Error) -> ! {
    let path = package::absolutize_path(path);
    let diagnostic = radix::module::diagnostics::Diagnostic::io_error(&path, err);
    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
    exit_status::exit_for_diagnostic(&diagnostic);
}

/// Exit with a structured write-failure diagnostic: an output file, a
/// directory or a standard stream that could not be written. The exit status is
/// `CANT_CREATE`.
pub(super) fn eprint_write_error(path: &std::path::Path, err: &std::io::Error) -> ! {
    let diagnostic = exit_status::write_diagnostic_error(path, err);
    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
    exit_status::exit_for_diagnostic(&diagnostic);
}

/// Parse process arguments and run the requested command with process-wide CLI policy.
///
/// With the `runner` feature, `-c`/`--command` takes precedence over subcommand dispatch. Without
/// that feature, evaluation and runner-dependent commands report `UNAVAILABLE`. Clap help/version
/// keep success status; malformed arguments or a missing subcommand exit with `USAGE`.
///
/// Normal completion returns `()`. A handler may instead exit, read or write files and standard
/// streams, launch tools, or execute user code. No caller-supplied session or reusable result is
/// returned; embedders should use the compiler or package services rather than this entry point.
pub fn run() {
    run_with_args(std::env::args_os().collect());
}

thread_local! {
    static INVOCATION_ARGS: std::cell::RefCell<Option<Vec<std::ffi::OsString>>> = const { std::cell::RefCell::new(None) };
}

/// The current dispatch's OS arguments, including argv[0]. Falls back to process arguments
/// outside an explicit dispatch. Kept thread-local so nested dispatch restores its caller.
pub(crate) fn invocation_args() -> Vec<std::ffi::OsString> {
    INVOCATION_ARGS
        .with(|current| current.borrow().clone())
        .unwrap_or_else(|| std::env::args_os().collect())
}

struct InvocationGuard(Option<Vec<std::ffi::OsString>>);

impl Drop for InvocationGuard {
    fn drop(&mut self) {
        INVOCATION_ARGS.with(|current| *current.borrow_mut() = self.0.take());
    }
}

pub(crate) fn run_with_args(args: Vec<std::ffi::OsString>) {
    let previous = INVOCATION_ARGS.with(|current| current.replace(Some(args)));
    let _guard = InvocationGuard(previous);
    let args = invocation_args();
    if args
        .first()
        .is_some_and(|arg0| shell::is_fsh_program_name(arg0))
    {
        shell::cmd_shell_from_raw("fsh", &args[1..]);
        return;
    }
    let cli = exit_status::parse_cli_from::<crate::cli::Cli, _, _>(args);
    if cli.version {
        version::cmd_version(cli.verify);
        return;
    }
    if cli.eval_source.is_some() {
        exit_interpreter_feature_unavailable("-c/--command");
    }
    let Some(command) = cli.command else {
        eprintln!("error: no subcommand provided; use `faber --help` for usage");
        exit_status::exit_usage();
    };
    dispatch(command);
}

/// Reject mixing explicit stdin (`-`) with filesystem paths in either order.
pub(crate) fn validate_source_inputs(input: &[String], command_name: &str) -> Result<(), String> {
    if input.len() > 1 && input.iter().any(|item| item == "-") {
        return Err(format!(
            "`{command_name}` cannot mix `-` (stdin) with file or package paths"
        ));
    }
    Ok(())
}

/// Resolve `-` stdin selection for `format` and `convert`, rejecting mixed paths or modes.
pub(crate) fn resolve_rewrite_stdin(
    paths: Vec<std::path::PathBuf>,
    check: bool,
    stdout: bool,
    write: bool,
    command_name: &str,
) -> Result<(Vec<std::path::PathBuf>, bool), String> {
    let has_stdin = paths
        .iter()
        .any(|path| path.as_path() == std::path::Path::new("-"));
    if !has_stdin {
        return Ok((paths, false));
    }
    if paths.len() > 1 {
        return Err(format!(
            "`{command_name}` cannot mix `-` (stdin) with file or directory paths"
        ));
    }
    if check || stdout || write {
        return Err(format!(
            "`{command_name} -` cannot be combined with `--check`, `--write`, or `--stdout`"
        ));
    }
    Ok((Vec::new(), true))
}

fn reject_mixed_stdin(input: &[String], command_name: &str) {
    if let Err(message) = validate_source_inputs(input, command_name) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
}

/// Dispatch commands whose public spelling is intentionally limited to the developer namespace.
fn dispatch_debug_command(command: crate::cli::DebugCommand) {
    use crate::cli::DebugCommand;

    match command {
        DebugCommand::Lex(args) => {
            reject_mixed_stdin(&args.input, "debug lex");
            cmd_inspect_lex(&args.input);
        }
        DebugCommand::Parse(args) => {
            reject_mixed_stdin(&args.input, "debug parse");
            cmd_inspect_parse(&args.input, args.full);
        }
        DebugCommand::Hir(args) => {
            reject_mixed_stdin(&args.input, "debug hir");
            cmd_inspect_hir(&args.input, args.load);
        }
        DebugCommand::Air(args) => {
            reject_mixed_stdin(&args.input.input, "debug air");
            emit_air::cmd_inspect_air(&args.input.input, args.library.library_home.as_deref());
        }
        #[cfg(feature = "run")]
        DebugCommand::Mir(args) => {
            reject_mixed_stdin(&args.input.input, "debug mir");
            cmd_inspect_mir(&args.input.input, args.library.library_home.as_deref());
        }
        #[cfg(not(feature = "run"))]
        DebugCommand::Mir(_) => exit_runner_feature_unavailable("debug mir"),
        DebugCommand::CliIr(args) => {
            reject_mixed_stdin(&args.input, "debug cli-ir");
            cmd_inspect_cli_ir(&args.input);
        }
        DebugCommand::Abi(args) => abi::cmd_abi(args),
        DebugCommand::DeviceKernels(args) => cmd_device_kernels(&args),
    }
}

/// Inspect lowered device kernels in-tree (or via plugin when built without `device-runtime`).
fn cmd_device_kernels(args: &crate::cli::DeviceKernelsArgs) {
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    {
        faber_cli::device_cli::commands::cmd_debug_device_kernels(args);
        return;
    }
    #[cfg(not(all(feature = "run", feature = "device-runtime")))]
    {
        let _args = args;
        device_plugin::forward_to_device_plugin(None, &device_plugin::raw_cli_args());
    }
}

/// Refuse emit-only document spellings where an artifact target is required.
///
/// MIR and KIR documents are not build or check products.
fn reject_emit_only_target(target: Option<crate::cli::FaberCliTarget>) {
    if target == Some(crate::cli::FaberCliTarget::HirDocument) {
        eprintln!(
            "error: `hir` emits a portable HIR document through `faber emit`; it has no build or check artifact"
        );
        exit_status::exit_usage();
    }
    if target == Some(crate::cli::FaberCliTarget::MirDocument) {
        eprintln!(
            "error: `mir` emits a MIR document through `faber emit`; it has no build or check artifact"
        );
        exit_status::exit_usage();
    }
    if target == Some(crate::cli::FaberCliTarget::AirDocument) {
        eprintln!(
            "error: `air` emits an AIR document through `faber emit`; it has no build or check artifact"
        );
        exit_status::exit_usage();
    }
    if target == Some(crate::cli::FaberCliTarget::LirDocument) {
        eprintln!(
            "error: `lir` emits an LIR document through `faber emit`; it has no build or check artifact"
        );
        exit_status::exit_usage();
    }
    if target == Some(crate::cli::FaberCliTarget::PtxText) {
        eprintln!("error: `ptx-text` is an emit-only target");
        exit_status::exit_usage();
    }
    if target.is_some_and(crate::cli::FaberCliTarget::is_kir) {
        eprintln!(
            "error: `kir` emits a KIR document through `faber emit`; it has no build or check artifact"
        );
        exit_status::exit_usage();
    }
}

/// Refuse an in-memory engine where build/emit requires an artifact to write.
/// `None` and artifact-producing targets return unchanged; `clif-jit` and `runner` print usage
/// guidance and exit. Backend availability is checked separately after route selection.
fn reject_in_memory_engine(target: Option<crate::cli::FaberCliTarget>) {
    let Some(target) = target.filter(|target| target.is_in_memory_engine()) else {
        return;
    };
    match target {
        crate::cli::FaberCliTarget::ClifJit => {
            eprintln!("error: clif-jit runs in memory; use --target clif to build an executable");
        }
        crate::cli::FaberCliTarget::Interpreter => {
            eprintln!(
                "error: interpreter is the in-memory interpreter; build needs a compiled target (see `faber targets`)"
            );
        }
        _ => {}
    }
    exit_status::exit_usage();
}

/// Install library lookup policy before invoking an admitted handler. Individual arms adapt
/// product arguments to typed services and retain their own feature, input-shape, and exit policy.
/// The embedded fallback is not installed here: only command paths that have admitted input and
/// are about to use standalone import lookup may materialize the embedded runtime table.
fn dispatch(command: Command) {
    if let Command::Shell(args) = command {
        shell::cmd_shell_from_raw("faber shell", &args.raw);
        return;
    }
    let (flag, probe) = command.library_home_inputs();
    faber_cli::library::configure_library_home(flag.as_deref(), probe.as_deref());
    match command {
        Command::Build(mut args) => {
            use clap::ValueEnum;
            let ir_cache_mode = Some(package::ir_cache_control::resolve_cache_mode(
                args.no_ir_cache,
            ));
            if !args.routing.no_package
                && args
                    .target
                    .as_deref()
                    .is_none_or(|t| t.eq_ignore_ascii_case("wasm"))
            {
                maybe_dispatch_wasm_browser_product(&args, ir_cache_mode);
            }
            let target = match args.target.as_deref() {
                Some(name) => match crate::cli::FaberCliTarget::from_str(name, true) {
                    Ok(target) => Some(target),
                    Err(_) => emitter_plugin::dispatch_build(&args, ir_cache_mode),
                },
                None => {
                    if !args.routing.no_package {
                        match faber_cli::package::manifest_declared_build_target(
                            std::path::Path::new(&args.input),
                        ) {
                            Err(_)
                                if faber_cli::package::manifest_target_spelling(
                                    std::path::Path::new(&args.input),
                                )
                                .as_deref()
                                .is_some_and(|name| {
                                    emitter_plugin::canonical_external_target(name) == "stablehlo"
                                }) =>
                            {
                                args.target = Some("stablehlo".to_owned());
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::HirRust)) => {
                                args.target = Some("rust".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::MirWasm)) => {
                                args.target = Some("wasm".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::HirC)) => {
                                args.target = Some("c".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::HirTypeScript)) => {
                                args.target = Some("ts".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::HirGo)) => {
                                args.target = Some("go".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::HirSwift)) => {
                                args.target = Some("swift".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            Ok(Some(radix::module::codegen::Target::HirPython)) => {
                                args.target = Some("python".to_owned());
                                args.routing.package = true;
                                emitter_plugin::dispatch_build(&args, ir_cache_mode);
                            }
                            _ => {}
                        }
                    }
                    None
                }
            };
            reject_in_memory_engine(target);
            reject_emit_only_target(target);
            experimental_bfab::reject_builtin_build_flags(&args, target);
            reject_reader_locale_without_package(
                args.source.locale.as_deref(),
                std::slice::from_ref(&args.input),
                args.routing.package,
            );
            #[cfg(all(feature = "mir-metal", feature = "run", feature = "device-runtime"))]
            if target == Some(crate::cli::FaberCliTarget::MirMetal) {
                faber_cli::device_cli::commands::cmd_build_metal_text(&args);
                return;
            }
            #[cfg(all(
                feature = "mir-metal",
                not(all(feature = "run", feature = "device-runtime"))
            ))]
            if target == Some(crate::cli::FaberCliTarget::MirMetal) {
                device_plugin::forward_to_device_plugin(
                    Some("metal"),
                    &device_plugin::raw_cli_args(),
                );
            }
            let target_explicit = target.is_some();
            validate_diagnostic_args(&args.diagnostics);
            let diagnostic_policy = args.diagnostics.diagnostic_policy();
            let out_dir_explicit = args.out_dir.is_some();
            let out_dir = args
                .out_dir
                .unwrap_or_else(|| std::path::PathBuf::from("."));
            let effective_target = target.unwrap_or(crate::cli::FaberCliTarget::MirClif);
            let track_clif_phases = effective_target == crate::cli::FaberCliTarget::MirClif;
            if track_clif_phases {
                phase_counts::begin_from_env("build", "clif");
                phase_counts::set_package_mode(args.routing.package);
                phase_counts::set_ir_cache_enabled(
                    ir_cache_mode == Some(radix::program::ir_cache::CacheControlMode::Enabled),
                );
                if ir_cache_mode == Some(radix::program::ir_cache::CacheControlMode::Bypass) {
                    phase_counts::record_ir_cache_miss("bypassed");
                }
                exit_status::set_before_exit_hook(phase_counts::finish_if_active);
            }
            #[cfg(all(feature = "mir-clif", feature = "hir-fhir"))]
            let clif_l1_plan = if track_clif_phases
                && ir_cache_mode == Some(radix::program::ir_cache::CacheControlMode::Enabled)
            {
                let req = ir_cache_clif::ClifL1BuildRequest {
                    input: &args.input,
                    out_dir: &out_dir,
                    out_dir_explicit,
                    package_flag: args.routing.package,
                    no_package: args.routing.no_package,
                    release: args.release,
                    safe: args.kernel.safe,
                    deterministic: args.kernel.deterministic,
                    format: args.format,
                    linter: args.linter,
                    threads: args.threads,
                    device_mode: args.kernel.device_mode.to_compiler(),
                    diagnostic_policy: &diagnostic_policy,
                    no_diagnostics: args.diagnostics.no_diagnostics,
                    locale: args.source.locale.as_deref(),
                    diagnostics_locale: args.diagnostics.diagnostics_locale.as_deref(),
                    library_home: args.library.library_home.as_deref(),
                    linker: args.linker.as_deref(),
                };
                match ir_cache_clif::try_hit_clif_build_l1(&req) {
                    ir_cache_clif::ClifL1LookupOutcome::Hit {
                        executable_path,
                        rendered_warnings,
                    } => {
                        if let Some(stderr_bytes) = rendered_warnings {
                            use std::io::Write;
                            drop(std::io::stderr().write_all(&stderr_bytes));
                        }
                        phase_counts::set_package_mode(true);
                        phase_counts::record_ir_cache_hit();
                        println!("{}", executable_path.display());
                        let status = phase_counts::finish_if_active(0);
                        if status != 0 {
                            std::process::exit(status);
                        }
                        return;
                    }
                    ir_cache_clif::ClifL1LookupOutcome::Miss { plan, reason } => {
                        phase_counts::record_ir_cache_miss(reason);
                        plan
                    }
                }
            } else {
                None
            };
            package::cmd_build(
                BuildCommand {
                    device_mode: args.kernel.device_mode.to_compiler(),
                    input: args.input,
                    out_dir,
                    out_dir_explicit,
                    package: args.routing.package,
                    release: args.release,
                    threads: args.threads,
                    target: effective_target.to_radix(),
                    target_explicit,
                    diagnostic_policy,
                    locale: args.source.locale,
                    diagnostics_locale: args.diagnostics.diagnostics_locale,
                    diagnostic_mode: diagnostic_mode(args.diagnostics.no_diagnostics),
                    linker: args.linker,
                },
                args.format,
                args.linter,
                args.kernel.safe,
                args.kernel.deterministic,
                args.routing.no_package,
                ir_cache_mode,
            );
            if track_clif_phases {
                #[cfg(feature = "mir-clif")]
                if ir_cache_mode == Some(radix::program::ir_cache::CacheControlMode::Enabled) {
                    #[cfg(feature = "hir-fhir")]
                    if let (Some(plan), Some(summary)) = (
                        clif_l1_plan.as_ref(),
                        package::take_last_clif_build_output_summary(),
                    ) {
                        ir_cache_clif::publish_clif_build_l1(plan, &summary);
                    }
                    match package::take_last_host_mir_cache_hits() {
                        Some(0) => phase_counts::record_ir_cache_miss("host_mir_miss"),
                        Some(hits) => {
                            for _ in 0..hits {
                                phase_counts::record_ir_cache_hit();
                            }
                        }
                        None => phase_counts::record_ir_cache_miss("host_mir_ineligible"),
                    }
                }
                let status = phase_counts::finish_if_active(0);
                if status != 0 {
                    std::process::exit(status);
                }
            }
        }
        Command::Cache(args) => cache::cmd_cache(&args),
        Command::Corpus(args) => cmd_corpus(&args),
        Command::Perf(args) => cmd_perf(&args),
        Command::Skill(args) => skills::run(args),
        Command::Targets(args) => cmd_targets(&args),
        Command::Library(args) => match args.command {
            crate::cli::LibraryCommand::Install(args) => library_links::install(args),
            crate::cli::LibraryCommand::List => library_links::list(),
            crate::cli::LibraryCommand::Update(args) => library_links::update(args),
            crate::cli::LibraryCommand::Remove(args) => library_links::remove(args),
            crate::cli::LibraryCommand::Check(check_args) => cmd_check_library(&check_args),
            crate::cli::LibraryCommand::Verify(verify_args) => cmd_verify_library(verify_args),
        },
        Command::Lift(args) => faber_cli::lift::run(args),
        Command::Doctor(_) => cmd_doctor(),
        Command::Doc(args) => {
            validate_diagnostic_args(&args.diagnostics);
            let diagnostic_mode = args.diagnostics.diagnostic_mode();
            let diagnostic_policy = args.diagnostics.diagnostic_policy();
            cmd_doc(&doc::DocCommand {
                input: args.input,
                json: args.json,
                locale: args.source.locale,
                diagnostic_mode,
                diagnostics_locale: args.diagnostics.diagnostics_locale,
                diagnostic_policy,
            });
        }
        Command::Cost(args) => {
            validate_diagnostic_args(&args.diagnostics);
            reject_reader_locale_without_package(args.source.locale.as_deref(), &args.input, false);
            cmd_cost(&args);
        }
        Command::Check(args) => {
            let ir_cache_mode = Some(package::ir_cache_control::resolve_cache_mode(
                args.no_ir_cache,
            ));
            cmd_check(args, ir_cache_mode);
        }
        Command::Init(args) => cmd_init(args),
        Command::Explain(args) => cmd_explain(args),
        #[cfg(feature = "run")]
        Command::Run(args) => {
            let ir_cache_mode = Some(package::ir_cache_control::resolve_cache_mode(
                args.no_ir_cache,
            ));
            cmd_run(&args, ir_cache_mode);
        }
        #[cfg(not(feature = "run"))]
        Command::Run(_) => exit_runner_feature_unavailable("run"),
        Command::Shell(args) => shell::cmd_shell_from_raw("faber shell", &args.raw),
        Command::Worker(args) => {
            #[cfg(all(feature = "run", feature = "device-runtime"))]
            {
                faber_cli::device_cli::commands::cmd_worker(&args);
                return;
            }
            #[cfg(not(all(feature = "run", feature = "device-runtime")))]
            {
                let _args = args;
                device_plugin::forward_to_device_plugin(
                    Some("cluster"),
                    &device_plugin::raw_cli_args(),
                );
            }
        }
        Command::Controller(args) => {
            #[cfg(all(feature = "run", feature = "device-runtime"))]
            {
                faber_cli::device_cli::commands::cmd_controller(&args);
                return;
            }
            #[cfg(not(all(feature = "run", feature = "device-runtime")))]
            {
                let _args = args;
                device_plugin::forward_to_device_plugin(
                    Some("cluster"),
                    &device_plugin::raw_cli_args(),
                );
            }
        }
        Command::Repl(_) => exit_interpreter_feature_unavailable("repl"),
        #[cfg(feature = "run")]
        Command::Test(args) => {
            let ir_cache_mode = Some(package::ir_cache_control::resolve_cache_mode(
                args.no_ir_cache,
            ));
            cmd_test(&args, ir_cache_mode);
        }
        #[cfg(not(feature = "run"))]
        Command::Test(_) => exit_runner_feature_unavailable("test"),
        Command::Debug(args) => dispatch_debug_command(args.command),
        Command::Ir(args) => ir_export::cmd_ir(&args),
        Command::Emit(args) => {
            if args.asm
                && !matches!(
                    emitter_plugin::canonical_external_target(&args.target),
                    "isa" | "llvm"
                )
            {
                eprintln!("error: `--asm` requires `--target isa` or `--target llvm`");
                exit_status::exit_usage();
            }
            let ir_cache_mode = Some(package::ir_cache_control::resolve_cache_mode(
                args.no_ir_cache,
            ));
            reject_mixed_stdin(&args.input, "emit");
            validate_diagnostic_args(&args.diagnostics);
            let target = match clap::ValueEnum::from_str(&args.target, true) {
                Ok(target) => target,
                // An unknown spelling dispatches to an external emitter after ordinary clap
                // parsing, so emit options are validated once for both routes.
                Err(_) => emitter_plugin::dispatch_emit(&args, ir_cache_mode),
            };
            reject_in_memory_engine(Some(target));
            emit_hir::validate_hir_format_args(&args, target);
            if let Err(refusal) = faber_cli::emitter_protocol::resolve_output_destination(
                args.output.is_some(),
                args.out_dir.is_some(),
            ) {
                let failure = refusal.into_failure();
                failure.report();
                exit_status::exit_with(failure.status);
            }
            if args.out_dir.is_some() {
                eprintln!("error: `--out-dir` is not supported for this target");
                exit_status::exit_usage();
            }
            experimental_bfab::reject_builtin_emit_flags(&args);
            let diagnostic_policy = args.diagnostics.diagnostic_policy();
            if args.emit_library && !args.internal_standalone_air {
                eprintln!("error: `--library` is not supported for this target");
                exit_status::exit_usage();
            }
            if args.internal_standalone_air
                && (target != crate::cli::FaberCliTarget::AirDocument || args.cache)
            {
                eprintln!("error: standalone AIR requires --target air without --cache");
                exit_status::exit_usage();
            }
            if args.internal_mir_arena && target != crate::cli::FaberCliTarget::MirDocument {
                eprintln!("error: internal MIR lowering option requires `--target mir`");
                exit_status::exit_usage();
            }
            if (args.internal_hir_host_float_widen || args.internal_hir_canonical)
                && (target != crate::cli::FaberCliTarget::HirDocument || args.cache)
            {
                eprintln!(
                    "error: internal HIR lowering option requires `--target hir` without `--cache`"
                );
                exit_status::exit_usage();
            }
            if args.internal_hir_host_float_widen && args.internal_hir_canonical {
                eprintln!(
                    "error: `--internal-hir-canonical` cannot be combined with `--internal-hir-host-float-widen`"
                );
                exit_status::exit_usage();
            }
            if args.internal_lir_canonical
                && (target != crate::cli::FaberCliTarget::LirDocument || args.cache)
            {
                eprintln!(
                    "error: internal LIR canonical option requires `--target lir` without `--cache`"
                );
                exit_status::exit_usage();
            }
            if args.cache
                && target != crate::cli::FaberCliTarget::HirDocument
                && target != crate::cli::FaberCliTarget::AirDocument
                && target != crate::cli::FaberCliTarget::LirDocument
            {
                eprintln!(
                    "error: `--cache` is only supported with `emit --target hir`, `emit --target air`, or `emit --target lir`"
                );
                exit_status::exit_usage();
            }
            if target == crate::cli::FaberCliTarget::HirDocument {
                let kernel = package::KernelPolicy {
                    device_mode: args.kernel.device_mode.to_compiler(),
                    safe: args.kernel.safe,
                    deterministic: args.kernel.deterministic,
                    providers: args.kernel.providers.map(crate::cli::Providers::choice),
                };
                emit_hir::cmd_emit_portable_hir(&args, &diagnostic_policy, kernel);
                return;
            }
            if target == crate::cli::FaberCliTarget::AirDocument {
                let kernel = package::KernelPolicy {
                    device_mode: args.kernel.device_mode.to_compiler(),
                    safe: args.kernel.safe,
                    deterministic: args.kernel.deterministic,
                    providers: args.kernel.providers.map(crate::cli::Providers::choice),
                };
                emit_air::cmd_emit_portable_air(&args, &diagnostic_policy, kernel, ir_cache_mode);
                return;
            }
            if target == crate::cli::FaberCliTarget::LirDocument {
                let kernel = package::KernelPolicy {
                    device_mode: args.kernel.device_mode.to_compiler(),
                    safe: args.kernel.safe,
                    deterministic: args.kernel.deterministic,
                    providers: args.kernel.providers.map(crate::cli::Providers::choice),
                };
                emit_lir::cmd_emit_portable_lir(&args, &diagnostic_policy, kernel, ir_cache_mode);
                return;
            }
            if target == crate::cli::FaberCliTarget::MirDocument {
                if args.kir_target.is_some()
                    || args.format
                    || args.linter
                    || args.reflection
                    || args.threads.is_some()
                    || args.routing.package
                    || args.routing.no_package
                    || args.diagnostics.diagnostics_locale.is_some()
                    || args.input.len() != 1
                {
                    eprintln!(
                        "error: `emit --target mir` accepts one source file or stdin and no package-routing, diagnostics-locale, KIR profile, postprocessing, reflection or threads options"
                    );
                    exit_status::exit_usage();
                }
                #[cfg(feature = "run")]
                {
                    configure_embedded_library_fallback_if_needed(true);
                    let (name, source) = read_source(&args.input);
                    let path = args
                        .input
                        .first()
                        .filter(|s| s.as_str() != "-")
                        .map(std::path::Path::new);
                    let kernel = package::KernelPolicy {
                        device_mode: args.kernel.device_mode.to_compiler(),
                        safe: args.kernel.safe,
                        deterministic: args.kernel.deterministic,
                        providers: args.kernel.providers.map(crate::cli::Providers::choice),
                    };
                    let effective_policy = match path {
                        Some(path) => package::resolve_diagnostic_policy(&diagnostic_policy, path)
                            .unwrap_or_else(|diagnostic| {
                                eprintln!(
                                    "{}",
                                    radix::module::diagnostics::render_plain(&diagnostic)
                                );
                                exit_status::exit_for_diagnostic(&diagnostic);
                            }),
                        None => diagnostic_policy.clone(),
                    };
                    let mut config =
                        mir_dump_config(&args.input, args.library.library_home.as_deref())
                            .with_diagnostic_policy(effective_policy);
                    if let Some(locale) = args.source.locale.as_deref() {
                        match package::locale_pack_for_emit_with_diagnostic(
                            &args.input,
                            Some(locale),
                        ) {
                            Ok(Some(pack)) => config = config.with_resolved_locale_pack(pack),
                            Ok(None) => {}
                            Err(diagnostic) => {
                                eprintln!(
                                    "{}",
                                    radix::module::diagnostics::render_plain(&diagnostic)
                                );
                                exit_status::exit_for_diagnostic(&diagnostic);
                            }
                        }
                    }
                    let config = kernel.apply(config, path);
                    match faber_cli::postprocess::emit_mir_document_with_options(
                        &name,
                        &source,
                        config,
                        args.output.as_deref(),
                        args.internal_mir_arena,
                        &mut std::io::stdout().lock(),
                    ) {
                        Ok(()) => {}
                        Err(faber_cli::postprocess::MirDocumentEmitError::Output(error)) => {
                            if error.kind() != std::io::ErrorKind::BrokenPipe {
                                eprintln!("error: failed to write MIR document: {error}");
                                exit_status::exit_cant_create();
                            }
                        }
                        Err(faber_cli::postprocess::MirDocumentEmitError::Source(messages)) => {
                            for message in messages {
                                eprintln!("{message}");
                            }
                            exit_status::exit_data_error();
                        }
                    }
                }
                #[cfg(not(feature = "run"))]
                exit_runner_feature_unavailable("emit --target mir");
                return;
            }
            if target == crate::cli::FaberCliTarget::PtxText {
                if args.kir_target.is_some()
                    || args.format
                    || args.linter
                    || args.reflection
                    || args.threads.is_some()
                {
                    eprintln!(
                        "error: `ptx-text` does not support --kir-target, --format, --linter, --reflection or --threads"
                    );
                    exit_status::exit_usage();
                }
                #[cfg(all(feature = "run", feature = "device-runtime"))]
                {
                    faber_cli::device_cli::commands::cmd_emit_ptx(&args, &diagnostic_policy);
                    return;
                }
                #[cfg(not(all(feature = "run", feature = "device-runtime")))]
                device_plugin::forward_to_device_plugin(
                    Some("cuda"),
                    &device_plugin::raw_cli_args(),
                );
            }
            #[cfg(all(feature = "mir-metal", feature = "run", feature = "device-runtime"))]
            if target == crate::cli::FaberCliTarget::MirMetal {
                faber_cli::device_cli::commands::cmd_emit_metal_text(&args, &diagnostic_policy);
                return;
            }
            #[cfg(all(
                feature = "mir-metal",
                not(all(feature = "run", feature = "device-runtime"))
            ))]
            if target == crate::cli::FaberCliTarget::MirMetal {
                device_plugin::forward_to_device_plugin(
                    Some("metal"),
                    &device_plugin::raw_cli_args(),
                );
            }
            if target.is_kir() {
                let Some(profile) = args.kir_target else {
                    eprintln!("error: `emit --target kir` requires `--kir-target <PROFILE>`");
                    exit_status::exit_usage();
                };
                if args.format || args.linter || args.reflection || args.threads.is_some() {
                    eprintln!(
                        "error: `emit --target kir` writes only the KIR document; `--format`, `--linter`, `--reflection` and `--threads` are unsupported"
                    );
                    exit_status::exit_usage();
                }
                #[cfg(all(feature = "run", feature = "kir"))]
                emit::cmd_emit_kir(
                    EmitCommand {
                        input: args.input,
                        package: args.routing.package,
                        target: target.to_radix(),
                        reflection: false,
                        output: args.output,
                        diagnostic_mode: args.diagnostics.diagnostic_mode(),
                        diagnostics_locale_pack: None,
                        locale: args.source.locale,
                        diagnostics_locale: args.diagnostics.diagnostics_locale,
                        output_mode: radix::module::codegen::OutputMode::Application,
                        module_name: None,
                    },
                    profile.id(),
                    package::KernelPolicy {
                        device_mode: args.kernel.device_mode.to_compiler(),
                        safe: args.kernel.safe,
                        deterministic: args.kernel.deterministic,
                        providers: args.kernel.providers.map(crate::cli::Providers::choice),
                    },
                    args.library.library_home.as_deref(),
                    ir_cache_mode,
                );
                #[cfg(not(all(feature = "run", feature = "kir")))]
                {
                    eprintln!(
                        "error: `emit --target kir --kir-target {}` requires runner and kir features",
                        profile.id()
                    );
                    exit_status::exit_unavailable();
                }
                return;
            }
            if args.kir_target.is_some() {
                eprintln!("error: `--kir-target` is valid only with `--target kir`");
                exit_status::exit_usage();
            }
            let emit_command = EmitCommand {
                input: args.input,
                package: args.routing.package,
                target: target.to_radix(),
                reflection: args.reflection,
                output: args.output,
                diagnostic_mode: args.diagnostics.diagnostic_mode(),
                diagnostics_locale_pack: None,
                locale: args.source.locale,
                diagnostics_locale: args.diagnostics.diagnostics_locale,
                output_mode: radix::module::codegen::OutputMode::Application,
                module_name: None,
            };
            // Availability is not a routing decision: even a known target can be absent from this
            // binary. Refuse it before choosing Faber-source, package, or single-file emission.
            if !package::target_gate::target_compiled_in(emit_command.target) {
                package::target_gate::exit_target_not_in_this_build(emit_command.target);
            }
            // Emitted host targets bake the worker count into the artifact; every other emit
            // target has no worker policy to select, so the flag has nowhere to land.
            if args.threads.is_some() && !package::emitted_host_target(emit_command.target) {
                eprintln!(
                    "error: `emit --threads` is valid only for emitted host targets `python`, `c`, `swift`, `go`, `ts` or `rust`"
                );
                exit_status::exit_usage();
            }
            let kernel = package::KernelPolicy {
                device_mode: args.kernel.device_mode.to_compiler(),
                safe: args.kernel.safe,
                deterministic: args.kernel.deterministic,
                providers: args.kernel.providers.map(crate::cli::Providers::choice),
            };
            if args.routing.no_package {
                if emit_command.input.len() > 1 {
                    eprintln!("error: `emit --no-package` accepts at most one input file");
                    exit_status::exit_usage();
                }
                if let Some(first) = emit_command.input.first()
                    && !first.is_empty()
                    && first != "-"
                {
                    let path = std::path::Path::new(first);
                    if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
                        eprintln!(
                            "error: `emit --no-package` requires a single source file, not a directory or manifest"
                        );
                        exit_status::exit_usage();
                    }
                }
            }
            if emit_command.target == radix::module::codegen::Target::HirFhir {
                reject_single_unit_fhir(emit_command.diagnostic_mode);
            }
            if emit::is_faber_emit(target) {
                if emit_command.package {
                    eprintln!("error: package Faber emit is not supported; use single-file input");
                    exit_status::exit_usage();
                }
                configure_embedded_library_fallback_if_needed(true);
                emit::cmd_emit_faber(
                    emit_command,
                    args.format,
                    args.linter,
                    &diagnostic_policy,
                    kernel,
                    args.routing.no_package,
                );
            } else if !args.routing.no_package
                && package::use_package_compiler_for_emit_from_args(
                    emit_command.target,
                    &emit_command.input,
                    args.routing.package,
                )
            {
                reject_reader_locale_without_package(
                    emit_command.locale.as_deref(),
                    &emit_command.input,
                    emit_command.package,
                );
                package::cmd_emit_package(
                    emit_command,
                    args.threads,
                    args.format,
                    args.linter,
                    &diagnostic_policy,
                    kernel,
                );
            } else {
                reject_reader_locale_without_package(
                    emit_command.locale.as_deref(),
                    &emit_command.input,
                    emit_command.package,
                );
                configure_embedded_library_fallback_if_needed(true);
                emit::cmd_emit_with_locale(
                    emit_command,
                    args.threads,
                    args.format,
                    args.linter,
                    &diagnostic_policy,
                    kernel,
                    args.routing.no_package,
                );
            }
        }
        Command::Convert(args) => {
            validate_diagnostic_args(&args.diagnostics);
            let diagnostic_mode = args.diagnostics.diagnostic_mode();
            let diagnostic_policy = args.diagnostics.diagnostic_policy();
            let (paths, stdin) = match resolve_rewrite_stdin(
                args.paths,
                args.check,
                args.stdout,
                args.write,
                "convert",
            ) {
                Ok(resolved) => resolved,
                Err(message) => {
                    eprintln!("error: {message}");
                    exit_status::exit_usage();
                }
            };
            cmd_convert(&convert::ConvertCommand {
                diagnostic_mode,
                diagnostics_locale: args.diagnostics.diagnostics_locale,
                diagnostic_policy,
                paths,
                library_home: args.library.library_home,
                to: args.to,
                from: args.from,
                check: args.check,
                stdout: args.stdout,
                write: args.write,
                stdin,
            });
        }
        Command::Migrate(args) => {
            migrate::cmd_migrate(&migrate::MigrateCommand {
                paths: args.paths,
                library_home: args.library.library_home,
                list: args.list,
                id: args.id,
                to_edition: args.to_edition,
                check: args.check,
                stdout: args.stdout,
                write: args.write,
            });
        }
        Command::Format(args) => {
            validate_diagnostic_args(&args.diagnostics);
            let diagnostic_mode = args.diagnostics.diagnostic_mode();
            let diagnostic_policy = args.diagnostics.diagnostic_policy();
            let (paths, stdin) = match resolve_rewrite_stdin(
                args.paths,
                args.check,
                args.stdout,
                args.write,
                "format",
            ) {
                Ok(resolved) => resolved,
                Err(message) => {
                    eprintln!("error: {message}");
                    exit_status::exit_usage();
                }
            };
            let style = if args.canonical {
                Some(radix::module::driver::FormatStyle::Canonical)
            } else if args.compact {
                Some(radix::module::driver::FormatStyle::Compact)
            } else if args.common {
                Some(radix::module::driver::FormatStyle::Common)
            } else {
                None
            };
            cmd_format(&format::FormatCommand {
                diagnostic_mode,
                diagnostics_locale: args.diagnostics.diagnostics_locale,
                diagnostic_policy,
                paths,
                library_home: args.library.library_home,
                check: args.check,
                stdout: args.stdout,
                write: args.write,
                stdin,
                width: args.width.and_then(std::num::NonZeroU32::new),
                style,
            });
        }
        Command::Host(args) => cmd_host(args.command),
        Command::Model(args) => cmd_model(args.command),
        Command::Lsp(args) => lsp::cmd_lsp(&args),
        Command::Mcp(args) => mcp::cmd_mcp(&args),
        Command::Agent(args) => agent::cmd_agent(&args),
        Command::Update(args) => cmd_update(&args),
        Command::Uninstall(args) => cmd_uninstall(&args),
        Command::Versions(args) => cmd_versions(&args),
    }
}

/// Route checking to package analysis or the single-source adapter after validating CLI policy.
///
/// Target, lowering, and device advice require path-backed input. AIR advice keeps regular files on
/// the single-source route and refuses forced packages or non-file package shapes. AIR JSON output
/// is passed only to the single-source advisory route; device advice receives its own JSON flag on
/// the package route. Package compilation and optional target refusals remain in
/// `faber_cli::package`; this function neither lowers nor executes a program itself.
/// Parse an optional CLI `--edition` value into a typed [`radix::diagnostics::Edition`].
///
/// Blank or unrecognized spellings return a structured `PKG001` (`package_edition_unsupported`)
/// diagnostic carrying `edition` and `accepted` arguments.
pub(crate) fn resolve_cli_edition(
    raw: Option<&str>,
) -> Result<Option<radix::diagnostics::Edition>, Box<radix::diagnostics::Diagnostic>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    radix::diagnostics::Edition::parse(trimmed)
        .map(Some)
        .ok_or_else(|| {
            let accepted = radix::diagnostics::Edition::accepted_names();
            Box::new(
                radix::diagnostics::Diagnostic::from_id_bridged_with_message(
                    radix::diagnostics::DiagnosticId::PackageEditionUnsupported,
                    format!("--edition '{trimmed}' is not supported; use one of: {accepted}"),
                )
                .with_phase(radix::diagnostics::DiagnosticPhase::Tool)
                .with_arg("edition", trimmed.to_owned())
                .with_arg("accepted", accepted),
            )
        })
}

/// Advise only when package loading confirms the root file is outside the import graph.
fn ignored_root_main(input: &std::path::Path, locale: Option<&str>) -> bool {
    let Ok(spec) = package::discover_package(input) else {
        return false;
    };
    let root_main = spec.package_root.join("main.fab");
    if !spec.manifest_backed
        || spec.explicit_file_input
        || spec.source_root != spec.package_root.join("src")
        || spec.entry != spec.source_root.join("main.fab")
        || !root_main.is_file()
    {
        return false;
    }
    let Ok(target) = package::executed_lane_analysis_target(&package::product_locale_base(), input)
    else {
        return false;
    };
    let Ok((config, _)) = package::config_with_locale(target, input, locale, None) else {
        return false;
    };
    let Ok(resolver) = package::library_resolver_for_package(&config, &spec.package_root) else {
        return false;
    };
    let Ok(files) = radix::program::analyze::load_package_with_config(
        &spec,
        &resolver,
        &config,
        false,
        None,
        &package::faber_analysis_seams(),
    ) else {
        return false;
    };
    let root_identity = root_main.canonicalize().ok();
    !files.iter().any(|file| {
        file.path == root_main
            || root_identity
                .as_ref()
                .is_some_and(|identity| file.path.canonicalize().ok().as_ref() == Some(identity))
    })
}

fn warn_ignored_root_main(input: &std::path::Path, locale: Option<&str>) {
    if ignored_root_main(input, locale) {
        eprintln!("note: ./main.fab is ignored; the package entry is src/main.fab");
    }
}

fn cmd_check(
    args: crate::cli::CheckArgs,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) {
    reject_mixed_stdin(&args.input, "check");
    if let Some(message) = check_locale_without_package_error(
        args.source.locale.as_deref(),
        &args.input,
        args.routing.package,
    ) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
    validate_diagnostic_args(&args.diagnostics);
    let diagnostic_policy = args.diagnostics.diagnostic_policy();
    let cli_edition = match resolve_cli_edition(args.edition.as_deref()) {
        Ok(edition) => edition,
        Err(diagnostic) => {
            faber_cli::postprocess::print_diagnostics(
                std::slice::from_ref(diagnostic.as_ref()),
                diagnostic_mode(args.diagnostics.no_diagnostics),
                None,
            );
            exit_status::exit_usage();
        }
    };
    reject_emit_only_target(args.target);
    if args.verify_hir {
        let kernel = package::KernelPolicy {
            device_mode: args.kernel.device_mode.to_compiler(),
            safe: args.kernel.safe,
            deterministic: args.kernel.deterministic,
            providers: args.kernel.providers.map(crate::cli::Providers::choice),
        };
        emit_hir::cmd_verify_portable_hir(&args, &diagnostic_policy, cli_edition, kernel);
        return;
    }
    let check_target = args.target.map(crate::cli::FaberCliTarget::to_radix);
    if check_target.is_some() {
        // The target-refusal step compiles what a build would compile, so it
        // needs the same input a build needs: a path, not stdin.
        if args.input.is_empty() || args.input[0] == "-" {
            eprintln!("error: `check --target` needs a file or package path, not stdin");
            exit_status::exit_usage();
        }
    }
    let stdin_input = args.input.is_empty() || args.input[0] == "-";
    if args.routing.no_package && args.input.len() > 1 {
        eprintln!("error: `check --no-package` accepts at most one input file");
        exit_status::exit_usage();
    }
    if args.routing.no_package
        && !stdin_input
        && (std::path::Path::new(&args.input[0]).is_dir()
            || std::path::Path::new(&args.input[0])
                .file_name()
                .is_some_and(|name| name == "faber.toml"))
    {
        eprintln!(
            "error: `check --no-package` requires a single source file, not a directory or manifest"
        );
        exit_status::exit_usage();
    }
    let package_shaped = if args.routing.no_package {
        false
    } else {
        args.routing.package
            || package::should_treat_as_package_from_args(&args.input)
            || verify_input_is_package_shaped(&args.input, args.routing.package)
    };
    if args.lower && stdin_input {
        eprintln!("error: `check --lower` needs a file or package path, not stdin");
        exit_status::exit_usage();
    }
    if args.device.is_some() && stdin_input {
        eprintln!("error: `check --device` needs a file or package path, not stdin");
        exit_status::exit_usage();
    }
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    if args.device.is_some() || args.target == Some(crate::cli::FaberCliTarget::MirMetal) {
        faber_cli::device_cli::commands::cmd_check_device(args);
        return;
    }
    #[cfg(not(all(feature = "run", feature = "device-runtime")))]
    {
        if let Some(device) = args.device {
            device_plugin::forward_to_device_plugin(
                device_plugin::backend_name_for(device),
                &device_plugin::raw_cli_args(),
            );
        }
        #[cfg(feature = "mir-metal")]
        if args.target == Some(crate::cli::FaberCliTarget::MirMetal) {
            device_plugin::forward_to_device_plugin(Some("metal"), &device_plugin::raw_cli_args());
        }
    }
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(crate::cli::Providers::choice),
    };
    if args.air {
        // AIR advice is computed from one source, not a linked graph. Keep plain files on that
        // adapter even though ordinary checking can discover them as packages; otherwise advice
        // would be silently omitted by the package route.
        let input_is_plain_file = if args.routing.package {
            false
        } else if package_shaped {
            !args.input.is_empty() && std::path::Path::new(&args.input[0]).is_file()
        } else {
            true
        };
        if !input_is_plain_file {
            let message = check_air::PACKAGE_AIR_MESSAGE;
            eprintln!("{message}");
            exit_status::exit_usage();
        }
        cmd_check_file(
            &CheckCommand {
                device_mode: kernel.device_mode,
                input: args.input,
                package: args.routing.package,
                permissive: args.permissive,
                diagnostic_policy,
                diagnostic_mode: diagnostic_mode(args.diagnostics.no_diagnostics),
                diagnostics_locale_pack: None,
                locale: args.source.locale.clone(),
                diagnostics_locale: args.diagnostics.diagnostics_locale.clone(),
                edition: cli_edition,
            },
            true,
            args.json,
            args.complexity_budget,
            args.kernel_complexity_budget,
            kernel,
            args.routing.no_package,
        );
    } else if package_shaped || args.lower || args.device.is_some() {
        if package_shaped && !args.routing.no_package && args.input.len() == 1 {
            warn_ignored_root_main(
                std::path::Path::new(&args.input[0]),
                args.source.locale.as_deref(),
            );
        }
        let refusal_step: package::CheckTargetRefusalStep = if args.routing.no_package {
            check_target_refusals_no_package
        } else {
            check_target_refusals
        };
        #[cfg(feature = "hir-fhir")]
        let check_cache_mode =
            check_ir_cache::check_cache_mode(ir_cache_mode, package_shaped, &args, stdin_input);
        let check_command = CheckCommand {
            device_mode: kernel.device_mode,
            input: args.input,
            package: args.routing.package,
            permissive: args.permissive,
            diagnostic_policy,
            diagnostic_mode: diagnostic_mode(args.diagnostics.no_diagnostics),
            diagnostics_locale_pack: None,
            locale: args.source.locale,
            diagnostics_locale: args.diagnostics.diagnostics_locale,
            edition: cli_edition,
        };
        #[cfg(feature = "hir-fhir")]
        if let Some(cache_mode) = check_cache_mode
            && check_ir_cache::try_cmd_check_package_cached(
                cache_mode,
                &check_command,
                args.complexity_budget,
                args.kernel_complexity_budget,
                check_target,
                Some(refusal_step),
                kernel,
            )
        {
            return;
        }
        package::cmd_check_package_with_routing(
            &check_command,
            args.complexity_budget,
            args.kernel_complexity_budget,
            args.lower,
            args.device.map(|device| package::DeviceAdviceRequest {
                json: args.json,
                device,
                partitions: args.partitions,
            }),
            check_target,
            Some(refusal_step),
            kernel,
            args.routing.no_package,
        );
    } else {
        let check_command = CheckCommand {
            device_mode: kernel.device_mode,
            input: args.input,
            package: args.routing.package,
            permissive: args.permissive,
            diagnostic_policy,
            diagnostic_mode: diagnostic_mode(args.diagnostics.no_diagnostics),
            diagnostics_locale_pack: None,
            locale: args.source.locale,
            diagnostics_locale: args.diagnostics.diagnostics_locale,
            edition: cli_edition,
        };
        cmd_check_file(
            &check_command,
            false,
            false,
            args.complexity_budget,
            args.kernel_complexity_budget,
            kernel,
            args.routing.no_package,
        );
        if let Some(target) = check_target {
            if stdin_input {
                eprintln!("error: `check --target` needs a file or package path, not stdin");
                exit_status::exit_usage();
            }
            let input_path =
                package::absolutize_path(std::path::Path::new(&check_command.input[0]));
            check_target_refusals_with_routing(
                target,
                &check_command,
                &input_path,
                None,
                kernel,
                args.routing.no_package,
            );
        }
    }
}

/// Compile for `check --target T` to expose target refusals without writing the resulting artifact.
///
/// `command` supplies routing and diagnostic policy; `input_path` is the resolved path for the same
/// input. `locale_pack` is an optional diagnostic pack, not the reader locale. The package
/// check caller invokes this after its analysis and before reporting success.
///
/// Uses emit's package-routing predicate, merged-consumer and MIR-artifact special routes, and
/// single-file package-analysis retry. Build may choose a wider route for C. The caller has already
/// converted the CLI spelling to compiler target identity; no engine is launched here. Unavailable
/// targets and the experimental EVM build route are refused. The single-file compiler explicitly
/// receives the command's warning policy.
///
/// Refusal errors are printed in the requested mode and exit through compilation failure
/// classification; non-error diagnostics already reported by the preceding check step are not
/// printed again. Success establishes acceptance on this compile route only, not that subsequent
/// artifact writing, host linking, or execution will succeed. Analysis may perform dependency I/O;
/// only the produced compiler artifact is discarded by this adapter.
pub(crate) fn check_target_refusals(
    target: radix::module::codegen::Target,
    command: &CheckCommand,
    input_path: &std::path::Path,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    kernel: package::KernelPolicy,
) {
    check_target_refusals_with_routing(target, command, input_path, locale_pack, kernel, false);
}

fn check_target_refusals_no_package(
    target: radix::module::codegen::Target,
    command: &CheckCommand,
    input_path: &std::path::Path,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    kernel: package::KernelPolicy,
) {
    check_target_refusals_with_routing(target, command, input_path, locale_pack, kernel, true);
}

fn check_target_refusals_with_routing(
    target: radix::module::codegen::Target,
    command: &CheckCommand,
    input_path: &std::path::Path,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    kernel: package::KernelPolicy,
    no_package: bool,
) {
    use radix::module::codegen::OutputMode;
    // A target this build lacks is refused before any routing, from the same
    // single decision point `faber build` refuses it at (target_gate), so the
    // backend-gated routes below only ever run their feature-on path.
    if !package::target_gate::target_compiled_in(target) {
        package::target_gate::exit_target_not_in_this_build(target);
    }
    // Package analysis uses its own resolver; the subsequent standalone target probe
    // resolves imports through the module driver and needs the same embedded fallback.
    configure_embedded_library_fallback_if_needed(true);
    let result = if !no_package
        && package::use_package_compiler_from_args(target, &command.input, command.package)
    {
        // Package lane. metal takes its merged-consumer compile (the
        // package planner has no artifact plan for it); everything else the
        // plan-driven package compiler owns, including the package-MIR `clif`
        // object emitter. The route question goes through the target
        // capability tables, never a private variant name.
        if target.compiles_package_through_merged_consumer() {
            let (config, _) = match package::config_with_locale(
                target,
                input_path,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            ) {
                Ok(selection) => selection,
                Err(diag) => {
                    package::fail_with_diagnostic(&package::attach_path_diagnostic_context(diag))
                }
            };
            let config = kernel.apply(config, Some(input_path));
            if let Err(diagnostics) = package::compile_package_metal_text(&config, input_path) {
                package::report_diagnostics_and_exit_mode(
                    &diagnostics,
                    locale_pack,
                    "metal package check failed",
                    command.diagnostic_mode,
                );
            }
            return;
        }
        // The artifact-family routes compile through their own prepare (the
        // stage `faber build -t scena` runs
        // before writing an image), not the plan-driven package compiler,
        // which has no artifact plan for them. The route comes from the
        // target capability tables, never a private variant name.
        #[cfg(feature = "run")]
        if let Some(route) = target.package_mir_artifact_route() {
            let config = match package::config_with_locale(
                target,
                input_path,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            ) {
                Ok((config, _)) => kernel.apply(config, Some(input_path)),
                Err(diag) => {
                    package::fail_with_diagnostic(&package::attach_path_diagnostic_context(diag))
                }
            };
            let route_check = match route {
                radix::module::codegen::PackageMirArtifactRoute::Scena => {
                    radix::program::mir::check_package_scena_route
                }
            };
            if let Err(diagnostics) =
                route_check(&config, input_path, &package::mir::faber_mir_seams())
            {
                let name = target.as_str();
                package::report_diagnostics_and_exit_mode(
                    &diagnostics,
                    locale_pack,
                    &format!("{name} package check failed"),
                    command.diagnostic_mode,
                );
            }
            return;
        }
        package::compile_package_input(
            &command.input,
            command.package,
            target,
            command.locale.as_deref(),
            command.diagnostics_locale.as_deref(),
            None,
            &command.diagnostic_policy,
            kernel,
        )
        .0
    } else {
        // Single-file lane, the route `faber emit -t T <file>` takes —
        // including its package-analysis retry, so a lone file whose
        // `comptime` reaches an import does not over-refuse where emit
        // re-emits through the linked import closure.
        let resolved = if no_package {
            package::no_package_config_with_locale(
                target,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            )
        } else {
            package::config_with_locale(
                target,
                input_path,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            )
        };
        let (config, code_pack) = match resolved {
            Ok((config, pack)) => {
                let effective_policy = if no_package {
                    command.diagnostic_policy.clone()
                } else {
                    match package::resolve_diagnostic_policy(&command.diagnostic_policy, input_path)
                    {
                        Ok(policy) => policy,
                        Err(diag) => package::fail_with_diagnostic(
                            &package::attach_path_diagnostic_context(diag),
                        ),
                    }
                };
                (
                    kernel.apply(
                        config
                            .with_target_explicit(true)
                            .with_diagnostic_policy(effective_policy),
                        (!no_package).then_some(input_path),
                    ),
                    pack,
                )
            }
            Err(diag) => {
                package::fail_with_diagnostic(&package::attach_path_diagnostic_context(diag))
            }
        };
        let result = if no_package {
            let source = match std::fs::read_to_string(input_path) {
                Ok(source) => source,
                Err(error) => {
                    let diag = radix::module::diagnostics::Diagnostic::io_error(input_path, &error)
                        .with_bridged_id(
                            radix::module::diagnostics::DiagnosticId::SourceReadFailed,
                        );
                    package::fail_with_diagnostic(&diag);
                }
            };
            radix::module::Compiler::new(config)
                .compile_str(&input_path.display().to_string(), &source)
        } else {
            radix::module::Compiler::new(config).compile(input_path)
        };
        if no_package {
            result
        } else {
            // The retry rebuilds its own config from this shape, exactly as emit
            // hands its command over — as the emit-command view the retry reads,
            // not a full emit command.
            emit::retry_single_file_via_package_analysis(
                emit::PackageAnalysisRetry {
                    input: &command.input,
                    target,
                    output_mode: OutputMode::Application,
                    module_name: None,
                    host_worker_count: None,
                },
                code_pack.as_ref(),
                result,
            )
        }
    };

    if result
        .diagnostics
        .iter()
        .any(radix::module::diagnostics::Diagnostic::is_error)
    {
        faber_cli::postprocess::print_diagnostics(
            &result.diagnostics,
            command.diagnostic_mode,
            locale_pack,
        );
        package::fail_compilation(&result.diagnostics);
    }
}

/// Resolve a `verify-library` CLI input (directory or `faber.toml` path) to an absolute root.
/// Absolutizing before stripping `faber.toml` keeps `.` and `./faber.toml` from normalizing to an
/// empty package-discovery input.
fn resolve_verify_library_root(input: &std::path::Path) -> std::path::PathBuf {
    let input = package::absolutize_path(input);
    if input.file_name().is_some_and(|name| name == "faber.toml") {
        input.parent().map_or_else(
            || std::path::PathBuf::from("."),
            std::path::Path::to_path_buf,
        )
    } else {
        input
    }
}

/// Verify library declarations/bindings for a target, accepting a root or manifest path.
/// Prints declaration/binding counts on success; reports diagnostics and exits on failure. This
/// delegates contract verification, not execution of library implementations.
fn cmd_verify_library(args: crate::cli::VerifyLibraryArgs) {
    validate_diagnostic_args(&args.diagnostics);
    let diagnostic_policy = args.diagnostics.diagnostic_policy();
    let root = resolve_verify_library_root(&args.input);
    let mode = args.diagnostics.diagnostic_mode();
    let diagnostics_locale_pack = match args.diagnostics.diagnostics_locale.as_deref() {
        Some(locale) => match package::load_locale_pack_for_input(&root, Some(locale)) {
            Ok(pack) => pack,
            Err(diagnostic) => {
                let diagnostic = *diagnostic;
                faber_cli::postprocess::print_diagnostics(
                    std::slice::from_ref(&diagnostic),
                    mode,
                    None,
                );
                exit_status::exit_for_diagnostic(&diagnostic);
            }
        },
        None => None,
    };
    match package::verify_library_bindings_with_diagnostic_policy(
        &root,
        &args.target,
        &diagnostic_policy,
    ) {
        Ok(report) => {
            if !report.diagnostics.is_empty() {
                faber_cli::postprocess::print_diagnostics(
                    &report.diagnostics,
                    mode,
                    diagnostics_locale_pack.as_ref(),
                );
            }
            println!(
                "ok: verified {} declarations and {} bindings for target {}",
                report.declarations, report.bindings, args.target
            );
        }
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(
                &diagnostics,
                mode,
                diagnostics_locale_pack.as_ref(),
            );
            exit_status::exit_for_diagnostics(&diagnostics);
        }
    }
}

/// Reject a reader-locale override without a supported package or `.fab` input shape.
/// No override means no restriction here; reader-pack loading happens in the selected handler.
fn reject_reader_locale_without_package(
    locale: Option<&str>,
    input: &[String],
    force_package: bool,
) {
    if let Some(message) = locale_without_package_error(locale, input, force_package) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
}

/// Print the service's inspection text to stdout and error strings to stderr in order.
/// Partial text is retained even on failure; `success == false` then exits with `DATA_ERROR`.
fn print_inspection(result: &radix::services::SourceInspection) {
    if !result.text.is_empty() {
        print!("{}", result.text);
    }
    for error in &result.errors {
        eprintln!("{error}");
    }
    if !result.success {
        exit_status::exit_data_error();
    }
}

/// Refuse a source whose only Faber section is a test.
///
/// A test-only file has no program to check, build, or run; say so by name instead
/// of silently succeeding over an empty program. Formatting is exempt: the
/// formatter preserves a file's sections as written.
fn refuse_test_only_source(name: &str, source: &str) {
    if radix::module::driver::split_frontmatter(source).is_ok_and(|split| split.is_test_only()) {
        // A structured refusal: the `PKG001:test_only_source` identity is the
        // oracle corpus reject cases and `faber explain` read.
        let diagnostic = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
            radix::module::diagnostics::DiagnosticId::TestOnlySource,
            format!(
                "{name}: this file holds only a `+++ faber test` section; there is no program to check, build, or run"
            ),
        )
        .with_file(name.to_owned())
        .with_arg("remediation", "use_faber_test")
        .with_help("run its tests with `faber test`");
        faber_cli::postprocess::print_diagnostics(
            std::slice::from_ref(&diagnostic),
            radix::services::DiagnosticMode::Diagnostics,
            None,
        );
        exit_status::exit_for_diagnostic(&diagnostic);
    }
}

/// Print token inspection JSON under the shared single-file reader policy, without parsing.
/// Input and service failures follow `read_source` and `print_inspection` respectively.
fn cmd_inspect_lex(input: &[String]) {
    let (name, source) = read_source(input);
    print_inspection(&radix::services::lex_inspection_for_source_with_config(
        &name,
        &source,
        &single_file_locale_config(input),
    ));
}

/// Print parsed syntax inspection JSON; no semantic typechecking or execution is requested.
/// Reader selection and failure handling match token inspection.
fn cmd_inspect_parse(input: &[String], full: bool) {
    let (name, source) = read_source(input);
    let inspect = if full {
        radix::services::full_parse_inspection_for_source_with_config
    } else {
        radix::services::parse_inspection_for_source_with_config
    };
    print_inspection(&inspect(&name, &source, &single_file_locale_config(input)));
}

fn reject_single_unit_fhir(mode: radix::services::DiagnosticMode) -> ! {
    let diagnostic = radix::services::single_unit_fhir_retired();
    faber_cli::postprocess::print_diagnostics(std::slice::from_ref(&diagnostic), mode, None);
    exit_status::exit_for_diagnostic(&diagnostic);
}

/// Debug authored HIR, or inspect an analyzed unit loaded from an IR-only `.fab` document.
fn cmd_inspect_hir(input: &[String], load: Option<std::path::PathBuf>) {
    if let Some(path) = load {
        cmd_inspect_hir_load_document(&path);
        return;
    }
    emit_hir::cmd_debug_portable_hir(input);
}

#[cfg(feature = "hir-fhir")]
fn cmd_inspect_hir_load_document(path: &std::path::Path) {
    let document = match std::fs::read_to_string(path) {
        Ok(document) => document,
        Err(error) => {
            eprintln!("Error: cannot read '{}': {error}", path.display());
            if error.kind() == std::io::ErrorKind::InvalidData {
                exit_status::exit_data_error();
            }
            exit_status::exit_no_input();
        }
    };
    let name = path.display().to_string();
    let config = single_file_locale_config(&[]);
    match radix::module::driver::load_portable_hir_document(&config, &name, &document) {
        Ok(unit) => {
            let source_file = radix::module::driver::SourceFile::inline(
                path.display().to_string(),
                String::new(),
            )
            .unwrap_or_else(|error| {
                eprintln!("Error: {error}");
                exit_status::exit_software();
            });
            print!(
                "{}",
                radix::services::hir_inspection_json(
                    &source_file,
                    &unit.hir,
                    Some(&unit.presentation),
                    &unit.interner,
                    &[],
                )
            );
        }
        Err(diagnostics) => {
            for diagnostic in &diagnostics {
                eprintln!(
                    "Error: {}: {}",
                    radix::diagnostics::render_plain(diagnostic),
                    diagnostic.message
                );
            }
            exit_status::exit_data_error();
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_inspect_hir_load_document(path: &std::path::Path) {
    eprintln!(
        "Error: cannot load '{}' because this faber build excludes portable HIR documents; rebuild with feature `hir-fhir`",
        path.display()
    );
    exit_status::exit_unavailable();
}

/// Analyze source and print a canonical MIR section without executing it.
/// Preparation/lowering errors are printed as service messages and exit with `DATA_ERROR`.
#[cfg(feature = "run")]
fn cmd_inspect_mir(input: &[String], library_home: Option<&std::path::Path>) {
    configure_embedded_library_fallback_if_needed(true);
    let (name, source) = read_source(input);
    match radix::services::mir_output_for_source_with_config(
        &name,
        &source,
        mir_dump_config(input, library_home),
    ) {
        Ok(output) => print!("{output}"),
        Err(messages) => {
            for message in messages {
                eprintln!("{message}");
            }
            exit_status::exit_data_error();
        }
    }
}

/// Reuse `single_file_locale_config` for MIR inspection rather than the compiler's bare default.
/// The owning manifest supplies a fallback reader; source frontmatter can still override it.
/// Configuration failures are diagnosed and terminate the process in the shared helper.
#[cfg(feature = "run")]
fn mir_dump_config(
    input: &[String],
    library_home: Option<&std::path::Path>,
) -> radix::module::Config {
    let config = single_file_locale_config(input);
    match library_home {
        Some(home) => config.with_library_home(package::absolutize_path(home)),
        None => config,
    }
}

/// Print normalized CLI-annotation IR JSON using the inspection service, without running the CLI.
/// Reader selection and process failure policy match the other source inspection adapters.
fn cmd_inspect_cli_ir(input: &[String]) {
    let (name, source) = read_source(input);
    print_inspection(&radix::services::cli_ir_inspection_for_source_with_config(
        &name,
        &source,
        &single_file_locale_config(input),
    ));
}

/// Reader-locale config for the single-file read lanes (`check`, `lex`,
/// `parse`, `hir`, `cli-ir`, `verify`): the owning manifest's locale, else
/// the product default `en`, plus the embedded reader packs as the
/// frontmatter-locale loader — a file's own `+++ locale = "…" +++` still
/// wins during analysis, and an installed binary resolves it with no
/// workspace `locale/` tree beside it.
///
/// Empty input and `-` use only product defaults. File input resolves package context from an
/// absolute path but does not make the chosen pack an explicit override of frontmatter. Discovery
/// or pack failures are rendered with path context and exit with their diagnostic class.
pub(crate) fn single_file_locale_config(input: &[String]) -> radix::module::Config {
    single_file_locale_config_and_pack(input, None, None).0
}

pub(crate) fn single_file_locale_config_and_pack(
    input: &[String],
    cli_locale: Option<&str>,
    cli_diagnostics_locale: Option<&str>,
) -> (
    radix::module::Config,
    Option<radix::module::locale::LocalePack>,
) {
    let target = package::product_locale_base().target;
    let result = if input.is_empty() || input[0] == "-" {
        package::no_package_config_with_locale(target, cli_locale, cli_diagnostics_locale)
    } else {
        let path = package::absolutize_path(std::path::Path::new(&input[0]));
        package::config_with_locale(target, &path, cli_locale, cli_diagnostics_locale)
    };
    match result {
        Ok(pair) => pair,
        Err(diagnostic) => {
            let diagnostic = package::attach_path_diagnostic_context(diagnostic);
            eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
            exit_status::exit_for_diagnostic(&diagnostic);
        }
    }
}

/// Check one UTF-8 source and apply warning denial before deciding success.
///
/// Reader selection uses the requested locale (explicitly overriding frontmatter) or the file's
/// normal locale defaults. Diagnostic rendering independently uses `command.diagnostics_locale`.
/// Warning denial is applied to service diagnostics before the final success test; AIR advice is a
/// separate analysis invocation.
///
/// `air` requests a separate advisory report if its analysis produces rows; `json` selects its
/// line-delimited representation and has no effect without `air`. Advice does not change semantic
/// success. Diagnostics go to stderr, advice to stdout, and `ok` goes to stderr only when both the
/// service success flag and post-policy diagnostics allow it. Errors exit with `DATA_ERROR`;
/// advisory-output write errors use `CANT_CREATE`.
///
/// `complexity_budget` and `kernel_complexity_budget` override the baked advisory defaults for
/// this single source; each applies only to its own layer.
fn cmd_check_file(
    command: &CheckCommand,
    air: bool,
    json: bool,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
    kernel: package::KernelPolicy,
    no_package: bool,
) {
    if command.package {
        // This adapter cannot load a package graph. Refuse an explicit package request instead of
        // checking just its first file and presenting that as package-wide success.
        eprintln!("{PACKAGE_CHECK_MESSAGE}");
        exit_status::exit_usage();
    }
    let (name, source) = read_source(&command.input);
    configure_embedded_library_fallback_if_needed(true);
    let (locale_config, diagnostics_locale_pack, input_path) =
        if no_package || command.input.is_empty() || command.input[0] == "-" {
            match package::no_package_config_with_locale(
                package::product_locale_base().target,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            ) {
                Ok((config, diag_pack)) => (config, diag_pack, None),
                Err(diagnostic) => {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }
            }
        } else {
            let path = package::absolutize_path(std::path::Path::new(&command.input[0]));
            match package::config_with_locale(
                package::product_locale_base().target,
                &path,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            ) {
                Ok((config, pack)) => (config, pack, Some(path)),
                Err(diagnostic) => {
                    let diagnostic = package::attach_path_diagnostic_context(diagnostic);
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }
            }
        };
    let locale_config = kernel.apply(locale_config, input_path.as_deref());
    let locale_config = match command.edition {
        Some(edition) => locale_config.with_explicit_edition(edition),
        None => locale_config,
    }
    .with_diagnostic_policy(command.diagnostic_policy.clone());
    // This single-source route reads no package `[check]` key, so each CLI override only has to
    // beat the baked default; the ordinary and kernel budgets never borrow each other's layer.
    let locale_config = match complexity_budget {
        Some(budget) => locale_config.with_complexity_budget(budget),
        None => locale_config,
    };
    let locale_config = match kernel_complexity_budget {
        Some(budget) => locale_config.with_kernel_complexity_budget(budget),
        None => locale_config,
    };
    let result = radix::services::check_diagnostics_for_source_with_config(
        &name,
        &source,
        command.permissive,
        None,
        None,
        &locale_config,
    );
    faber_cli::postprocess::print_diagnostics(
        &result.diagnostics,
        command.diagnostic_mode,
        diagnostics_locale_pack.as_ref(),
    );
    if air && let Some(rows) = check_air::advisory_rows(&name, &source, command.device_mode) {
        let mut out = std::io::stdout().lock();
        if json {
            if let Err(err) = air_json::render_json_rows(&mut out, &rows) {
                eprint_write_error(std::path::Path::new("<stdout>"), &err);
            }
        } else if let Err(err) = check_air::render_report(&mut out, &rows) {
            eprint_write_error(std::path::Path::new("<stdout>"), &err);
        }
    }
    // A successful service flag predates warning denial. Recheck the now-promoted diagnostics so
    // a denied warning cannot reach the success message.
    let success = result.success
        && !result
            .diagnostics
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error);
    if success {
        eprintln!("ok: {name}");
    } else {
        exit_status::exit_data_error();
    }
}

/// Emit an embedded corpus entry (single file or package directory) to stdout
/// using the standard `faber emit` target-gate and compilation pipeline.
pub(super) fn emit_corpus_target(
    target: crate::cli::FaberCliTarget,
    input_path: &std::path::Path,
    locale: Option<String>,
) {
    reject_in_memory_engine(Some(target));
    if target == crate::cli::FaberCliTarget::HirDocument {
        eprintln!(
            "error: `faber corpus emit` does not emit portable HIR documents; use `faber emit --target hir` with a source file"
        );
        exit_status::exit_usage();
    }
    if target == crate::cli::FaberCliTarget::MirDocument {
        eprintln!(
            "error: `faber corpus emit` does not emit MIR documents; use `faber emit --target mir` with a source file"
        );
        exit_status::exit_usage();
    }
    if target == crate::cli::FaberCliTarget::LirDocument {
        eprintln!(
            "error: `faber corpus emit` does not emit LIR documents; use `faber emit --target lir` with a source file"
        );
        exit_status::exit_usage();
    }
    let radix_target = target.to_radix();
    if !package::target_gate::target_compiled_in(radix_target) {
        package::target_gate::exit_target_not_in_this_build(radix_target);
    }
    let diagnostic_policy = radix::module::driver::DiagnosticPolicy::default();
    let kernel = package::KernelPolicy {
        device_mode: radix::module::driver::DeviceMode::default(),
        safe: false,
        deterministic: false,
        providers: None,
    };
    let emit_command = EmitCommand {
        input: vec![input_path.display().to_string()],
        package: input_path.is_dir(),
        target: radix_target,
        reflection: false,
        output: None,
        diagnostic_mode: radix::services::DiagnosticMode::Normal,
        diagnostics_locale_pack: None,
        locale,
        diagnostics_locale: None,
        output_mode: radix::module::codegen::OutputMode::Application,
        module_name: None,
    };
    if radix_target == radix::module::codegen::Target::HirFhir {
        reject_single_unit_fhir(emit_command.diagnostic_mode);
    }
    if emit::is_faber_emit(target) {
        configure_embedded_library_fallback_if_needed(true);
        emit::cmd_emit_faber(
            emit_command,
            false,
            false,
            &diagnostic_policy,
            kernel,
            false,
        );
    } else if package::use_package_compiler_for_emit_from_args(
        emit_command.target,
        &emit_command.input,
        emit_command.package,
    ) {
        package::cmd_emit_package(emit_command, None, false, false, &diagnostic_policy, kernel);
    } else {
        configure_embedded_library_fallback_if_needed(true);
        emit::cmd_emit_with_locale(
            emit_command,
            None,
            false,
            false,
            &diagnostic_policy,
            kernel,
            false,
        );
    }
}

/// Dispatch `[product] kind = "browser-app"` with `emit = "wasm"` via `faber-emit-wasm`.
///
/// Returns cleanly when the input has no `[product]` or requests TypeScript; otherwise runs
/// the staged Wasm browser-app build and terminates with the build's exit status.
fn maybe_dispatch_wasm_browser_product(
    args: &crate::cli::BuildArgs,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) {
    let product_info =
        match faber_cli::package::manifest_product_for_input(std::path::Path::new(&args.input)) {
            Ok(Some(info)) => info,
            Ok(None) => return,
            Err(diag) => faber_cli::package::fail_with_diagnostic(&diag),
        };
    let (package_root, entry_path, product) = product_info;
    if product.emit != faber_cli::package::ManifestProductEmit::Wasm {
        return;
    }
    let library_home = args.library.library_home.as_deref();
    let result = faber_cli::package::build_wasm_browser_product(
        &package_root,
        &entry_path,
        &product,
        |entry, out_wasm| {
            let entry_str = entry.display().to_string();
            emitter_plugin::emit(
                "wasm",
                &entry_str,
                None,
                Some(out_wasm),
                library_home,
                false,
                false,
                ir_cache_mode,
            )
            .map_err(|failure| {
                Box::new(
                    faber_cli::package_diagnostic_error(failure.to_string())
                        .with_file(entry_str)
                        .with_arg("issue", "product_wasm_emit_failed"),
                )
            })
        },
    );
    match result {
        Ok(build) => {
            println!("{}", build.wasm_module.display());
            std::process::exit(0);
        }
        Err(diag) => faber_cli::package::fail_with_diagnostic(&diag),
    }
}
