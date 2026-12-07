//! Package emission routing over the shared analysis graph.
//!
//! Source entry points take `Config`, a resolved package input, and product
//! callbacks. The ordinary route prepares reader configuration, discovers the
//! package, constructs its library resolver, analyzes the graph, and checks
//! contract execution targets before dispatch. `analyze` owns coherent HIR and
//! companion arenas: each node's IDs remain local to that analysis. Rust assembly
//! lives in `rust_target`, Wasm in `wasm`; Go, TypeScript, and Python assembly
//! enter through callbacks over the same borrowed graph, not fresh analysis.
//!
//! [`crate::artifact_plan::plan_package`] support, backend feature availability,
//! and an implemented assembly route are separate gates. This dispatcher does not
//! fall back to compiling only the entry file. `compile_package_clif` is a separate
//! merged, validated MIR route through `mir`, not an arm of ordinary source assembly.
//!
//! Ordinary compile wrappers apply warning policy after assembly and clear the
//! primary output on any error; they do not clear collected sibling files.
//! Consumers must withhold the entire artifact set when the primary result fails.
//! Results carry files explicitly, without shared output state. Analysis can read
//! source/library files and evaluate compile-time initializers. The separate
//! native route can allocate a JIT image but does not call it.
//! Output publication, external toolchains, and entry execution belong to product
//! consumers. Neither callback failures nor filesystem writes are rolled back.

use std::path::Path;

use radix_module::CompileResult;
use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;

use crate::analyze::{
    AnalysisSeams, AnalyzedProgram, analyze_package_spec, effective_package_config,
    package_root_for_input,
};
use crate::artifact_plan::{ArtifactPlan, plan_package};
use crate::discovery::discover_package;
use crate::frontmatter::RustTestSelection;
use crate::library::LibraryResolver;
use crate::test_source_filter::TestSourceFilter;

/// Primary backend output and optional target-specific sibling source files.
///
/// Collections belong to this invocation, not thread-local or global storage.
/// Consumers must check the primary result's success before writing siblings:
/// warning promotion can remove the primary output without clearing these files.
/// Empty collections mean no sibling files were returned, not proof of success.
pub struct PackageCompileResult {
    /// Primary output and diagnostics; `output = None` means nothing may be emitted.
    pub compile_result: CompileResult,
    /// Go sibling files `(file name, source)` returned by the Go callback.
    /// Normally non-entry units; empty on other routes and on `compile_failure`.
    #[cfg(feature = "hir-go")]
    pub go_modules: Vec<(String, String)>,
    /// Python companion `(relative output path, file body)` pairs, excluding
    /// the entry and including any shared runtime source supplied by assembly.
    /// Paths are relative to the consumer's generated package root. Empty on
    /// non-Python routes; a nonempty set is not permission to emit after failure.
    pub python_modules: Vec<(String, String)>,
}

/// Target-neutral result of assembling an entry and its companion source files.
///
/// The Python callback returns this envelope; dispatch moves its files unchanged
/// into [`PackageCompileResult::python_modules`]. The single-stream Python route
/// refuses a nonempty collection because separate module namespaces cannot be
/// preserved by concatenating source. Constructing this value validates neither
/// paths nor consistency between diagnostics and output; the assembler owns that.
pub struct PackageModuleEmission {
    /// Entry output and diagnostics. Assemblers must return no output on refusal;
    /// the outer compile wrapper additionally enforces warning/error policy.
    pub compile_result: CompileResult,
    /// Companion `(relative output path, file body)` pairs in assembler order,
    /// excluding the entry. Paths use the consumer's generated package root.
    /// Empty means no companions, not success. Dispatch does not sanitize paths
    /// or check collisions before returning them.
    pub modules: Vec<(String, String)>,
}

/// Product callback for assembling an already analyzed Go package.
///
/// Receives the coherent graph after contract, feature, and plan gates; `Path`
/// is the original input for diagnostic attribution. Return the entry output,
/// diagnostics, and separate Go sources in [`PackageCompileResult`], with no
/// primary output on refusal. The single-stream wrapper may merge these sources;
/// multi-file consumers retain them. The callback owns any I/O and panics.
#[cfg(feature = "hir-go")]
pub type GoPackageEmit = fn(
    &AnalyzedProgram,
    &Path,
    Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult;

/// Product callback for assembling an already analyzed TypeScript package.
///
/// Called after feature/plan gates with the graph and original diagnostic input.
/// Assembly must fit in one `CompileResult`: this seam carries no sibling files.
/// Report refusals as diagnostics without output. The callback owns any I/O and
/// panics. Outer wrappers enforce final warning policy after the callback returns.
#[cfg(feature = "hir-ts")]
pub type TsPackageEmit =
    fn(&AnalyzedProgram, &Path, Option<radix_codegen_shared::HostWorkerCount>) -> CompileResult;

/// Product callback for assembling an already analyzed Swift package.
///
/// Called after feature/plan gates with the graph and original diagnostic input.
/// Assembly folds every local unit into one source, so this seam carries no sibling
/// files. Report refusals as diagnostics without output. The callback owns any I/O
/// and panics. Outer wrappers enforce final warning policy after it returns.
#[cfg(feature = "hir-swift")]
pub type SwiftPackageEmit =
    fn(&AnalyzedProgram, &Path, Option<radix_codegen_shared::HostWorkerCount>) -> CompileResult;

/// Product callback for assembling an analyzed package as separate Python modules.
///
/// Receives the coherent graph after contract, feature, and plan gates and the
/// original input path for diagnostics. Return the entry and companion files in
/// [`PackageModuleEmission`], with no output on refusal. Dispatch preserves module
/// boundaries rather than merging Python source. The callback owns any I/O and
/// panics; it must reject unsafe output paths and filename collisions itself.
#[cfg(feature = "hir-python")]
pub type PythonPackageEmit = fn(
    &AnalyzedProgram,
    &Path,
    Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageModuleEmission;

/// Product-supplied analysis policy and feature-enabled package assemblers.
///
/// All enabled callback fields are required, even if the selected target will
/// not call them. Analysis callbacks supply locale, manifest, and library policy;
/// emission callbacks consume that analysis rather than rediscovering the graph.
/// The bundle defines no caching or process-global state of its own.
#[derive(Clone, Copy)]
pub struct EmissionSeams {
    /// Locale loading, manifest validation, and library-resolver construction.
    pub analysis: AnalysisSeams,
    /// Package MIR callbacks required for linked Wasm emission. Dispatch uses
    /// `analysis` above for analysis policy even if this bundle differs.
    #[cfg(feature = "mir-wasm")]
    pub mir: Option<crate::mir::MirSeams>,
    /// Product Go assembler, called only for the Go route.
    #[cfg(feature = "hir-go")]
    pub emit_go: GoPackageEmit,
    /// Product TypeScript assembler, called only for the TypeScript route.
    #[cfg(feature = "hir-ts")]
    pub emit_ts: TsPackageEmit,
    /// Product Swift assembler, called only for the Swift route.
    #[cfg(feature = "hir-swift")]
    pub emit_swift: SwiftPackageEmit,
    /// Product Python assembler, returning the entry and its companion module set.
    #[cfg(feature = "hir-python")]
    pub emit_python: PythonPackageEmit,
}

impl EmissionSeams {
    /// Build a bundle with the required analysis callbacks and no product assemblers.
    ///
    /// A feature-enabled assembler starts as a refusal. This keeps the bundle
    /// constructible when Cargo unifies a consumer's backend features into this
    /// crate while the product consumer itself does not implement that backend.
    /// Set `mir` when using the public Wasm package compilation route.
    #[must_use]
    pub fn with_analysis(analysis: AnalysisSeams) -> Self {
        Self {
            analysis,
            #[cfg(feature = "mir-wasm")]
            mir: None,
            #[cfg(feature = "hir-go")]
            emit_go: unavailable_go_emission,
            #[cfg(feature = "hir-ts")]
            emit_ts: unavailable_ts_emission,
            #[cfg(feature = "hir-swift")]
            emit_swift: unavailable_swift_emission,
            #[cfg(feature = "hir-python")]
            emit_python: unavailable_python_emission,
        }
    }
}

/// Refuse a Go assembly request when the product binary provides no Go emitter.
#[cfg(feature = "hir-go")]
fn unavailable_go_emission(
    _package: &AnalyzedProgram,
    input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    compile_failure(vec![
        crate::package_diagnostic_error(
            "target `go` is not available in this faber build; rebuild with feature `hir-go`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "go"),
    ])
}

/// Refuse a TypeScript assembly request when the product binary provides no TypeScript emitter.
#[cfg(feature = "hir-ts")]
fn unavailable_ts_emission(
    _package: &AnalyzedProgram,
    input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> CompileResult {
    compile_failure(vec![
        crate::package_diagnostic_error(
            "target `ts` is not available in this faber build; rebuild with feature `hir-ts`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "ts"),
    ])
    .compile_result
}

/// Refuse a Swift assembly request when the product binary provides no Swift emitter.
#[cfg(feature = "hir-swift")]
fn unavailable_swift_emission(
    _package: &AnalyzedProgram,
    input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> CompileResult {
    compile_failure(vec![
        crate::package_diagnostic_error(
            "target `swift` is not available in this faber build; rebuild with feature `hir-swift`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "swift"),
    ])
    .compile_result
}

/// Refuse a Python assembly request when the product binary provides no Python emitter.
#[cfg(feature = "hir-python")]
fn unavailable_python_emission(
    _package: &AnalyzedProgram,
    input: &Path,
    _host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageModuleEmission {
    PackageModuleEmission {
        compile_result: compile_failure(vec![
            crate::package_diagnostic_error(
                "target `python` is not available in this faber build; rebuild with feature `hir-python`",
            )
            .with_file(input.display().to_string())
            .with_arg("issue", "package_target_unavailable")
            .with_arg("target", "python"),
        ])
        .compile_result,
        modules: Vec::new(),
    }
}

/// Construct a result with no primary output and empty sibling collections.
///
/// Diagnostics are retained verbatim; warning policy is not applied here. Even
/// an empty vector produces no output, so this helper alone does not assert that
/// an error diagnostic is present.
#[must_use]
pub fn compile_failure(diagnostics: Vec<Diagnostic>) -> PackageCompileResult {
    PackageCompileResult {
        compile_result: CompileResult {
            output: None,
            diagnostics,
        },
        #[cfg(feature = "hir-go")]
        go_modules: Vec::new(),
        python_modules: Vec::new(),
    }
}

/// Apply diagnostic policy after assembly so promoted diagnostics suppress output too.
/// This acts only on the primary result, not sibling files in the outer envelope.
fn finalize_package_compile_result(
    mut result: CompileResult,
    diagnostic_policy: &radix_module::driver::DiagnosticPolicy,
) -> CompileResult {
    radix_module::apply_diagnostic_policy(&mut result.diagnostics, diagnostic_policy);
    if result.diagnostics.iter().any(Diagnostic::is_error) {
        result.output = None;
    }
    result
}

/// Fail closed with the planner's rejection reason for an unsupported target.
fn unsupported_plan_failure(plan: ArtifactPlan, input: &Path) -> PackageCompileResult {
    compile_failure(vec![
        crate::package_diagnostic_error(
            plan.rejection
                .unwrap_or_else(|| "package compilation does not support this target".to_owned()),
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unsupported")
        .with_arg("target", plan.target),
    ])
}

/// Compile a package graph to the selected route's primary backend output.
///
/// Uses `compile_package_result`, then merges Go siblings into the entry source
/// for single-stream consumers. A Go merge failure adds `package_go_merge_shape`
/// and leaves no output. A nonempty Python sibling collection instead suppresses
/// output with `package_python_single_stream_unsupported`: concatenation would
/// destroy import namespaces. Use `compile_package_result` for the complete
/// Python file set. Wasm returns entry text after writing all package modules.
///
/// Supply an absolute source-file, package-directory, or `faber.toml` path and
/// matching product callbacks. Paths are not made absolute here; relative probes
/// use the process working directory. Dispatch itself launches no external compiler
/// or emitted program; callbacks own their effects. Analysis may evaluate compile-time
/// initializers, and Wasm or callback writes can survive a later failure, including
/// warning promotion.
///
/// # Errors
///
/// Discovery, analysis, contract qualification, unavailable features, unsupported
/// plans or assembly routes, codegen, and single-stream refusals return diagnostics
/// with no primary output rather than falling back to entry-only compilation.
/// Warning policy can also suppress otherwise emitted output.
#[must_use]
pub fn compile_package(config: &Config, input: &Path, seams: &EmissionSeams) -> CompileResult {
    let mut result = compile_package_result(config, input, seams);
    fold_go_modules_into_output(&mut result);
    fold_python_modules_into_output(&mut result, input);
    std::mem::replace(
        &mut result.compile_result,
        compile_failure(Vec::new()).compile_result,
    )
}

/// Merge Go sibling declarations for consumers that can return only one source.
/// Multi-file build consumers use the envelope directly. Taking the entry output
/// before merging ensures a shape refusal cannot leak an incomplete entry file;
/// non-Go outputs pass through unchanged and the sibling collection is retained.
#[cfg(feature = "hir-go")]
fn fold_go_modules_into_output(result: &mut PackageCompileResult) {
    if result.go_modules.is_empty() {
        return;
    }
    match result.compile_result.output.take() {
        Some(radix_module::Output::Go(go)) => {
            match radix_module::codegen::go::merge_package_modules(&go.code, &result.go_modules) {
                Ok(code) => {
                    result.compile_result.output =
                        Some(radix_module::Output::Go(radix_module::GoOutput { code }));
                }
                Err(err) => {
                    result.compile_result.diagnostics.push(
                        crate::package_diagnostic_error(err.to_string())
                            .with_arg("issue", "package_go_merge_shape")
                            .with_arg("target", "go"),
                    );
                }
            }
        }
        output => result.compile_result.output = output,
    }
}

/// Refuse the Python multi-module collection on the single-stream path.
///
/// Python has no fold: every unit is its own module namespace, so the entry
/// references its siblings through module bindings (`planum.area`) and a
/// merged source would drop those bindings. Silently emitting only the entry
/// (unrunnable, siblings unreferenced) is the failure this refuses by name;
/// `faber build --target python` writes the module set instead. A package
/// whose assembly produced no sibling modules (single unit) keeps the entry
/// stream.
#[cfg(feature = "hir-python")]
fn fold_python_modules_into_output(result: &mut PackageCompileResult, input: &Path) {
    if result.python_modules.is_empty() {
        return;
    }
    result.compile_result.output = None;
    result.compile_result.diagnostics.push(
        crate::package_diagnostic_error(format!(
            "the Python target cannot emit a package to a single stream: {} sibling \
             module(s) would be dropped; `faber build --target python` writes the \
             module set instead",
            result.python_modules.len()
        ))
        .with_file(input.display().to_string())
        .with_arg("issue", "package_python_single_stream_unsupported")
        .with_arg("target", "python")
        .with_arg("siblings", result.python_modules.len().to_string()),
    );
}

/// Without `hir-python` there is no Python collection to refuse.
#[cfg(not(feature = "hir-python"))]
fn fold_python_modules_into_output(_result: &mut PackageCompileResult, _input: &Path) {}

/// Without `hir-go` there is no Go output to fold.
#[cfg(not(feature = "hir-go"))]
fn fold_go_modules_into_output(_result: &mut PackageCompileResult) {}

/// Compile a package while retaining Go or Python sibling file collections.
///
/// Runs discovery and shared analysis without test sources, then routes Rust,
/// Go, TypeScript, Python, or text Wasm assembly when enabled. Other targets
/// return a diagnostic even if an artifact plan exists; C uses its separate
/// package builder and Cranelift uses `compile_package_clif`.
///
/// Applies `config.diagnostic_policy` (overriding `faber.toml [diagnostics]`) to returned diagnostics and suppresses the
/// primary output on error. Sibling files are not cleared after warning
/// promotion; consumers must check primary success before using them. Inputs,
/// callbacks, and effects follow `compile_package`, but no siblings are folded.
/// The returned paths and ordering are those of the assembler; dispatch does not
/// write Go/Python files or independently validate their names.
///
/// # Errors
///
/// Returns diagnostics for the setup, qualification, feature/route, and assembly
/// failures described by `compile_package`, without single-stream merge/refusal
/// checks. Any error after warning policy clears only the primary output.
#[must_use]
pub fn compile_package_result(
    config: &Config,
    input: &Path,
    seams: &EmissionSeams,
) -> PackageCompileResult {
    let mut result = compile_package_internal(config, input, None, false, None, seams);
    match crate::manifest::resolve_package_diagnostic_policy(&config.diagnostic_policy, input) {
        Ok(effective_policy) => {
            result.compile_result =
                finalize_package_compile_result(result.compile_result, &effective_policy);
        }
        Err(diag) => {
            if !result
                .compile_result
                .diagnostics
                .iter()
                .any(Diagnostic::is_error)
            {
                result.compile_result.diagnostics.push(*diag);
                result.compile_result.output = None;
            }
        }
    }
    result
}

/// Compile a package while forwarding a Rust test-selection policy to codegen.
///
/// Includes test sources and forwards `test_selection` only to Rust assembly;
/// `None` supplies no caller selection override (entry frontmatter can still
/// contribute selection). Uses no path filter. Returns the primary result after
/// warning policy, without folding or returning sibling files. This is the Rust
/// source-harness route, not the product's MIR test executor. Failures are
/// diagnostics with no primary output; effects follow `compile_package`.
///
/// # Errors
///
/// Returns the diagnostics from `compile_package_with_test_options`, including
/// test-source loading and analysis refusals. No partial primary output is returned.
#[must_use]
pub fn compile_package_with_test_selection(
    config: &Config,
    input: &Path,
    test_selection: Option<&RustTestSelection>,
    seams: &EmissionSeams,
) -> CompileResult {
    compile_package_with_test_options(config, input, test_selection, None, seams)
}

/// Compile the source-harness graph with optional test selection and path filtering.
///
/// `proba_filter = None` imposes no caller path filter on `*.proba` discovery;
/// a supplied filter is applied during source loading. Test sources are included
/// even if `test_selection` is `None`. Selection affects Rust codegen, while the
/// path filter affects analysis for any selected route. Applies warning policy,
/// returns only the primary output/diagnostics, and discards sibling collections
/// without merging Go files or applying the Python single-stream refusal. Callers
/// selecting a multi-file target through this API therefore lose its companion
/// files; use `compile_package_result` for ordinary multi-file builds instead.
/// Effects follow `compile_package`.
///
/// # Errors
///
/// Setup, test-source loading/filtering, graph analysis, contract/target gates,
/// and assembly refusals return diagnostics with no primary output. Promoted
/// warnings also remove output. A path filter does not bypass semantic checks
/// for production sources or dependencies needed by selected tests.
#[must_use]
pub fn compile_package_with_test_options(
    config: &Config,
    input: &Path,
    test_selection: Option<&RustTestSelection>,
    proba_filter: Option<&TestSourceFilter>,
    seams: &EmissionSeams,
) -> CompileResult {
    let mut result =
        compile_package_internal(config, input, test_selection, true, proba_filter, seams);
    match crate::manifest::resolve_package_diagnostic_policy(&config.diagnostic_policy, input) {
        Ok(effective_policy) => {
            result.compile_result =
                finalize_package_compile_result(result.compile_result, &effective_policy);
        }
        Err(diag) => {
            if !result
                .compile_result
                .diagnostics
                .iter()
                .any(Diagnostic::is_error)
            {
                result.compile_result.diagnostics.push(*diag);
                result.compile_result.output = None;
            }
        }
    }
    result.compile_result
}

/// Analyze a package and lend its graph/resolver to a caller-owned runtime planner.
///
/// `R` is the product's plan type; the callback borrows the same resolver used
/// for this analysis. No test sources are included. This helper neither emits
/// code nor executes the plan, and does not apply the compile wrappers' final
/// warning policy. Source/metadata reads, compile-time evaluation, and callbacks
/// determine effects. The callback cannot return borrows of the temporary graph
/// or resolver; both are dropped on return. Callback panics propagate.
///
/// # Errors
///
/// Returns locale, discovery, resolver, or package-analysis diagnostics. A planner
/// callback failure is converted from one boxed diagnostic into a one-element
/// vector; no partially constructed plan is returned.
pub fn package_rust_runtime_plan<R>(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    build_runtime_plan: impl Fn(&AnalyzedProgram, &LibraryResolver) -> Result<R, Box<Diagnostic>>,
) -> Result<R, Vec<Diagnostic>> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let spec = discover_package(input).map_err(|diag| vec![*diag])?;
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let package = analyze_package_spec(&config, spec, &library_resolver, false, None, seams)?;
    build_runtime_plan(&package, &library_resolver).map_err(|diag| vec![*diag])
}

/// Establish one analyzed graph before target dispatch, with test loading explicit.
/// Each route returns an envelope; public wrappers own final warning policy and
/// decide whether sibling files are kept, folded, or discarded.
fn compile_package_internal(
    config: &Config,
    input: &Path,
    test_selection: Option<&RustTestSelection>,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    seams: &EmissionSeams,
) -> PackageCompileResult {
    #[cfg(feature = "mir-wasm")]
    if config.target == Target::MirWasm {
        return match seams.mir.as_ref() {
            Some(mir) => PackageCompileResult {
                compile_result: compile_package_wasm(
                    config,
                    input,
                    &crate::mir::MirSeams {
                        analysis: seams.analysis,
                        ..*mir
                    },
                ),
                #[cfg(feature = "hir-go")]
                go_modules: Vec::new(),
                python_modules: Vec::new(),
            },
            None => compile_failure(vec![
                crate::package_diagnostic_error(
                    "Wasm package compilation requires package MIR callbacks",
                )
                .with_file(input.display().to_string())
                .with_arg("issue", "package_target_unavailable")
                .with_arg("target", "wasm-text"),
            ]),
        };
    }
    // Analyze before target rejection so assembly and planner diagnostics see
    // the same graph instead of independently rediscovering source per target.
    let config = match effective_package_config(config, input, seams.analysis.locale_loader) {
        Ok(config) => config,
        Err(diagnostics) => {
            return compile_failure(diagnostics);
        }
    };

    let spec = match discover_package(input) {
        Ok(spec) => spec,
        Err(diag) => {
            return compile_failure(vec![*diag]);
        }
    };

    let package_root = package_root_for_input(input);
    let library_resolver = match (seams.analysis.resolver_for_package)(&config, &package_root) {
        Ok(resolver) => resolver,
        Err(diagnostics) => {
            return compile_failure(diagnostics);
        }
    };
    let package = match analyze_package_spec(
        &config,
        spec,
        &library_resolver,
        include_proba,
        proba_filter,
        &seams.analysis,
    ) {
        Ok(package) => package,
        Err(diagnostics) => {
            return compile_failure(diagnostics);
        }
    };

    if let Err(diagnostics) =
        crate::qualify::require_contract_execution_targets(&package, config.target)
    {
        return compile_failure(diagnostics);
    }

    if config.target == Target::HirGo {
        return compile_package_go(&package, input, seams, config.host_worker_count);
    }

    if config.target == Target::HirTypeScript {
        return compile_package_ts(&package, input, seams, config.host_worker_count);
    }

    if config.target == Target::HirSwift {
        return compile_package_swift(&package, input, seams, config.host_worker_count);
    }

    if config.target == Target::HirPython {
        return compile_package_python(&package, input, seams, config.host_worker_count);
    }

    if config.target != Target::HirRust {
        // A plan is an inspectable layout, not an assembly implementation.
        // Targets with separate builders still cannot use this generic route;
        // distinguish a planner refusal from a missing assembly arm.
        let plan = plan_package(&package, config.target);
        if !plan.supported {
            return unsupported_plan_failure(plan, input);
        }
        return compile_failure(vec![
            crate::package_diagnostic_error(format!(
                "package compilation has a {} artifact plan but no package assembly route",
                plan.target
            ))
            .with_file(input.display().to_string())
            .with_arg("issue", "package_target_unsupported")
            .with_arg("target", plan.target),
        ]);
    }

    #[cfg(not(feature = "hir-rust"))]
    {
        return compile_failure(vec![crate::package_diagnostic_error(
            "target `rust` is not available in this faber build; rebuild with feature `hir-rust`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "rust")]);
    }

    #[cfg(feature = "hir-rust")]
    {
        crate::rust_target::compile_package_rust(
            package,
            &library_resolver,
            test_selection,
            seams.analysis.locale_loader,
            config.host_worker_count,
        )
    }
}

/// Require the Go feature and planner before invoking the product assembler.
/// The callback returns sibling files explicitly; only the outer wrapper may merge them.
fn compile_package_go(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
    host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    #[cfg(not(feature = "hir-go"))]
    return compile_failure(vec![
        crate::package_diagnostic_error(
            "target `go` is not available in this faber build; rebuild with feature `hir-go`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "go"),
    ]);

    #[cfg(feature = "hir-go")]
    {
        let plan = plan_package(package, Target::HirGo);
        if !plan.supported {
            return unsupported_plan_failure(plan, input);
        }
        (seams.emit_go)(package, input, host_worker_count)
    }
}

/// Gate TypeScript assembly and wrap its single-stream callback result.
/// Other targets' sibling collections stay empty on this route.
fn compile_package_ts(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
    host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    #[cfg(not(feature = "hir-ts"))]
    return compile_failure(vec![
        crate::package_diagnostic_error(
            "target `ts` is not available in this faber build; rebuild with feature `hir-ts`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "ts"),
    ]);

    #[cfg(feature = "hir-ts")]
    {
        let plan = plan_package(package, Target::HirTypeScript);
        if !plan.supported {
            return unsupported_plan_failure(plan, input);
        }
        PackageCompileResult {
            compile_result: (seams.emit_ts)(package, input, host_worker_count),
            #[cfg(feature = "hir-go")]
            go_modules: Vec::new(),
            python_modules: Vec::new(),
        }
    }
}

/// Gate Swift assembly and wrap its single-stream callback result.
/// Other targets' sibling collections stay empty on this route.
fn compile_package_swift(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
    host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    #[cfg(not(feature = "hir-swift"))]
    return compile_failure(vec![
        crate::package_diagnostic_error(
            "target `swift` is not available in this faber build; rebuild with feature `hir-swift`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "swift"),
    ]);

    #[cfg(feature = "hir-swift")]
    {
        let plan = plan_package(package, Target::HirSwift);
        if !plan.supported {
            return unsupported_plan_failure(plan, input);
        }
        PackageCompileResult {
            compile_result: (seams.emit_swift)(package, input, host_worker_count),
            #[cfg(feature = "hir-go")]
            go_modules: Vec::new(),
            python_modules: Vec::new(),
        }
    }
}

/// Gate Python assembly, then move its module set into the common result without
/// folding namespaces or writing files. The public wrapper owns warning policy.
fn compile_package_python(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
    host_worker_count: Option<radix_codegen_shared::HostWorkerCount>,
) -> PackageCompileResult {
    #[cfg(not(feature = "hir-python"))]
    return compile_failure(vec![
        crate::package_diagnostic_error(
            "target `python` is not available in this faber build; rebuild with feature `hir-python`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "python"),
    ]);

    #[cfg(feature = "hir-python")]
    {
        let plan = plan_package(package, Target::HirPython);
        if !plan.supported {
            return unsupported_plan_failure(plan, input);
        }
        let emission = (seams.emit_python)(package, input, host_worker_count);
        PackageCompileResult {
            compile_result: emission.compile_result,
            #[cfg(feature = "hir-go")]
            go_modules: Vec::new(),
            python_modules: emission.modules,
        }
    }
}

/// Refuse a native effect leaf the `clif` target does not declare, before
/// the capability classifier runs.
///
/// A leaf a target does not serve is a target-capability fact, not a subset
/// gap, and naming it (`leaf_unsupported_on_target`) is the refusal every
/// other package emit path already gives. Both engines (object and JIT) pass
/// through here, so the declaration and the runtime archive cannot drift
/// apart silently.
#[cfg(feature = "mir-clif")]
fn clif_leaf_gate(lowered: &crate::mir::LoweredMirUnit<'_>, input: &Path) -> Option<Diagnostic> {
    let routes =
        radix_mir_clif::capability::sermo_opened_routes(&lowered.validated, &lowered.interner);
    radix_codegen_shared::reject_unsupported_leaf(&routes, Target::MirClif)
        .err()
        .map(|error| {
            crate::package_diagnostic_error(error.message.clone())
                .with_file(input.display().to_string())
                .with_phase(radix_module::diagnostics::DiagnosticPhase::Codegen)
                .with_args(error.args.clone())
        })
}

#[cfg(feature = "mir-clif")]
fn clif_refusal_diagnostic(input: &Path, error: radix_mir_clif::ClifError) -> Diagnostic {
    let diagnostic = if error.category == "clif-policy" {
        Diagnostic::from_id_bridged_with_message(
            radix_module::diagnostics::DiagnosticId::CodegenUnsupportedNotYet,
            error.message,
        )
        .with_phase(radix_module::diagnostics::DiagnosticPhase::Codegen)
    } else {
        crate::package_diagnostic_error(error.message)
    };
    diagnostic
        .with_file(input.display().to_string())
        .with_arg("issue", error.category.clone())
        .with_arg("category", error.category)
        .with_arg("shape", error.shape)
        .with_arg("detail", error.detail)
}

/// Emit a native object or JIT image from linked, validated package MIR.
///
/// Supply an absolute source-file, package-directory, or `faber.toml` input and
/// native-target configuration. Preparation uses the interpreted consumer's
/// effective-target policy and library-body linking, not interpreter execution.
/// Local and external library definitions are merged with their arenas and
/// lowering metadata before the backend sees the `ValidatedMir` token.
/// Required CLI operands are refused, as for other build routes. Run routes can
/// supply values via [`compile_package_clif_with_arguments`].
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif(
    config: &Config,
    input: &Path,
    mir_seams: &crate::mir::MirSeams,
) -> CompileResult {
    compile_package_clif_with_arguments(config, input, mir_seams, &[])
}

/// Compile a package for CLIF with concrete run arguments.
///
/// [`radix_module::ClifEngine`] selects object bytes for later linking or an
/// in-memory JIT program using the configured runtime symbols. Both routes run
/// the native-effect leaf gate, then backend capability checks; a named subset
/// decline is a refusal, never an interpreter fallback. A JIT image is constructed
/// but not called. Preparation reads sources/libraries and can evaluate compile-time
/// initializers; this adapter writes no object file and invokes no linker.
///
/// Success returns exactly one primary output, no sibling files, and the non-error
/// diagnostics retained by package analysis and qualification, so a run or build that renders
/// `CompileResult.diagnostics` on acceptance surfaces them exactly as the single-file compiler
/// does. Unlike the source wrappers, this adapter does not run a final warning-policy pass
/// over the result; promotion stays with the consumer.
///
/// # Errors
///
/// Returns no output and preparation, CLI-planning, contract, linking, lowering,
/// validation, leaf-capability, or native-emission diagnostics on failure. `argumenta`
/// supply the concrete CLI values a run plans; an empty vector rejects a required
/// operand before codegen, which is the build/emission contract.
///
/// # Panics
///
/// Seam and Cranelift panics propagate, including dependency invariant failures
/// and JIT profiling-map setup failures. The result channel covers reported
/// compilation refusals, not panics in callbacks or the native backend.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif_with_arguments(
    config: &Config,
    input: &Path,
    mir_seams: &crate::mir::MirSeams,
    argumenta: &[String],
) -> CompileResult {
    let mut analysis_diagnostics: Vec<Diagnostic> = Vec::new();
    let emitted = crate::mir::with_interpreted_lowered_package_mir_and_native_help(
        config,
        input,
        argumenta,
        mir_seams,
        |lowered, native_help, retained| {
            analysis_diagnostics = retained.to_vec();
            if let Some(diagnostic) = clif_leaf_gate(lowered, input) {
                return Err(vec![diagnostic]);
            }
            let declined =
                |error: radix_mir_clif::ClifError| vec![clif_refusal_diagnostic(input, error)];
            match &config.clif_engine {
                radix_module::ClifEngine::Object => {
                    // The empty route binds the runtime archive's host-tensor
                    // entries: dense tensor values and the tensor collection and
                    // arithmetic operations link against `runtime/clif`, while
                    // every kernel dispatch stays refused by name.
                    let route = radix_mir_clif::capability::DeviceRoute::default();
                    radix_mir_clif::emit_object_with_cli_help(
                        &lowered.validated,
                        &lowered.interner,
                        &route,
                        native_help.map(str::to_owned),
                    )
                    .map(|object| {
                        radix_module::Output::ClifObject(radix_module::ClifObjectOutput {
                            bytes: object.bytes,
                        })
                    })
                    .map_err(declined)
                }
                radix_module::ClifEngine::Jit(runtime) => radix_mir_clif::emit_jit(
                    &lowered.validated,
                    &lowered.interner,
                    &runtime.symbols(),
                )
                .map(|program| {
                    radix_module::Output::ClifJit(radix_module::ClifJitOutput { program })
                })
                .map_err(declined),
            }
        },
    );
    match emitted {
        Ok(Ok(output)) => CompileResult {
            output: Some(output),
            diagnostics: analysis_diagnostics,
        },
        Ok(Err(diagnostics)) | Err(diagnostics) => compile_failure(diagnostics).compile_result,
    }
}

/// An accepted timed package CLIF compile.
///
/// The timings and the retained analysis diagnostics travel together: a timed run that renders
/// `diagnostics` reports the same accepted-compile warnings and advisories as the untimed
/// [`compile_package_clif_with_arguments`] route instead of dropping them with the clocks.
#[cfg(feature = "mir-clif")]
pub struct TimedClifCompile {
    /// The compiled object bytes or JIT program.
    pub output: radix_module::Output,
    /// Package-analysis and MIR-preparation timings.
    pub timing: crate::mir::MirPreparationTiming,
    /// Host backend compile time in nanoseconds.
    pub host_compile_ns: u64,
    /// Non-error diagnostics retained by package analysis; empty when none were retained.
    pub diagnostics: Vec<Diagnostic>,
}

/// Compile a package to CLIF while preserving source-analysis, MIR-preparation, and backend-emission
/// timings for host-JIT run statistics.
///
/// Acceptance carries the non-error diagnostics retained by package analysis so a timed run
/// renders them.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif_with_timing(
    config: &Config,
    input: &Path,
    mir_seams: &crate::mir::MirSeams,
    argumenta: &[String],
) -> Result<TimedClifCompile, Vec<Diagnostic>> {
    let emitted = crate::mir::with_interpreted_lowered_package_mir_with_timing_and_retained(
        config,
        input,
        argumenta,
        mir_seams,
        |lowered, timing, retained| {
            if let Some(diagnostic) = clif_leaf_gate(lowered, input) {
                return Err(vec![diagnostic]);
            }
            let started = std::time::Instant::now();
            let declined =
                |error: radix_mir_clif::ClifError| vec![clif_refusal_diagnostic(input, error)];
            let output = match &config.clif_engine {
                radix_module::ClifEngine::Object => {
                    radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
                        .map(|object| {
                            radix_module::Output::ClifObject(radix_module::ClifObjectOutput {
                                bytes: object.bytes,
                            })
                        })
                        .map_err(declined)
                }
                radix_module::ClifEngine::Jit(runtime) => radix_mir_clif::emit_jit(
                    &lowered.validated,
                    &lowered.interner,
                    &runtime.symbols(),
                )
                .map(|program| {
                    radix_module::Output::ClifJit(radix_module::ClifJitOutput { program })
                })
                .map_err(declined),
            };
            let host_compile_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            output.map(|output| TimedClifCompile {
                output,
                timing,
                host_compile_ns,
                diagnostics: retained.to_vec(),
            })
        },
    );
    match emitted {
        Ok(result) => result,
        Err(diagnostics) => Err(diagnostics),
    }
}

/// Emit one runnable Racket program from linked, validated package MIR.
///
/// Supply an absolute source-file, package-directory, or `faber.toml` input and
/// MIR seams. Preparation uses the interpreted consumer's effective-target policy
/// and library-body linking, so sibling modules and imported library definitions
/// arrive in the merged program rather than as separate files the target cannot
/// assemble.
///
/// Success returns exactly one primary S-expression output, no sibling files, and
/// an empty diagnostic vector. A shape the s-expression emitter refuses is reported
/// with its category and shape as structured facts, never as a partial program.
///
/// # Errors
///
/// Returns preparation, analysis, linking, lowering, validation, or emission
/// diagnostics on failure. A refused shape returns no output.
///
/// # Panics
///
/// Seam and emitter panics propagate.
#[cfg(feature = "mir-sexp")]
#[must_use]
pub fn compile_package_sexp(
    config: &Config,
    input: &Path,
    mir_seams: &crate::mir::MirSeams,
) -> CompileResult {
    let emitted =
        crate::mir::with_interpreted_lowered_package_mir(config, input, mir_seams, |lowered| {
            radix_module::mir::emit_sexp_text(&lowered.validated, &lowered.interner)
                .map(|code| radix_module::Output::Sexp(radix_module::SexpOutput { code }))
                .map_err(|error| {
                    vec![
                        crate::package_diagnostic_error(error.message)
                            .with_file(input.display().to_string())
                            .with_arg("issue", error.category)
                            .with_arg("shape", error.shape),
                    ]
                })
        });
    match emitted {
        Ok(Ok(output)) => CompileResult {
            output: Some(output),
            diagnostics: Vec::new(),
        },
        Ok(Err(diagnostics)) | Err(diagnostics) => compile_failure(diagnostics).compile_result,
    }
}

/// Build the package's linked Wasm module and return only its WAT text.
///
/// The whole package (entry, siblings, and linked library bodies) merges into
/// one module through the interpreted package-MIR consumer; same-program calls
/// resolve internally instead of staying `faber_external` imports. The linked
/// `.wasm` binary is the product build's artifact; this emit surface returns
/// the same module's WAT because there is no binary `Output` variant.
///
/// # Errors
///
/// Returns no output and the analysis, admission, linking, lowering, validation,
/// or emission diagnostics of [`crate::wasm::compile_package_wasm_text`] on
/// failure.
#[cfg(feature = "mir-wasm")]
#[must_use]
pub fn compile_package_wasm(
    config: &Config,
    input: &Path,
    mir_seams: &crate::mir::MirSeams,
) -> CompileResult {
    match crate::wasm::compile_package_wasm_text(config, input, mir_seams) {
        Ok(text) => CompileResult {
            output: Some(radix_module::Output::WasmText(
                radix_module::WasmTextOutput { code: text.code },
            )),
            diagnostics: text.diagnostics,
        },
        Err(diagnostics) => compile_failure(diagnostics).compile_result,
    }
}

#[cfg(test)]
#[path = "emit_test.rs"]
mod tests;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "elementary_math_refusal_test.rs"]
mod elementary_math_refusal_test;

#[cfg(feature = "package-mir")]
#[path = "emit_deprecated_io.rs"]
pub(crate) mod emit_deprecated_io;
#[cfg(feature = "mir-clif")]
pub use emit_deprecated_io::compile_file_clif;
