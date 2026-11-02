//! Package emission routing over the shared analysis graph.
//!
//! Public source entry points take `Config`, an already resolved package input,
//! and explicit product callbacks. The ordinary route applies locale policy,
//! discovers the package, constructs its library resolver, analyzes once, and
//! checks contract execution targets before choosing assembly. `analyze` owns
//! coherent HIR and companion arenas; leaf emitters must not reconstruct those
//! facts from generated text. Rust assembly lives in `rust_target`, Python in
//! `python`, Wasm in `wasm`; Go and TypeScript assembly enter through callbacks.
//!
//! [`crate::artifact_plan::plan_package`] support, backend feature availability,
//! and an implemented assembly route are separate gates. This dispatcher does not
//! fall back to compiling only the entry file. `compile_package_clif` is a separate
//! merged, validated MIR route through `mir`, not an arm of ordinary source assembly.
//!
//! Failures are carried as diagnostics with no primary output. Ordinary compile
//! wrappers apply warning policy after assembly and clear the primary output on
//! any resulting error; they do not clear already collected sibling files.
//! Results carry those files explicitly, without shared output state. Source
//! analysis and metadata planning read files, the Wasm builder writes its unit
//! set, and callbacks control their own effects. This module does not invoke
//! external toolchains or execute emitted programs; product consumers own that.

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
    /// Python package files `(relative path, file body)` for units that reached
    /// codegen. This output is explicit, never hidden thread-local state.
    pub python_modules: Vec<(String, String)>,
}

/// Target-neutral envelope for a multi-module package emission: the entry's
/// compile result plus the sibling files `(relative path, file body)`. The
/// dispatch wraps it into [`PackageCompileResult`]; the single-stream emit
/// path refuses sibling collections by name instead of folding them (see
/// `fold_python_modules_into_output`).
pub struct PackageModuleEmission {
    pub compile_result: CompileResult,
    pub modules: Vec<(String, String)>,
}

/// Go package-emission seam: faber's `generate_package_go_result` (uses the
/// product `go_build` module). `None`-free under `hir-go`; the seam is the
/// explicit toolchain-bound input.
#[cfg(feature = "hir-go")]
pub type GoPackageEmit = fn(&AnalyzedProgram, &Path) -> PackageCompileResult;

/// Product callback for assembling an already analyzed TypeScript package.
///
/// Called after feature/plan gates with the graph and original diagnostic input.
/// Assembly must fit in one `CompileResult`: this seam carries no sibling files.
/// Report refusals as diagnostics without output. The callback owns any I/O.
#[cfg(feature = "hir-ts")]
pub type TsPackageEmit = fn(&AnalyzedProgram, &Path) -> CompileResult;

/// Python package-emission seam: faber's Python package assembly
/// (`python_build`). Python is a multi-module target like Go; the seam returns
/// the target-neutral [`PackageModuleEmission`] envelope and the dispatch
/// folds it into [`PackageCompileResult`].
#[cfg(feature = "hir-python")]
pub type PythonPackageEmit = fn(&AnalyzedProgram, &Path) -> PackageModuleEmission;

/// Faber-supplied package-emission seams (RP4).
///
/// All enabled callback fields are required, even if the selected target will
/// not call them. Analysis callbacks supply locale, manifest, and library policy;
/// emission callbacks consume that analysis rather than rediscovering the graph.
/// The bundle defines no caching or process-global state of its own.
#[derive(Clone, Copy)]
pub struct EmissionSeams {
    /// Locale loading, manifest validation, and library-resolver construction.
    pub analysis: AnalysisSeams,
    /// Product Go assembler, called only for the Go route.
    #[cfg(feature = "hir-go")]
    pub emit_go: GoPackageEmit,
    /// Product TypeScript assembler, called only for the TypeScript route.
    #[cfg(feature = "hir-ts")]
    pub emit_ts: TsPackageEmit,
    #[cfg(feature = "hir-python")]
    pub emit_python: PythonPackageEmit,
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

/// Apply warning policy after assembly so promoted warnings suppress output too.
/// This acts only on the primary result, not sibling files in the outer envelope.
fn finalize_package_compile_result(
    mut result: CompileResult,
    warn_policy: &radix_module::driver::WarnPolicy,
) -> CompileResult {
    radix_module::apply_warn_policy(&mut result.diagnostics, warn_policy);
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
/// and leaves no output. Python siblings are not folded and are discarded by
/// this wrapper: use `compile_package_result` for a complete Python file set.
/// Wasm returns entry text after its builder writes all package modules.
///
/// Supply an already resolved, preferably absolute input and the matching product
/// callbacks. Discovery, analysis, unavailable features, unsupported plans or
/// assembly routes, and codegen refusals return diagnostics rather than falling
/// back to entry-only compilation. Warning policy can suppress otherwise emitted
/// output. No external compiler or emitted program is launched here.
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
/// Applies `config.warn_policy` to returned diagnostics and suppresses the
/// primary output on error. Sibling files are not cleared after warning
/// promotion; consumers must check primary success before using them. Inputs,
/// callbacks, and effects follow `compile_package`, but Go files are not merged.
#[must_use]
pub fn compile_package_result(
    config: &Config,
    input: &Path,
    seams: &EmissionSeams,
) -> PackageCompileResult {
    let mut result = compile_package_internal(config, input, None, false, None, seams);
    result.compile_result =
        finalize_package_compile_result(result.compile_result, &config.warn_policy);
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
/// without merging Go files. Failures and effects follow `compile_package`.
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
    result.compile_result =
        finalize_package_compile_result(result.compile_result, &config.warn_policy);
    result.compile_result
}

/// Analyze a package and lend its graph/resolver to a caller-owned runtime planner.
///
/// `R` is the product's plan type; the callback borrows the same resolver used
/// for this analysis. No test sources are included. This helper neither emits
/// code nor executes the plan, and does not apply the compile wrappers' final
/// warning policy. Source/metadata reads and supplied callbacks determine I/O.
///
/// # Errors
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
        return compile_package_go(&package, input, seams);
    }

    // Text Wasm assembly writes the entry and siblings as separate modules;
    // binary conversion belongs to the product, not this output dispatcher.
    if config.target == Target::MirWasm {
        return compile_package_wasm(package, input);
    }

    if config.target == Target::HirTypeScript {
        return compile_package_ts(&package, input, seams);
    }

    if config.target == Target::HirPython {
        return compile_package_python(&package, input, seams);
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
        )
    }
}

/// Require the Go feature and planner before invoking the product assembler.
/// The callback returns sibling files explicitly; only the outer wrapper may merge them.
fn compile_package_go(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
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
        (seams.emit_go)(package, input)
    }
}

/// Gate TypeScript assembly and wrap its single-stream callback result.
/// Other targets' sibling collections stay empty on this route.
fn compile_package_ts(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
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
            compile_result: (seams.emit_ts)(package, input),
            #[cfg(feature = "hir-go")]
            go_modules: Vec::new(),
            python_modules: Vec::new(),
        }
    }
}

fn compile_package_python(
    package: &AnalyzedProgram,
    input: &Path,
    seams: &EmissionSeams,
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
        let emission = (seams.emit_python)(package, input);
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

/// Compile a package `.fab` entry to a native object through the interpreted
/// merged package MIR.
///
/// The configured [`radix_module::ClifEngine`] picks the object (for the linker)
/// or the in-memory image (`clif-jit`); both run the same lowering.
/// [`radix_mir_clif::emit_object`] runs the CLIF capability classifier itself,
/// so a package shape outside the CLIF subset fails here with its named gap —
/// the caller never classifies again.
///
/// # Errors
/// Returns no output and the decline diagnostics when the package-MIR link or
/// the CLIF lowering fails.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif(
    config: &Config,
    input: &Path,
    mir_seams: &crate::mir::MirSeams,
) -> CompileResult {
    let emitted =
        crate::mir::with_interpreted_lowered_package_mir(config, input, mir_seams, |lowered| {
            if let Some(diagnostic) = clif_leaf_gate(lowered, input) {
                return Err(vec![diagnostic]);
            }
            let declined = |error: radix_mir_clif::ClifError| {
                vec![
                    crate::package_diagnostic_error(error.message)
                        .with_file(input.display().to_string())
                        .with_arg("issue", error.category)
                        .with_arg("shape", error.shape),
                ]
            };
            match &config.clif_engine {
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
            }
        });
    match emitted {
        Ok(Ok(output)) => CompileResult {
            output: Some(output),
            diagnostics: Vec::new(),
        },
        Ok(Err(diagnostics)) | Err(diagnostics) => compile_failure(diagnostics).compile_result,
    }
}

/// Build the full on-disk Wasm module set but return only its entry text.
/// The builder selects exactly one entry before writing, so an ordinary successful
/// build has entry text; this adapter's final lookup defensively defaults to empty.
fn compile_package_wasm(package: AnalyzedProgram, input: &Path) -> PackageCompileResult {
    #[cfg(not(feature = "mir-wasm"))]
    return compile_failure(vec![
        crate::package_diagnostic_error(
            "target `wasm` is not available in this faber build; rebuild with feature `mir-wasm`",
        )
        .with_file(input.display().to_string())
        .with_arg("issue", "package_target_unavailable")
        .with_arg("target", "wasm"),
    ]);

    #[cfg(feature = "mir-wasm")]
    {
        let plan = plan_package(&package, Target::MirWasm);
        if !plan.supported {
            return unsupported_plan_failure(plan, input);
        }
        let mut package = package;
        let options = crate::wasm::PackageWasmOptions::new(
            package
                .spec
                .package_root
                .join("target")
                .join("faber")
                .join("wasm"),
        );
        let build = match crate::wasm::build_package_wasm_from_graph(&mut package, &options) {
            Ok(build) => build,
            Err(diagnostics) => return compile_failure(diagnostics),
        };
        let entry_wat = build
            .modules
            .iter()
            .find(|module| module.is_entry)
            .map(|module| module.wat.clone())
            .unwrap_or_default();
        PackageCompileResult {
            compile_result: CompileResult {
                output: Some(radix_module::Output::WasmText(
                    radix_module::WasmTextOutput { code: entry_wat },
                )),
                diagnostics: package.diagnostics.clone(),
            },
            #[cfg(feature = "hir-go")]
            go_modules: Vec::new(),
            python_modules: Vec::new(),
        }
    }
}

#[cfg(test)]
#[path = "emit_test.rs"]
mod tests;
