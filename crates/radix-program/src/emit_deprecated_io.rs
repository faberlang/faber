//! Lower a prepared single-file unit with its carried provider graph.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::driver::{AnalyzeRequest, Config, Session};
use radix_module::semantic::deprecated_io::CONSOLE;
#[cfg(feature = "mir-clif")]
use radix_module::{ClifEngine, Output};
use radix_module::{CompileResult, Diagnostic};

use crate::analyze::analyze_carried::{CarriedExpandCtx, expand_carried_provider_nodes};
use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleId};
use crate::discovery::PackageSpec;
#[cfg(feature = "mir-clif")]
use crate::mir::MirSeams;

type CarriedLinks = BTreeMap<PathBuf, BTreeMap<String, PathBuf>>;

/// Prepare the ordinary single-file contract and link its carried providers.
/// Do not discover an ambient source package or resolve providers a second time.
/// CLIF admission happens on reachable MIR, not on the entire analysis type arena.
pub(crate) fn compile_file_with_console(
    config: &Config,
    input: &Path,
    link: impl FnOnce(AnalyzedProgram, &CarriedLinks) -> CompileResult,
) -> CompileResult {
    let source = match std::fs::read_to_string(input) {
        Ok(source) => source,
        Err(error) => {
            return failure(vec![Diagnostic::io_error(input, &error).with_bridged_id(
                radix_module::diagnostics::DiagnosticId::SourceReadFailed,
            )]);
        }
    };
    let session = Session::new(config.clone());
    let prepared = match radix_module::program::prepare_program_module(input, &source, &session) {
        Ok(prepared) => prepared,
        Err(diagnostic) => return failure(vec![*diagnostic]),
    };
    let name = input.display().to_string();
    let mut analysis = match radix_module::driver::analyze_source(
        &prepared.session,
        &name,
        &source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    ) {
        Ok(analysis) => analysis,
        Err(diagnostics) => return failure(diagnostics),
    };
    analysis.package_import_identities = prepared.package_identities;
    if !prepared.provider_units.is_empty() || analysis.provider_units.is_empty() {
        analysis.provider_units = prepared.provider_units;
    }
    let uses_console = analysis
        .resolver
        .deprecated_io_console(&analysis.interner)
        .is_some();
    radix_module::driver::apply_diagnostic_policy_with_scopes(
        &mut analysis.diagnostics,
        &config.diagnostic_policy,
        &analysis.scoped_policies,
    );
    if analysis.diagnostics.iter().any(Diagnostic::is_error) {
        return failure(analysis.diagnostics);
    }
    let input = crate::paths::normalize_path(input);
    let root = input.parent().unwrap_or(Path::new(".")).to_path_buf();
    let spec = PackageSpec {
        package_root: root.clone(),
        source_root: root.clone(),
        entry: input.clone(),
        templates: BTreeMap::new(),
        manifest_backed: false,
        explicit_file_input: true,
        entry_import_dir: None,
    };
    let mut package = AnalyzedProgram::from_spec(spec);
    package.locale_pack = prepared.session.config.locale_pack.clone();
    package.device_mode = config.device_mode;
    let segments = vec![
        input
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("main")
            .to_owned(),
    ];
    let id = ModuleId::for_spec(&package.spec, segments.clone());
    let mut edges = BTreeMap::new();
    let namespace_exports = match expand_carried_provider_nodes(
        &mut CarriedExpandCtx {
            spec: &package.spec,
            provider_path: None,
            package_name: None,
            locale_pack: package.locale_pack.as_ref(),
            nodes: &mut package.nodes,
            real_nodes: &BTreeMap::from([(id.clone(), input.clone())]),
            imports: &mut package.imports,
            carried_links: &mut edges,
            visited: &mut BTreeSet::from([input.clone()]),
        },
        &id,
        &input,
        &analysis,
    ) {
        Ok(exports) => exports,
        Err(diagnostics) => return failure(diagnostics),
    };
    debug_assert!(
        !uses_console
            || edges
                .get(&input)
                .is_some_and(|bindings| bindings.contains_key(CONSOLE))
    );
    package.diagnostics = std::mem::take(&mut analysis.diagnostics);
    package.entry = Some(id.clone());
    package.roots = vec![id.clone()];
    package.nodes.insert(
        id,
        AnalyzedProgramNode {
            path: input.clone(),
            module_segments: segments,
            is_entry: true,
            analysis,
            file_interface: Default::default(),
            export_names: Vec::new(),
            namespace_exports,
            portable_hir_import_digests: None,
            expanded_library_imports: Vec::new(),
            locale_pack: package.locale_pack.clone(),
        },
    );
    link(package, &edges)
}

/// Compile a file with the normal module contract, linking synthesized console I/O when needed.
///
/// JIT runs parse supplied `arguments` before lowering. Native objects validate the CLI
/// descriptor at compile time and bind the argument record from process argv at launch.
#[cfg(feature = "mir-clif")]
pub fn compile_file_clif(
    config: &Config,
    input: &Path,
    seams: &MirSeams,
    arguments: Option<&[String]>,
) -> CompileResult {
    use crate::mir::driver::CarriedCli;

    let cli = match &config.clif_engine {
        ClifEngine::Object => CarriedCli::NativeProcess,
        ClifEngine::Jit(_) => arguments.map_or(CarriedCli::Check, CarriedCli::Parsed),
    };
    compile_file_with_console(config, input, |package, edges| {
        match crate::mir::driver::with_prepared_package_mir_from_loaded(
            config,
            package,
            edges,
            cli,
            seams,
            |prepared, lowered| {
                if let Some(diagnostic) = super::clif_leaf_gate(lowered, input) {
                    return Err(vec![diagnostic]);
                }
                let output = match &config.clif_engine {
                    ClifEngine::Jit(runtime) => {
                        // Match the Object arm below: the empty route binds the
                        // runtime's host-tensor entries, while every kernel
                        // dispatch stays refused by name.
                        let route = radix_mir_clif::capability::DeviceRoute::default();
                        radix_mir_clif::emit_jit_with_device(
                            &lowered.validated,
                            &lowered.interner,
                            &runtime.symbols(),
                            &route,
                        )
                        .map(|program| Output::ClifJit(radix_module::ClifJitOutput { program }))
                    }
                    ClifEngine::Object => radix_mir_clif::emit_object_with_cli_help(
                        &lowered.validated,
                        &lowered.interner,
                        &radix_mir_clif::capability::DeviceRoute::default(),
                        prepared.native_help.clone(),
                    )
                    .map(|object| {
                        Output::ClifObject(radix_module::ClifObjectOutput {
                            bytes: object.bytes,
                        })
                    }),
                }
                .map_err(|error| vec![super::clif_refusal_diagnostic(input, error)])?;
                Ok(CompileResult {
                    output: Some(output),
                    diagnostics: prepared.analysis_diagnostics.clone(),
                })
            },
        ) {
            Ok(result) => result,
            Err(diagnostics) => failure(diagnostics),
        }
    })
}

fn failure(diagnostics: Vec<Diagnostic>) -> CompileResult {
    CompileResult {
        output: None,
        diagnostics,
    }
}
