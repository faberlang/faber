//! Single-pass multi-target IR/emit stage for the FCH1 mesh-reactor corpus runner.
//!
//! Analyzes each eligible [`ManifestCase`] **once** in portable `Target::HirFhir` mode (or reuses
//! verified `V2Store` cache entries via [`super::cache`]), evaluates emitter initializers once,
//! fans out across HIR targets (with at most 2 `HirArtifact` widenings, `BuildFiles` for multi-file
//! `c`/`ts`/`go`/`python`, `Emit` for `rust`/`swift`, `PackageDir` for `wasm`, and shared
//! `+++ sexp hir` text for single-file-only Stage-2 emitters), and lowers **one** shared
//! `ValidatedMir` / `radix_lir::Program` / per-profile KIR bundle across native/device targets.
//!
//! Verifies `dispatched_reanalyses == 0` across every dispatched branch and never mutates global
//! `CONFIGURED_LIBRARY_HOME`.

#[cfg(test)]
#[path = "compile_stage_test.rs"]
mod compile_stage_test;

use super::super::RefusalClass;
use super::super::manifest::{ManifestCase, ResolvedOutcome, TargetApplicability, TargetContract};
use super::super::unified_targets::{
    EmitBytesOutcome, classify_text_emit_error, rational_refusals_for_graph,
    view_refusals_for_graph,
};
use super::cache::{self, CacheProfile, CacheStatus, CacheTelemetry};
use super::protocol::{
    ArtifactContent, ArtifactFile, CompileCaseRequest, CompileCaseResponse, PreJudgedOutcome,
    TargetArtifactSet,
};
use faber_cli::emitter_protocol::faber_emitter_api::{
    self, EmitterInput, EmitterOptions, EmitterRequest, EmitterVerb,
};
use faber_cli::package;
use radix::module::codegen::Target;
use radix::module::diagnostics::render_expanded_diagnostics;
use radix::module::driver::{Config, DiagnosticPolicy};
use radix::program::analyze::{self, AnalyzedProgram};
use radix::program::qualify;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Targets whose multi-file packages invoke `EmitterVerb::BuildFiles` (`package_files_v1`).
const BUILD_FILES_TARGETS: &[&str] = &["c", "ts", "go", "python"];
/// Single-file-only Stage-2 / Document HIR emitters (`supports_package: false`).
const SINGLE_FILE_ONLY_HIR_TARGETS: &[&str] = &[
    "wgsl", "basic", "fortran", "haskell", "odin", "pascal", "cobol", "evm", "blood",
];

/// Configuration passed into [`compile_case`].
#[derive(Clone, Debug)]
pub(super) struct CompileStageConfig {
    pub(super) library_home: Option<PathBuf>,
    pub(super) cache_dir: Option<PathBuf>,
    pub(super) cache_profile: CacheProfile,
    pub(super) diagnostic_policy: DiagnosticPolicy,
    pub(super) device: String,
}

impl CompileStageConfig {
    #[must_use]
    pub(super) fn new(device: impl Into<String>) -> Self {
        Self {
            library_home: None,
            cache_dir: None,
            cache_profile: CacheProfile::default(),
            diagnostic_policy: DiagnosticPolicy::default(),
            device: device.into(),
        }
    }
}

/// Rich output of one single-pass multi-target compile stage.
pub(super) struct CompiledCase {
    pub(super) response: CompileCaseResponse,
    pub(super) frontend_analyses: u64,
    pub(super) library_interfaces_analyzed: u64,
    pub(super) shared_mir_lowerings: u64,
    pub(super) dispatched_reanalyses: u64,
    pub(super) cache_hit: bool,
    pub(super) cache_telemetry: Option<CacheTelemetry>,
    #[cfg(feature = "lir")]
    pub(super) shared_lir_program: Option<radix_lir::Program>,
}

/// Strict `package_files_v1` wire payload (intentionally forbids a `"version"` field).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageFilesV1 {
    entry: String,
    files: Vec<PackageFileEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageFileEntry {
    path: String,
    text: String,
}

/// Parse and validate a `package_files_v1` JSON payload returned by `EmitterVerb::BuildFiles`.
pub(super) fn parse_package_files_v1(
    bytes: &[u8],
    target: &str,
) -> Result<TargetArtifactSet, String> {
    let parsed: PackageFilesV1 = serde_json::from_slice(bytes)
        .map_err(|err| format!("{target} invalid package_files_v1 JSON: {err}"))?;
    if parsed.entry.is_empty() {
        return Err(format!("{target} package_files_v1 has empty entry"));
    }
    if parsed.files.is_empty() {
        return Err(format!("{target} package_files_v1 has empty files list"));
    }
    let files = parsed
        .files
        .into_iter()
        .map(|f| {
            if f.path.is_empty() {
                return Err(format!(
                    "{target} package_files_v1 contains empty file path"
                ));
            }
            Ok(ArtifactFile {
                path: f.path,
                content: ArtifactContent::Text(f.text),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !files.iter().any(|f| f.path == parsed.entry) {
        return Err(format!(
            "{target} package_files_v1 entry `{}` missing from files",
            parsed.entry
        ));
    }
    Ok(TargetArtifactSet {
        target: target.to_owned(),
        entry: parsed.entry,
        files,
    })
}

fn outcome_ok(target: &str, phase: &str, timing_ms: u64) -> PreJudgedOutcome {
    PreJudgedOutcome {
        target: target.to_owned(),
        ok: true,
        phase: phase.to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        timing_ms,
    }
}

fn outcome_fail(
    target: &str,
    phase: &str,
    refusal: Option<RefusalClass>,
    diagnostics: String,
    timing_ms: u64,
) -> PreJudgedOutcome {
    PreJudgedOutcome {
        target: target.to_owned(),
        ok: false,
        phase: phase.to_owned(),
        refusal_class: refusal.map(|c| c.label().to_owned()),
        refusal_feature: None,
        diagnostics,
        timing_ms,
    }
}

fn outcome_from_emit_err(
    target: &str,
    phase: &str,
    text: &str,
    timing_ms: u64,
) -> PreJudgedOutcome {
    match classify_text_emit_error(text) {
        EmitBytesOutcome::Refused { class, diagnostics } => {
            outcome_fail(target, phase, Some(class), diagnostics, timing_ms)
        }
        EmitBytesOutcome::Unavailable(diagnostics) => outcome_fail(
            target,
            phase,
            Some(RefusalClass::Never),
            diagnostics,
            timing_ms,
        ),
        EmitBytesOutcome::Failed(diagnostics) => {
            outcome_fail(target, phase, None, diagnostics, timing_ms)
        }
        EmitBytesOutcome::Bytes(_) => outcome_ok(target, phase, timing_ms),
    }
}

fn is_single_file_only_target(target: &str) -> bool {
    target == "roundtrip" || SINGLE_FILE_ONLY_HIR_TARGETS.contains(&target)
}

fn is_hir_source_target(target: &str) -> bool {
    matches!(
        target,
        "c" | "go" | "python" | "rust" | "swift" | "ts" | "wasm" | "hir" | "fhir" | "roundtrip"
    ) || SINGLE_FILE_ONLY_HIR_TARGETS.contains(&target)
}

fn is_mir_or_below_target(target: &str) -> bool {
    matches!(
        target,
        "mir"
            | "clif-jit"
            | "clif"
            | "interpreter"
            | "lir"
            | "isa"
            | "llvm"
            | "wasm32"
            | "kir"
            | "metal"
            | "cuda"
            | "amd"
    )
}

fn hir_target_flags(target: &str) -> (Option<Target>, bool) {
    match target {
        "c" => (Some(Target::HirC), true),
        "python" => (Some(Target::HirPython), true),
        "go" => (Some(Target::HirGo), false),
        "rust" => (Some(Target::HirRust), false),
        "swift" => (Some(Target::HirSwift), false),
        "ts" => (Some(Target::HirTypeScript), false),
        _ => (None, false),
    }
}

fn default_ext(target: &str) -> &'static str {
    match target {
        "c" => "c",
        "go" => "go",
        "python" => "py",
        "rust" => "rs",
        "swift" => "swift",
        "ts" => "ts",
        "wasm" | "wasm32" => "wasm",
        "wgsl" => "wgsl",
        "basic" => "bas",
        "fortran" => "f90",
        "haskell" => "hs",
        "odin" => "odin",
        "pascal" => "pas",
        "cobol" => "cob",
        "evm" => "evm",
        "blood" => "blood",
        "isa" => "o",
        "llvm" => "ll",
        "metal" => "metal",
        "cuda" => "ptx",
        "amd" => "ll",
        "hir" | "fhir" | "mir" | "lir" | "kir" => "fab",
        _ => "out",
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn build_case_config(
    entry: &ManifestCase,
    canonical_entry: &Path,
    stage_cfg: &CompileStageConfig,
) -> Config {
    let mut cfg = package::product_locale_base().with_target(Target::HirFhir);
    let lib_home = stage_cfg
        .library_home
        .as_deref()
        .or(entry.package_library_home.as_deref());
    if let Some(home) = lib_home {
        cfg = cfg.with_library_home(package::absolutize_path(home));
    }
    let mut cfg = package::KernelPolicy::default().apply(cfg, Some(canonical_entry));
    cfg.diagnostic_policy = stage_cfg.diagnostic_policy.clone();
    cfg
}

/// Analyze and emit all requested targets for `entry` in a single frontend pass.
#[must_use]
pub(super) fn compile_case(
    req: &CompileCaseRequest,
    entry: &ManifestCase,
    stage_cfg: &CompileStageConfig,
) -> CompiledCase {
    let started = Instant::now();
    let mut artifacts: Vec<TargetArtifactSet> = Vec::new();
    let mut outcomes: Vec<PreJudgedOutcome> = Vec::new();
    let mut applicable: Vec<&TargetContract> = Vec::new();

    for name in &req.targets {
        let Some(contract) = entry.target(name) else {
            outcomes.push(outcome_fail(
                name,
                "discover",
                Some(RefusalClass::Never),
                format!("target `{name}` missing from manifest"),
                0,
            ));
            continue;
        };
        if matches!(
            contract.applicability_on_device(&stage_cfg.device),
            TargetApplicability::Applicable
        ) {
            applicable.push(contract);
        }
    }

    if applicable.is_empty()
        || (entry.test_only
            && applicable
                .iter()
                .all(|c| matches!(c.outcome, ResolvedOutcome::Pass)))
    {
        return finish_case(
            req, artifacts, outcomes, 0, 0, 0, 0, false, None, started, None,
        );
    }

    let canonical_entry =
        std::fs::canonicalize(&entry.input).unwrap_or_else(|_| entry.input.clone());
    let cfg = build_case_config(entry, &canonical_entry, stage_cfg);
    let seams = package::faber_analysis_seams();

    let (analysis_res, frontend_analyses, lib_interfaces, cache_telemetry) =
        if let Some(cache_root) = stage_cfg.cache_dir.as_deref() {
            match cache::load_or_analyze_case(
                cache_root,
                &entry.id,
                &canonical_entry,
                &cfg,
                &stage_cfg.cache_profile,
                &seams,
            ) {
                Ok(hit) => (
                    Ok((hit.graph, hit.library_cache)),
                    hit.frontend_analyses,
                    hit.library_interfaces_analyzed,
                    Some(hit.telemetry),
                ),
                Err((diags, tel)) => (Err(diags), tel.reanalyzed_modules, 0, Some(tel)),
            }
        } else {
            let (res, counts) = analyze::phase_counts::measure(|| {
                analyze::analyze_package_retaining_library_cache(&cfg, &canonical_entry, &seams)
            });
            (
                res.map(|(g, c)| (g, Some(c))),
                counts.modules_analyzed,
                counts.library_interfaces_analyzed,
                None,
            )
        };
    let cache_hit = cache_telemetry
        .as_ref()
        .is_some_and(|t| t.status == CacheStatus::Hit);

    let (mut graph, lib_cache) = match analysis_res {
        Ok(pair) => pair,
        Err(diags) => {
            let text = render_expanded_diagnostics(&diags);
            for c in &applicable {
                outcomes.push(outcome_from_emit_err(
                    &c.target,
                    "analyze",
                    &text,
                    elapsed_ms(started),
                ));
            }
            return finish_case(
                req,
                artifacts,
                outcomes,
                frontend_analyses,
                lib_interfaces,
                0,
                0,
                cache_hit,
                cache_telemetry,
                started,
                None,
            );
        }
    };

    if let Err(diags) = qualify::evaluate_emitter_initializers(&mut graph, &cfg) {
        let text = render_expanded_diagnostics(&diags);
        for c in &applicable {
            outcomes.push(outcome_from_emit_err(
                &c.target,
                "analyze",
                &text,
                elapsed_ms(started),
            ));
        }
        return finish_case(
            req,
            artifacts,
            outcomes,
            frontend_analyses,
            lib_interfaces,
            0,
            0,
            cache_hit,
            cache_telemetry,
            started,
            None,
        );
    }

    let is_multi_file = graph.spec.manifest_backed
        || graph
            .nodes
            .keys()
            .any(|id| !graph.imports.local_edges(id).is_empty());
    let mut dispatched_reanalyses: u64 = 0;

    // Phase 1: HIR targets (measured to guarantee dispatched_reanalyses == 0).
    let ((), hir_counts) = analyze::phase_counts::measure(|| {
        fan_out_hir_targets(
            &graph,
            &canonical_entry,
            &cfg,
            is_multi_file,
            &applicable,
            &mut artifacts,
            &mut outcomes,
        );
    });
    dispatched_reanalyses += hir_counts.modules_analyzed;

    // Phase 2: Shared MIR / LIR / KIR targets (lowered at most once).
    let need_mir = applicable.iter().any(|c| is_mir_or_below_target(&c.target));
    let mut shared_mir_lowerings: u64 = 0;
    #[cfg(feature = "lir")]
    let mut shared_lir_program: Option<radix_lir::Program> = None;

    if need_mir {
        let (mir_count, mir_counts) = analyze::phase_counts::measure(|| {
            fan_out_mir_targets(
                graph,
                lib_cache,
                &canonical_entry,
                &cfg,
                &applicable,
                &mut artifacts,
                &mut outcomes,
                #[cfg(feature = "lir")]
                &mut shared_lir_program,
            )
        });
        shared_mir_lowerings = mir_count;
        dispatched_reanalyses += mir_counts.modules_analyzed;
    }

    finish_case(
        req,
        artifacts,
        outcomes,
        frontend_analyses,
        lib_interfaces,
        shared_mir_lowerings,
        dispatched_reanalyses,
        cache_hit,
        cache_telemetry,
        started,
        #[cfg(feature = "lir")]
        shared_lir_program,
        #[cfg(not(feature = "lir"))]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_case(
    req: &CompileCaseRequest,
    artifacts: Vec<TargetArtifactSet>,
    outcomes: Vec<PreJudgedOutcome>,
    frontend_analyses: u64,
    library_interfaces_analyzed: u64,
    shared_mir_lowerings: u64,
    dispatched_reanalyses: u64,
    cache_hit: bool,
    cache_telemetry: Option<CacheTelemetry>,
    started: Instant,
    #[cfg(feature = "lir")] shared_lir_program: Option<radix_lir::Program>,
    #[cfg(not(feature = "lir"))] _shared_lir_program: Option<()>,
) -> CompiledCase {
    let response = CompileCaseResponse {
        job_id: req.job_id.clone(),
        case_id: req.case_id.clone(),
        artifacts,
        outcomes,
        frontend_analyses,
        shared_mir_lowerings,
        cache_hit,
        timing_ms: elapsed_ms(started),
    };
    CompiledCase {
        response,
        frontend_analyses,
        library_interfaces_analyzed,
        shared_mir_lowerings,
        dispatched_reanalyses,
        cache_hit,
        cache_telemetry,
        #[cfg(feature = "lir")]
        shared_lir_program,
    }
}

fn relative_source(root: &Path, path: &Path) -> Result<String, String> {
    path.strip_prefix(root)
        .ok()
        .and_then(Path::to_str)
        .map(|s| s.replace('\\', "/"))
        .ok_or_else(|| {
            format!(
                "source `{}` outside package root `{}`",
                path.display(),
                root.display()
            )
        })
}

#[cfg(feature = "hir-fhir")]
fn build_sealed_package(
    graph: &AnalyzedProgram,
    cfg: &Config,
    widen: bool,
) -> Result<
    (
        radix_hir_fhir::emitter_package::EmitterPackage,
        Vec<radix_hir_fhir::HirArtifact>,
    ),
    String,
> {
    use radix_hir_fhir::emitter_package::{
        EmitterImport, EmitterModule, EmitterPackage, EmitterProvider,
    };
    let root = &graph.spec.package_root;
    let entry = graph
        .entry
        .as_ref()
        .and_then(|id| graph.nodes.get(id))
        .map(|n| relative_source(root, &n.path))
        .transpose()?;
    let manifest = if graph.spec.manifest_backed {
        Some(
            std::fs::read_to_string(root.join("faber.toml"))
                .map_err(|e| format!("manifest: {e}"))?,
        )
    } else {
        None
    };
    let mut modules = Vec::with_capacity(graph.nodes.len());
    let mut artifacts = Vec::with_capacity(graph.nodes.len());
    for (idx, (id, node)) in graph.nodes.iter().enumerate() {
        let source = relative_source(root, &node.path)?;
        let imports = graph
            .imports
            .local_edges(id)
            .into_iter()
            .filter_map(|(binding, tid)| {
                let target_src = relative_source(root, &graph.nodes.get(tid)?.path).ok()?;
                Some(EmitterImport {
                    binding: binding.clone(),
                    source: target_src,
                })
            })
            .collect();
        let providers = node
            .expanded_library_imports
            .iter()
            .map(|b| EmitterProvider {
                binding: b.binding.clone(),
                selective: b.selective,
                provider: b.module.package.clone(),
                module: b.module.module_path.clone(),
                visibility: match b.visibility {
                    radix::module::syntax::Visibility::Private => "private".to_owned(),
                    radix::module::syntax::Visibility::Public => "public".to_owned(),
                },
            })
            .collect();
        let omitted: BTreeSet<String> = graph
            .imports
            .local_edges(id)
            .into_iter()
            .map(|(b, _)| b.clone())
            .collect();
        let artifact =
            radix::services::prepare_portable_hir_package_artifact_with_omitted_providers(
                &source,
                &node.analysis,
                cfg,
                widen,
                Some(&omitted),
            )
            .map_err(|d| render_expanded_diagnostics(&d))?;
        modules.push(EmitterModule {
            source,
            segments: id.segments.clone(),
            document: format!("module-{idx}.fab"),
            imports,
            providers,
            module_digest: None,
            kind: "module".to_owned(),
            owner: None,
            unit_id: None,
        });
        artifacts.push(artifact);
    }
    let pkg = EmitterPackage {
        version: 1,
        manifest,
        entry,
        modules,
        device: None,
        test_focus: None,
    };
    pkg.validate()?;
    Ok((pkg, artifacts))
}

#[cfg(feature = "hir-fhir")]
fn stage_package_dir(
    pkg: &radix_hir_fhir::emitter_package::EmitterPackage,
    hir_artifacts: &[radix_hir_fhir::HirArtifact],
) -> Result<tempfile::TempDir, String> {
    let dir = tempfile::TempDir::new().map_err(|e| format!("stage tempdir: {e}"))?;
    let mut mod_json = Vec::with_capacity(pkg.modules.len());
    for (m, art) in pkg.modules.iter().zip(hir_artifacts) {
        let body = radix_hir_fhir::encode_sexp(art).map_err(|e| format!("encode hir: {e}"))?;
        let doc = format!("+++ toml\n\n+++ sexp hir\n{body}\n");
        std::fs::write(dir.path().join(&m.document), doc)
            .map_err(|e| format!("write module: {e}"))?;
        let imports: Vec<_> = m
            .imports
            .iter()
            .map(|i| serde_json::json!({"binding": i.binding, "source": i.source}))
            .collect();
        let providers: Vec<_> = m
            .providers
            .iter()
            .map(|p| {
                serde_json::json!({
                    "binding": p.binding, "selective": p.selective, "provider": p.provider,
                    "module": p.module, "visibility": p.visibility,
                })
            })
            .collect();
        mod_json.push(serde_json::json!({
            "source": m.source, "segments": m.segments, "document": m.document,
            "imports": imports, "providers": providers, "kind": m.kind,
        }));
    }
    let meta = serde_json::json!({
        "version": 1, "manifest": pkg.manifest, "entry": pkg.entry,
        "modules": mod_json, "device": serde_json::Value::Null,
    });
    std::fs::write(dir.path().join("package.json"), meta.to_string())
        .map_err(|e| format!("write package.json: {e}"))?;
    Ok(dir)
}

#[allow(clippy::too_many_arguments)]
fn fan_out_hir_targets(
    graph: &AnalyzedProgram,
    canonical_entry: &Path,
    cfg: &Config,
    is_multi_file: bool,
    applicable: &[&TargetContract],
    artifacts: &mut Vec<TargetArtifactSet>,
    outcomes: &mut Vec<PreJudgedOutcome>,
) {
    let hir_contracts: Vec<&TargetContract> = applicable
        .iter()
        .copied()
        .filter(|c| is_hir_source_target(&c.target))
        .collect();
    if hir_contracts.is_empty() {
        return;
    }
    let Some(entry_key) = graph.entry.as_ref() else {
        for c in hir_contracts {
            outcomes.push(outcome_fail(
                &c.target,
                "analyze",
                None,
                "missing package entry".to_owned(),
                0,
            ));
        }
        return;
    };
    let entry_unit = &graph.nodes[entry_key].analysis;
    let entry_str = canonical_entry.display().to_string();
    #[cfg(feature = "hir-fhir")]
    let (mut sf_widen, mut sf_nowiden) = (None, None);
    #[cfg(feature = "hir-fhir")]
    let (mut mf_widen, mut mf_nowiden) = (None, None);
    let mut doc_nowiden: Option<Result<String, String>> = None;

    for c in hir_contracts {
        let t0 = Instant::now();
        let name = c.target.as_str();
        if is_multi_file && is_single_file_only_target(name) {
            outcomes.push(PreJudgedOutcome {
                target: name.to_owned(),
                ok: true,
                phase: "not-applicable".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: "single-file-only target on multi-file package".to_owned(),
                timing_ms: 0,
            });
            continue;
        }
        let (view_target, widen) = hir_target_flags(name);
        if let Some(vt) = view_target
            && let Err((class, text)) = view_refusals_for_graph(graph, vt)
        {
            outcomes.push(outcome_fail(
                name,
                "qualify",
                Some(class),
                text,
                elapsed_ms(t0),
            ));
            continue;
        }
        if matches!(name, "c" | "go" | "python" | "rust" | "swift" | "ts")
            && let Err((class, text)) = rational_refusals_for_graph(graph, name)
        {
            outcomes.push(outcome_fail(
                name,
                "qualify",
                Some(class),
                text,
                elapsed_ms(t0),
            ));
            continue;
        }
        if matches!(name, "hir" | "fhir" | "roundtrip") {
            let doc = doc_nowiden.get_or_insert_with(|| {
                radix::services::prepare_portable_hir_package_document(
                    &entry_str, entry_unit, cfg, false,
                )
                .map(|d| d.text)
                .map_err(|d| render_expanded_diagnostics(&d))
            });
            match doc {
                Ok(text) => {
                    artifacts.push(TargetArtifactSet {
                        target: name.to_owned(),
                        entry: format!("main.{}", default_ext(name)),
                        files: vec![ArtifactFile {
                            path: format!("main.{}", default_ext(name)),
                            content: ArtifactContent::Text(text.clone()),
                        }],
                    });
                    outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
                }
                Err(msg) => outcomes.push(outcome_from_emit_err(name, "emit", msg, elapsed_ms(t0))),
            }
            continue;
        }
        let Some(emitter) = faber_emitter_api::get(name) else {
            outcomes.push(outcome_fail(
                name,
                "emit",
                Some(RefusalClass::Never),
                format!("{name} emitter unavailable: not registered in-process"),
                elapsed_ms(t0),
            ));
            continue;
        };
        #[cfg(feature = "hir-fhir")]
        {
            let res = if is_multi_file {
                let slot = if widen {
                    &mut mf_widen
                } else {
                    &mut mf_nowiden
                };
                let sealed = slot.get_or_insert_with(|| build_sealed_package(graph, cfg, widen));
                match sealed {
                    Ok((pkg, arts)) => {
                        if name == "wasm" {
                            stage_package_dir(pkg, arts).and_then(|dir| {
                                emitter
                                    .execute(EmitterRequest {
                                        verb: EmitterVerb::Emit,
                                        input: EmitterInput::PackageDir(dir.path()),
                                        options: EmitterOptions::default(),
                                    })
                                    .map(|p| p.bytes)
                                    .map_err(|e| {
                                        String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()
                                    })
                            })
                        } else if BUILD_FILES_TARGETS.contains(&name) {
                            let pair = (clone_pkg(pkg), arts.clone());
                            emitter
                                .execute(EmitterRequest {
                                    verb: EmitterVerb::BuildFiles,
                                    input: EmitterInput::SealedIr(&pair),
                                    options: EmitterOptions::default(),
                                })
                                .map_err(|e| {
                                    String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()
                                })
                                .and_then(|p| {
                                    let set = parse_package_files_v1(&p.bytes, name)?;
                                    artifacts.push(set);
                                    Ok(Vec::new())
                                })
                        } else {
                            let pair = (clone_pkg(pkg), arts.clone());
                            emitter
                                .execute(EmitterRequest::emit_sealed_ir(&pair))
                                .map(|p| p.bytes)
                                .map_err(|e| {
                                    String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()
                                })
                        }
                    }
                    Err(msg) => Err(msg.clone()),
                }
            } else if SINGLE_FILE_ONLY_HIR_TARGETS.contains(&name) || name == "wasm" {
                let doc = doc_nowiden.get_or_insert_with(|| {
                    radix::services::prepare_portable_hir_package_document(
                        &entry_str, entry_unit, cfg, false,
                    )
                    .map(|d| d.text)
                    .map_err(|d| render_expanded_diagnostics(&d))
                });
                match doc {
                    Ok(text) => emitter
                        .execute(EmitterRequest {
                            verb: EmitterVerb::Emit,
                            input: EmitterInput::Document(text),
                            options: EmitterOptions::default(),
                        })
                        .map(|p| p.bytes)
                        .map_err(|e| String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()),
                    Err(msg) => Err(msg.clone()),
                }
            } else {
                let slot = if widen {
                    &mut sf_widen
                } else {
                    &mut sf_nowiden
                };
                let art = slot.get_or_insert_with(|| {
                    radix::services::prepare_portable_hir_package_artifact(
                        &entry_str, entry_unit, cfg, widen,
                    )
                    .map_err(|d| render_expanded_diagnostics(&d))
                });
                match art {
                    Ok(a) => emitter
                        .execute(EmitterRequest::emit_sealed_ir(a))
                        .map(|p| p.bytes)
                        .map_err(|e| String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()),
                    Err(msg) => Err(msg.clone()),
                }
            };
            match res {
                Ok(bytes) => {
                    if !bytes.is_empty() {
                        let file = format!("main.{}", default_ext(name));
                        let content = match String::from_utf8(bytes) {
                            Ok(s) => ArtifactContent::Text(s),
                            Err(e) => ArtifactContent::Bytes(e.into_bytes()),
                        };
                        artifacts.push(TargetArtifactSet {
                            target: name.to_owned(),
                            entry: file.clone(),
                            files: vec![ArtifactFile {
                                path: file,
                                content,
                            }],
                        });
                    }
                    outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
                }
                Err(msg) => {
                    outcomes.push(outcome_from_emit_err(name, "emit", &msg, elapsed_ms(t0)))
                }
            }
        }
    }
}

#[cfg(feature = "hir-fhir")]
fn clone_pkg(
    p: &radix_hir_fhir::emitter_package::EmitterPackage,
) -> radix_hir_fhir::emitter_package::EmitterPackage {
    use radix_hir_fhir::emitter_package::{
        EmitterImport, EmitterModule, EmitterPackage, EmitterProvider,
    };
    EmitterPackage {
        version: p.version,
        manifest: p.manifest.clone(),
        entry: p.entry.clone(),
        device: p.device.clone(),
        test_focus: p.test_focus.clone(),
        modules: p
            .modules
            .iter()
            .map(|m| EmitterModule {
                source: m.source.clone(),
                segments: m.segments.clone(),
                document: m.document.clone(),
                imports: m
                    .imports
                    .iter()
                    .map(|i| EmitterImport {
                        binding: i.binding.clone(),
                        source: i.source.clone(),
                    })
                    .collect(),
                providers: m
                    .providers
                    .iter()
                    .map(|pr| EmitterProvider {
                        binding: pr.binding.clone(),
                        selective: pr.selective,
                        provider: pr.provider.clone(),
                        module: pr.module.clone(),
                        visibility: pr.visibility.clone(),
                    })
                    .collect(),
                module_digest: m.module_digest.clone(),
                kind: m.kind.clone(),
                owner: m.owner.clone(),
                unit_id: m.unit_id.clone(),
            })
            .collect(),
    }
}

#[allow(clippy::too_many_arguments)]
fn fan_out_mir_targets(
    mut graph: AnalyzedProgram,
    lib_cache: Option<radix::program::library::LibraryInterfaceCache>,
    _canonical_entry: &Path,
    cfg: &Config,
    applicable: &[&TargetContract],
    artifacts: &mut Vec<TargetArtifactSet>,
    outcomes: &mut Vec<PreJudgedOutcome>,
    #[cfg(feature = "lir")] shared_lir_out: &mut Option<radix_lir::Program>,
) -> u64 {
    let targets: Vec<&TargetContract> = applicable
        .iter()
        .copied()
        .filter(|c| is_mir_or_below_target(&c.target))
        .collect();
    if targets.is_empty() {
        return 0;
    }
    let native_cfg = cfg.clone().with_target(Target::MirClif);
    if let Err((class, text)) = view_refusals_for_graph(&graph, Target::MirClif) {
        for c in targets {
            outcomes.push(outcome_fail(
                &c.target,
                "qualify",
                Some(class),
                text.clone(),
                0,
            ));
        }
        return 0;
    }
    if let Err(diags) = qualify::qualify_program(&mut graph, &native_cfg) {
        let text = render_expanded_diagnostics(&diags);
        for c in targets {
            outcomes.push(outcome_from_emit_err(&c.target, "qualify", &text, 0));
        }
        return 0;
    }
    let seams = package::mir::faber_mir_seams();
    let res = radix::program::mir::with_check_lowered_package_mir_qualified(
        &native_cfg,
        graph,
        lib_cache,
        &seams,
        |lowered| {
            #[cfg(feature = "lir")]
            let validated = &lowered.validated;
            for c in &targets {
                if matches!(
                    c.target.as_str(),
                    "mir" | "clif-jit" | "clif" | "interpreter"
                ) {
                    outcomes.push(outcome_ok(&c.target, "check", 0));
                }
            }
            #[cfg(feature = "lir")]
            {
                let lir_targets: Vec<&&TargetContract> = targets
                    .iter()
                    .filter(|c| matches!(c.target.as_str(), "lir" | "isa" | "llvm" | "wasm32"))
                    .collect();
                if !lir_targets.is_empty() {
                    match radix::services::lower_validated_mir_to_lir_program_with_options(
                        validated, None, true,
                    ) {
                        Ok(program) => {
                            let mut lir_doc: Option<String> = None;
                            for c in lir_targets {
                                let name = c.target.as_str();
                                let t0 = Instant::now();
                                if name == "lir" {
                                    let text = lir_doc.get_or_insert_with(|| {
                                        let enc = radix_lir::sexp::encode_canonical(&program);
                                        format!("+++ sexp lir\n{}\n", enc.to_string_pretty())
                                    });
                                    artifacts.push(TargetArtifactSet {
                                        target: name.to_owned(),
                                        entry: "main.fab".to_owned(),
                                        files: vec![ArtifactFile {
                                            path: "main.fab".to_owned(),
                                            content: ArtifactContent::Text(text.clone()),
                                        }],
                                    });
                                    outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
                                    continue;
                                }
                                let Some(emitter) = faber_emitter_api::get(name) else {
                                    outcomes.push(outcome_fail(
                                        name,
                                        "emit",
                                        Some(RefusalClass::Never),
                                        format!("{name} emitter unavailable"),
                                        elapsed_ms(t0),
                                    ));
                                    continue;
                                };
                                let req = if name == "isa" {
                                    let mut r = EmitterRequest::emit_sealed_ir(&program);
                                    r.options.opt = Some(faber_emitter_api::OptMode::None);
                                    r
                                } else {
                                    let text = lir_doc.get_or_insert_with(|| {
                                        let enc = radix_lir::sexp::encode_canonical(&program);
                                        format!("+++ sexp lir\n{}\n", enc.to_string_pretty())
                                    });
                                    EmitterRequest {
                                        verb: EmitterVerb::Emit,
                                        input: EmitterInput::Document(text),
                                        options: EmitterOptions::default(),
                                    }
                                };
                                match emitter.execute(req) {
                                    Ok(p) => {
                                        let file = format!("main.{}", default_ext(name));
                                        let content = match String::from_utf8(p.bytes) {
                                            Ok(s) => ArtifactContent::Text(s),
                                            Err(e) => ArtifactContent::Bytes(e.into_bytes()),
                                        };
                                        artifacts.push(TargetArtifactSet {
                                            target: name.to_owned(),
                                            entry: file.clone(),
                                            files: vec![ArtifactFile {
                                                path: file,
                                                content,
                                            }],
                                        });
                                        outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
                                    }
                                    Err(err) => {
                                        let text = String::from_utf8_lossy(&err.to_stderr_bytes())
                                            .into_owned();
                                        outcomes.push(outcome_from_emit_err(
                                            name,
                                            "emit",
                                            &text,
                                            elapsed_ms(t0),
                                        ));
                                    }
                                }
                            }
                            *shared_lir_out = Some(program);
                        }
                        Err(errs) => {
                            let text = errs.join("\n");
                            for c in lir_targets {
                                outcomes.push(outcome_from_emit_err(&c.target, "lir", &text, 0));
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "kir")]
            fan_out_kir_targets(lowered, cfg, &targets, artifacts, outcomes);
        },
    );
    match res {
        Ok(()) => 1,
        Err(diags) => {
            let text = render_expanded_diagnostics(&diags);
            for c in targets {
                outcomes.push(outcome_from_emit_err(&c.target, "mir", &text, 0));
            }
            0
        }
    }
}

#[cfg(feature = "kir")]
fn fan_out_kir_targets(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    cfg: &Config,
    targets: &[&TargetContract],
    artifacts: &mut Vec<TargetArtifactSet>,
    outcomes: &mut Vec<PreJudgedOutcome>,
) {
    let kir_targets: Vec<&&TargetContract> = targets
        .iter()
        .filter(|c| matches!(c.target.as_str(), "kir" | "metal" | "cuda" | "amd"))
        .collect();
    if kir_targets.is_empty() {
        return;
    }
    let det = if cfg.deterministic_kernels {
        radix_kir::Determinism::Deterministic
    } else {
        radix_kir::Determinism::Bounded
    };
    for c in kir_targets {
        let name = c.target.as_str();
        let profile = match name {
            "metal" => "metal",
            "cuda" => "nvptx-sm80",
            "amd" => "amdgcn-gfx942",
            _ => "cranelift",
        };
        let t0 = Instant::now();
        let Some(ktarget) = radix_kir::Target::builtin(&radix_kir::target::TargetId::new(profile))
        else {
            outcomes.push(outcome_fail(
                name,
                "kir",
                Some(RefusalClass::Never),
                format!("unknown KIR profile `{profile}`"),
                elapsed_ms(t0),
            ));
            continue;
        };
        let built = radix_kir_lower::kir_build::program::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::kir_build::group_options(
                radix_kir_lower::kir_build::shared_gemv_limit(&ktarget),
                radix_kir_lower::kir_build::resident_transpose_policy(&ktarget),
            ),
            None,
        );
        let Some((device, _, _, emissions)) = (match built {
            Ok(opt) => opt,
            Err(d) => {
                outcomes.push(outcome_from_emit_err(
                    name,
                    "kir",
                    &render_expanded_diagnostics(&d),
                    elapsed_ms(t0),
                ));
                continue;
            }
        }) else {
            outcomes.push(outcome_fail(
                name,
                "kir",
                Some(RefusalClass::Never),
                "no device kernels".to_owned(),
                elapsed_ms(t0),
            ));
            continue;
        };
        let mut programs: Vec<(radix_kir::Program, radix_kir::Target)> = Vec::new();
        let mut err_msg = None;
        for (unit, em) in device.kernels.iter().zip(&emissions) {
            match radix_kir_lower::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                unit,
                em,
                &ktarget,
                det,
            ) {
                Ok(classes) => programs.extend(classes.into_iter().map(|p| (p, ktarget.clone()))),
                Err(e) => {
                    err_msg = Some(e.to_string());
                    break;
                }
            }
        }
        if let Some(msg) = err_msg {
            outcomes.push(outcome_from_emit_err(name, "kir", &msg, elapsed_ms(t0)));
            continue;
        }
        if name == "kir" {
            match radix_kir::program_codec::encode_programs(&programs) {
                Ok(text) => {
                    artifacts.push(TargetArtifactSet {
                        target: name.to_owned(),
                        entry: "main.fab".to_owned(),
                        files: vec![ArtifactFile {
                            path: "main.fab".to_owned(),
                            content: ArtifactContent::Text(format!(
                                "+++ toml\n\n+++ sexp kir\n{text}\n"
                            )),
                        }],
                    });
                    outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
                }
                Err(e) => outcomes.push(outcome_from_emit_err(
                    name,
                    "kir",
                    &e.to_string(),
                    elapsed_ms(t0),
                )),
            }
            continue;
        }
        let Some(emitter) = faber_emitter_api::get(name) else {
            outcomes.push(outcome_fail(
                name,
                "emit",
                Some(RefusalClass::Never),
                format!("{name} emitter unavailable"),
                elapsed_ms(t0),
            ));
            continue;
        };
        match emitter.execute(EmitterRequest::emit_sealed_ir(&programs)) {
            Ok(p) => {
                let file = format!("main.{}", default_ext(name));
                let content = match String::from_utf8(p.bytes) {
                    Ok(s) => ArtifactContent::Text(s),
                    Err(e) => ArtifactContent::Bytes(e.into_bytes()),
                };
                artifacts.push(TargetArtifactSet {
                    target: name.to_owned(),
                    entry: file.clone(),
                    files: vec![ArtifactFile {
                        path: file,
                        content,
                    }],
                });
                outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
            }
            Err(err) => outcomes.push(outcome_from_emit_err(
                name,
                "emit",
                &String::from_utf8_lossy(&err.to_stderr_bytes()),
                elapsed_ms(t0),
            )),
        }
    }
}
