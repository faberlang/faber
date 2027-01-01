//! Single-pass multi-target IR/emit stage for the FCH1 mesh-reactor corpus runner.
//!
//! Analyzes each eligible [`ManifestCase`] **once** in portable `Target::HirFhir` mode (or reuses
//! verified `V2Store` cache entries via [`super::cache`]), evaluates emitter initializers once,
//! fans out across HIR targets via [`compile_stage_hir`], and lowers **one** shared
//! `ValidatedMir` / `radix_lir::Program` / per-profile KIR bundle via [`compile_stage_mir`].
//!
//! Verifies `dispatched_reanalyses == 0` across every dispatched branch and never mutates global
//! `CONFIGURED_LIBRARY_HOME`.

#[path = "compile_stage_hir.rs"]
mod compile_stage_hir;
#[path = "compile_stage_mir.rs"]
mod compile_stage_mir;
#[cfg(test)]
#[path = "compile_stage_test.rs"]
mod compile_stage_test;

use self::compile_stage_hir::{default_ext, fan_out_hir_targets};
use self::compile_stage_mir::fan_out_mir_targets;
use super::super::RefusalClass;
use super::super::manifest::{ManifestCase, ResolvedOutcome, TargetApplicability, TargetContract};
use super::super::unified_targets::{
    EmitBytesOutcome, classify_text_emit_error, parse_capability_refusal,
};
use super::cache::{self, CacheProfile, CacheStatus, CacheTelemetry};
use super::protocol::{
    ArtifactContent, ArtifactFile, CompileCaseRequest, CompileCaseResponse, PreJudgedOutcome,
    TargetArtifactSet,
};
use faber_cli_core::emitter_protocol::faber_emitter_api::{
    EmitterError, EmitterPayload, EmitterRequest, InProcessEmitter,
};
use faber_cli_core::package;
use radix::module::codegen::Target;
use radix::module::diagnostics::{
    Diagnostic, render_expanded_diagnostics, render_expanded_diagnostics_with_pack,
};
use radix::module::driver::{Config, DiagnosticPolicy};
use radix::module::locale::LocalePack;
use radix::program::analyze;
use radix::program::qualify;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

/// Targets whose multi-file packages invoke `EmitterVerb::BuildFiles` (`package_files_v1`).
pub(super) const BUILD_FILES_TARGETS: &[&str] = &["c", "ts", "go", "python"];
/// Single-file-only Stage-2 / Document HIR emitters (`supports_package: false`).
pub(super) const SINGLE_FILE_ONLY_HIR_TARGETS: &[&str] = &[
    "wgsl",
    "fortran",
    "haskell",
    "odin",
    "pascal",
    "cobol",
    "evm",
    "blood",
    "stablehlo",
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

pub(super) fn outcome_ok(target: &str, phase: &str, timing_ms: u64) -> PreJudgedOutcome {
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

pub(super) fn outcome_fail(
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

pub(super) fn outcome_from_emit_err(
    target: &str,
    phase: &str,
    text: &str,
    timing_ms: u64,
) -> PreJudgedOutcome {
    match classify_text_emit_error(text) {
        EmitBytesOutcome::Refused { class, diagnostics } => PreJudgedOutcome {
            refusal_feature: parse_capability_refusal(&diagnostics).map(|(name, _)| name),
            ..outcome_fail(target, phase, Some(class), diagnostics, timing_ms)
        },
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

/// Render an [`EmitterError`] so structured refusals retain both `error[E1765]` and JSON lines.
pub(super) fn format_emitter_error(err: &EmitterError) -> String {
    let bytes = err.to_stderr_bytes();
    let raw = String::from_utf8_lossy(&bytes);
    if matches!(err, EmitterError::Refusal(_)) {
        format!("error[E1765] codegen\n{raw}")
    } else {
        raw.into_owned()
    }
}

/// Extract a human-readable message from a caught panic payload.
pub(super) fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

/// Execute an in-process emitter while isolating panics to the failing target.
pub(super) fn execute_emitter_isolated(
    emitter: &dyn InProcessEmitter,
    req: EmitterRequest<'_>,
) -> Result<EmitterPayload, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| emitter.execute(req))) {
        Ok(Ok(payload)) => Ok(payload),
        Ok(Err(err)) => Err(format_emitter_error(&err)),
        Err(payload) => Err(format!(
            "emitter panicked: {}",
            panic_payload_message(payload)
        )),
    }
}

pub(super) fn is_single_file_only_target(target: &str) -> bool {
    matches!(target, "roundtrip" | "faber" | "air" | "basic")
        || SINGLE_FILE_ONLY_HIR_TARGETS.contains(&target)
}

pub(super) fn is_hir_source_target(target: &str) -> bool {
    matches!(
        target,
        "c" | "go"
            | "python"
            | "rust"
            | "swift"
            | "ts"
            | "wasm"
            | "hir"
            | "fhir"
            | "roundtrip"
            | "faber"
            | "air"
    ) || SINGLE_FILE_ONLY_HIR_TARGETS.contains(&target)
}

pub(super) fn is_mir_or_below_target(target: &str) -> bool {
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
            | "sexp"
            | "basic"
    )
}

pub(super) fn hir_target_flags(target: &str) -> (Option<Target>, bool) {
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

pub(super) fn elapsed_ms(started: Instant) -> u64 {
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

/// Render expanded diagnostics using `cfg.locale_pack` (falling back to embedded `"en"` so
/// interpolated prose and fragment tokens match `faber run` / `faber check`).
pub(super) fn render_case_diagnostics(diags: &[Diagnostic], cfg: &Config) -> String {
    if diags.is_empty() {
        return String::new();
    }
    static EN_PACK: OnceLock<Option<LocalePack>> = OnceLock::new();
    let pack = cfg.locale_pack.as_ref().or_else(|| {
        EN_PACK
            .get_or_init(|| package::embedded_conversion_locale_pack("en").ok())
            .as_ref()
    });
    if let Some(pack) = pack
        && let Ok(rendered) = render_expanded_diagnostics_with_pack(diags, pack)
    {
        return rendered;
    }
    render_expanded_diagnostics(diags)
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
        match contract.applicability_on_device(&stage_cfg.device) {
            TargetApplicability::Applicable => applicable.push(contract),
            TargetApplicability::NotApplicable { reason } => outcomes.push(PreJudgedOutcome {
                target: name.to_owned(),
                ok: true,
                phase: "not-applicable".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: reason.unwrap_or("not applicable").to_owned(),
                timing_ms: 0,
            }),
        }
    }

    if entry.test_only
        && applicable
            .iter()
            .all(|c| matches!(c.outcome, ResolvedOutcome::Pass))
    {
        for c in applicable {
            outcomes.push(PreJudgedOutcome {
                target: c.target.clone(),
                ok: true,
                phase: "not-applicable".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: "test-only case".to_owned(),
                timing_ms: 0,
            });
        }
        return finish_case(
            req, artifacts, outcomes, 0, 0, 0, 0, false, None, started, None,
        );
    }

    if applicable.is_empty() {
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
            let text = render_case_diagnostics(&diags, &cfg);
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
        let text = render_case_diagnostics(&diags, &cfg);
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

    // Ignore synthetic external-provider edges inserted by V2Store multi-provider reconstruction
    // under `.carried/`; only real local package edges make a case multi-file.
    let is_multi_file = (!canonical_entry.is_file() && graph.spec.manifest_backed)
        || graph.nodes.keys().any(|id| {
            graph.imports.local_edges(id).iter().any(|(_, tid)| {
                graph.nodes.get(tid).is_some_and(|target| {
                    !target
                        .path
                        .components()
                        .any(|c| c.as_os_str() == ".carried")
                })
            })
        });
    let mut dispatched_reanalyses: u64 = 0;

    // Phase 1: HIR targets (measured to guarantee dispatched_reanalyses == 0).
    let mut hir_doc_nowiden: Option<Result<String, String>> = None;
    let ((), hir_counts) = analyze::phase_counts::measure(|| {
        fan_out_hir_targets(
            &graph,
            &canonical_entry,
            &cfg,
            req.tier,
            is_multi_file,
            &applicable,
            &mut hir_doc_nowiden,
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
                req.tier,
                is_multi_file,
                &applicable,
                &mut hir_doc_nowiden,
                &mut artifacts,
                &mut outcomes,
                #[cfg(feature = "lir")]
                &mut shared_lir_program,
            )
        });
        shared_mir_lowerings = mir_count;
        dispatched_reanalyses += mir_counts.modules_analyzed;
    }

    // Defensively close any applicable target not routed into outcomes or artifacts.
    for c in &applicable {
        let handled = outcomes.iter().any(|o| o.target == c.target)
            || artifacts.iter().any(|a| a.target == c.target);
        if !handled {
            outcomes.push(outcome_fail(
                &c.target,
                "emit",
                Some(RefusalClass::Never),
                format!(
                    "{} emitter unavailable: unsupported in mesh compile stage",
                    c.target
                ),
                0,
            ));
        }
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
