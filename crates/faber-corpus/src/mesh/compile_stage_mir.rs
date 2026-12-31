//! Shared MIR, LIR, and per-profile KIR fan-out for [`super::compile_stage`].

use super::super::super::RefusalClass;
use super::super::super::manifest::TargetContract;
use super::super::super::unified_targets::view_refusals_for_graph;
use super::super::in_process_check;
use super::super::protocol::{
    ArtifactContent, ArtifactFile, PreJudgedOutcome, TargetArtifactSet, Tier,
};
use super::{
    default_ext, elapsed_ms, execute_emitter_isolated, is_mir_or_below_target, outcome_fail,
    outcome_from_emit_err, outcome_ok, render_case_diagnostics,
};
use faber_cli_core::emitter_protocol::faber_emitter_api::{
    self, EmitterInput, EmitterOptions, EmitterRequest, EmitterVerb,
};
use faber_cli_core::package;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix::program::analyze::AnalyzedProgram;
use radix::program::qualify;
use std::path::Path;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn fan_out_mir_targets(
    mut graph: AnalyzedProgram,
    lib_cache: Option<radix::program::library::LibraryInterfaceCache>,
    canonical_entry: &Path,
    cfg: &Config,
    tier: Tier,
    is_multi_file: bool,
    applicable: &[&TargetContract],
    hir_doc_nowiden: &mut Option<Result<String, String>>,
    #[cfg_attr(not(any(feature = "lir", feature = "kir")), allow(unused_variables))]
    artifacts: &mut Vec<TargetArtifactSet>,
    outcomes: &mut Vec<PreJudgedOutcome>,
    #[cfg(feature = "lir")] shared_lir_out: &mut Option<radix_lir::Program>,
) -> u64 {
    let mut targets: Vec<&TargetContract> = applicable
        .iter()
        .copied()
        .filter(|c| is_mir_or_below_target(&c.target))
        .collect();
    if is_multi_file {
        targets.retain(|c| {
            if c.target == "basic" {
                outcomes.push(PreJudgedOutcome {
                    target: c.target.clone(),
                    ok: true,
                    phase: "not-applicable".to_owned(),
                    refusal_class: None,
                    refusal_feature: None,
                    diagnostics: "single-file-only target on multi-file package".to_owned(),
                    timing_ms: 0,
                });
                false
            } else {
                true
            }
        });
    }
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
    if !is_multi_file && targets.iter().any(|c| c.target == "basic") && hir_doc_nowiden.is_none() {
        if let Some(entry_key) = graph.entry.as_ref() {
            let entry_unit = &graph.nodes[entry_key].analysis;
            let entry_str = canonical_entry.display().to_string();
            *hir_doc_nowiden = Some(
                radix::services::prepare_portable_hir_package_document(
                    &entry_str, entry_unit, cfg, false,
                )
                .map(|d| d.text)
                .map_err(|d| render_case_diagnostics(&d, cfg)),
            );
        } else {
            *hir_doc_nowiden = Some(Err("missing package entry".to_owned()));
        }
    }
    if let Err(diags) = qualify::qualify_program(&mut graph, &native_cfg) {
        let text = render_case_diagnostics(&diags, &native_cfg);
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
            for c in &targets {
                if matches!(
                    c.target.as_str(),
                    "mir" | "clif-jit" | "clif" | "interpreter"
                ) {
                    let o = if tier == Tier::Check {
                        in_process_check::check_mir_target(&c.target, lowered)
                    } else {
                        outcome_ok(&c.target, "check", 0)
                    };
                    outcomes.push(o);
                }
            }
            #[cfg(feature = "lir")]
            fan_out_lir_targets(
                &lowered.validated,
                tier,
                &targets,
                artifacts,
                outcomes,
                shared_lir_out,
            );
            #[cfg(not(feature = "lir"))]
            emit_unavailable_lir_outcomes(&targets, outcomes);
            #[cfg(feature = "kir")]
            fan_out_kir_targets(lowered, cfg, tier, &targets, artifacts, outcomes);
            #[cfg(not(feature = "kir"))]
            emit_unavailable_kir_outcomes(&targets, outcomes);
            fan_out_mir_doc_targets(
                lowered,
                tier,
                hir_doc_nowiden.as_ref(),
                &targets,
                artifacts,
                outcomes,
            );
        },
    );
    match res {
        Ok(()) => 1,
        Err(diags) => {
            let text = render_case_diagnostics(&diags, &native_cfg);
            for c in targets {
                outcomes.push(outcome_from_emit_err(&c.target, "mir", &text, 0));
            }
            0
        }
    }
}

#[cfg(not(feature = "lir"))]
fn emit_unavailable_lir_outcomes(
    targets: &[&TargetContract],
    outcomes: &mut Vec<PreJudgedOutcome>,
) {
    for c in targets {
        if matches!(c.target.as_str(), "lir" | "isa" | "llvm" | "wasm32") {
            outcomes.push(outcome_fail(
                &c.target,
                "emit",
                Some(RefusalClass::Never),
                format!(
                    "{} emitter unavailable: built without `lir` feature",
                    c.target
                ),
                0,
            ));
        }
    }
}

#[cfg(not(feature = "kir"))]
fn emit_unavailable_kir_outcomes(
    targets: &[&TargetContract],
    outcomes: &mut Vec<PreJudgedOutcome>,
) {
    for c in targets {
        if matches!(c.target.as_str(), "kir" | "metal" | "cuda" | "amd") {
            outcomes.push(outcome_fail(
                &c.target,
                "emit",
                Some(RefusalClass::Never),
                format!(
                    "{} emitter unavailable: built without `kir` feature",
                    c.target
                ),
                0,
            ));
        }
    }
}

fn fan_out_mir_doc_targets(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    tier: Tier,
    hir_doc_nowiden: Option<&Result<String, String>>,
    targets: &[&TargetContract],
    artifacts: &mut Vec<TargetArtifactSet>,
    outcomes: &mut Vec<PreJudgedOutcome>,
) {
    let doc_targets: Vec<&str> = targets
        .iter()
        .map(|c| c.target.as_str())
        .filter(|t| matches!(*t, "sexp" | "basic"))
        .collect();
    if doc_targets.is_empty() {
        return;
    }
    let mut mir_body: Option<Result<String, String>> = None;
    for name in doc_targets {
        let t0 = Instant::now();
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
        let body = mir_body.get_or_insert_with(|| {
            radix_mir::sexp::serde_codec::encode_arena_document(
                lowered.validated.program(),
                lowered.validated.validation(),
            )
            .map_err(|err| err.to_string())
        });
        let body = match body {
            Ok(text) => text,
            Err(msg) => {
                outcomes.push(outcome_from_emit_err(name, "mir", msg, elapsed_ms(t0)));
                continue;
            }
        };
        let doc = if name == "basic" {
            let hir_doc = match hir_doc_nowiden {
                Some(Ok(text)) => text,
                Some(Err(msg)) => {
                    outcomes.push(outcome_from_emit_err(name, "emit", msg, elapsed_ms(t0)));
                    continue;
                }
                None => {
                    outcomes.push(outcome_fail(
                        name,
                        "emit",
                        None,
                        "missing portable HIR document for basic target".to_owned(),
                        elapsed_ms(t0),
                    ));
                    continue;
                }
            };
            format!("{}\n\n+++ sexp mir\n{body}\n", hir_doc.trim_end())
        } else {
            format!("+++ toml\n\n+++ sexp mir\n{body}\n")
        };
        match execute_emitter_isolated(
            emitter,
            EmitterRequest {
                verb: EmitterVerb::Emit,
                input: EmitterInput::Document(&doc),
                options: EmitterOptions::default(),
            },
        ) {
            Ok(p) if name == "basic" && tier == Tier::Check => {
                outcomes.push(in_process_check::check_outcome(
                    name,
                    "check",
                    in_process_check::verify_emitted_artifact(name, &p.bytes),
                    elapsed_ms(t0),
                ));
            }
            Ok(p) if name == "sexp" && p.bytes.is_empty() => {
                outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
            }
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
            }
            Err(msg) => outcomes.push(outcome_from_emit_err(name, "emit", &msg, elapsed_ms(t0))),
        }
    }
}

#[cfg(feature = "lir")]
fn fan_out_lir_targets(
    validated: &radix_mir::ValidatedMir<'_>,
    tier: Tier,
    targets: &[&TargetContract],
    artifacts: &mut Vec<TargetArtifactSet>,
    outcomes: &mut Vec<PreJudgedOutcome>,
    shared_lir_out: &mut Option<radix_lir::Program>,
) {
    let lir_targets: Vec<&&TargetContract> = targets
        .iter()
        .filter(|c| matches!(c.target.as_str(), "lir" | "isa" | "llvm" | "wasm32"))
        .collect();
    if lir_targets.is_empty() {
        return;
    }
    let program = match radix::services::lower_validated_mir_to_lir_program_with_options(
        validated, None, true,
    ) {
        Ok(program) => program,
        Err(errs) => {
            let text = errs.join("\n");
            for c in lir_targets {
                outcomes.push(outcome_from_emit_err(&c.target, "lir", &text, 0));
            }
            return;
        }
    };
    let mut lir_doc: Option<String> = None;
    for c in lir_targets {
        let name = c.target.as_str();
        let t0 = Instant::now();
        if name == "lir" {
            let outcome = if tier == Tier::Check {
                in_process_check::check_outcome(
                    name,
                    "check",
                    in_process_check::verify_lir_program(&program),
                    elapsed_ms(t0),
                )
            } else {
                outcome_ok(name, "emit", elapsed_ms(t0))
            };
            outcomes.push(outcome);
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
        match execute_emitter_isolated(emitter, req) {
            Ok(p) => {
                if tier == Tier::Check && in_process_check::is_artifact_check_target(name) {
                    let check = if name == "isa" {
                        in_process_check::verify_isa_artifact(
                            &p.bytes,
                            !program.functions.is_empty(),
                        )
                    } else {
                        in_process_check::verify_emitted_artifact(name, &p.bytes)
                    };
                    outcomes.push(in_process_check::check_outcome(
                        name,
                        "check",
                        check,
                        elapsed_ms(t0),
                    ));
                    continue;
                }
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
            }
            Err(text) => {
                outcomes.push(outcome_from_emit_err(name, "emit", &text, elapsed_ms(t0)));
            }
        }
    }
    *shared_lir_out = Some(program);
}

#[cfg(feature = "kir")]
fn fan_out_kir_targets(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    cfg: &Config,
    tier: Tier,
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
                    &render_case_diagnostics(&d, cfg),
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
            let outcome = if tier == Tier::Check {
                in_process_check::check_outcome(
                    name,
                    "check",
                    in_process_check::verify_kir_programs(&programs),
                    elapsed_ms(t0),
                )
            } else {
                outcome_ok(name, "emit", elapsed_ms(t0))
            };
            outcomes.push(outcome);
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
        match execute_emitter_isolated(emitter, EmitterRequest::emit_sealed_ir(&programs)) {
            Ok(p) => {
                if tier == Tier::Check && in_process_check::is_artifact_check_target(name) {
                    outcomes.push(in_process_check::check_outcome(
                        name,
                        "check",
                        in_process_check::verify_emitted_artifact(name, &p.bytes),
                        elapsed_ms(t0),
                    ));
                    continue;
                }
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
            }
            Err(msg) => outcomes.push(outcome_from_emit_err(name, "emit", &msg, elapsed_ms(t0))),
        }
    }
}
