//! HIR target fan-out, sealed package construction, and `wasm` `PackageDir` staging.

use super::super::super::RefusalClass;
use super::super::super::manifest::TargetContract;
use super::super::super::unified_targets::{rational_refusals_for_graph, view_refusals_for_graph};
use super::super::in_process_check;
use super::super::protocol::{
    ArtifactContent, ArtifactFile, PreJudgedOutcome, TargetArtifactSet, Tier,
};
use super::{
    BUILD_FILES_TARGETS, SINGLE_FILE_ONLY_HIR_TARGETS, elapsed_ms, hir_target_flags,
    is_hir_source_target, is_single_file_only_target, outcome_fail, outcome_from_emit_err,
    outcome_ok, parse_package_files_v1,
};
use faber_cli::emitter_protocol::faber_emitter_api::{
    self, EmitterInput, EmitterOptions, EmitterRequest, EmitterVerb,
};
use radix::module::diagnostics::render_expanded_diagnostics;
use radix::module::driver::Config;
use radix::program::analyze::AnalyzedProgram;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

pub(super) fn default_ext(target: &str) -> &'static str {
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
        "llvm" | "amd" => "ll",
        "metal" => "metal",
        "cuda" => "ptx",
        "sexp" => "rkt",
        "stablehlo" => "mlir",
        "hir" | "fhir" | "mir" | "lir" | "kir" => "fab",
        _ => "out",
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
pub(super) fn fan_out_hir_targets(
    graph: &AnalyzedProgram,
    canonical_entry: &Path,
    cfg: &Config,
    tier: Tier,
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
        if let Some(outcome) =
            in_process_check::check_special_hir_target(name, tier, canonical_entry, entry_unit, cfg)
        {
            outcomes.push(outcome);
            continue;
        }
        if matches!(name, "hir" | "fhir" | "roundtrip" | "faber") {
            let doc = doc_nowiden.get_or_insert_with(|| {
                radix::services::prepare_portable_hir_package_document(
                    &entry_str, entry_unit, cfg, false,
                )
                .map(|d| d.text)
                .map_err(|d| render_expanded_diagnostics(&d))
            });
            match doc {
                Ok(_) => outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0))),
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
            enum HirEmitOutput {
                Artifact(TargetArtifactSet),
                Bytes(Vec<u8>),
            }
            let res: Result<HirEmitOutput, String> = if is_multi_file {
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
                                    .map(|p| HirEmitOutput::Bytes(p.bytes))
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
                                    parse_package_files_v1(&p.bytes, name)
                                        .map(HirEmitOutput::Artifact)
                                })
                        } else {
                            let pair = (clone_pkg(pkg), arts.clone());
                            emitter
                                .execute(EmitterRequest::emit_sealed_ir(&pair))
                                .map(|p| HirEmitOutput::Bytes(p.bytes))
                                .map_err(|e| {
                                    String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()
                                })
                        }
                    }
                    Err(msg) => Err(msg.clone()),
                }
            } else if name == "stablehlo" {
                #[cfg(feature = "device")]
                {
                    std::fs::read_to_string(canonical_entry)
                        .map_err(|e| format!("cannot read AIR source: {e}"))
                        .and_then(|source| {
                            radix::services::emit_portable_air_document(
                                &entry_str,
                                &source,
                                cfg.clone(),
                            )
                            .map_err(|d| d.join("\n"))
                        })
                        .and_then(|air| {
                            emitter
                                .execute(EmitterRequest {
                                    verb: EmitterVerb::Emit,
                                    input: EmitterInput::Document(&air.text),
                                    options: EmitterOptions::default(),
                                })
                                .map(|p| HirEmitOutput::Bytes(p.bytes))
                                .map_err(|e| {
                                    String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()
                                })
                        })
                }
                #[cfg(not(feature = "device"))]
                {
                    outcomes.push(outcome_fail(
                        name,
                        "emit",
                        Some(RefusalClass::Never),
                        "stablehlo emitter unavailable: built without `device` feature".to_owned(),
                        elapsed_ms(t0),
                    ));
                    continue;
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
                        .map(|p| HirEmitOutput::Bytes(p.bytes))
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
                        .map(|p| HirEmitOutput::Bytes(p.bytes))
                        .map_err(|e| String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned()),
                    Err(msg) => Err(msg.clone()),
                }
            };
            match res {
                Ok(HirEmitOutput::Artifact(set)) => artifacts.push(set),
                Ok(HirEmitOutput::Bytes(bytes))
                    if tier == Tier::Check && in_process_check::is_artifact_check_target(name) =>
                {
                    outcomes.push(in_process_check::check_outcome(
                        name,
                        "check",
                        in_process_check::verify_emitted_artifact(name, &bytes),
                        elapsed_ms(t0),
                    ));
                }
                Ok(HirEmitOutput::Bytes(bytes)) if bytes.is_empty() => {
                    outcomes.push(outcome_ok(name, "emit", elapsed_ms(t0)));
                }
                Ok(HirEmitOutput::Bytes(bytes)) => {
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
                Err(msg) => {
                    outcomes.push(outcome_from_emit_err(name, "emit", &msg, elapsed_ms(t0)))
                }
            }
        }
    }
}
