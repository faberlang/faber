//! In-process `faber-emit-c` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use radix_hir_fhir::HirArtifact;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};
use serde::Serialize;

use std::collections::BTreeMap;

use crate::build::{
    BuildError, build_c_document, build_c_emitter_package, build_c_loaded_unit, build_c_package_dir,
};
use crate::document::{EmitError, emit_c_document, emit_c_loaded_unit};
use crate::package::{emit_c_package, emit_c_package_dir};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_UNAVAILABLE,
    EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `c` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "c"
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match request.verb {
            EmitterVerb::Emit => run_emit(request),
            EmitterVerb::Build => run_build(request),
            EmitterVerb::BuildFiles => run_build_files(request),
        }
    }
}

#[derive(Serialize)]
struct JsonEmitOutput {
    target: &'static str,
    code: String,
}

fn refusal_error(refusal: &Refusal, status: u8) -> EmitterError {
    EmitterError::Refusal(EmitterRefusal {
        status,
        kind: refusal.kind.to_owned(),
        category: refusal.category.clone(),
        issue: refusal.issue.clone(),
        target: refusal.target.to_owned(),
        shape: refusal.shape.clone(),
        message: refusal.message.clone(),
    })
}

fn emit_error(error: &EmitError) -> EmitterError {
    let status = match error {
        EmitError::Document(_) => EXIT_DATA_ERROR,
        EmitError::Codegen(_) => EXIT_TARGET_REFUSAL,
    };
    let (refusal, _) = Refusal::from_emit_error(error);
    refusal_error(&refusal, status)
}

fn build_error(err: &BuildError) -> EmitterError {
    match err {
        BuildError::Emit(emit_err) => emit_error(emit_err),
        BuildError::ToolchainUnavailable(msg) => refusal_error(
            &Refusal::build("c_compiler_unavailable", "toolchain", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::CompileFailed(msg) => refusal_error(
            &Refusal::build("c_compile_failed", "compile", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::LinkFailed(msg) => refusal_error(
            &Refusal::build("c_link_failed", "link", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::Io(msg) => refusal_error(
            &Refusal::build("c_build_io_error", "io", msg),
            EXIT_IO_ERROR,
        ),
    }
}

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let code = match request.input {
        EmitterInput::Document(doc) => emit_c_document(doc).map(|out| out.code),
        EmitterInput::PackageDir(dir) => emit_c_package_dir(dir).map(|out| out.render_combined()),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                emit_c_loaded_unit(unit).map(|out| out.code)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|unit| emit_c_loaded_unit(&unit).map(|out| out.code))
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                emit_c_package(package, units).map(|out| out.render_combined())
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|units| emit_c_package(package, &units).map(|out| out.render_combined()))
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`c` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                    ),
                    EXIT_USAGE,
                ));
            }
        }
    }
    .map_err(|err| emit_error(&err))?;

    let rendered = match request.options.output_format {
        OutputFormat::Json => {
            let payload = JsonEmitOutput { target: "c", code };
            let text = serde_json::to_string_pretty(&payload).map_err(|err| {
                refusal_error(
                    &Refusal::io(format!("failed to serialize output: {err}")),
                    EXIT_IO_ERROR,
                )
            })?;
            format!("{text}\n")
        }
        OutputFormat::Default => code,
        other => {
            return Err(refusal_error(
                &Refusal::usage(format!("unsupported output format `{other:?}` for `c`")),
                EXIT_USAGE,
            ));
        }
    };

    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let built = match request.input {
        EmitterInput::Document(doc) => build_c_document(doc),
        EmitterInput::PackageDir(dir) => build_c_package_dir(dir),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                build_c_loaded_unit(unit)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| {
                        BuildError::Emit(EmitError::Document(crate::document::DocumentError::from(
                            err,
                        )))
                    })
                    .and_then(|unit| build_c_loaded_unit(&unit))
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                build_c_emitter_package(package, units)
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| {
                        BuildError::Emit(EmitError::Document(crate::document::DocumentError::from(
                            err,
                        )))
                    })
                    .and_then(|units| build_c_emitter_package(package, &units))
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`c` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                    ),
                    EXIT_USAGE,
                ));
            }
        }
    }
    .map_err(|err| build_error(&err))?;

    Ok(EmitterPayload::executable(built.bytes))
}

#[derive(Serialize)]
struct PackageFileArtifact {
    path: String,
    text: String,
}

#[derive(Serialize)]
struct PackageFilesBundle {
    entry: String,
    files: Vec<PackageFileArtifact>,
}

fn serialize_c_package_files(
    output: crate::package::CPackageOutput,
) -> Result<EmitterPayload, EmitterError> {
    let mut by_path: BTreeMap<String, String> = BTreeMap::new();
    let mut entry = None;
    for unit in output.units {
        if unit.is_entry {
            if entry.replace(unit.file.clone()).is_some() {
                return Err(refusal_error(
                    &Refusal::new(
                        "section",
                        "package_c_duplicate_entry",
                        "package",
                        "package C build produced multiple entry units",
                    ),
                    EXIT_DATA_ERROR,
                ));
            }
        }
        if by_path.insert(unit.file.clone(), unit.code).is_some() {
            return Err(refusal_error(
                &Refusal::new(
                    "section",
                    "package_c_unit_file_collision",
                    "package",
                    format!("duplicate C package output path `{}`", unit.file),
                ),
                EXIT_DATA_ERROR,
            ));
        }
    }
    let Some(entry) = entry else {
        return Err(refusal_error(
            &Refusal::new(
                "section",
                "package_c_entry_missing",
                "package",
                "package C build produced no entry unit",
            ),
            EXIT_DATA_ERROR,
        ));
    };
    let files = by_path
        .into_iter()
        .map(|(path, text)| PackageFileArtifact { path, text })
        .collect();
    let mut serialized =
        serde_json::to_string(&PackageFilesBundle { entry, files }).map_err(|err| {
            refusal_error(
                &Refusal::io(format!("failed to serialize package bundle: {err}")),
                EXIT_IO_ERROR,
            )
        })?;
    serialized.push('\n');
    Ok(EmitterPayload::text(serialized))
}

fn run_build_files(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let output = match request.input {
        EmitterInput::PackageDir(dir) => emit_c_package_dir(dir),
        EmitterInput::SealedIr(ir) => {
            if let Some((package, units)) = ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>() {
                emit_c_package(package, units)
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|units| emit_c_package(package, &units))
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`c build-files` sealed IR requires `(EmitterPackage, Vec<LoadedUnit>)` or `(EmitterPackage, Vec<HirArtifact>)`",
                    ),
                    EXIT_USAGE,
                ));
            }
        }
        EmitterInput::Document(_) => {
            return Err(refusal_error(
                &Refusal::usage("`build-files` requires a package input"),
                EXIT_USAGE,
            ));
        }
    }
    .map_err(|err| emit_error(&err))?;

    serialize_c_package_files(output)
}

#[cfg(test)]
#[path = "in_process_build_files_test.rs"]
mod build_files_tests;
