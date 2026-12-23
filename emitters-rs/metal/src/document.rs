//! `+++ sexp kir` document section extraction, canonical KIR decoding, and Metal MSL emission.

use crate::kir::{MetalModule, MetalPrinter};
use radix_kir::param::ExtentMap;
use radix_kir::printer::{Artifact, PrintError, PrintedStage, Printer};
use radix_kir::program::Scratch;
use radix_kir::program_codec::{ProgramCodecError, decode_program, decode_programs};
use radix_kir::{Program, Target, TargetKind};
use serde::Serialize;
use std::fmt;

/// Error selecting or decoding a `+++ sexp kir` input document.
#[derive(Debug)]
pub enum DocumentError {
    /// Input contained `.fab` section fences (`+++`) but no `+++ sexp kir` section.
    MissingSection(String),
    /// Input was empty or failed canonical KIR S-expression decoding/validation.
    Codec(String),
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSection(msg) | Self::Codec(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for DocumentError {}

impl From<ProgramCodecError> for DocumentError {
    fn from(err: ProgramCodecError) -> Self {
        Self::Codec(err.0)
    }
}

/// Full error surface when turning a `+++ sexp kir` document into Metal MSL.
#[derive(Debug)]
pub enum EmitError {
    /// Document framing or KIR S-expression codec error.
    Document(DocumentError),
    /// Printer refusal, capability mismatch, or validation failure for a program.
    Print { program: String, error: PrintError },
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Document(err) => err.fmt(f),
            Self::Print { program, error } => write!(f, "program `{program}`: {error}"),
        }
    }
}

impl std::error::Error for EmitError {}

impl From<DocumentError> for EmitError {
    fn from(err: DocumentError) -> Self {
        Self::Document(err)
    }
}

/// One printed Metal MSL program and its dispatch metadata.
#[derive(Debug, Clone, Serialize)]
pub struct EmittedProgram {
    /// Logical KIR program name.
    pub name: String,
    /// Target profile identifier carried by the KIR document (e.g. `metal`).
    pub target_id: String,
    /// Printed Apple Metal Shading Language source text.
    pub msl: String,
    /// Checked launch and binding metadata for consumers of the JSON protocol.
    pub dispatch: radix_kir::DispatchRecord,
    /// Stage entry symbols, launch geometry, and parameter bindings.
    #[serde(skip_serializing)]
    pub stages: Vec<PrintedStage>,
    /// Stage entry symbols in order (serializable summary for JSON output).
    pub entries: Vec<String>,
    /// Extent map carried through from the KIR program.
    #[serde(skip_serializing)]
    pub extent_map: ExtentMap,
    /// Scratch buffer declarations referenced by stage bindings.
    #[serde(skip_serializing)]
    pub scratch: Vec<Scratch>,
    /// Human-readable KIR dump for `--kir` inspection mode.
    #[serde(skip_serializing)]
    pub kir_dump: String,
}

/// One program inside a batched Metal MSL library.
#[derive(Debug, Clone, Serialize)]
pub struct EmittedModuleProgram {
    /// Logical KIR program name.
    pub name: String,
    /// Target profile identifier carried by the KIR document (e.g. `metal` or `metal4`).
    pub target_id: String,
    /// Standalone Metal MSL library containing only this program's kernels and helpers.
    pub isolated_msl: String,
    /// Checked launch and binding metadata with module-unique stage entry names.
    pub dispatch: radix_kir::DispatchRecord,
    /// Stage entry symbols in order.
    pub entries: Vec<String>,
    /// First kernel index in the combined library (inclusive).
    pub kernel_start: usize,
    /// Last kernel index in the combined library (exclusive).
    pub kernel_end: usize,
}

/// One batched Metal MSL library holding multiple programs with shared headers and helpers.
#[derive(Debug, Clone, Serialize)]
pub struct EmittedModule {
    /// Combined Apple Metal Shading Language library text.
    pub msl: String,
    /// Every unique stage entry symbol in the combined library.
    pub entries: Vec<String>,
    /// Per-program dispatch records and isolated libraries in input order.
    pub programs: Vec<EmittedModuleProgram>,
}

/// Check whether a `+++` fence header selects the `sexp kir` section.
///
/// Accepts `+++ sexp kir` as well as freshness-stamped headers such as
/// `+++ sexp kir sha256:<digest>`.
fn is_sexp_kir_fence(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("+++") else {
        return false;
    };
    let mut words = rest.split_whitespace();
    matches!((words.next(), words.next()), (Some("sexp"), Some("kir")))
}

/// Check whether a line begins a `.fab` section fence (`+++` followed by EOL or whitespace).
fn is_section_fence(line: &str) -> bool {
    let trimmed = line.trim();
    match trimmed.strip_prefix("+++") {
        Some("") => true,
        Some(rest) => rest.starts_with(char::is_whitespace),
        None => false,
    }
}

/// Extract the `+++ sexp kir` section body from a `.fab` document, or pass
/// through a raw `(kir ...)` / `(kir-programs ...)` S-expression document.
///
/// # Errors
///
/// Returns [`DocumentError::MissingSection`] if the input is empty or contains no
/// `+++ sexp kir` section.
pub fn select_kir_section(input: &str) -> Result<String, DocumentError> {
    let body = if input.starts_with("#!") {
        match input.find('\n') {
            Some(pos) => &input[pos + 1..],
            None => "",
        }
    } else {
        input
    };
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(DocumentError::MissingSection(
            "input document is empty; expected `+++ sexp kir` section or `(kir ...)` S-expression"
                .to_owned(),
        ));
    }

    // Allow direct raw KIR S-expressions without `.fab` fences.
    if trimmed.starts_with("(kir") {
        return Ok(trimmed.to_owned());
    }

    let mut saw_fence = false;
    let mut in_kir = false;
    let mut out = String::new();
    for raw_line in body.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if is_section_fence(line) {
            saw_fence = true;
            if in_kir {
                break;
            }
            if is_sexp_kir_fence(line) {
                in_kir = true;
            }
            continue;
        }
        if in_kir {
            out.push_str(line);
            out.push('\n');
        }
    }

    if !in_kir {
        let msg = if saw_fence {
            "document has no `+++ sexp kir` section"
        } else {
            "expected `+++ sexp kir` section or `(kir ...)` S-expression"
        };
        return Err(DocumentError::MissingSection(msg.to_owned()));
    }

    let extracted = out.trim();
    if extracted.is_empty() {
        return Err(DocumentError::MissingSection(
            "`+++ sexp kir` section is empty".to_owned(),
        ));
    }
    Ok(extracted.to_owned())
}

/// Decode a `+++ sexp kir` document (single `(kir ...)` or `(kir-programs ...)` collection).
///
/// # Errors
///
/// Returns [`DocumentError`] if the KIR section is missing or fails S-expression decoding.
pub fn decode_kir_document(input: &str) -> Result<Vec<(Program, Target)>, DocumentError> {
    let section = select_kir_section(input)?;
    let trimmed = section.trim();
    if trimmed.starts_with("(kir-programs") {
        Ok(decode_programs(trimmed)?)
    } else if trimmed.starts_with("(kir") {
        Ok(vec![decode_program(trimmed)?])
    } else {
        Err(DocumentError::Codec(
            "expected top-level `(kir ...)` or `(kir-programs ...)` S-expression".to_owned(),
        ))
    }
}

/// Print one loadable Metal MSL library with shared headers, helpers, and unique entry names.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails, a target descriptor is not Metal,
/// or the Metal printer refuses a program.
pub fn emit_msl_module(input: &str, include_kir: bool) -> Result<String, EmitError> {
    let decoded = decode_kir_document(input)?;
    emit_msl_programs(&decoded, include_kir)
}

/// Print one loadable Metal MSL library from already-decoded KIR programs.
///
/// # Errors
///
/// Returns [`EmitError`] if a target descriptor is not Metal or the Metal printer refuses a program.
pub fn emit_msl_programs(
    decoded: &[(Program, Target)],
    include_kir: bool,
) -> Result<String, EmitError> {
    let printer = MetalPrinter;
    let mut module = MetalModule::default();
    let mut text = String::new();
    for (program, descriptor) in decoded {
        if descriptor.kind != TargetKind::Metal {
            return Err(EmitError::Print {
                program: program.name.clone(),
                error: PrintError::unsupported("target descriptor is not Metal", "metal"),
            });
        }
        if include_kir {
            text.push_str("// === KIR (");
            text.push_str(&program.name);
            text.push_str(") ===\n");
            for line in radix_kir::dump::dump(program).lines() {
                text.push_str("// ");
                text.push_str(line);
                text.push('\n');
            }
        }
        printer
            .print_into(&mut module, program, descriptor)
            .map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error,
            })?;
    }
    text.push_str(&module.text());
    Ok(text)
}

/// Decode a `+++ sexp kir` document and emit Metal MSL for every embedded program.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails or the Metal printer refuses any program.
pub fn emit_metal_document(input: &str) -> Result<Vec<EmittedProgram>, EmitError> {
    emit_metal_document_with_taken(input, &[])
}

/// Decode a `+++ sexp kir` document and emit Metal MSL for every embedded program,
/// disambiguating stage entry names against `taken`.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails or the Metal printer refuses any program.
pub fn emit_metal_document_with_taken(
    input: &str,
    taken: &[String],
) -> Result<Vec<EmittedProgram>, EmitError> {
    let programs = decode_kir_document(input)?;
    emit_metal_programs_with_taken(&programs, taken)
}

/// Emit Metal MSL for already-decoded KIR programs, disambiguating stage entry names against `taken`.
///
/// # Errors
///
/// Returns [`EmitError`] if the Metal printer refuses any program.
pub fn emit_metal_programs_with_taken(
    programs: &[(Program, Target)],
    taken: &[String],
) -> Result<Vec<EmittedProgram>, EmitError> {
    let printer = MetalPrinter;
    let mut emitted = Vec::with_capacity(programs.len());
    for (program, target) in programs {
        let output = if taken.is_empty() {
            printer.print(program, target)
        } else {
            let mut module = MetalModule::with_taken_entries(taken.iter().cloned());
            printer
                .print_into(&mut module, program, target)
                .map(|mut printed| {
                    printed.artifact = Artifact::Text(module.text());
                    printed
                })
        }
        .map_err(|error| EmitError::Print {
            program: program.name.clone(),
            error,
        })?;
        let dispatch =
            radix_kir::DispatchRecord::new(program, &output).map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error: PrintError::internal(error.to_string(), "metal"),
            })?;
        let msl = match output.artifact {
            Artifact::Text(text) => text,
            Artifact::Bytes(_) => {
                return Err(EmitError::Print {
                    program: program.name.clone(),
                    error: PrintError::internal("Metal printer returned binary artifact", "metal"),
                });
            }
        };
        let entries = output.stages.iter().map(|s| s.entry.clone()).collect();
        let kir_dump = radix_kir::dump::dump(program);
        emitted.push(EmittedProgram {
            name: program.name.clone(),
            target_id: target.id.0.clone(),
            msl,
            dispatch,
            stages: output.stages,
            entries,
            extent_map: output.extent_map,
            scratch: output.scratch,
            kir_dump,
        });
    }
    Ok(emitted)
}

/// Decode a `+++ sexp kir` document and emit one combined Metal MSL library plus
/// per-program dispatch metadata and isolated per-program libraries.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails, a target descriptor is not Metal,
/// or the Metal printer refuses any program.
pub fn emit_metal_module(input: &str) -> Result<EmittedModule, EmitError> {
    emit_metal_module_with_taken(input, &[])
}

/// Decode a `+++ sexp kir` document and emit one combined Metal MSL library,
/// disambiguating stage entry names against `taken`.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails, a target descriptor is not Metal,
/// or the Metal printer refuses any program.
pub fn emit_metal_module_with_taken(
    input: &str,
    taken: &[String],
) -> Result<EmittedModule, EmitError> {
    let decoded = decode_kir_document(input)?;
    emit_metal_module_programs_with_taken(&decoded, taken)
}

/// Emit one combined Metal MSL library from already-decoded KIR programs.
///
/// # Errors
///
/// Returns [`EmitError`] if a target descriptor is not Metal or the Metal printer refuses any program.
pub fn emit_metal_module_programs_with_taken(
    decoded: &[(Program, Target)],
    taken: &[String],
) -> Result<EmittedModule, EmitError> {
    let printer = MetalPrinter;
    let mut module = MetalModule::with_taken_entries(taken.iter().cloned());
    let mut programs = Vec::with_capacity(decoded.len());
    let mut emitted_entries = Vec::new();
    for (program, target) in decoded {
        if target.kind != TargetKind::Metal {
            return Err(EmitError::Print {
                program: program.name.clone(),
                error: PrintError::unsupported("target descriptor is not Metal", "metal"),
            });
        }
        let kernel_start = module.kernel_count();
        let output = printer
            .print_into(&mut module, program, target)
            .map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error,
            })?;
        let dispatch =
            radix_kir::DispatchRecord::new(program, &output).map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error: PrintError::internal(error.to_string(), "metal"),
            })?;
        let kernel_end = module.kernel_count();
        let entries: Vec<String> = output.stages.iter().map(|s| s.entry.clone()).collect();
        emitted_entries.extend(entries.iter().cloned());
        let isolated_msl = module.text_of(kernel_start..kernel_end);
        programs.push(EmittedModuleProgram {
            name: program.name.clone(),
            target_id: target.id.0.clone(),
            isolated_msl,
            dispatch,
            entries,
            kernel_start,
            kernel_end,
        });
    }
    Ok(EmittedModule {
        msl: module.text(),
        entries: emitted_entries,
        programs,
    })
}
