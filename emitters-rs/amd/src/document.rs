//! `+++ sexp kir` document section extraction, canonical KIR decoding, and AMD LLVM emission.

use radix_kir::param::ExtentMap;
use radix_kir::printer::{Artifact, PrintError, PrintedStage, Printer};
use radix_kir::program::Scratch;
use radix_kir::program_codec::{ProgramCodecError, decode_program, decode_programs};
use radix_kir::{Program, Target};
use radix_kir_llvm::LlvmPrinter;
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

/// Full error surface when turning a `+++ sexp kir` document into AMD LLVM IR.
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

/// One printed AMD LLVM program and its dispatch metadata.
#[derive(Debug, Clone, Serialize)]
pub struct EmittedProgram {
    /// Logical KIR program name.
    pub name: String,
    /// Target profile identifier carried by the KIR document (e.g. `amdgcn-gfx942`).
    pub target_id: String,
    /// Printed AMDGCN LLVM IR text.
    pub llvm_ir: String,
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

/// Print one LLVM IR module for all programs in the document.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails, a target descriptor differs from `amdgcn-gfx942`,
/// or the LLVM printer refuses any program.
pub fn emit_llvm_module(input: &str, include_kir: bool) -> Result<String, EmitError> {
    let programs = decode_kir_document(input)?;
    emit_llvm_programs(&programs, include_kir)
}

/// Print one LLVM IR module from already-decoded KIR programs, sharing the
/// preamble, declarations, helpers, kernel attribute group, and a unique entry
/// namespace.
///
/// # Errors
///
/// Returns [`EmitError`] if a target descriptor differs from `amdgcn-gfx942` or printing fails.
pub fn emit_llvm_programs(
    decoded: &[(Program, Target)],
    include_kir: bool,
) -> Result<String, EmitError> {
    let target = Target::amdgcn_gfx942();
    let mut programs = Vec::with_capacity(decoded.len());
    let mut text = String::new();
    for (program, descriptor) in decoded {
        if descriptor != &target {
            return Err(EmitError::Print {
                program: program.name.clone(),
                error: PrintError::unsupported(
                    "target descriptor differs from amdgcn-gfx942",
                    "amd",
                ),
            });
        }
        if include_kir {
            text.push_str("; === KIR (");
            text.push_str(&program.name);
            text.push_str(") ===\n");
            for line in radix_kir::dump::dump(program).lines() {
                text.push_str("; ");
                text.push_str(line);
                text.push('\n');
            }
        }
        programs.push(program);
    }
    let module = LlvmPrinter::amdgcn_gfx942()
        .print_programs(&programs, &target)
        .map_err(|error| EmitError::Print {
            program: if programs.len() == 1 {
                programs[0].name.clone()
            } else {
                "module".into()
            },
            error,
        })?;
    text.push_str(&module);
    Ok(text)
}

/// Decode and print each AMD program, preserving dispatch metadata.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails, a target descriptor differs from `amdgcn-gfx942`,
/// or the LLVM printer refuses any program.
pub fn emit_amd_document(input: &str) -> Result<Vec<EmittedProgram>, EmitError> {
    let decoded = decode_kir_document(input)?;
    emit_amd_programs(&decoded)
}

/// Print already-decoded AMD KIR programs to LLVM IR, preserving dispatch metadata.
///
/// # Errors
///
/// Returns [`EmitError`] if a target descriptor differs from `amdgcn-gfx942` or printing fails.
pub fn emit_amd_programs(decoded: &[(Program, Target)]) -> Result<Vec<EmittedProgram>, EmitError> {
    let mut emitted = Vec::new();
    for (program, target) in decoded {
        if target != &Target::amdgcn_gfx942() {
            return Err(EmitError::Print {
                program: program.name.clone(),
                error: PrintError::unsupported(
                    "target descriptor differs from amdgcn-gfx942",
                    "amd",
                ),
            });
        }
        let output = LlvmPrinter::amdgcn_gfx942()
            .print(program, target)
            .map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error,
            })?;
        let dispatch =
            radix_kir::DispatchRecord::new(program, &output).map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error: PrintError::internal(error.to_string(), "amd"),
            })?;
        let llvm_ir = match output.artifact {
            Artifact::Text(text) => text,
            Artifact::Bytes(_) => {
                return Err(EmitError::Print {
                    program: program.name.clone(),
                    error: PrintError::internal("LLVM printer returned binary", "amd"),
                });
            }
        };
        emitted.push(EmittedProgram {
            name: program.name.clone(),
            target_id: target.id.0.clone(),
            llvm_ir,
            dispatch,
            entries: output.stages.iter().map(|s| s.entry.clone()).collect(),
            stages: output.stages,
            extent_map: output.extent_map,
            scratch: output.scratch,
            kir_dump: radix_kir::dump::dump(program),
        });
    }
    Ok(emitted)
}

/// One direct machine-code image and its checked launch record.
#[derive(Debug, Serialize)]
pub struct DirectProgram {
    pub name: String,
    pub target_id: String,
    pub hsaco: Vec<u8>,
    pub dispatch: radix_kir::DispatchRecord,
}

/// Produce direct `gfx942` code objects; no LLVM fallback is attempted.
///
/// # Errors
///
/// Returns [`EmitError`] if decoding fails, a target descriptor differs from `amdgcn-gfx942`,
/// or the direct `gfx942` printer refuses any program.
pub fn emit_direct_document(input: &str) -> Result<Vec<DirectProgram>, EmitError> {
    let decoded = decode_kir_document(input)?;
    emit_direct_programs(&decoded)
}

/// Produce direct `gfx942` code objects from already-decoded KIR programs.
///
/// # Errors
///
/// Returns [`EmitError`] if a target descriptor differs from `amdgcn-gfx942` or printing fails.
pub fn emit_direct_programs(
    decoded: &[(Program, Target)],
) -> Result<Vec<DirectProgram>, EmitError> {
    let mut result = Vec::new();
    for (program, target) in decoded {
        if target != &Target::amdgcn_gfx942() {
            return Err(EmitError::Print {
                program: program.name.clone(),
                error: PrintError::unsupported(
                    "target descriptor differs from amdgcn-gfx942",
                    "amd",
                ),
            });
        }
        let output = radix_amd_gfx942::AmdDirectPrinter::gfx942()
            .print(program, target)
            .map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error,
            })?;
        let dispatch =
            radix_kir::DispatchRecord::new(program, &output).map_err(|error| EmitError::Print {
                program: program.name.clone(),
                error: PrintError::internal(error.to_string(), "amd"),
            })?;
        let hsaco = match output.artifact {
            Artifact::Bytes(bytes) => bytes,
            Artifact::Text(_) => {
                return Err(EmitError::Print {
                    program: program.name.clone(),
                    error: PrintError::internal("direct printer returned text", "amd"),
                });
            }
        };
        result.push(DirectProgram {
            name: program.name.clone(),
            target_id: target.id.0.clone(),
            hsaco,
            dispatch,
        });
    }
    Ok(result)
}
