//! `+++ sexp lir` document extraction, decoding, validation, and multi-target ISA compilation.

use isa_aarch64::OptLevel;
use isa_elf::emit_x86_64_object;
use isa_macho::emit_arm64_object;
use radix_lir::{FuncId, Program, Target};
use std::collections::BTreeMap;
use std::fmt;

/// Supported native ISA targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetArch {
    AArch64Darwin,
    X86_64Linux,
}

impl TargetArch {
    /// Default target for the current host machine.
    pub const fn host_default() -> Self {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            Self::X86_64Linux
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            Self::AArch64Darwin
        }
    }

    pub fn parse(spec: &str) -> Option<Self> {
        match spec {
            "aarch64-apple-darwin" | "aarch64" | "arm64" => Some(Self::AArch64Darwin),
            "x86_64-unknown-linux-gnu" | "x86_64" | "x86-64" | "amd64" => Some(Self::X86_64Linux),
            _ => None,
        }
    }

    pub const fn triple(self) -> &'static str {
        match self {
            Self::AArch64Darwin => "aarch64-apple-darwin",
            Self::X86_64Linux => "x86_64-unknown-linux-gnu",
        }
    }

    pub fn lir_target(self) -> Target {
        match self {
            Self::AArch64Darwin => Target::aarch64_apple_darwin(),
            Self::X86_64Linux => Target::x86_64_unknown_linux_gnu(),
        }
    }
}

/// Target-agnostic compiled object output.
#[derive(Debug, Clone)]
pub struct CompiledOutput {
    pub arch: TargetArch,
    pub asm: String,
    pub obj_bytes: Vec<u8>,
    pub func_symbols: BTreeMap<FuncId, String>,
}

#[derive(Debug)]
pub enum DocumentError {
    MissingSection(String),
    Codec(String),
    Validation(String),
    Capability(String),
    Lower {
        feature: &'static str,
        message: String,
    },
}

impl From<isa_aarch64::LowerError> for DocumentError {
    fn from(err: isa_aarch64::LowerError) -> Self {
        Self::Lower {
            feature: err.feature,
            message: err.message,
        }
    }
}

impl From<isa_x86_64::LowerError> for DocumentError {
    fn from(err: isa_x86_64::LowerError) -> Self {
        Self::Lower {
            feature: err.feature,
            message: err.message,
        }
    }
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSection(m) => write!(f, "missing LIR section: {m}"),
            Self::Codec(m) => write!(f, "LIR decode failed: {m}"),
            Self::Validation(m) => write!(f, "LIR validation failed: {m}"),
            Self::Capability(m) => write!(f, "target capability refusal: {m}"),
            Self::Lower { feature, message } => {
                write!(f, "unsupported LIR feature `{feature}`: {message}")
            }
        }
    }
}

impl std::error::Error for DocumentError {}

/// Extract the `+++ sexp lir` section from a bundled `.fab` document, or accept a raw `(lir ...)` sexp.
pub fn extract_lir_section(input: &str) -> Result<String, DocumentError> {
    let trimmed = input.trim_start();
    if trimmed.starts_with('(') {
        return Ok(trimmed.to_owned());
    }

    let mut in_lir = false;
    let mut found = false;
    let mut body = String::new();

    for line in input.lines() {
        if let Some(rest) = line.strip_prefix("+++ ") {
            let header = rest.trim();
            if header == "sexp lir" || header.starts_with("sexp lir ") {
                if found {
                    return Err(DocumentError::MissingSection(
                        "duplicate `+++ sexp lir` sections".to_owned(),
                    ));
                }
                in_lir = true;
                found = true;
                continue;
            }
            in_lir = false;
            continue;
        }
        if in_lir {
            body.push_str(line);
            body.push('\n');
        }
    }

    if !found || body.trim().is_empty() {
        return Err(DocumentError::MissingSection(
            "document contains no `+++ sexp lir` section".to_owned(),
        ));
    }
    Ok(body)
}

/// Decode, validate, and capability-check a `+++ sexp lir` payload for the given target.
pub fn decode_and_validate_for_target(
    input: &str,
    arch: TargetArch,
) -> Result<Program, DocumentError> {
    let payload = extract_lir_section(input)?;
    let program = radix_lir::sexp::decode(&payload)
        .map_err(|err| DocumentError::Codec(format!("{err:?}")))?;
    let validated = radix_lir::validate(&program)
        .map_err(|errs| DocumentError::Validation(format!("{errs:?}")))?;

    let target = arch.lir_target();
    let report = radix_lir::capability::report(validated.program(), &target);
    if !report.is_supported() {
        return Err(DocumentError::Capability(report.render()));
    }
    Ok(program)
}

/// Decode, validate, and capability-check a `+++ sexp lir` payload for `aarch64-apple-darwin`.
pub fn decode_and_validate(input: &str) -> Result<Program, DocumentError> {
    decode_and_validate_for_target(input, TargetArch::AArch64Darwin)
}

/// Compile a `+++ sexp lir` document into AArch64 machine code + Mach-O `.o` bytes (default opt).
pub fn compile_to_aarch64(
    input: &str,
) -> Result<(Program, isa_aarch64::CompiledProgram, Vec<u8>), DocumentError> {
    compile_to_aarch64_with_opt(input, OptLevel::Basic)
}

/// Compile a `+++ sexp lir` document for AArch64 at the specified [`OptLevel`].
pub fn compile_to_aarch64_with_opt(
    input: &str,
    opt: OptLevel,
) -> Result<(Program, isa_aarch64::CompiledProgram, Vec<u8>), DocumentError> {
    let program = decode_and_validate_for_target(input, TargetArch::AArch64Darwin)?;
    let (compiled, obj_bytes) = compile_program_to_aarch64_with_opt(&program, opt)?;
    Ok((program, compiled, obj_bytes))
}

/// Compile an already-decoded [`Program`] for AArch64 at the specified [`OptLevel`].
pub fn compile_program_to_aarch64_with_opt(
    program: &Program,
    opt: OptLevel,
) -> Result<(isa_aarch64::CompiledProgram, Vec<u8>), DocumentError> {
    validate_program_for_target(program, TargetArch::AArch64Darwin)?;
    let validated = radix_lir::validate(program)
        .map_err(|errs| DocumentError::Validation(format!("{errs:?}")))?;
    let compiled = isa_aarch64::compile_program_with_opt(&validated, opt)?;
    let obj_bytes = emit_arm64_object(&compiled.macho);
    Ok((compiled, obj_bytes))
}

/// Compile a `+++ sexp lir` document into x86-64 machine code + ELF64 `.o` bytes (default opt).
pub fn compile_to_x86_64(
    input: &str,
) -> Result<(Program, isa_x86_64::CompiledProgram, Vec<u8>), DocumentError> {
    compile_to_x86_64_with_opt(input, OptLevel::Basic)
}

/// Compile a `+++ sexp lir` document for x86-64 Linux at the specified [`OptLevel`].
pub fn compile_to_x86_64_with_opt(
    input: &str,
    opt: OptLevel,
) -> Result<(Program, isa_x86_64::CompiledProgram, Vec<u8>), DocumentError> {
    let program = decode_and_validate_for_target(input, TargetArch::X86_64Linux)?;
    let (compiled, obj_bytes) = compile_program_to_x86_64_with_opt(&program, opt)?;
    Ok((program, compiled, obj_bytes))
}

/// Compile an already-decoded [`Program`] for x86-64 Linux at the specified [`OptLevel`].
pub fn compile_program_to_x86_64_with_opt(
    program: &Program,
    opt: OptLevel,
) -> Result<(isa_x86_64::CompiledProgram, Vec<u8>), DocumentError> {
    validate_program_for_target(program, TargetArch::X86_64Linux)?;
    let validated = radix_lir::validate(program)
        .map_err(|errs| DocumentError::Validation(format!("{errs:?}")))?;
    let x86_opt = match opt {
        OptLevel::None => isa_x86_64::OptLevel::None,
        OptLevel::Basic => isa_x86_64::OptLevel::Basic,
    };
    let compiled = isa_x86_64::compile_program_with_opt(&validated, x86_opt)?;
    let obj_bytes = emit_x86_64_object(&compiled.elf);
    Ok((compiled, obj_bytes))
}

fn validate_program_for_target(program: &Program, arch: TargetArch) -> Result<(), DocumentError> {
    let target = arch.lir_target();
    let report = radix_lir::capability::report(program, &target);
    if !report.is_supported() {
        return Err(DocumentError::Capability(format!("{report:?}")));
    }
    Ok(())
}

/// Compile a `+++ sexp lir` document for any supported [`TargetArch`].
pub fn compile_for_target(
    input: &str,
    arch: TargetArch,
    opt: OptLevel,
) -> Result<(Program, CompiledOutput), DocumentError> {
    let program = decode_and_validate_for_target(input, arch)?;
    let compiled = compile_program_for_target(&program, arch, opt)?;
    Ok((program, compiled))
}

/// Compile an already-decoded [`Program`] for any supported [`TargetArch`].
pub fn compile_program_for_target(
    program: &Program,
    arch: TargetArch,
    opt: OptLevel,
) -> Result<CompiledOutput, DocumentError> {
    match arch {
        TargetArch::AArch64Darwin => {
            let (compiled, obj_bytes) = compile_program_to_aarch64_with_opt(program, opt)?;
            Ok(CompiledOutput {
                arch,
                asm: compiled.asm,
                obj_bytes,
                func_symbols: compiled.func_symbols,
            })
        }
        TargetArch::X86_64Linux => {
            let (compiled, obj_bytes) = compile_program_to_x86_64_with_opt(program, opt)?;
            Ok(CompiledOutput {
                arch,
                asm: compiled.asm,
                obj_bytes,
                func_symbols: compiled.func_symbols,
            })
        }
    }
}
