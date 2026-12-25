//! Pure CLI provider logic for the `radix-lir-oracle` differential runner.
//!
//! Decodes canonical `+++ sexp lir` documents, validates them, resolves exported
//! integer-signature entries, runs [`crate::run_for_target`] under [`Target::wasm32`],
//! and formats stdout/stderr/exit codes according to the wasmtime-canonical scalar contract.

use crate::{NoopHost, OracleError, Outcome, run_for_target};
use radix_lir::semantics::Scalar;
use radix_lir::{EntryKind, Target, Ty, ValidatedLir, sexp, validate};
use std::fmt;

/// Protocol version printed by `radix-lir-oracle --version`.
pub const VERSION_LINE: &str = "radix-lir-oracle 1";

/// Exit code for successful version output or returned function values.
pub const EXIT_OK: u8 = 0;

/// Exit code for usage, decode, validation, signature, argument, or oracle errors.
pub const EXIT_ERROR: u8 = 2;

/// Exit code when the invoked LIR function terminates with a program trap.
pub const EXIT_TRAP: u8 = 3;

const USAGE: &str =
    "usage: radix-lir-oracle --version | radix-lir-oracle <lir-path> <export> [decimal-args...]";

/// Parsed command-line action for `radix-lir-oracle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Version,
    Invoke {
        lir_path: String,
        export: String,
        args: Vec<String>,
    },
}

/// Complete stdout, stderr, and exit-code outcome produced by the provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOutput {
    pub exit_code: u8,
    pub stdout: String,
    pub stderr: String,
}

/// Errors reported by the provider with exit code [`EXIT_ERROR`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    Decode(String),
    Validate(String),
    UnknownExport(String),
    MissingFunction(String),
    ArityMismatch {
        export: String,
        expected: usize,
        actual: usize,
    },
    UnsupportedType {
        export: String,
        ty: Ty,
    },
    MalformedArg {
        token: String,
    },
    Oracle(OracleError),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(msg) => write!(f, "decode failed: {msg}"),
            Self::Validate(msg) => write!(f, "validation failed: {msg}"),
            Self::UnknownExport(name) => write!(f, "unknown export `{name}`"),
            Self::MissingFunction(name) => write!(f, "missing function for export `{name}`"),
            Self::ArityMismatch {
                export,
                expected,
                actual,
            } => write!(
                f,
                "arity mismatch for `{export}`: expected {expected}, got {actual}"
            ),
            Self::UnsupportedType { export, ty } => {
                write!(f, "unsupported type `{ty}` in export `{export}`")
            }
            Self::MalformedArg { token } => write!(f, "malformed integer argument `{token}`"),
            Self::Oracle(err) => write!(f, "oracle error: {err}"),
        }
    }
}

impl std::error::Error for ProviderError {}

/// Construct the `--version` output (`radix-lir-oracle 1\n`, exit 0).
pub fn version_output() -> CliOutput {
    CliOutput {
        exit_code: EXIT_OK,
        stdout: format!("{VERSION_LINE}\n"),
        stderr: String::new(),
    }
}

/// Construct an error output with empty stdout, `error: ...\n` stderr, and exit code 2.
pub fn error_output(msg: impl fmt::Display) -> CliOutput {
    CliOutput {
        exit_code: EXIT_ERROR,
        stdout: String::new(),
        stderr: format!("error: {msg}\n"),
    }
}

/// Parse CLI arguments (excluding `argv[0]`).
///
/// # Errors
/// Returns a usage message if the argument list does not match the contract.
pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.first().map(String::as_str) == Some("--version") {
        if args.len() == 1 {
            return Ok(CliAction::Version);
        }
        return Err(USAGE.to_owned());
    }
    if args.len() < 2 {
        return Err(USAGE.to_owned());
    }
    Ok(CliAction::Invoke {
        lir_path: args[0].clone(),
        export: args[1].clone(),
        args: args[2..].to_vec(),
    })
}

fn ensure_supported_ty(export: &str, ty: Ty) -> Result<(), ProviderError> {
    match ty {
        Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::I128 => Ok(()),
        Ty::F32 | Ty::F64 | Ty::Ptr | Ty::V128(_) => Err(ProviderError::UnsupportedType {
            export: export.to_owned(),
            ty,
        }),
    }
}

/// Parse a decimal `i128` argument token and wrap/truncate it to `ty`.
///
/// # Errors
/// Returns [`ProviderError::MalformedArg`] on non-decimal or overflowing tokens, or
/// [`ProviderError::UnsupportedType`] if `ty` is not an integer scalar.
#[allow(clippy::cast_possible_truncation)]
pub fn parse_arg_token(export: &str, token: &str, ty: Ty) -> Result<Scalar, ProviderError> {
    ensure_supported_ty(export, ty)?;
    let parsed = token
        .parse::<i128>()
        .map_err(|_| ProviderError::MalformedArg {
            token: token.to_owned(),
        })?;
    match ty {
        Ty::I8 => Ok(Scalar::I8(parsed as i8)),
        Ty::I16 => Ok(Scalar::I16(parsed as i16)),
        Ty::I32 => Ok(Scalar::I32(parsed as i32)),
        Ty::I64 => Ok(Scalar::I64(parsed as i64)),
        Ty::I128 => Ok(Scalar::I128(parsed)),
        Ty::F32 | Ty::F64 | Ty::Ptr | Ty::V128(_) => Err(ProviderError::UnsupportedType {
            export: export.to_owned(),
            ty,
        }),
    }
}

/// Format an integer scalar result using wasmtime-canonical output rules:
/// `I8` and `I16` render as unsigned decimal; `I32`, `I64`, and `I128` render as signed decimal.
///
/// # Errors
/// Returns [`ProviderError::UnsupportedType`] if `scalar` is not an integer scalar.
pub fn format_scalar(export: &str, scalar: Scalar) -> Result<String, ProviderError> {
    match scalar {
        Scalar::I8(v) => Ok(v.cast_unsigned().to_string()),
        Scalar::I16(v) => Ok(v.cast_unsigned().to_string()),
        Scalar::I32(v) => Ok(v.to_string()),
        Scalar::I64(v) => Ok(v.to_string()),
        Scalar::I128(v) => Ok(v.to_string()),
        other => Err(ProviderError::UnsupportedType {
            export: export.to_owned(),
            ty: other.ty(),
        }),
    }
}

/// Resolve `export`, validate argument arity and types, and run it under [`Target::wasm32`].
///
/// # Errors
/// Returns [`ProviderError`] for unknown/non-export entries, unsupported types, bad arguments,
/// or oracle execution errors.
pub fn invoke(
    validated: &ValidatedLir<'_>,
    export: &str,
    arg_tokens: &[String],
) -> Result<Outcome, ProviderError> {
    let program = validated.program();
    let entry = program
        .entries
        .iter()
        .find(|e| e.name == export && e.kind == EntryKind::Export)
        .ok_or_else(|| ProviderError::UnknownExport(export.to_owned()))?;
    let func = program
        .function(entry.func)
        .ok_or_else(|| ProviderError::MissingFunction(export.to_owned()))?;

    if arg_tokens.len() != func.sig.params.len() {
        return Err(ProviderError::ArityMismatch {
            export: export.to_owned(),
            expected: func.sig.params.len(),
            actual: arg_tokens.len(),
        });
    }

    for &ty in &func.sig.params {
        ensure_supported_ty(export, ty)?;
    }
    for &ty in &func.sig.rets {
        ensure_supported_ty(export, ty)?;
    }

    let args = func
        .sig
        .params
        .iter()
        .zip(arg_tokens)
        .map(|(&ty, token)| parse_arg_token(export, token, ty))
        .collect::<Result<Vec<_>, _>>()?;

    let mut host = NoopHost;
    run_for_target(validated, &Target::wasm32(), func.id, &args, &mut host)
        .map_err(ProviderError::Oracle)
}

/// Format an oracle [`Outcome`] into [`CliOutput`].
///
/// # Errors
/// Returns [`ProviderError::UnsupportedType`] if a returned scalar is not an integer.
pub fn format_outcome(export: &str, outcome: &Outcome) -> Result<CliOutput, ProviderError> {
    match outcome {
        Outcome::Returned(vals) if vals.is_empty() => Ok(CliOutput {
            exit_code: EXIT_OK,
            stdout: "returned\n".to_owned(),
            stderr: String::new(),
        }),
        Outcome::Returned(vals) => {
            let formatted = vals
                .iter()
                .map(|&v| format_scalar(export, v))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CliOutput {
                exit_code: EXIT_OK,
                stdout: format!("returned {}\n", formatted.join(" ")),
                stderr: String::new(),
            })
        }
        Outcome::Trapped { kind, .. } => Ok(CliOutput {
            exit_code: EXIT_TRAP,
            stdout: format!("trap {}\n", kind.name()),
            stderr: String::new(),
        }),
    }
}

/// Decode, validate, execute, and format a LIR document invocation.
pub fn execute_text(source: &str, export: &str, arg_tokens: &[String]) -> CliOutput {
    let program = match sexp::decode(source) {
        Ok(p) => p,
        Err(err) => return error_output(ProviderError::Decode(err.to_string())),
    };
    let validated = match validate(&program) {
        Ok(v) => v,
        Err(errs) => {
            let joined = errs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ");
            return error_output(ProviderError::Validate(joined));
        }
    };
    match invoke(&validated, export, arg_tokens).and_then(|out| format_outcome(export, &out)) {
        Ok(output) => output,
        Err(err) => error_output(err),
    }
}

#[cfg(test)]
#[path = "provider_test.rs"]
mod tests;
