//! `+++ sexp hir` document framing, decoding via `radix-hir-fhir`, and C emission.

use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::HirModule;
use radix_hir_fhir::loaded::{LoadedUnit, load_sexp};
use radix_hir_fhir::{CallableDisciplineKeyWire as Key, HirArtifactError};
use radix_target::Target;
use std::fmt;

/// Error selecting or decoding a `+++ sexp hir` input document.
#[derive(Debug)]
pub enum DocumentError {
    /// Input was empty or contained no `+++ sexp hir` section.
    MissingSection(String),
    /// Input contained more than one `+++ sexp hir` section.
    DuplicateSection(String),
    /// Input failed canonical HIR S-expression decoding, schema check, or reconstruction.
    Codec(String),
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSection(msg) | Self::DuplicateSection(msg) | Self::Codec(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for DocumentError {}

impl From<HirArtifactError> for DocumentError {
    fn from(err: HirArtifactError) -> Self {
        Self::Codec(err.to_string())
    }
}

/// Full error surface when turning a `+++ sexp hir` document into C source.
#[derive(Debug)]
pub enum EmitError {
    /// Document framing or HIR S-expression codec error.
    Document(DocumentError),
    /// C target refusal or codegen failure.
    Codegen(CodegenError),
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Document(err) => err.fmt(f),
            Self::Codegen(err) => f.write_str(&err.message),
        }
    }
}

impl std::error::Error for EmitError {}

impl From<DocumentError> for EmitError {
    fn from(err: DocumentError) -> Self {
        Self::Document(err)
    }
}

impl From<CodegenError> for EmitError {
    fn from(err: CodegenError) -> Self {
        Self::Codegen(err)
    }
}

/// Check whether a `+++` fence header selects the `sexp hir` section.
///
/// Accepts `+++ sexp hir` as well as freshness-stamped headers such as
/// `+++ sexp hir sha256:<digest>`.
fn is_sexp_hir_fence(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("+++") else {
        return false;
    };
    let mut words = rest.split_whitespace();
    matches!((words.next(), words.next()), (Some("sexp"), Some("hir")))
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

/// Extract the `+++ sexp hir` section body from a `.fab` document, or pass
/// through a raw `(hir ...)` S-expression document.
///
/// # Errors
///
/// Returns `DocumentError::MissingSection` if the input is empty or lacks a
/// `+++ sexp hir` section, or `DocumentError::DuplicateSection` if multiple
/// `+++ sexp hir` sections are present.
pub fn select_hir_section(input: &str) -> Result<String, DocumentError> {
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
            "input document is empty; expected `+++ sexp hir` section or HIR S-expression"
                .to_owned(),
        ));
    }

    // Allow raw HIR S-expressions without `.fab` fences.
    if trimmed.starts_with('(') {
        return Ok(trimmed.to_owned());
    }

    let mut saw_fence = false;
    let mut in_hir = false;
    let mut found_hir = false;
    let mut out = String::new();
    for raw_line in body.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if is_section_fence(line) {
            saw_fence = true;
            if in_hir {
                in_hir = false;
            }
            if is_sexp_hir_fence(line) {
                if found_hir {
                    return Err(DocumentError::DuplicateSection(
                        "document contains multiple `+++ sexp hir` sections".to_owned(),
                    ));
                }
                found_hir = true;
                in_hir = true;
            }
            continue;
        }
        if in_hir {
            out.push_str(line);
            out.push('\n');
        }
    }

    if !found_hir {
        let msg = if saw_fence {
            "document has no `+++ sexp hir` section"
        } else {
            "expected `+++ sexp hir` section or HIR S-expression"
        };
        return Err(DocumentError::MissingSection(msg.to_owned()));
    }

    let extracted = out.trim();
    if extracted.is_empty() {
        return Err(DocumentError::MissingSection(
            "`+++ sexp hir` section is empty".to_owned(),
        ));
    }
    Ok(extracted.to_owned())
}

/// Decode a `+++ sexp hir` document into a validated `LoadedUnit`.
///
/// # Errors
///
/// Returns `DocumentError` if the section is missing/duplicated or fails
/// `radix_hir_fhir::loaded::load_sexp` decoding and integrity checks.
pub fn decode_hir_document(input: &str) -> Result<LoadedUnit, DocumentError> {
    let section = select_hir_section(input)?;
    Ok(load_sexp(&section)?)
}

/// Run C target admission gates on one decoded unit and return the pruned HIR.
pub(crate) fn check_c_admission(unit: &LoadedUnit) -> Result<HirModule, CodegenError> {
    let hir = unit
        .artifact
        .hir
        .without_unavailable_declarations(&unit.interner);
    radix_codegen_shared::reject_hir_errors(&hir)?;
    radix_codegen_shared::reject_rational_route(&unit.types, "c", false)?;
    radix_codegen_shared::reject_bits_type(&unit.types, Target::HirC)?;
    radix_codegen_shared::reject_pages_type(&unit.types, Target::HirC)?;
    radix_codegen_shared::reject_non_native_int_type(&unit.types, Target::HirC)?;
    radix_codegen_shared::reject_complex_type(&unit.types, Target::HirC)?;
    radix_codegen_shared::reject_param_float_type(&unit.types, Target::HirC)?;
    radix_codegen_shared::reject_param_decimal_type(&unit.types, Target::HirC)?;
    radix_codegen_shared::reject_ledger_type(&unit.types, Target::HirC)?;
    let mut routes = Vec::new();
    radix_codegen_shared::collect_ad_routes(&hir, &unit.interner, &mut routes);
    radix_codegen_shared::reject_unsupported_leaf(&routes, Target::HirC)?;
    Ok(hir.into_owned())
}

/// Construct a `CCodegen` configured with all portable semantic side-tables from `unit`.
pub(crate) fn configure_codegen<'a>(
    hir: &'a HirModule,
    unit: &'a LoadedUnit,
) -> crate::CCodegen<'a> {
    let mut emitter = crate::CCodegen::new(hir, &unit.interner);
    emitter.set_display_tokens(unit.display_tokens.clone());
    emitter.set_discard_binding_exprs(unit.artifact.discard_binding_exprs.iter().copied());
    emitter.set_word_routes(
        unit.tensor_edge_policies
            .word_routes
            .iter()
            .map(|(site, route)| (*site, *route)),
    );
    let mut static_defs = Vec::new();
    for row in &unit.artifact.callable_discipline {
        if !row.settled_static {
            continue;
        }
        match row.key {
            Key::Function(id) => static_defs.push(id),
            Key::Method(owner, name) => {
                if let Some(method) =
                    hir.items
                        .iter()
                        .find(|i| i.def_id == owner)
                        .and_then(|i| match &i.kind {
                            radix_hir::HirItemKind::Struct(s) => {
                                s.methods.iter().find(|m| m.func.name == name)
                            }
                            _ => None,
                        })
                {
                    static_defs.push(method.def_id);
                }
            }
            _ => {}
        }
    }
    emitter.set_static_functions(static_defs);
    emitter.set_static_closures(unit.artifact.callable_discipline.iter().filter_map(|row| {
        match row.key {
            Key::Closure(id) if row.settled_static => Some(id),
            _ => None,
        }
    }));
    emitter
}

/// Emit a validated portable unit using the C backend.
///
/// # Errors
///
/// Returns `EmitError` if the document cannot be decoded or fails C admission/codegen.
pub fn emit_c_document(input: &str) -> Result<crate::COutput, EmitError> {
    let unit = decode_hir_document(input)?;
    emit_c_loaded_unit(&unit)
}

/// Emit an already-decoded [`LoadedUnit`] using the C backend.
///
/// # Errors
///
/// Returns `EmitError` if the unit fails C admission or codegen.
pub fn emit_c_loaded_unit(unit: &LoadedUnit) -> Result<crate::COutput, EmitError> {
    let hir = check_c_admission(unit)?;
    let mut emitter = configure_codegen(&hir, unit);
    if let Some(cli) = &unit.cli_program {
        let command_def = |command: &radix_codegen_shared::cli_ir::CliCommand| {
            hir.items.iter().find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(func) if func.name == command.function_symbol => {
                    Some(item.def_id)
                }
                _ => None,
            })
        };
        emitter.set_cli_plan(crate::build_cli_plan(cli, &command_def)?);
        Ok(emitter.generate_cli_unit(&hir, &unit.types)?)
    } else {
        Ok(emitter.generate(&hir, &unit.types, &unit.interner)?)
    }
}
