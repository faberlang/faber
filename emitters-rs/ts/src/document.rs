use radix_hir_fhir::loaded::{LoadedUnit, load_sexp};
#[derive(Debug)]
pub enum DocumentError {
    MissingSection(String),
    DuplicateSection(String),
    Codec(String),
}
impl From<radix_hir_fhir::HirArtifactError> for DocumentError {
    fn from(e: radix_hir_fhir::HirArtifactError) -> Self {
        Self::Codec(e.to_string())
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
