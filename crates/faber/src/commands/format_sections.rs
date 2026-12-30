//! Stable section ordering and inter-section separator handling for `faber format`.
//!
//! The driver owns the language-level section reader. This module only treats complete marker
//! blocks as opaque bytes, classifies the section headings it knows, and stable-sorts known runs.
//! Unknown headings are anchors: no section crosses one, and the caller reports them.

use radix::module::driver::section_rank;

#[derive(Debug)]
struct Block<'a> {
    marker: Option<&'a str>,
    content: &'a str,
    rank: Option<u8>,
}

/// Put recognized sections in canonical order and return headings the formatter cannot rank.
///
/// Section payloads are borrowed verbatim from the input. At every section boundary exactly one
/// empty physical line is removed from the preceding payload and reintroduced as the separator;
/// all earlier blank lines remain payload. An initial code prefix is the implicit `faber` block.
pub(super) fn canonicalize_sections(source: &str) -> (String, Vec<String>) {
    if source.starts_with("#!") {
        let shebang_end = source.find('\n').map_or(source.len(), |idx| idx + 1);
        let (rest, unknown) = canonicalize_sections_body(&source[shebang_end..]);
        let mut output = String::with_capacity(shebang_end + rest.len());
        output.push_str(&source[..shebang_end]);
        output.push_str(&rest);
        return (output, unknown);
    }
    canonicalize_sections_body(source)
}

fn canonicalize_sections_body(source: &str) -> (String, Vec<String>) {
    let markers = radix::module::driver::section_marker_lines(source);
    if markers.is_empty() {
        return (source.to_owned(), Vec::new());
    }

    let mut blocks = Vec::with_capacity(markers.len() + 1);
    if markers[0].0 > 0 {
        let prefix = &source[..markers[0].0];
        blocks.push(Block {
            marker: None,
            content: &source[..without_separator(source, 0, markers[0].0)],
            // EDGE: a marker-less leading program has no `+++ faber` header and `+++ toml`
            // can never follow code, so rank 0 keeps it ahead of `+++ latex explain` (rank 2)
            // rather than letting another section sort in front of it and absorb its bytes.
            rank: Some(0),
        });
        if prefix.trim().is_empty() {
            // Leading trivia before the first marker is invalid in most section forms, but it is
            // still opaque bytes here and must not be lost by a formatter helper.
            if let Some(block) = blocks.last_mut() {
                block.rank = None;
            }
        }
    }

    for (index, (start, header_end, marker)) in markers.iter().copied().enumerate() {
        let next_start = markers.get(index + 1).map_or(source.len(), |entry| entry.0);
        let content_end = if index + 1 < markers.len() {
            without_separator(source, header_end, next_start)
        } else {
            next_start
        };
        blocks.push(Block {
            marker: Some(&source[start..header_end]),
            content: &source[header_end..content_end],
            rank: section_rank(marker),
        });
    }

    let unknown = blocks
        .iter()
        .filter_map(|block| block.marker.filter(|_| block.rank.is_none()))
        .map(|marker| marker.trim_end_matches(['\r', '\n']).to_owned())
        .collect::<Vec<_>>();

    // Unknown blocks are fixed anchors. Stable sorting each known run keeps every unknown in
    // place relative to its neighbours, without moving or discarding any opaque payload.
    let mut run_start = 0;
    while run_start < blocks.len() {
        if blocks[run_start].rank.is_none() {
            run_start += 1;
            continue;
        }
        let mut run_end = run_start + 1;
        while run_end < blocks.len() && blocks[run_end].rank.is_some() {
            run_end += 1;
        }
        blocks[run_start..run_end].sort_by_key(|block| block.rank.unwrap_or(u8::MAX));
        run_start = run_end;
    }

    let mut output = String::with_capacity(source.len() + blocks.len() * 2);
    for (index, block) in blocks.iter().enumerate() {
        if index > 0 {
            if !output.ends_with('\n') {
                output.push('\n');
            }
            output.push('\n');
        }
        if let Some(marker) = block.marker {
            output.push_str(marker);
        }
        output.push_str(block.content);
    }

    (output, unknown)
}

/// Remove complete validated IR marker blocks, including those before the program.
pub(super) fn drop_ir_sections(source: &str) -> String {
    let markers = radix::module::driver::section_marker_lines(source);
    let mut output = String::with_capacity(source.len());
    let mut cursor = 0;
    for (index, (start, _, marker)) in markers.iter().copied().enumerate() {
        if radix::module::driver::SexpIrKind::parse_marker(marker).is_some() {
            output.push_str(&source[cursor..start]);
            cursor = markers.get(index + 1).map_or(source.len(), |entry| entry.0);
        }
    }
    output.push_str(&source[cursor..]);
    output
}

/// End offset after removing the newline that terminates the empty separator line, if present.
fn without_separator(source: &str, start: usize, end: usize) -> usize {
    let ending_len = if source[start..end].ends_with("\r\n") {
        2
    } else if source[start..end].ends_with('\n') {
        1
    } else {
        return end;
    };
    let ending_start = end - ending_len;
    let preceding_line_start = source[start..ending_start]
        .rfind('\n')
        .map_or(start, |offset| start + offset + 1);
    let preceding_line = source[preceding_line_start..ending_start]
        .strip_suffix('\r')
        .unwrap_or(&source[preceding_line_start..ending_start]);
    if preceding_line.is_empty() {
        ending_start
    } else {
        end
    }
}

/// Failure from assembling a formatted document before writing or printing it.
#[derive(Debug)]
pub(super) enum WriteAssembleError {
    /// Structured compiler diagnostic (for example `E1978` on signed documents).
    Diagnostic(radix::module::diagnostics::Diagnostic),
    /// Unstructured error message (splitting error or invalid TOML header).
    Message(String),
}

impl WriteAssembleError {
    /// Format this error for `String`-returning helper callers.
    pub(super) fn into_message(self) -> String {
        match self {
            Self::Diagnostic(diag) => match diag.code {
                Some(code) => format!("{code}: {}", diag.message),
                None => diag.message,
            },
            Self::Message(message) => message,
        }
    }
}

/// Whether `source` contains a `+++ signature` section marker outside Faber string literals.
pub(super) fn has_signature_marker(source: &str) -> bool {
    radix::module::driver::section_marker_lines(source)
        .into_iter()
        .any(|(_, _, marker)| marker == "+++ signature" || marker.starts_with("+++ signature "))
}

/// Refuse any formatting rewrite that would change bytes of a signed document.
pub(super) fn check_signed_document_unchanged(
    name: &str,
    split: &radix::module::driver::SplitFrontmatter<'_>,
    raw: &str,
    candidate: &str,
) -> Result<(), WriteAssembleError> {
    if candidate == raw {
        return Ok(());
    }
    let signatures = split.signature_sections();
    let Some(first) = signatures.first() else {
        return Ok(());
    };
    let mut diagnostic = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::SignedDocumentImmutable,
        format!(
            "{name}: line {}: cannot reformat a document with a signature trailer",
            first.line
        ),
    )
    .with_phase(radix::module::diagnostics::DiagnosticPhase::Parse)
    .with_file(name.to_owned())
    .with_help(
        "remove signatures explicitly or write an unsigned out-of-place copy before reformatting",
    );
    diagnostic.line = u32::try_from(first.line).ok();
    Err(WriteAssembleError::Diagnostic(diagnostic))
}

/// Report a document-assembly failure and return its exit status.
pub(super) fn report_write_error(
    error: WriteAssembleError,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    fallback_status: i32,
) -> i32 {
    match error {
        WriteAssembleError::Diagnostic(diagnostic) => {
            let status = faber_cli::exit_status::status_for_diagnostic(&diagnostic);
            faber_cli::postprocess::print_diagnostics(
                &[diagnostic],
                diagnostic_mode,
                diagnostics_pack,
            );
            status
        }
        WriteAssembleError::Message(message) => {
            eprintln!("error: {message}");
            fallback_status
        }
    }
}

/// Try layout-only recovery when `split_frontmatter` failed on a non-IR, unsigned document.
///
/// Returns `Some(Ok(document))` if section layout was normalized, `Some(Err(status))` if a
/// policy-promoted section warning failed, or `None` when the document must go through normal
/// frontmatter error handling.
#[cfg(feature = "hir-faber")]
pub(super) fn recover_section_layout(
    name: &str,
    source: &str,
    error: &radix::module::driver::FrontmatterError,
    effective_policy: &radix::module::driver::DiagnosticPolicy,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
) -> Option<Result<String, i32>> {
    use radix::module::driver::FrontmatterError;
    // Invalid IR or signed documents must not take the layout-only recovery path.
    let has_ir = source.lines().any(|line| {
        let line = line.trim_end_matches('\r');
        line == "+++ sexp" || line.starts_with("+++ sexp ")
    });
    if has_ir || has_signature_marker(source) {
        return None;
    }
    let primary_message = match error {
        FrontmatterError::UnknownFormat { line, format } => format!(
            "{name}: unknown section format `{format}` on line {line}; opaque sections were retained"
        ),
        FrontmatterError::UnknownName {
            format,
            name: section,
            line,
        } => format!(
            "{name}: unknown section name `{section}` for format `{format}` on line {line}; opaque sections were retained"
        ),
        FrontmatterError::EmptyTest { .. } => format!(
            "{name}: empty test marker prevents code formatting; section layout was normalized without changing payloads"
        ),
        FrontmatterError::DuplicateSection { .. } => format!(
            "{name}: duplicate section prevents code formatting; section layout was normalized without changing payloads"
        ),
        _ => return None,
    };
    let (document, unknown) = canonicalize_sections(source);
    let mut warnings = vec![
        radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
            radix::module::diagnostics::DiagnosticId::FormatterSectionWarning,
            primary_message,
        )
        .with_phase(radix::module::diagnostics::DiagnosticPhase::Parse)
        .with_file(name.to_owned()),
    ];
    for marker in unknown {
        warnings.push(
            radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix::module::diagnostics::DiagnosticId::FormatterSectionWarning,
                format!(
                    "{name}: formatter does not know section kind `{marker}`; leaving it in place"
                ),
            )
            .with_phase(radix::module::diagnostics::DiagnosticPhase::Parse)
            .with_file(name.to_owned()),
        );
    }
    radix::module::apply_diagnostic_policy(&mut warnings, effective_policy);
    faber_cli::postprocess::print_diagnostics(&warnings, diagnostic_mode, diagnostics_pack);
    if warnings
        .iter()
        .any(radix::module::diagnostics::Diagnostic::is_error)
    {
        return Some(Err(faber_cli::exit_status::status_for_diagnostics(
            &warnings,
        )));
    }
    Some(Ok(document))
}

#[cfg(test)]
#[path = "format_sections_test.rs"]
mod tests;
