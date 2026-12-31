//! JSON fragments for source/CLI inspection, not compiler artifact encoding.
//!
//! `services::inspect` supplies syntax, presentation, or CLI-analysis values;
//! builders return owned JSON objects or explicitly documented array-item
//! fragments. Collection order follows the input slices. Symbols must be
//! resolved with their originating interner, and spans/IDs are copied without
//! validation or remapping. The output is a debug summary rather than a complete
//! AST/HIR schema or the versioned FHIR/FMIR format.
//!
//! Most formatting is hand-written with `escape_json` for source-derived strings;
//! frontmatter delegates to `serde_json` and falls back to `null` on failure.
//! Optional values generally render as `null`, while empty slices yield empty
//! arrays or empty item fragments. Numeric CLI defaults are formatted directly;
//! callers requiring strict JSON must supply finite floating-point defaults.
//! These helpers perform no analysis, I/O, or process effects. Writes to owned
//! strings have no recoverable formatting-error channel. Callers assembling
//! larger objects must supply brackets around item fragments and must not
//! quote complete objects a second time; these return values are JSON text,
//! not user-facing strings to be escaped as a whole.

use crate::diagnostics::DiagnosticConvert;
use std::fmt::Write;
/// Serialize parsed TOML frontmatter, or `null` if absent or serialization fails.
/// No diagnostic distinguishes those two null cases on this inspection surface.
/// The TOML table is serialized as held, including keys unknown to the driver;
/// inspection does not project only recognized locale/package fields.
pub(crate) fn frontmatter_json(frontmatter: Option<&crate::driver::FileFrontmatter>) -> String {
    match frontmatter {
        None => "null".to_owned(),
        Some(frontmatter) => {
            serde_json::to_string(frontmatter).unwrap_or_else(|_| "null".to_owned())
        }
    }
}

/// Return comma-separated AST trivia objects without enclosing array brackets.
///
/// Preserve slice order and body byte spans, resolving comment text through its
/// own `interner`. Empty input returns an empty fragment, not `[]`.
pub(crate) fn leading_trivia_json(
    trivia: &[crate::syntax::Trivia],
    interner: &crate::lexer::Interner,
) -> String {
    trivia
        .iter()
        .map(|item| match item {
            crate::syntax::Trivia::CommentLine(comment) => format!(
                "{{ \"kind\": \"CommentLine\", \"text\": \"{}\", \"span\": [{}, {}] }}",
                escape_json(interner.resolve(comment.text)),
                comment.span.start,
                comment.span.end
            ),
            crate::syntax::Trivia::Newline(newline) => format!(
                "{{ \"kind\": \"Newline\", \"span\": [{}, {}] }}",
                newline.span.start, newline.span.end
            ),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Summarize presentation owners, trivia attachments, structural ends, and entry anchor.
///
/// `interner` must own the sidecar's comment symbols. IDs remain module-local;
/// missing semantic references and a missing entry anchor render as `null`.
/// Slice ordering is preserved. Authored-form witnesses and other unlisted
/// sidecar fields are omitted, so this is not a presentation round-trip codec.
/// The function does not validate owner/attachment coherence or alter HIR.
/// Anchor numbers use the presentation namespace; `hir` and `def` back-references
/// use their respective semantic namespaces even when the numbers happen to match.
pub(crate) fn presentation_json(
    presentation: &radix_hir::HirPresentation,
    interner: &crate::lexer::Interner,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");

    out.push_str("  \"owners\": [\n");
    for (i, owner) in presentation.trivia.owners.iter().enumerate() {
        let comma = if i + 1 < presentation.trivia.owners.len() {
            ","
        } else {
            ""
        };
        let semantic = match &owner.semantic {
            Some(radix_hir::HirOwnerRef::Hir(id)) => format!("{{ \"hir\": {} }}", id.0),
            Some(radix_hir::HirOwnerRef::Def(def)) => format!("{{ \"def\": {} }}", def.0),
            None => "null".to_owned(),
        };
        writeln!(
            out,
            "    {{ \"anchor\": {}, \"kind\": \"{}\", \"semantic\": {} }}{}",
            owner.id.0,
            hir_owner_kind_name(&owner.kind),
            semantic,
            comma
        )
        .ok();
    }
    out.push_str("  ],\n");

    out.push_str("  \"attachments\": [\n");
    for (i, attachment) in presentation.trivia.attachments.iter().enumerate() {
        let comma = if i + 1 < presentation.trivia.attachments.len() {
            ","
        } else {
            ""
        };
        writeln!(
            out,
            "    {{ \"anchor\": {}, \"leading\": [{}] }}{}",
            attachment.anchor.0,
            hir_trivia_json(&attachment.leading, interner),
            comma
        )
        .ok();
    }
    out.push_str("  ],\n");

    let block_ends = presentation
        .trivia
        .block_ends
        .iter()
        .map(|end| {
            format!(
                "{{ \"anchor\": {anchor}, \"span\": [{start}, {finish}] }}",
                anchor = end.id.0,
                start = end.span.start,
                finish = end.span.end
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(out, "  \"block_ends\": [{block_ends}],").ok();

    let program_end = &presentation.trivia.program_end;
    writeln!(
        out,
        "  \"program_end\": {{ \"anchor\": {}, \"span\": [{}, {}] }},",
        program_end.id.0, program_end.span.start, program_end.span.end
    )
    .ok();

    match presentation.trivia.entry.start_anchor() {
        Some(anchor) => {
            writeln!(out, "  \"entry_start_anchor\": {}", anchor.0).ok();
        }
        None => {
            writeln!(out, "  \"entry_start_anchor\": null").ok();
        }
    }

    write!(out, "}}").ok();
    out
}

/// Map owner kinds to inspection labels, omitting variant-specific payloads.
fn hir_owner_kind_name(kind: &radix_hir::HirTriviaOwnerKind) -> &'static str {
    match kind {
        radix_hir::HirTriviaOwnerKind::Item => "Item",
        radix_hir::HirTriviaOwnerKind::Statement => "Statement",
        radix_hir::HirTriviaOwnerKind::Member => "Member",
        radix_hir::HirTriviaOwnerKind::UnionSharedField { .. } => "UnionSharedField",
        radix_hir::HirTriviaOwnerKind::Entry => "Entry",
        radix_hir::HirTriviaOwnerKind::BlockEnd => "BlockEnd",
        radix_hir::HirTriviaOwnerKind::ProgramEnd => "ProgramEnd",
        radix_hir::HirTriviaOwnerKind::Region => "Region",
        radix_hir::HirTriviaOwnerKind::Continuation => "Continuation",
    }
}

/// Return ordered HIR trivia object fragments, resolving symbols in the matching interner.
/// Like AST trivia formatting, this omits brackets and returns empty text for no trivia.
fn hir_trivia_json(trivia: &[radix_hir::HirTrivia], interner: &crate::lexer::Interner) -> String {
    trivia
        .iter()
        .map(|item| match item {
            radix_hir::HirTrivia::CommentLine { text, span } => format!(
                "{{ \"kind\": \"CommentLine\", \"text\": \"{}\", \"span\": [{}, {}] }}",
                escape_json(interner.resolve(*text)),
                span.start,
                span.end
            ),
            radix_hir::HirTrivia::Newline { span } => {
                format!(
                    "{{ \"kind\": \"Newline\", \"span\": [{}, {}] }}",
                    span.start, span.end
                )
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Return comma-separated annotation kind/span objects without brackets.
///
/// Only the variant label and body-relative span are retained, not arguments or
/// nested annotation data. Empty input returns an empty fragment.
pub(crate) fn annotation_json(annotations: &[crate::syntax::Annotation]) -> String {
    annotations
        .iter()
        .map(|annotation| {
            let kind = match &annotation.kind {
                crate::syntax::AnnotationKind::Cli(_) => "Cli",
                crate::syntax::AnnotationKind::Command(_) => "Imperium",
                crate::syntax::AnnotationKind::Option(_) => "Optio",
                crate::syntax::AnnotationKind::Operand(_) => "Operandus",
                crate::syntax::AnnotationKind::RadixTypeDomain(_) => "RadixTypusDomain",
                crate::syntax::AnnotationKind::RadixLane(_) => "RadixLane",
                crate::syntax::AnnotationKind::FaberDeprecated(_) => "FaberDeprecated",
                crate::syntax::AnnotationKind::FaberDiagnostic(_) => "FaberDiagnostic",
                crate::syntax::AnnotationKind::FaberKernel(_) => "FaberKernel",
                crate::syntax::AnnotationKind::Kernel(_) => "Nucleum",
                crate::syntax::AnnotationKind::Conversion => "Conversio",
                crate::syntax::AnnotationKind::Route(_) => "Ad",
                crate::syntax::AnnotationKind::Statement(_) => "Statement",
                crate::syntax::AnnotationKind::Future => "Futura",
                crate::syntax::AnnotationKind::Cursor => "Cursor",
                crate::syntax::AnnotationKind::Tag => "Tag",
                crate::syntax::AnnotationKind::Only => "Solum",
                crate::syntax::AnnotationKind::Skip => "Omitte",
                crate::syntax::AnnotationKind::Measure => "Metior",
                crate::syntax::AnnotationKind::Public => "Publica",
                crate::syntax::AnnotationKind::Protected => "Protecta",
                crate::syntax::AnnotationKind::Private => "Privata",
                crate::syntax::AnnotationKind::Internal => "Interna",
                crate::syntax::AnnotationKind::Braced(_) => "Braced",
            };
            format!(
                "{{ \"kind\": \"{}\", \"span\": [{}, {}] }}",
                kind, annotation.span.start, annotation.span.end
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Format CLI annotation analysis, including any partial command model and errors.
///
/// JSON success is exactly an empty analysis error list. `program == None`
/// renders as `null`, which can be valid for a non-CLI source. This summarizes
/// annotation analysis only, not successful semantic compilation or execution.
pub(crate) fn cli_analysis_json(analysis: &crate::cli::CliAnalysis) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    writeln!(out, "  \"mode\": \"{}\",", cli_mode_name(analysis.mode)).ok();
    writeln!(out, "  \"success\": {},", analysis.errors.is_empty()).ok();
    if let Some(program) = &analysis.program {
        out.push_str("  \"program\": ");
        out.push_str(&cli_program_json(program, 2));
        out.push_str(",\n");
    } else {
        out.push_str("  \"program\": null,\n");
    }
    write!(
        out,
        "  \"errors\": {}\n}}",
        cli_analysis_errors_json(&analysis.errors)
    )
    .ok();
    out
}

/// Keep CLI-analysis diagnostics in encounter order within a complete JSON array.
fn cli_analysis_errors_json(errors: &[crate::semantic::SemanticError]) -> String {
    format!(
        "[{}]",
        errors
            .iter()
            .map(cli_analysis_error_json)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Render one normalized diagnostic into the inspection error JSON shape,
/// appending `"fixes"` only when structured fixes are present so existing
/// consumers without fixes keep identical output.
pub(crate) fn diagnostic_error_json(
    diagnostic: &crate::diagnostics::Diagnostic,
    fallback_span: crate::lexer::Span,
) -> String {
    let span = diagnostic.span.unwrap_or(fallback_span);
    if diagnostic.fixes.is_empty() {
        format!(
            "{{ \"message\": \"{}\", \"span\": [{}, {}] }}",
            escape_json(&diagnostic.message),
            span.start,
            span.end
        )
    } else {
        format!(
            "{{ \"message\": \"{}\", \"span\": [{}, {}], \"fixes\": {} }}",
            escape_json(&diagnostic.message),
            span.start,
            span.end,
            diagnostic_fixes_json(&diagnostic.fixes)
        )
    }
}

/// Serialize structured diagnostic fixes matching `Diagnostic::fixes`'s JSON contract.
pub(crate) fn diagnostic_fixes_json(fixes: &[crate::diagnostics::DiagnosticFix]) -> String {
    format!(
        "[{}]",
        fixes
            .iter()
            .map(diagnostic_fix_json)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Serialize one `DiagnosticFix` with its applicability variant name and ordered edits.
fn diagnostic_fix_json(fix: &crate::diagnostics::DiagnosticFix) -> String {
    let applicability = match fix.applicability {
        crate::diagnostics::FixApplicability::MachineApplicable => "MachineApplicable",
        crate::diagnostics::FixApplicability::MaybeIncorrect => "MaybeIncorrect",
        crate::diagnostics::FixApplicability::HasPlaceholders => "HasPlaceholders",
    };
    let edits = fix
        .edits
        .iter()
        .map(|edit| {
            format!(
                "{{ \"span\": {{ \"start\": {}, \"end\": {} }}, \"replacement\": \"{}\" }}",
                edit.span.start,
                edit.span.end,
                escape_json(&edit.replacement)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("{{ \"applicability\": \"{applicability}\", \"edits\": [{edits}] }}")
}

/// Render a CLI-analysis diagnostic with its span and any attached fixes; synthetic
/// source identity is not exposed.
fn cli_analysis_error_json(err: &crate::semantic::SemanticError) -> String {
    let diagnostic = crate::diagnostics::Diagnostic::from_semantic_error("<cli>", "", err);
    diagnostic_error_json(&diagnostic, err.span)
}

/// Render the normalized CLI model with cosmetic indentation, preserving list order.
/// Optional version/description values remain distinct from empty strings via `null`.
fn cli_program_json(program: &crate::cli::CliProgram, indent: usize) -> String {
    let pad = " ".repeat(indent);
    let inner = " ".repeat(indent + 2);
    let mut out = String::new();
    out.push_str("{\n");
    writeln!(out, "{inner}\"name\": \"{}\",", escape_json(&program.name)).ok();
    writeln!(
        out,
        "{inner}\"entry_args\": \"{}\",",
        escape_json(&program.entry_args)
    )
    .ok();
    writeln!(out, "{inner}\"mode\": \"{}\",", cli_mode_name(program.mode)).ok();
    writeln!(
        out,
        "{inner}\"version\": {},",
        json_string_opt(program.version.as_deref())
    )
    .ok();
    writeln!(
        out,
        "{inner}\"description\": {},",
        json_string_opt(program.description.as_deref())
    )
    .ok();
    writeln!(
        out,
        "{inner}\"global_options\": {},",
        cli_options_json(&program.global_options)
    )
    .ok();
    writeln!(
        out,
        "{inner}\"global_operands\": {},",
        cli_operands_json(&program.global_operands)
    )
    .ok();
    writeln!(
        out,
        "{inner}\"options\": {},",
        cli_options_json(&program.options)
    )
    .ok();
    writeln!(
        out,
        "{inner}\"operands\": {},",
        cli_operands_json(&program.operands)
    )
    .ok();
    writeln!(
        out,
        "{inner}\"commands\": {}",
        cli_commands_json(&program.commands)
    )
    .ok();
    write!(out, "{pad}}}").ok();
    out
}

/// Render commands in normalized-model order; empty input yields `[]`.
fn cli_commands_json(commands: &[crate::cli::CliCommand]) -> String {
    format!(
        "[{}]",
        commands
            .iter()
            .map(cli_command_json)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Preserve the command path and aliases as arrays rather than flattening qualified names.
fn cli_command_json(command: &crate::cli::CliCommand) -> String {
    format!(
        "{{ \"path\": [{}], \"function\": \"{}\", \"aliases\": [{}], \"description\": {}, \"options\": {}, \"operands\": {} }}",
        json_string_array_items(&command.path),
        escape_json(&command.function),
        json_string_array_items(&command.aliases),
        json_string_opt(command.description.as_deref()),
        cli_options_json(&command.options),
        cli_operands_json(&command.operands)
    )
}

/// Keep declared option order for command-model inspection, including an empty array.
fn cli_options_json(options: &[crate::cli::CliOption]) -> String {
    format!(
        "[{}]",
        options
            .iter()
            .map(cli_option_json)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Render option binding/type and optional spellings/default without resolving target flags.
fn cli_option_json(option: &crate::cli::CliOption) -> String {
    format!(
        "{{ \"binding\": \"{}\", \"type\": \"{}\", \"short\": {}, \"long\": {}, \"global\": {}, \"flag\": {}, \"default\": {} }}",
        escape_json(&option.binding),
        cli_type_name(&option.ty),
        json_string_opt(option.short.as_deref()),
        json_string_opt(option.long.as_deref()),
        option.global,
        option.flag,
        cli_default_json(option.default.as_ref())
    )
}

/// Preserve operand order, which determines positional command-line meaning.
fn cli_operands_json(operands: &[crate::cli::CliOperand]) -> String {
    format!(
        "[{}]",
        operands
            .iter()
            .map(cli_operand_json)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Expose rest/global posture alongside the normalized binding, type, and default.
fn cli_operand_json(operand: &crate::cli::CliOperand) -> String {
    format!(
        "{{ \"binding\": \"{}\", \"type\": \"{}\", \"rest\": {}, \"global\": {}, \"default\": {} }}",
        escape_json(&operand.binding),
        cli_type_name(&operand.ty),
        operand.rest,
        operand.global,
        cli_default_json(operand.default.as_ref())
    )
}

/// Retain default kind tags so explicit nil differs from no default (`null`).
/// Expression defaults remain source text, not evaluated values. Float values
/// are interpolated directly; strict JSON requires callers to exclude non-finite values.
fn cli_default_json(default: Option<&crate::cli::CliDefault>) -> String {
    match default {
        Some(crate::cli::CliDefault::Text(value)) => {
            format!(
                "{{ \"kind\": \"text\", \"value\": \"{}\" }}",
                escape_json(value)
            )
        }
        Some(crate::cli::CliDefault::Integer(value)) => {
            format!("{{ \"kind\": \"integer\", \"value\": {value} }}")
        }
        Some(crate::cli::CliDefault::Float(value)) => {
            format!("{{ \"kind\": \"float\", \"value\": {value} }}")
        }
        Some(crate::cli::CliDefault::Bool(value)) => {
            format!("{{ \"kind\": \"bool\", \"value\": {value} }}")
        }
        Some(crate::cli::CliDefault::Nil) => "{ \"kind\": \"nil\" }".to_owned(),
        Some(crate::cli::CliDefault::Expr(value)) => {
            format!(
                "{{ \"kind\": \"expr\", \"value\": \"{}\" }}",
                escape_json(value)
            )
        }
        None => "null".to_owned(),
    }
}

/// Use inspection spellings rather than Rust debug names for CLI mode.
fn cli_mode_name(mode: crate::cli::CliMode) -> &'static str {
    match mode {
        crate::cli::CliMode::NotCli => "not-cli",
        crate::cli::CliMode::SingleCommand => "single-command",
        crate::cli::CliMode::Subcommand => "subcommand",
    }
}

/// Use canonical semantic CLI type labels, independent of reader locale.
fn cli_type_name(ty: &crate::cli::CliType) -> &'static str {
    match ty {
        crate::cli::CliType::Text => "textus",
        crate::cli::CliType::Int => "signatus",
        crate::cli::CliType::Float => "fractus",
        crate::cli::CliType::Bool => "bivalens",
        crate::cli::CliType::Bytes => "lista<b8>",
        crate::cli::CliType::Unknown => "ignotum",
        crate::cli::CliType::TextList => "lista<textus>",
        crate::cli::CliType::IntList => "lista<signatus>",
    }
}

/// Render absent strings as JSON null, keeping present empty strings as `""`.
fn json_string_opt(value: Option<&str>) -> String {
    match value {
        Some(value) => format!("\"{}\"", escape_json(value)),
        None => "null".to_owned(),
    }
}

/// Quote and join string values without brackets; empty input yields an empty fragment.
fn json_string_array_items(values: &[String]) -> String {
    values
        .iter()
        .map(|value| format!("\"{}\"", escape_json(value)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Escape a string's contents for JSON, without adding surrounding quotes.
///
/// Quotes, backslashes, and control characters are escaped; other Unicode is
/// retained without normalization or ASCII-only conversion. Empty input returns
/// empty text. This is a string-fragment helper, not a serializer for raw JSON
/// or a validator of the surrounding document.
#[must_use]
pub(crate) fn escape_json(s: &str) -> String {
    let mut escaped = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            ch if ch.is_control() => {
                write!(escaped, "\\u{:04x}", ch as u32).ok();
            }
            ch => escaped.push(ch),
        }
    }
    escaped
}

#[cfg(test)]
#[path = "json_test.rs"]
mod tests;
