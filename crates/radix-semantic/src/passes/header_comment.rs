//! Top-of-file header comment checks (`W0070` and `W0071`).
//!
//! Inspects only the leading trivia attached to the file's first top-level
//! construct (`Program::region`, else `Program::statements[0]`, else
//! `Program::end_trivia` for comment-only files). Comments placed after
//! imports or mid-file are intentionally out of scope.
//!
//! - `W0071` (`LicenseComment`) detects SPDX identifiers and standard license
//!   boilerplate regardless of line count, and suppresses `W0070` on that same
//!   header block.
//! - `W0070` (`LargeHeaderComment`) warns when the header comment line count
//!   exceeds `budget` (blank spacer lines between paragraphs do not count).
//!   A `budget` of `0` disables `W0070` without disabling `W0071`.
//!
//! Both warnings are scoped to main `+++ faber` sections; callers skip this
//! pass when `PassConfig::is_test_section` is set.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;
use radix_lexer::Interner;
use radix_syntax::{Program, Trivia};

/// Default maximum number of comment lines allowed in a file header before
/// `W0070` warns.
pub const DEFAULT_HEADER_COMMENT_BUDGET: u32 = 10;

/// Standalone case-insensitive phrases that unambiguously identify a license
/// notice in a file header comment.
const LICENSE_PHRASES: &[&str] = &[
    "spdx-license-identifier:",
    "permission is hereby granted",
    "licensed under the",
    "redistribution and use in source and binary forms",
    "gnu general public license",
    "gnu lesser general public license",
    "gnu affero general public license",
    "apache license, version",
    "apache license version",
    "mozilla public license",
    "without warranties or conditions of any kind",
    "without warranty of any kind",
    "the software is provided \"as is\"",
];

/// Phrases that confirm a license header when paired with `copyright` or `©`.
const COPYRIGHT_LICENSE_PHRASES: &[&str] = &[
    "all rights reserved",
    "mit license",
    "isc license",
    "unlicense",
    "licensed under",
    "permission is hereby granted",
];

/// Short license acronyms checked on ASCII word boundaries when paired with
/// `copyright` or `©`, so ordinary words such as `template` do not match `mpl`.
const COPYRIGHT_LICENSE_WORDS: &[&str] = &["bsd", "apache", "mpl", "gpl", "lgpl"];

/// Check the top-of-file header comment block for `W0071` and `W0070`.
///
/// The primary span points strictly to the first `#` comment line so large
/// headers are not echoed verbatim. `W0071` takes precedence over `W0070` on
/// the same header block. Passing `budget == 0` disables `W0070` only.
#[must_use]
pub fn check(program: &Program, interner: &Interner, budget: u32) -> Vec<SemanticError> {
    let trivia = if let Some(region) = &program.region {
        region.leading_trivia.as_slice()
    } else if let Some(first) = program.statements.first() {
        first.leading_trivia.as_slice()
    } else {
        program.end_trivia.as_slice()
    };

    let mut first_span = None;
    let mut line_count: u32 = 0;
    let mut texts = Vec::new();
    for entry in trivia {
        if let Trivia::CommentLine(comment) = entry {
            if first_span.is_none() {
                first_span = Some(comment.span);
            }
            line_count = line_count.saturating_add(1);
            texts.push(interner.resolve(comment.text));
        }
    }

    let Some(span) = first_span else {
        return Vec::new();
    };

    if is_license_header(&texts) {
        return vec![SemanticError::from_id(
            DiagnosticId::LicenseComment,
            SemanticErrorKind::Warning(WarningKind::LicenseComment),
            span,
        )];
    }

    if budget == 0 || line_count <= budget {
        return Vec::new();
    }

    vec![
        SemanticError::from_id(
            DiagnosticId::LargeHeaderComment,
            SemanticErrorKind::Warning(WarningKind::LargeHeaderComment),
            span,
        )
        .with_arg("lines", line_count.to_string())
        .with_arg("budget", budget.to_string()),
    ]
}

/// Normalize header comment lines to lowercase single-spaced text so wrapped
/// boilerplate phrases are matched cleanly without regex overhead.
fn is_license_header(lines: &[&str]) -> bool {
    let mut normalized = String::new();
    for line in lines {
        for word in line.split_whitespace() {
            if !normalized.is_empty() {
                normalized.push(' ');
            }
            for ch in word.chars() {
                for lower in ch.to_lowercase() {
                    normalized.push(lower);
                }
            }
        }
    }

    if LICENSE_PHRASES
        .iter()
        .any(|phrase| normalized.contains(phrase))
    {
        return true;
    }

    let has_copyright = contains_ascii_word(&normalized, "copyright") || normalized.contains('©');
    if !has_copyright {
        return false;
    }

    COPYRIGHT_LICENSE_PHRASES
        .iter()
        .any(|phrase| normalized.contains(phrase))
        || COPYRIGHT_LICENSE_WORDS
            .iter()
            .any(|word| contains_ascii_word(&normalized, word))
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle_len = needle.len();
    let mut offset = 0;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + needle_len;
        let before_ok = start == 0 || !is_word_byte(bytes[start - 1]);
        let after_ok = end == bytes.len() || !is_word_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

const fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

#[cfg(test)]
#[path = "header_comment_test.rs"]
mod tests;
