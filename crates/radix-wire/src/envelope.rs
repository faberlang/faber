//! Legacy `(schema N)` and Format-2 `(format F R)` + `(requires (...))` envelopes
//! plus shared named-field extraction helpers.

use std::fmt;

use radix_sexp::sexp::{self, Sexp, SexpError};

use crate::features::{FeatureListError, validate_feature_tags};

/// Wire envelope family carried by an IR S-expression document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WireFamily {
    /// Legacy sequential schema envelope: `(<tier> (schema N) ...)`.
    Legacy,
    /// Canonical Format-2 envelope: `(<tier> (format F R) (requires (<tag> ...)) ...)`.
    Format2,
}

/// Decoded Format-2 envelope header (`(format F R)` and `(requires (<tag> ...))`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Format2Header {
    /// Root tier symbol (for example `"hir"`, `"mir"`, `"lir"`, `"air"`).
    pub tier: String,
    /// Wire format major version.
    pub format: u16,
    /// Wire format revision within [`Format2Header::format`].
    pub revision: u16,
    /// Validated, strictly ascending, deduplicated required semantic feature tags.
    pub requires: Vec<String>,
}

/// Failure to read an IR S-expression envelope before decoding its section bodies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvelopeError {
    /// The input is not one complete S-expression.
    Syntax(SexpError),
    /// The top-level form or one of its header nodes has the wrong shape.
    InvalidEnvelope {
        /// Human-readable description of the malformed envelope shape.
        detail: String,
    },
    /// The legacy `(schema N)` header names an unsupported schema version.
    UnsupportedSchema {
        /// Schema version found in the input.
        found: u64,
        /// Schema version expected by the caller.
        expected: u64,
    },
    /// Child `1` of a Format-2 envelope is missing the `(format F R)` header.
    MissingFormatHeader,
    /// The `(format F R)` header names an unsupported `(format, revision)` pair.
    UnsupportedFormat {
        /// Format major version found in the input.
        found_format: u64,
        /// Format revision found in the input.
        found_revision: u64,
        /// Format major version expected by the caller.
        expected_format: u16,
        /// Format revision expected by the caller.
        expected_revision: u16,
    },
    /// Child `2` of a Format-2 envelope is missing `(requires (...))` or has the wrong shape.
    InvalidRequires {
        /// Human-readable description of the malformed `requires` header.
        detail: String,
    },
    /// A tag inside `(requires (...))` failed grammar, uniqueness, or sort-order validation.
    RequiresList(FeatureListError),
}

impl From<SexpError> for EnvelopeError {
    fn from(error: SexpError) -> Self {
        Self::Syntax(error)
    }
}

impl From<FeatureListError> for EnvelopeError {
    fn from(error: FeatureListError) -> Self {
        Self::RequiresList(error)
    }
}

impl fmt::Display for EnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(error) => write!(f, "{error}"),
            Self::InvalidEnvelope { detail } => {
                write!(f, "invalid S-expression envelope: {detail}")
            }
            Self::UnsupportedSchema { found, expected } => {
                write!(f, "unsupported schema {found} (expected {expected})")
            }
            Self::MissingFormatHeader => {
                f.write_str("envelope is missing `(format <major> <revision>)` header")
            }
            Self::UnsupportedFormat {
                found_format,
                found_revision,
                expected_format,
                expected_revision,
            } => write!(
                f,
                "unsupported wire format ({found_format}, {found_revision}) (expected ({expected_format}, {expected_revision}))"
            ),
            Self::InvalidRequires { detail } => {
                write!(f, "invalid requires header: {detail}")
            }
            Self::RequiresList(error) => write!(f, "invalid requires list: {error}"),
        }
    }
}

impl std::error::Error for EnvelopeError {}

/// Parse a legacy `(<expected_head> (schema <expected_schema>) ...)` text envelope
/// and return its remaining body fields.
///
/// # Errors
/// Returns [`EnvelopeError`] for malformed syntax, wrong root tag or header shape,
/// or an unsupported schema version.
pub fn parse_legacy_envelope(
    text: &str,
    expected_head: &str,
    expected_schema: u64,
) -> Result<Vec<Sexp>, EnvelopeError> {
    let parsed = sexp::parse(text)?;
    extract_legacy_envelope(&parsed, expected_head, expected_schema).map(<[Sexp]>::to_vec)
}

/// Extract the unvalidated body fields from a parsed legacy `(<expected_head> (schema N) ...)`
/// [`Sexp`] node.
///
/// # Errors
/// Returns [`EnvelopeError`] for wrong root tag/header shape or an unsupported schema version.
pub fn extract_legacy_envelope<'a>(
    root: &'a Sexp,
    expected_head: &str,
    expected_schema: u64,
) -> Result<&'a [Sexp], EnvelopeError> {
    let Sexp::List(fields) = root else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected top-level `({expected_head} ...)` list"),
        });
    };
    let Some(Sexp::Symbol(head)) = fields.first() else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected top-level head symbol `{expected_head}`"),
        });
    };
    if head != expected_head {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected top-level head `{expected_head}`, found `{head}`"),
        });
    }
    let Some(Sexp::List(header)) = fields.get(1) else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: "missing `(schema <uint>)` header".to_owned(),
        });
    };
    let [Sexp::Symbol(tag), version_atom] = header.as_slice() else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: "header must be `(schema <uint>)`".to_owned(),
        });
    };
    if tag != "schema" {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected `(schema <uint>)` header, found `{tag}`"),
        });
    }
    match version_atom {
        Sexp::Uint(version) if *version == expected_schema => Ok(&fields[2..]),
        Sexp::Uint(version) => Err(EnvelopeError::UnsupportedSchema {
            found: *version,
            expected: expected_schema,
        }),
        _ => Err(EnvelopeError::InvalidEnvelope {
            detail: "schema version must be an unsigned integer".to_owned(),
        }),
    }
}

/// Encode a legacy `(<head> (schema <schema_version>) <fields>...)` [`Sexp`] envelope.
pub fn encode_legacy_envelope(
    head: &str,
    schema_version: u64,
    fields: impl IntoIterator<Item = Sexp>,
) -> Sexp {
    let mut items = vec![
        Sexp::Symbol(head.to_owned()),
        Sexp::List(vec![
            Sexp::Symbol("schema".to_owned()),
            Sexp::Uint(schema_version),
        ]),
    ];
    items.extend(fields);
    Sexp::List(items)
}

/// Parse a standalone `(format <uint:major> <uint:revision>)` [`Sexp`] node.
///
/// # Errors
/// Returns [`EnvelopeError::MissingFormatHeader`] if `node` is not a `(format ...)` form, or
/// [`EnvelopeError::InvalidEnvelope`] if `(format ...)` does not contain two unsigned integers.
pub fn parse_format_header_node(node: &Sexp) -> Result<(u64, u64), EnvelopeError> {
    let Sexp::List(items) = node else {
        return Err(EnvelopeError::MissingFormatHeader);
    };
    let Some(Sexp::Symbol(head)) = items.first() else {
        return Err(EnvelopeError::MissingFormatHeader);
    };
    if head != "format" {
        return Err(EnvelopeError::MissingFormatHeader);
    }
    let [_, Sexp::Uint(major), Sexp::Uint(revision)] = items.as_slice() else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: "format header must be `(format <uint> <uint>)`".to_owned(),
        });
    };
    Ok((*major, *revision))
}

/// Parse and validate a standalone `(requires (<tag> ...))` [`Sexp`] node.
///
/// # Errors
/// Returns [`EnvelopeError::InvalidRequires`] if the node shape is wrong or any tag is not a bare
/// symbol, or [`EnvelopeError::RequiresList`] if tag syntax, sorting, or uniqueness fails.
pub fn parse_requires_node(node: &Sexp) -> Result<Vec<String>, EnvelopeError> {
    let Sexp::List(items) = node else {
        return Err(EnvelopeError::InvalidRequires {
            detail: "expected `(requires (<tag> ...))`".to_owned(),
        });
    };
    let [Sexp::Symbol(head), Sexp::List(raw_tags)] = items.as_slice() else {
        return Err(EnvelopeError::InvalidRequires {
            detail: "requires header must be `(requires (<tag> ...))`".to_owned(),
        });
    };
    if head != "requires" {
        return Err(EnvelopeError::InvalidRequires {
            detail: format!("expected `requires` header, found `{head}`"),
        });
    }
    let mut tags = Vec::with_capacity(raw_tags.len());
    for item in raw_tags {
        let Sexp::Symbol(tag) = item else {
            return Err(EnvelopeError::InvalidRequires {
                detail: "requires tags must be bare symbols".to_owned(),
            });
        };
        tags.push(tag.clone());
    }
    validate_feature_tags(&tags)?;
    Ok(tags)
}

/// Validate a Format-2 `(tier (format F R) (requires (...)) ...)` root [`Sexp`] and return its
/// [`Format2Header`] paired with the remaining section slice.
///
/// Validates `(format F R)` against `(expected_format, expected_revision)` before parsing
/// `(requires (...))`.
///
/// # Errors
/// Returns [`EnvelopeError`] for wrong tier, missing/malformed `(format F R)`, unsupported
/// `(format, revision)`, or malformed/unsorted/invalid `(requires (...))`.
pub fn extract_format2_header<'a>(
    root: &'a Sexp,
    expected_tier: &str,
    expected_format: u16,
    expected_revision: u16,
) -> Result<(Format2Header, &'a [Sexp]), EnvelopeError> {
    let Sexp::List(items) = root else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected top-level `({expected_tier} ...)` list"),
        });
    };
    let Some(Sexp::Symbol(tier)) = items.first() else {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected top-level tier symbol `{expected_tier}`"),
        });
    };
    if tier != expected_tier {
        return Err(EnvelopeError::InvalidEnvelope {
            detail: format!("expected top-level tier `{expected_tier}`, found `{tier}`"),
        });
    }
    let Some(format_node) = items.get(1) else {
        return Err(EnvelopeError::MissingFormatHeader);
    };
    let (found_format, found_revision) = parse_format_header_node(format_node)?;
    if found_format != u64::from(expected_format) || found_revision != u64::from(expected_revision)
    {
        return Err(EnvelopeError::UnsupportedFormat {
            found_format,
            found_revision,
            expected_format,
            expected_revision,
        });
    }
    let Some(requires_node) = items.get(2) else {
        return Err(EnvelopeError::InvalidRequires {
            detail: "envelope is missing `(requires (...))` header".to_owned(),
        });
    };
    let requires = parse_requires_node(requires_node)?;
    Ok((
        Format2Header {
            tier: tier.clone(),
            format: expected_format,
            revision: expected_revision,
            requires,
        },
        &items[3..],
    ))
}

/// Parse a Format-2 S-expression text document and validate its `(tier (format F R) (requires (...)))`
/// header against `(expected_tier, expected_format, expected_revision)`.
///
/// # Errors
/// Returns [`EnvelopeError`] for syntax errors, missing/malformed headers, or version mismatch.
pub fn parse_format2_envelope(
    text: &str,
    expected_tier: &str,
    expected_format: u16,
    expected_revision: u16,
) -> Result<(Format2Header, Vec<Sexp>), EnvelopeError> {
    let parsed = sexp::parse(text)?;
    let (header, sections) =
        extract_format2_header(&parsed, expected_tier, expected_format, expected_revision)?;
    Ok((header, sections.to_vec()))
}

/// Encode a Format-2 `(<tier> (format F R) (requires (<tag> ...)) <sections>...)` envelope.
///
/// Validates `requires` tags for valid grammar, strict ascending UTF-8 byte order, and uniqueness
/// before constructing the [`Sexp`].
///
/// # Errors
/// Returns [`EnvelopeError::RequiresList`] if `requires` fails [`validate_feature_tags`].
pub fn encode_format2_envelope<S: AsRef<str>>(
    tier: &str,
    format: u16,
    revision: u16,
    requires: &[S],
    sections: impl IntoIterator<Item = Sexp>,
) -> Result<Sexp, EnvelopeError> {
    validate_feature_tags(requires)?;
    let req_atoms = requires
        .iter()
        .map(|tag| Sexp::Symbol(tag.as_ref().to_owned()))
        .collect();
    let mut items = vec![
        Sexp::Symbol(tier.to_owned()),
        Sexp::List(vec![
            Sexp::Symbol("format".to_owned()),
            Sexp::Uint(u64::from(format)),
            Sexp::Uint(u64::from(revision)),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("requires".to_owned()),
            Sexp::List(req_atoms),
        ]),
    ];
    items.extend(sections);
    Ok(Sexp::List(items))
}

/// A malformed set of named fields in an IR S-expression form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldError {
    /// A field is not a nonempty list headed by a symbol.
    InvalidField {
        /// Zero-based index of the offending field in the input slice.
        index: usize,
    },
    /// The form contains a field not declared by its schema.
    UnknownField {
        /// Unknown field head symbol.
        name: String,
    },
    /// A field occurs more than once.
    DuplicateField {
        /// Duplicated field head symbol.
        name: String,
    },
    /// A required field is absent.
    MissingField {
        /// Missing required field head symbol.
        name: String,
    },
}

impl fmt::Display for FieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidField { index } => write!(f, "invalid field at index {index}"),
            Self::UnknownField { name } => write!(f, "unknown field `{name}`"),
            Self::DuplicateField { name } => write!(f, "duplicate field `{name}`"),
            Self::MissingField { name } => write!(f, "missing field `{name}`"),
        }
    }
}

impl std::error::Error for FieldError {}

/// Extracted required and optional named fields from a slice of `(name args...)` S-expressions.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedFields<'a> {
    /// Arguments `&parts[1..]` for each required field in the caller's `required` slice order.
    pub required: Vec<&'a [Sexp]>,
    /// Arguments `&parts[1..]` for each optional field in the caller's `optional` slice order.
    pub optional: Vec<Option<&'a [Sexp]>>,
}

/// Match required named fields, rejecting unknown, duplicate, and malformed forms.
///
/// Returns each field's arguments (`&parts[1..]`) in the order given by `required`, independent of
/// input order. `required` must contain distinct names.
///
/// # Errors
/// Returns a structured [`FieldError`] for a malformed, unknown, duplicate, or missing field.
pub fn required_fields<'a>(
    fields: &'a [Sexp],
    required: &[&str],
) -> Result<Vec<&'a [Sexp]>, FieldError> {
    let extracted = extract_fields(fields, required, &[])?;
    Ok(extracted.required)
}

/// Match required and optional named fields, rejecting unknown, duplicate, and malformed forms.
///
/// Returns argument slices (`&parts[1..]`) in the order of `required` and `optional`, independent
/// of input order. `required` and `optional` must contain distinct names.
///
/// # Errors
/// Returns a structured [`FieldError`] for a malformed, unknown, duplicate, or missing field.
pub fn extract_fields<'a>(
    fields: &'a [Sexp],
    required: &[&str],
    optional: &[&str],
) -> Result<ExtractedFields<'a>, FieldError> {
    let mut matched_req = vec![None; required.len()];
    let mut matched_opt = vec![None; optional.len()];
    for (index, field) in fields.iter().enumerate() {
        let Sexp::List(parts) = field else {
            return Err(FieldError::InvalidField { index });
        };
        let Some(Sexp::Symbol(name)) = parts.first() else {
            return Err(FieldError::InvalidField { index });
        };
        if let Some(pos) = required.iter().position(|expected| *expected == name) {
            if matched_req[pos].replace(&parts[1..]).is_some() {
                return Err(FieldError::DuplicateField { name: name.clone() });
            }
        } else if let Some(pos) = optional.iter().position(|expected| *expected == name) {
            if matched_opt[pos].replace(&parts[1..]).is_some() {
                return Err(FieldError::DuplicateField { name: name.clone() });
            }
        } else {
            return Err(FieldError::UnknownField { name: name.clone() });
        }
    }
    let required_out = matched_req
        .into_iter()
        .zip(required)
        .map(|(value, name)| {
            value.ok_or_else(|| FieldError::MissingField {
                name: (*name).to_owned(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ExtractedFields {
        required: required_out,
        optional: matched_opt,
    })
}

#[cfg(test)]
#[path = "envelope_test.rs"]
mod tests;
