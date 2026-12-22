//! Canonical IR semantic feature-tag grammar, ordering, and admission checks.
//!
//! Feature tags follow `^[a-z][a-z0-9-]*-v[1-9][0-9]*$` and travel in
//! `(requires (<tag> ...))` headers in strictly ascending raw UTF-8 byte order
//! without duplicates.

use std::collections::BTreeSet;
use std::fmt;

/// Error returned when validating or normalizing a feature-tag list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureListError {
    /// A tag failed the `^[a-z][a-z0-9-]*-v[1-9][0-9]*$` grammar.
    InvalidTag {
        /// The offending feature tag.
        tag: String,
    },
    /// A feature tag appeared more than once.
    DuplicateTag {
        /// The repeated feature tag.
        tag: String,
    },
    /// Feature tags were not in strictly ascending raw UTF-8 byte order.
    UnsortedTag {
        /// The preceding tag in the list.
        previous: String,
        /// The out-of-order tag that followed `previous`.
        tag: String,
    },
}

impl fmt::Display for FeatureListError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTag { tag } => write!(f, "invalid feature tag `{tag}`"),
            Self::DuplicateTag { tag } => write!(f, "duplicate feature tag `{tag}`"),
            Self::UnsortedTag { previous, tag } => write!(
                f,
                "unsorted feature tag `{tag}` (must follow `{previous}` in UTF-8 byte order)"
            ),
        }
    }
}

impl std::error::Error for FeatureListError {}

/// Validate a canonical IR feature tag against `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`.
pub fn is_valid_feature_tag(tag: &str) -> bool {
    let Some((prefix, version)) = tag.rsplit_once("-v") else {
        return false;
    };
    let prefix_bytes = prefix.as_bytes();
    if prefix_bytes.is_empty() || !prefix_bytes[0].is_ascii_lowercase() {
        return false;
    }
    if !prefix_bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
    {
        return false;
    }
    let version_bytes = version.as_bytes();
    if version_bytes.is_empty() || !matches!(version_bytes[0], b'1'..=b'9') {
        return false;
    }
    version_bytes[1..].iter().all(u8::is_ascii_digit)
}

/// Validate that every tag satisfies [`is_valid_feature_tag`] and that the list
/// is strictly ascending in raw UTF-8 byte order with no duplicates.
///
/// # Errors
/// Returns [`FeatureListError`] on the first invalid, duplicate, or out-of-order tag.
pub fn validate_feature_tags<S: AsRef<str>>(tags: &[S]) -> Result<(), FeatureListError> {
    let mut previous: Option<&str> = None;
    for raw in tags {
        let tag = raw.as_ref();
        if !is_valid_feature_tag(tag) {
            return Err(FeatureListError::InvalidTag {
                tag: tag.to_owned(),
            });
        }
        if let Some(prev) = previous {
            match prev.as_bytes().cmp(tag.as_bytes()) {
                std::cmp::Ordering::Equal => {
                    return Err(FeatureListError::DuplicateTag {
                        tag: tag.to_owned(),
                    });
                }
                std::cmp::Ordering::Greater => {
                    return Err(FeatureListError::UnsortedTag {
                        previous: prev.to_owned(),
                        tag: tag.to_owned(),
                    });
                }
                std::cmp::Ordering::Less => {}
            }
        }
        previous = Some(tag);
    }
    Ok(())
}

/// Validate, sort in raw UTF-8 byte order, and deduplicate a collection of feature tags.
///
/// # Errors
/// Returns [`FeatureListError::InvalidTag`] if any tag fails [`is_valid_feature_tag`].
pub fn normalize_feature_tags<I, S>(tags: I) -> Result<Vec<String>, FeatureListError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut out = Vec::new();
    for raw in tags {
        let tag = raw.into();
        if !is_valid_feature_tag(&tag) {
            return Err(FeatureListError::InvalidTag { tag });
        }
        out.push(tag);
    }
    out.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    out.dedup();
    Ok(out)
}

/// Check `program_requires ⊆ supported_features` before decoding a section body.
///
/// Missing tags are deduplicated and returned sorted in ascending raw UTF-8 byte order.
///
/// # Errors
/// Returns `Err(missing)` containing every required tag absent from `supported_features`.
pub fn check_requires<P: AsRef<str>, S: AsRef<str>>(
    program_requires: &[P],
    supported_features: &[S],
) -> Result<(), Vec<String>> {
    let mut missing = BTreeSet::new();
    for required in program_requires {
        let tag = required.as_ref();
        if !supported_features
            .iter()
            .any(|supported| supported.as_ref() == tag)
        {
            missing.insert(tag.to_owned());
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing.into_iter().collect())
    }
}

#[cfg(test)]
#[path = "features_test.rs"]
mod tests;
