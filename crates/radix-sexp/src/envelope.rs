//! Shared validation for canonical IR envelopes.

/// Validate a canonical IR feature tag against `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`.
#[must_use]
pub fn valid_feature_tag(tag: &str) -> bool {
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
