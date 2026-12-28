//! Canonical v1 document-signature message framing.
//!
//! This module only constructs the signed bytes; it does not establish trust in a signer.

/// The string claims included in a v1 document signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignerClaims<'a> {
    pub key: &'a str,
    pub role: &'a str,
    pub release: Option<&'a str>,
    pub created: &'a str,
}

/// Construct the domain-separated, length-prefixed v1 signed message.
///
/// Callers must validate the claims and algorithm identifiers before using this framing.
/// Returns `None` if any component is too large for the v1 32-bit length fields.
pub fn canonical_signing_message(
    signing_algorithm: &str,
    digest_algorithm: &str,
    digest_hex: &str,
    claims: &SignerClaims<'_>,
) -> Option<Vec<u8>> {
    fn field(out: &mut Vec<u8>, value: &str) -> Option<()> {
        let len = u32::try_from(value.len()).ok()?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(value.as_bytes());
        Some(())
    }
    let mut out = b"faber.document.signature.v1\n".to_vec();
    for value in [signing_algorithm, digest_algorithm, digest_hex] {
        field(&mut out, value)?;
    }
    out.extend_from_slice(&(if claims.release.is_some() { 4u32 } else { 3u32 }).to_be_bytes());
    for (key, value) in [
        ("created", Some(claims.created)),
        ("key", Some(claims.key)),
        ("release", claims.release),
        ("role", Some(claims.role)),
    ] {
        if let Some(value) = value {
            field(&mut out, key)?;
            field(&mut out, value)?;
        }
    }
    Some(out)
}

#[cfg(test)]
#[path = "document_signing_test.rs"]
mod tests;
