//! BFAB v1 packed TOC `tier_schema_version` and fixed `item_index` header/requires
//! verification helpers for Format-2 sections.
//!
//! Format-2 packs `(format << 16) | revision` into each TOC entry's `tier_schema_version`
//! (`u32` LE), placing legacy sequential schemas (`<= 65535`) cleanly in `format == 0`
//! and `[2, 0]` at `0x0002_0000` (`131072`). When `SECTION_FLAG_ITEM_INDEX` is enabled,
//! pre-order depth-1/depth-2 offsets place the tier head, `(format F R)` header,
//! `(requires (...))` gate, and first sorted root section at fixed `item_index` slots
//! so readers verify version compatibility and feature support before decoding any body.

use std::fmt;

use radix_sexp::bfab::{
    BfabError, BfabLimits, DecodedSection, HEADER_SIZE, MAGIC, TOC_ENTRY_SIZE, decode_sexp_item_at,
    decode_sexp_section_by_name,
};
use radix_sexp::sexp::Sexp;

use crate::envelope::{
    EnvelopeError, Format2Header, parse_format_header_node, parse_requires_node,
};
use crate::features::check_requires;

/// Packed TOC `tier_schema_version` for Format 2, revision 0 (`0x0002_0000` / `131072`).
pub const FORMAT2_REV0_TOC_VERSION: u32 = pack_tier_version(2, 0);

/// Fixed `item_index` slot for the depth-1 root tier symbol (e.g. `hir`).
pub const ITEM_INDEX_TIER: usize = 0;

/// Fixed `item_index` slot for the depth-1 `(format F R)` header node.
pub const ITEM_INDEX_FORMAT_HEADER: usize = 1;

/// Fixed `item_index` slot for the depth-1 `(requires (...))` gate node.
pub const ITEM_INDEX_REQUIRES: usize = 5;

/// Fixed `item_index` slot for the depth-1 first sorted root section record.
pub const ITEM_INDEX_FIRST_SECTION: usize = 8;

/// Pack `(format, revision)` into a BFAB v1 TOC `tier_schema_version` `u32`.
///
/// Matches `(u32::from(format) << 16) | u32::from(revision)`.
pub const fn pack_tier_version(format: u16, revision: u16) -> u32 {
    let [f0, f1] = format.to_le_bytes();
    let [r0, r1] = revision.to_le_bytes();
    u32::from_le_bytes([r0, r1, f0, f1])
}

/// Unpack a BFAB v1 TOC `tier_schema_version` `u32` into `(format, revision)`.
///
/// Legacy sequential schemas (`<= 65535`) naturally unpack as `(0, raw as u16)`.
pub const fn unpack_tier_version(raw: u32) -> (u16, u16) {
    let [lo0, lo1, hi0, hi1] = raw.to_le_bytes();
    (
        u16::from_le_bytes([hi0, hi1]),
        u16::from_le_bytes([lo0, lo1]),
    )
}

/// Verified Format-2 BFAB section header obtained before full body decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBfabHeader {
    /// BFAB TOC section name (for example `"hir"`).
    pub section: String,
    /// Root S-expression tier symbol at [`ITEM_INDEX_TIER`].
    pub tier: String,
    /// Verified wire format major version.
    pub format: u16,
    /// Verified wire format revision.
    pub revision: u16,
    /// Packed `tier_schema_version` read from the BFAB TOC.
    pub toc_version: u32,
    /// Validated, strictly ascending, deduplicated required feature tags from [`ITEM_INDEX_REQUIRES`].
    pub requires: Vec<String>,
}

/// Failure during pre-body BFAB Format-2 header and feature verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BfabVerifyError {
    /// Underlying BFAB container, checksum, bounds, or `item_index` failure.
    Bfab(BfabError),
    /// Malformed `(format F R)` or `(requires (...))` header node inside the section.
    Envelope(EnvelopeError),
    /// The requested section was not present in the container TOC.
    MissingSection {
        /// Requested BFAB section name.
        section: String,
    },
    /// The BFAB TOC `tier_schema_version` named an unsupported `(format, revision)`.
    UnsupportedTocVersion {
        /// Packed format major read from TOC.
        found_format: u16,
        /// Packed revision read from TOC.
        found_revision: u16,
        /// Format major expected by the consumer.
        expected_format: u16,
        /// Revision expected by the consumer.
        expected_revision: u16,
    },
    /// The BFAB TOC `tier_schema_version` disagreed with `(format F R)` at `item_index[1]`.
    TocHeaderMismatch {
        /// Packed format major from TOC.
        toc_format: u16,
        /// Packed revision from TOC.
        toc_revision: u16,
        /// Format major from `(format F R)` at `item_index[1]`.
        header_format: u64,
        /// Revision from `(format F R)` at `item_index[1]`.
        header_revision: u64,
    },
    /// The depth-1 tier symbol at `item_index[0]` did not match `expected_tier`.
    TierMismatch {
        /// Tier symbol expected by the consumer.
        expected: String,
        /// Tier symbol or non-symbol description found at `item_index[0]`.
        found: String,
    },
    /// One or more features in `(requires (...))` are absent from the consumer's supported set.
    UnsupportedFeatures {
        /// Sorted, deduplicated missing feature tags.
        missing: Vec<String>,
    },
}

impl From<BfabError> for BfabVerifyError {
    fn from(error: BfabError) -> Self {
        Self::Bfab(error)
    }
}

impl From<EnvelopeError> for BfabVerifyError {
    fn from(error: EnvelopeError) -> Self {
        Self::Envelope(error)
    }
}

impl fmt::Display for BfabVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bfab(error) => write!(f, "{error}"),
            Self::Envelope(error) => write!(f, "{error}"),
            Self::MissingSection { section } => {
                write!(f, "BFAB container does not contain section `{section}`")
            }
            Self::UnsupportedTocVersion {
                found_format,
                found_revision,
                expected_format,
                expected_revision,
            } => write!(
                f,
                "unsupported BFAB TOC tier version ({found_format}, {found_revision}) (expected ({expected_format}, {expected_revision}))"
            ),
            Self::TocHeaderMismatch {
                toc_format,
                toc_revision,
                header_format,
                header_revision,
            } => write!(
                f,
                "BFAB TOC tier version ({toc_format}, {toc_revision}) does not match section header `(format {header_format} {header_revision})`"
            ),
            Self::TierMismatch { expected, found } => write!(
                f,
                "BFAB section root tier mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::UnsupportedFeatures { missing } => write!(
                f,
                "BFAB section requires unsupported features: {}",
                missing.join(", ")
            ),
        }
    }
}

impl std::error::Error for BfabVerifyError {}

/// Inspect the BFAB TOC and return the raw packed `tier_schema_version` for `section_name`
/// if `data` has a structurally plausible header and contains that section.
///
/// Returns `None` when the header/TOC is too short, magic mismatches, or `section_name` is absent;
/// callers still run full [`radix_sexp::bfab`] decoding/seeking to obtain exact [`BfabError`]
/// diagnostics.
pub fn read_toc_tier_version(data: &[u8], section_name: &str, limits: &BfabLimits) -> Option<u32> {
    if data.len() < HEADER_SIZE || data.get(0..4) != Some(MAGIC.as_slice()) {
        return None;
    }
    let section_count_bytes: [u8; 4] = data.get(8..12)?.try_into().ok()?;
    let section_count = u32::from_le_bytes(section_count_bytes);
    if section_count == 0 || section_count > limits.max_sections {
        return None;
    }
    let toc_len = usize::try_from(section_count)
        .ok()?
        .checked_mul(TOC_ENTRY_SIZE)?;
    let toc_end = HEADER_SIZE.checked_add(toc_len)?;
    if data.len() < toc_end {
        return None;
    }
    for i in 0..usize::try_from(section_count).ok()? {
        let base = HEADER_SIZE + i * TOC_ENTRY_SIZE;
        let name_len = usize::from(*data.get(base)?);
        if !(1..=15).contains(&name_len) {
            continue;
        }
        let name_slice = data.get(base + 1..base + 1 + name_len)?;
        if name_slice == section_name.as_bytes() {
            let ver_bytes: [u8; 4] = data.get(base + 16..base + 20)?.try_into().ok()?;
            return Some(u32::from_le_bytes(ver_bytes));
        }
    }
    None
}

/// Verify a BFAB section's packed TOC version, `(format F R)` at `item_index[1]`, tier tag at
/// `item_index[0]`, and `(requires (...))` at `item_index[5]` **before** decoding the full body.
///
/// # Errors
/// Returns [`BfabVerifyError`] if the TOC version is unsupported, the container/section fails BFAB
/// integrity or `item_index` checks, the TOC version disagrees with `(format F R)` at
/// `item_index[1]`, the tier symbol mismatches, or `requires` names any feature absent from
/// `supported_features`.
pub fn verify_section_header<S: AsRef<str>>(
    data: &[u8],
    section_name: &str,
    expected_tier: &str,
    expected_format: u16,
    expected_revision: u16,
    supported_features: &[S],
    limits: &BfabLimits,
) -> Result<VerifiedBfabHeader, BfabVerifyError> {
    let Some(toc_version) = read_toc_tier_version(data, section_name, limits) else {
        // Trigger authoritative BFAB container/TOC/section validation error or MissingSection.
        decode_sexp_item_at(data, section_name, ITEM_INDEX_FORMAT_HEADER, limits)?;
        return Err(BfabVerifyError::MissingSection {
            section: section_name.to_owned(),
        });
    };

    let (toc_format, toc_revision) = unpack_tier_version(toc_version);
    if toc_format != expected_format || toc_revision != expected_revision {
        return Err(BfabVerifyError::UnsupportedTocVersion {
            found_format: toc_format,
            found_revision: toc_revision,
            expected_format,
            expected_revision,
        });
    }

    // Direct-seek `(format F R)` at item_index[1] (this also validates container + section SHA-256).
    let Some(format_node) =
        decode_sexp_item_at(data, section_name, ITEM_INDEX_FORMAT_HEADER, limits)?
    else {
        return Err(BfabVerifyError::MissingSection {
            section: section_name.to_owned(),
        });
    };
    let (header_format, header_revision) = parse_format_header_node(&format_node)?;
    if header_format != u64::from(toc_format) || header_revision != u64::from(toc_revision) {
        return Err(BfabVerifyError::TocHeaderMismatch {
            toc_format,
            toc_revision,
            header_format,
            header_revision,
        });
    }

    // Direct-seek tier symbol at item_index[0].
    let Some(tier_node) = decode_sexp_item_at(data, section_name, ITEM_INDEX_TIER, limits)? else {
        return Err(BfabVerifyError::MissingSection {
            section: section_name.to_owned(),
        });
    };
    let tier = match tier_node {
        Sexp::Symbol(sym) if sym == expected_tier => sym,
        Sexp::Symbol(other) => {
            return Err(BfabVerifyError::TierMismatch {
                expected: expected_tier.to_owned(),
                found: other,
            });
        }
        other => {
            return Err(BfabVerifyError::TierMismatch {
                expected: expected_tier.to_owned(),
                found: other.to_string_compact(),
            });
        }
    };

    // Direct-seek `(requires (...))` at item_index[5] and enforce feature admission pre-body.
    let Some(requires_node) = decode_sexp_item_at(data, section_name, ITEM_INDEX_REQUIRES, limits)?
    else {
        return Err(BfabVerifyError::MissingSection {
            section: section_name.to_owned(),
        });
    };
    let requires = parse_requires_node(&requires_node)?;
    if let Err(missing) = check_requires(&requires, supported_features) {
        return Err(BfabVerifyError::UnsupportedFeatures { missing });
    }

    Ok(VerifiedBfabHeader {
        section: section_name.to_owned(),
        tier,
        format: expected_format,
        revision: expected_revision,
        toc_version,
        requires,
    })
}

/// Verify a Format-2 BFAB section via [`verify_section_header`] and then decode the full section.
///
/// # Errors
/// Returns [`BfabVerifyError`] if pre-body header/requires verification or full section decoding
/// fails.
pub fn decode_verified_section<S: AsRef<str>>(
    data: &[u8],
    section_name: &str,
    expected_tier: &str,
    expected_format: u16,
    expected_revision: u16,
    supported_features: &[S],
    limits: &BfabLimits,
) -> Result<(Format2Header, DecodedSection<Sexp>), BfabVerifyError> {
    let verified = verify_section_header(
        data,
        section_name,
        expected_tier,
        expected_format,
        expected_revision,
        supported_features,
        limits,
    )?;
    let Some(decoded) = decode_sexp_section_by_name(data, section_name, limits)? else {
        return Err(BfabVerifyError::MissingSection {
            section: section_name.to_owned(),
        });
    };
    let header = Format2Header {
        tier: verified.tier,
        format: verified.format,
        revision: verified.revision,
        requires: verified.requires,
    };
    Ok((header, decoded))
}

#[cfg(test)]
#[path = "bfab_test.rs"]
mod tests;
