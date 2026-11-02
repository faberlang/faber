//! Reader-locale packs embedded as gzip bytes, with lazy parsing and a process-local cache.
//!
//! `build.rs` compresses `locale/<id>/pack.toml`; this module selects an exact locale ID,
//! decompresses only its payload, and validates it with `LocalePack::from_toml_str`.
//! `locale.rs` owns selection policy and conversion of load errors into product diagnostics.
//! No runtime filesystem lookup, locale fallback, or external process is involved here.
//!
//! Successful loads return owned clones and populate a mutex-protected cache. Failures remain
//! retryable; concurrent misses may parse the same pack independently. Embedded bytes are trusted
//! build artifacts, but gzip, UTF-8, and pack errors are still returned explicitly. Inheritance
//! remains pack metadata: parsing embedded TOML does not load parent packs or resolve exemplar
//! paths. The selected ID chooses bytes; agreement with the decoded pack's metadata ID is not
//! checked here and belongs to consumers that require it.

use flate2::read::GzDecoder;
use radix::module::locale::{LocalePack, LocalePackLoadError};
use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Exact, case-sensitive locale IDs accepted by the embedded loader, in a stable display order.
///
/// Keep this list and the byte selector aligned with `build.rs`'s `LOCALES` table.
pub(crate) const EMBEDDED_LOCALE_IDS: &[&str] =
    &["ar", "en", "hi", "la", "th-TH", "vi", "zh-Hans", "zh-Hant"];

// Keep payloads compressed until selected; listing the available IDs does not decode them.
const PACK_AR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/ar.pack.toml.gz"));
const PACK_EN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/en.pack.toml.gz"));
const PACK_HI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/hi.pack.toml.gz"));
const PACK_LA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/la.pack.toml.gz"));
const PACK_TH_TH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/th-TH.pack.toml.gz"));
const PACK_VI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/vi.pack.toml.gz"));
const PACK_ZH_HANS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/locale/zh-Hans.pack.toml.gz"));
const PACK_ZH_HANT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/locale/zh-Hant.pack.toml.gz"));

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    // Per-thread instrumentation keeps unrelated parallel tests out of a decode count.
    static DECOMPRESSIONS: Cell<usize> = const { Cell::new(0) };
}

/// Failure selecting or validating a reader pack carried by the binary.
///
/// Errors retain the failing stage and its underlying cause; the locale policy layer decides
/// which diagnostic to show. No variant triggers a fallback to another locale.
#[derive(Debug)]
pub(crate) enum EmbeddedLocaleError {
    /// The requested exact ID has no embedded payload; carries the unmodified request.
    UnknownLocale(String),
    /// Gzip decode of the selected pack failed.
    Decompress(std::io::Error),
    /// Decompressed bytes are not UTF-8.
    Utf8(std::str::Utf8Error),
    /// TOML deserialization or in-memory pack validation failed; this path does not resolve
    /// filesystem inheritance, even though the shared error type can represent file-load errors.
    Parse(LocalePackLoadError),
}

impl fmt::Display for EmbeddedLocaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownLocale(locale) => {
                write!(f, "no embedded reader pack for locale '{locale}'")
            }
            Self::Decompress(err) => {
                write!(f, "cannot decompress embedded reader pack: {err}")
            }
            Self::Utf8(err) => {
                write!(f, "embedded reader pack is not UTF-8: {err}")
            }
            Self::Parse(err) => write!(f, "cannot parse embedded reader pack: {err}"),
        }
    }
}

impl std::error::Error for EmbeddedLocaleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnknownLocale(_) => None,
            Self::Decompress(err) => Some(err),
            Self::Utf8(err) => Some(err),
            Self::Parse(err) => Some(err),
        }
    }
}

/// Borrow the selected locale's static gzip payload without decompressing or caching it.
///
/// Matching is exact and case-sensitive. `None` means the ID is not embedded, including an
/// empty string; aliases and fallback locale policy are deliberately not handled here.
pub(crate) fn compressed_pack_bytes(locale: &str) -> Option<&'static [u8]> {
    match locale {
        "ar" => Some(PACK_AR),
        "en" => Some(PACK_EN),
        "hi" => Some(PACK_HI),
        "la" => Some(PACK_LA),
        "th-TH" => Some(PACK_TH_TH),
        "vi" => Some(PACK_VI),
        "zh-Hans" => Some(PACK_ZH_HANS),
        "zh-Hant" => Some(PACK_ZH_HANT),
        _ => None,
    }
}

/// Decode one gzip stream into newly allocated bytes, without checking UTF-8 or pack syntax.
///
/// Intended for the trusted embedded payloads; no decompressed-size limit is imposed.
/// Test builds count each call on the current thread, including failing calls.
///
/// # Errors
/// Returns the decoder's I/O error for a malformed or unreadable gzip stream.
pub(crate) fn decompress_gzip(gzip: &[u8]) -> Result<Vec<u8>, std::io::Error> {
    #[cfg(test)]
    DECOMPRESSIONS.with(|count| count.set(count.get() + 1));
    let mut decoder = GzDecoder::new(gzip);
    let mut out = Vec::new();
    decoder.read_to_end(&mut out)?;
    Ok(out)
}

/// Return an owned, validated reader pack for an exact embedded locale ID.
///
/// A successful load is cached for the process and subsequent hits return clones. Only the
/// requested pack is decompressed. Parsing occurs outside the cache lock, so concurrent misses
/// can decode the same locale more than once. Poisoned locks are recovered rather than panicking.
/// Failures are not cached, and no filesystem lookup or fallback is attempted. The cache key is
/// the exact requested string, not the parsed metadata ID. Editing public pack rows affects only
/// the caller's copy, not cached rows; `LocalePack` can still share internal suggestion
/// memoization. Pack inheritance is not expanded.
///
/// # Errors
/// Returns `EmbeddedLocaleError` for an unknown ID, gzip failure, invalid UTF-8, or rejected
/// TOML/pack content. A failed load does not insert a cache entry.
pub(crate) fn load_embedded_locale_pack(locale: &str) -> Result<LocalePack, EmbeddedLocaleError> {
    static CACHE: OnceLock<Mutex<HashMap<String, LocalePack>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Mutex::default);
    if let Some(pack) = cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(locale)
    {
        return Ok(pack.clone());
    }
    // Parsing outside the mutex avoids blocking hits for other locales during decompression.
    let pack = parse_embedded_locale_pack(locale)?;
    cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(locale.to_owned(), pack.clone());
    Ok(pack)
}

/// Uncached load path, preserving selection, gzip, UTF-8, and pack-validation failures.
/// Unknown IDs are rejected before any decompression is attempted. The string parser validates
/// the embedded document alone, keeping runtime loading independent of a locale directory tree.
fn parse_embedded_locale_pack(locale: &str) -> Result<LocalePack, EmbeddedLocaleError> {
    let gzip = compressed_pack_bytes(locale)
        .ok_or_else(|| EmbeddedLocaleError::UnknownLocale(locale.to_owned()))?;
    let bytes = decompress_gzip(gzip).map_err(EmbeddedLocaleError::Decompress)?;
    let toml = std::str::from_utf8(&bytes).map_err(EmbeddedLocaleError::Utf8)?;
    LocalePack::from_toml_str(toml).map_err(EmbeddedLocaleError::Parse)
}

/// Reset the current test thread's decode count without clearing the process-wide pack cache.
#[cfg(test)]
fn reset_decompressions() {
    DECOMPRESSIONS.with(|count| count.set(0));
}

/// Read the current test thread's decode count.
#[cfg(test)]
fn decompressions() -> usize {
    DECOMPRESSIONS.with(Cell::get)
}

#[cfg(test)]
#[path = "embedded_locale_test.rs"]
mod tests;
