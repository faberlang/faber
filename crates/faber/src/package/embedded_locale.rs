//! Reader-locale packs embedded as build-time-compiled postcard images, with a process-local cache.
//!
//! `build.rs` parses and validates `locale/<id>/pack.toml` with the same loader the driver
//! uses and embeds the compiled rows; this module selects an exact locale ID, decodes only
//! its image, and rebuilds the derived caches via `LocalePack::from_postcard`. A pack that
//! fails validation fails the build, never the first runtime use of its locale.
//! `locale.rs` owns selection policy and conversion of load errors into product diagnostics.
//! No runtime filesystem lookup, TOML parsing, locale fallback, or external process is
//! involved here.
//!
//! Successful loads return owned clones and populate a mutex-protected cache. Failures remain
//! retryable; concurrent misses may decode the same pack independently. Embedded bytes are
//! trusted build artifacts, but image-revision and decode errors are still returned explicitly.
//! Inheritance was resolved when the build cut the image (the build-time load merges parent
//! rows and checks exemplar paths); decoding here loads no parent packs and resolves no
//! exemplar paths. The selected ID chooses bytes; agreement with the decoded pack's metadata
//! ID is not checked here and belongs to consumers that require it.

use radix::module::locale::{LocalePack, LocalePackImageError};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Exact, case-sensitive locale IDs accepted by the embedded loader, in a stable display order.
///
/// Keep this list and the byte selector aligned with `build.rs`'s `LOCALES` table.
pub(crate) const EMBEDDED_LOCALE_IDS: &[&str] =
    &["ar", "en", "hi", "la", "th-TH", "vi", "zh-Hans", "zh-Hant"];

// Keep payloads compressed until selected; listing the available IDs does not decode them.
const PACK_AR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/ar.pack.postcard"));
const PACK_EN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/en.pack.postcard"));
const PACK_HI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/hi.pack.postcard"));
const PACK_LA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/la.pack.postcard"));
const PACK_TH_TH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/th-TH.pack.postcard"));
const PACK_VI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/locale/vi.pack.postcard"));
const PACK_ZH_HANS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/locale/zh-Hans.pack.postcard"));
const PACK_ZH_HANT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/locale/zh-Hant.pack.postcard"));

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    // Per-thread instrumentation keeps unrelated parallel tests out of a decode count.
    static DECODES: Cell<usize> = const { Cell::new(0) };
}

/// Failure selecting or validating a reader pack carried by the binary.
///
/// Errors retain the failing stage and its underlying cause; the locale policy layer decides
/// which diagnostic to show. No variant triggers a fallback to another locale.
#[derive(Debug)]
pub(crate) enum EmbeddedLocaleError {
    /// The requested exact ID has no embedded payload; carries the unmodified request.
    UnknownLocale(String),
    /// The selected pack image cannot be decoded or carries an unsupported revision.
    /// Decoding resolves no filesystem inheritance; any inheritance was merged into the
    /// rows when the build cut the image.
    Image(LocalePackImageError),
}

impl fmt::Display for EmbeddedLocaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownLocale(locale) => {
                write!(f, "no embedded reader pack for locale '{locale}'")
            }
            Self::Image(err) => {
                write!(f, "cannot load embedded reader pack image: {err}")
            }
        }
    }
}

impl std::error::Error for EmbeddedLocaleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnknownLocale(_) => None,
            Self::Image(err) => Some(err),
        }
    }
}

/// Borrow the selected locale's static pack image without decoding or caching it.
///
/// Matching is exact and case-sensitive. `None` means the ID is not embedded, including an
/// empty string; aliases and fallback locale policy are deliberately not handled here.
pub(crate) fn pack_image_bytes(locale: &str) -> Option<&'static [u8]> {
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
/// Returns `EmbeddedLocaleError` for an unknown ID, an undecodable postcard image, or an
/// unsupported image or pack-schema revision. A failed load does not insert a cache entry.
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
    // Decoding outside the mutex avoids blocking hits for other locales during a decode.
    let pack = parse_embedded_locale_pack(locale)?;
    cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(locale.to_owned(), pack.clone());
    Ok(pack)
}

/// Uncached load path, preserving selection and image-decode failures.
/// Unknown IDs are rejected before any decoding is attempted. Decoding the image
/// is independent of any locale directory tree. Test builds count each decode
/// on the current thread, including failing calls.
fn parse_embedded_locale_pack(locale: &str) -> Result<LocalePack, EmbeddedLocaleError> {
    let image = pack_image_bytes(locale)
        .ok_or_else(|| EmbeddedLocaleError::UnknownLocale(locale.to_owned()))?;
    #[cfg(test)]
    DECODES.with(|count| count.set(count.get() + 1));
    LocalePack::from_postcard(image).map_err(EmbeddedLocaleError::Image)
}

/// Reset the current test thread's decode count without clearing the process-wide pack cache.
#[cfg(test)]
fn reset_decodes() {
    DECODES.with(|count| count.set(0));
}

/// Read the current test thread's decode count.
#[cfg(test)]
fn decodes() -> usize {
    DECODES.with(Cell::get)
}

#[cfg(all(feature = "interpreter", test))]
#[path = "embedded_locale_test.rs"]
mod tests;
