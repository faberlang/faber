//! Embedded Norma sources and analyzed interfaces.
//!
//! The product installs its build-matched bundle once. Virtual paths identify
//! its modules for diagnostics and linking without creating a filesystem tree.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A bundled standard library module, with its authored source and portable HIR.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct StdlibModule {
    /// Original source, retained for diagnostics and source targets.
    pub source: String,
    /// Zstd-compressed postcard of the analyzed HIR, decoded only on import.
    #[cfg(feature = "hir-fhir")]
    #[serde(deserialize_with = "decode_hir_bytes")]
    pub hir_zstd: Option<Vec<u8>>,
}

impl StdlibModule {
    /// Decode the build-matched HIR on demand. Invalid data is treated as a cache miss.
    #[cfg(feature = "hir-fhir")]
    pub fn decode_hir(&self) -> Option<radix_hir_fhir::HirArtifact> {
        let bytes = zstd::stream::decode_all(self.hir_zstd.as_deref()?).ok()?;
        postcard::from_bytes(&bytes).ok()
    }
}

/// Build-matched standard library modules keyed by slash-separated module path.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct StdlibBundle {
    /// Module names omit the provider prefix and file extension.
    pub modules: BTreeMap<String, StdlibModule>,
    /// Library member fragments keyed by reader locale.
    pub locales: BTreeMap<String, String>,
}

static STDLIB: OnceLock<&'static StdlibBundle> = OnceLock::new();
pub(crate) const VIRTUAL_ROOT: &str = radix_module::driver::EMBEDDED_NORMA_ROOT;

/// Install the process-wide bundle before compiling. Subsequent calls retain
/// the first bundle, so all resolver and cache identities remain stable.
pub fn set_stdlib_bundle(bundle: &'static StdlibBundle) {
    let _ = STDLIB.set(bundle);
}

pub(crate) fn stdlib_bundle() -> Option<&'static StdlibBundle> {
    STDLIB.get().copied()
}

/// Construct a diagnostic path for a bundled module without filesystem I/O.
pub fn virtual_norma_path(module_path: &[String]) -> PathBuf {
    Path::new(VIRTUAL_ROOT)
        .join(module_path.join("/"))
        .with_extension("fab")
}

/// Copy bundled sources into the driver's in-memory overlay for single-file tools.
///
/// Existing overlays can be extended with this map before constructing a session.
pub fn stdlib_source_overlay() -> &'static BTreeMap<PathBuf, String> {
    static SOURCES: OnceLock<BTreeMap<PathBuf, String>> = OnceLock::new();
    SOURCES.get_or_init(|| {
        let Some(bundle) = stdlib_bundle() else {
            return BTreeMap::new();
        };
        bundle
            .modules
            .iter()
            .map(|(key, module)| {
                let segments = key.split('/').map(str::to_owned).collect::<Vec<_>>();
                (virtual_norma_path(&segments), module.source.clone())
            })
            .collect()
    })
}

/// Return a bundled module only for a matching virtual source path.
pub fn embedded_norma_module(path: &Path) -> Option<&'static StdlibModule> {
    let relative = path.strip_prefix(VIRTUAL_ROOT).ok()?;
    if relative.extension()?.to_str()? != "fab" {
        return None;
    }
    let key = relative.with_extension("");
    let key = key.to_str()?.replace('\\', "/");
    stdlib_bundle()?.modules.get(&key)
}

/// Merge the installed Norma member fragment for the reader's locale, if present.
///
/// # Errors
/// Returns an error if the bundled fragment is invalid.
pub fn merge_norma_locale(
    pack: &mut radix_module::locale::LocalePack,
) -> Result<(), radix_module::locale::LocalePackLoadError> {
    let Some(source) = stdlib_bundle().and_then(|bundle| bundle.locales.get(&pack.metadata.id))
    else {
        return Ok(());
    };
    use radix_module::locale::LocalePack;
    // A reader may request the same fragment for every module in a package.
    static FRAGMENTS: OnceLock<BTreeMap<String, OnceLock<LocalePack>>> = OnceLock::new();
    let slots = FRAGMENTS.get_or_init(|| {
        stdlib_bundle()
            .expect("installed bundle")
            .locales
            .keys()
            .map(|id| (id.clone(), OnceLock::new()))
            .collect()
    });
    let slot = &slots[&pack.metadata.id];
    if slot.get().is_none() {
        let _ = slot.set(LocalePack::from_library_members_str(source)?);
    }
    pack.merge_library_members_from(slot.get().expect("initialized member fragment"));
    Ok(())
}

// Postcard encodes a byte vector as a length and contiguous payload. Borrow
// that slice during decoding so startup never visits millions of u8 elements.
#[cfg(feature = "hir-fhir")]
fn decode_hir_bytes<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> Result<Option<Vec<u8>>, D::Error> {
    use serde::Deserialize as _;
    Ok(Option::<&[u8]>::deserialize(decoder)?.map(<[u8]>::to_vec))
}
