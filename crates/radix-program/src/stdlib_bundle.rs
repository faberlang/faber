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

use radix_module::locale::{LocalePack, LocalePackLoadError};

#[derive(Default)]
struct ReaderSlot {
    fragment: OnceLock<LocalePack>,
    // Keep both allocations alive. A locale ID alone cannot identify a local override.
    prepared: OnceLock<(LocalePack, LocalePack)>,
}

impl ReaderSlot {
    fn apply(&self, pack: &mut LocalePack, fragment: &LocalePack, embedded: bool) {
        let pair = if embedded {
            Some(self.prepared.get_or_init(|| {
                let mut ready = pack.clone();
                ready.merge_library_members_from(fragment);
                (pack.clone(), ready)
            }))
        } else {
            self.prepared.get()
        };
        if let Some((base, ready)) = pair {
            // A second merge with the very same installed fragment is idempotent.
            if std::ptr::eq(&**pack, &**ready) {
                return;
            }
            if std::ptr::eq(&**pack, &**base) {
                *pack = ready.clone();
                return;
            }
        }
        pack.merge_library_members_from(fragment);
    }
}

/// Merge the installed Norma member fragment, preserving case-specific reader data.
///
/// # Errors
/// Returns an error if the bundled fragment is invalid.
pub fn merge_norma_locale(pack: &mut LocalePack) -> Result<(), LocalePackLoadError> {
    apply_fragment(pack, false)
}

/// Remember one prepared reader per installed locale. Only pass embedded packs.
///
/// # Errors
/// Returns an error if the bundled fragment is invalid.
#[doc(hidden)]
pub fn prepare_embedded_reader(pack: &mut LocalePack) -> Result<(), LocalePackLoadError> {
    apply_fragment(pack, true)
}

fn apply_fragment(pack: &mut LocalePack, embedded: bool) -> Result<(), LocalePackLoadError> {
    let Some(source) = stdlib_bundle().and_then(|bundle| bundle.locales.get(&pack.metadata.id))
    else {
        return Ok(());
    };
    static FRAGMENTS: OnceLock<BTreeMap<String, ReaderSlot>> = OnceLock::new();
    let slots = FRAGMENTS.get_or_init(|| {
        stdlib_bundle()
            .expect("installed bundle")
            .locales
            .keys()
            .map(|id| (id.clone(), ReaderSlot::default()))
            .collect()
    });
    let slot = &slots[&pack.metadata.id];
    if slot.fragment.get().is_none() {
        let _ = slot
            .fragment
            .set(LocalePack::from_library_members_str(source)?);
    }
    slot.apply(
        pack,
        slot.fragment.get().expect("initialized member fragment"),
        embedded,
    );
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

#[cfg(test)]
#[test]
fn resident_reader_requires_the_same_allocation() {
    let slot = ReaderSlot::default();
    let base = radix_module::locale::latin_locale_pack();
    let fragment = LocalePack::from_library_members_str(
        r#"
[pack]
id = "la"
schema_version = 2

[[library_members]]
provider = "norma"
module_path = ["reader_test"]
kind = "function"
canonical = "read"
surface = "lege"
"#,
    )
    .expect("valid reader fragment");
    let (identity, members) = fragment
        .library_members
        .first_key_value()
        .expect("test module");
    let key = members.keys().next().expect("test member");
    let check_projection = |pack: &LocalePack| {
        assert_eq!(
            pack.library_member_surface(identity, None, key.kind, "read"),
            Some("lege")
        );
        assert_eq!(
            pack.library_member_surfaces(identity, None, key.kind, "read"),
            ["lege"]
        );
    };
    assert!(!base.library_members.contains_key(identity));
    let mut first = base.clone();
    slot.apply(&mut first, &fragment, true);
    let mut second = base.clone();
    slot.apply(&mut second, &fragment, true);
    check_projection(&first);
    assert!(std::ptr::eq(&*first, &*second));
    slot.apply(&mut first, &fragment, false);
    assert!(std::ptr::eq(&*first, &*second));
    let mut local = base.clone();
    local.diagnostics.clear();
    slot.apply(&mut local, &fragment, false);
    check_projection(&local);
    assert!(local.diagnostics.is_empty());
    assert!(!first.diagnostics.is_empty());
}
