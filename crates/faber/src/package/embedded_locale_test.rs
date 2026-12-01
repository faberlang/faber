use super::*;
use radix::module::locale::LocalePack;
use std::fs;

#[test]
fn every_embedded_reader_has_a_nonempty_entry_keyword() {
    for locale in EMBEDDED_LOCALE_IDS {
        let pack = load_embedded_locale_pack(locale).expect("load embedded locale");
        let entry = pack.keywords.get("incipit").expect("entry keyword");
        assert!(
            !entry.canonical.is_empty(),
            "empty entry keyword in {locale}"
        );
    }
}

/// The live workspace definition of one locale, parsed and validated from
/// `locale/<id>/pack.toml` — the ground truth the build-time images are cut
/// from.
fn tree_pack(locale: &str) -> LocalePack {
    let path = radix::module::locale::workspace_locale_root()
        .join(locale)
        .join("pack.toml");
    LocalePack::from_toml_path(&path)
        .unwrap_or_else(|err| panic!("parse {}: {err}", path.display()))
}

#[test]
fn embedded_ids_match_installed_locale_registry() {
    let expected = radix::module::locale::installed_locale_registry().all_ids();
    assert_eq!(EMBEDDED_LOCALE_IDS, expected.as_slice());
}

/// The compiled image is semantically the live pack: rows rebuilt from the
/// embedded bytes equal a fresh parse of the workspace source file. This is
/// the honesty check on the whole build-time pipeline — validation, row
/// extraction, postcard, and cache reconstruction.
#[test]
fn all_embedded_packs_match_the_tree_definition() {
    for locale in EMBEDDED_LOCALE_IDS {
        let image = pack_image_bytes(locale)
            .unwrap_or_else(|| panic!("missing embedded image for {locale}"));
        let embedded = LocalePack::from_postcard(image)
            .unwrap_or_else(|err| panic!("decode embedded {locale}: {err}"));
        let from_tree = tree_pack(locale);
        assert_eq!(
            embedded, from_tree,
            "embedded {locale} image must equal locale/{locale}/pack.toml"
        );
        assert_eq!(embedded.metadata.id, *locale);
    }
}

#[test]
fn loader_loads_every_embedded_locale() {
    for locale in EMBEDDED_LOCALE_IDS {
        let pack = load_embedded_locale_pack(locale)
            .unwrap_or_else(|err| panic!("load embedded {locale}: {err}"));
        assert_eq!(pack.metadata.id, *locale);
    }
}

#[test]
fn load_decodes_only_the_requested_locale() {
    reset_decodes();
    let pack = parse_embedded_locale_pack("vi").expect("load vi");
    assert_eq!(pack.metadata.id, "vi");
    assert_eq!(decodes(), 1, "one locale in, one image decode");

    let pack = parse_embedded_locale_pack("zh-Hant").expect("load zh-Hant");
    assert_eq!(pack.metadata.id, "zh-Hant");
    assert_eq!(
        decodes(),
        2,
        "second locale is a second decode, not all eight"
    );
}

#[test]
fn unknown_locale_does_not_decode() {
    reset_decodes();
    match parse_embedded_locale_pack("zz") {
        Err(EmbeddedLocaleError::UnknownLocale(locale)) => assert_eq!(locale, "zz"),
        other => panic!("expected UnknownLocale, got {other:?}"),
    }
    assert_eq!(decodes(), 0);
}

#[test]
fn loader_needs_no_share_tree_install_prefix_or_checkout() {
    // The carrier takes only a locale id. Payload is include_bytes! of build
    // artifacts; image decode + cache rebuild never open share/, an install
    // prefix, or a sibling stdlib checkout.
    for locale in EMBEDDED_LOCALE_IDS {
        let image = pack_image_bytes(locale)
            .unwrap_or_else(|| panic!("{locale} pack is a 'static image blob"));
        assert!(
            !image.is_empty(),
            "{locale} embedded payload is in the binary, not read from disk"
        );
        let pack = load_embedded_locale_pack(locale)
            .unwrap_or_else(|err| panic!("load {locale} from embedded bytes: {err}"));
        assert_eq!(pack.metadata.id, *locale);
    }
}

#[test]
fn loader_decodes_each_locale_once_per_process() {
    reset_decodes();
    let first = load_embedded_locale_pack("hi").expect("first load hi");
    let after_first = decodes();
    let second = load_embedded_locale_pack("hi").expect("second load hi");
    assert_eq!(first, second);
    assert_eq!(
        decodes(),
        after_first,
        "second load of a cached locale must not decode again"
    );
}

/// The handshake must fail loudly on a revision mismatch, not deserialize an
/// image into rows that no longer mean the same thing.
#[test]
fn a_stale_image_revision_is_rejected() {
    let image = pack_image_bytes("en").expect("en image");
    let mut stale = image.to_vec();
    // postcard varint for image_version 1 is a single byte; flip it to a
    // revision this build cannot accept.
    stale[0] = 0x7f;
    match LocalePack::from_postcard(&stale) {
        Err(err @ radix::module::locale::LocalePackImageError::UnsupportedImageVersion { .. }) => {
            assert!(err.to_string().contains("rebuild the binary"), "{err}");
        }
        Err(err) => panic!("expected UnsupportedImageVersion, got {err}"),
        Ok(pack) => panic!("stale revision must not load, got {}", pack.metadata.id),
    }
}
