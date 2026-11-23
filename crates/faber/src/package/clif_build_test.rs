use super::*;

#[test]
fn prebuilt_archive_rides_only_with_the_feature() {
    // The build feature controls whether this faber embeds a runtime archive.
    assert_eq!(
        PREBUILT_CLIF_RUNTIME.is_some(),
        cfg!(feature = "prebuilt-clif-runtime")
    );
}

#[test]
fn refuses_when_the_host_archive_is_not_embedded() {
    let diagnostic = embedded_runtime_for_host(None, "x86_64-unknown-linux-gnu").unwrap_err();
    assert_eq!(diagnostic.issue(), Some("clif_runtime_archive_unavailable"));
}

#[test]
fn refuses_an_embedded_archive_for_another_host() {
    let diagnostic = embedded_runtime_for_host(
        Some(("aarch64-apple-darwin", b"archive")),
        "x86_64-unknown-linux-gnu",
    )
    .unwrap_err();
    assert_eq!(diagnostic.issue(), Some("clif_runtime_archive_unavailable"));
}

#[test]
fn materializes_the_embedded_bytes_under_the_cache() {
    let cache = tempfile::tempdir().unwrap();
    let (archive, first) = {
        let path = stage_runtime_archive(cache.path(), "aarch64-apple-darwin", b"archive")
            .expect("materializes");
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        (path, modified)
    };
    assert!(archive.starts_with(cache.path().join("clif")));
    assert!(archive.to_string_lossy().contains("aarch64-apple-darwin"));
    assert_eq!(fs::read(&archive).unwrap(), b"archive");
    // An intact entry is reused, not rewritten.
    let again =
        stage_runtime_archive(cache.path(), "aarch64-apple-darwin", b"archive").expect("reuses");
    assert_eq!(again, archive);
    assert_eq!(
        fs::metadata(&again).unwrap().modified().unwrap(),
        first,
        "a matching cache entry must not be rewritten"
    );
}

#[test]
fn repairs_a_damaged_cache_entry() {
    let cache = tempfile::tempdir().unwrap();
    let archive =
        stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"bytes").unwrap();
    fs::write(&archive, b"damaged").unwrap();
    let repaired =
        stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"bytes").unwrap();
    assert_eq!(repaired, archive);
    assert_eq!(fs::read(&repaired).unwrap(), b"bytes");
}

#[test]
fn different_bytes_land_under_different_names() {
    let cache = tempfile::tempdir().unwrap();
    let one = stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"one").unwrap();
    let two = stage_runtime_archive(cache.path(), "x86_64-unknown-linux-gnu", b"two").unwrap();
    assert_ne!(one, two);
    assert_eq!(fs::read(&one).unwrap(), b"one");
    assert_eq!(fs::read(&two).unwrap(), b"two");
}
