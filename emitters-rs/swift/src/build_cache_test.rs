use super::*;

#[test]
fn runtime_ready_requires_all_artifacts() {
    let dir = tempfile::tempdir().unwrap();
    assert!(!runtime_cache_ready(dir.path()));
    for name in [".ready", "libFaberRuntime.a", "FaberRuntime.swiftmodule"] {
        std::fs::write(dir.path().join(name), "").unwrap();
        if name != "FaberRuntime.swiftmodule" {
            assert!(!runtime_cache_ready(dir.path()));
        }
    }
    assert!(runtime_cache_ready(dir.path()));
    std::fs::remove_file(dir.path().join("libFaberRuntime.a")).unwrap();
    assert!(!runtime_cache_ready(dir.path()));
}
