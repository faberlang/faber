//! `workspace_root` must resolve this checkout when the test runs, not bake in
//! the path from compile time: a reused target directory keeps binaries whose
//! baked checkout path no longer exists, and the workspace ratchets would then
//! read a dead tree (or pass vacuously on absent files).

#[test]
fn workspace_root_resolves_after_the_compile_time_path_goes_stale() {
    let resolved = radix_hygiene::workspace_root().expect("locate this checkout's workspace root");
    let root_manifest =
        std::fs::read_to_string(resolved.join("Cargo.toml")).expect("read the root manifest");
    assert!(
        root_manifest.contains("[workspace]"),
        "resolved root {resolved:?} is not a workspace"
    );
    assert!(
        resolved.join("crates/radix-hygiene/Cargo.toml").is_file(),
        "resolved root {resolved:?} does not hold this crate"
    );

    // The compile-time path of a stale binary names a checkout that no longer
    // exists; resolution must fall through to the running binary's location and
    // still land here, with and without the runtime override set.
    let original = std::env::var("CARGO_MANIFEST_DIR").ok();
    unsafe {
        std::env::set_var(
            "CARGO_MANIFEST_DIR",
            "/nonexistent/radix/crates/radix-hygiene",
        )
    };
    let stale = radix_hygiene::workspace_root().expect("resolve with a stale runtime path");
    assert_eq!(stale, resolved, "a stale runtime path must not win");
    unsafe { std::env::remove_var("CARGO_MANIFEST_DIR") };
    let unset = radix_hygiene::workspace_root().expect("resolve with no runtime path");
    assert_eq!(
        unset, resolved,
        "no runtime path must still find the checkout"
    );
    if let Some(value) = original {
        unsafe { std::env::set_var("CARGO_MANIFEST_DIR", value) };
    }
}
