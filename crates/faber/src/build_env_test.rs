use crate::build_env::{
    AmbientEnv, nested_runtime_env, release_manifest_is_pinned_for_version, resolve_display_version,
};

fn ambient(
    encoded: Option<&str>,
    rustflags: Option<&str>,
    cflags: Option<&str>,
    target_cflags: Option<&str>,
) -> AmbientEnv {
    AmbientEnv {
        encoded_rustflags: encoded.map(str::to_string),
        rustflags: rustflags.map(str::to_string),
        cflags: cflags.map(str::to_string),
        target_cflags: target_cflags.map(str::to_string),
    }
}

/// A remap whose checkout path contains a space stays one flag in the
/// nested build: the forwarding uses the separator-encoded form, never a
/// space-joined `RUSTFLAGS` string that would split it in two.
#[test]
fn a_spaced_remap_path_is_forwarded_whole() {
    let nested = nested_runtime_env(&ambient(
        Some(
            "--remap-path-prefix=/mi domus/faberlang=/faberlang\u{1f}--remap-path-prefix=/repo=/faberlang",
        ),
        None,
        None,
        None,
    ));
    let encoded = nested
        .iter()
        .find(|(key, _)| key == "CARGO_ENCODED_RUSTFLAGS")
        .expect("remaps forward as CARGO_ENCODED_RUSTFLAGS");
    let flags: Vec<&str> = encoded.1.split('\u{1f}').collect();
    assert_eq!(
        flags,
        vec![
            "--remap-path-prefix=/mi domus/faberlang=/faberlang",
            "--remap-path-prefix=/repo=/faberlang",
        ]
    );
}

/// Inherited C compiler flags (an SDK's `-isysroot`, say) survive a
/// remapped nested build: the prefix maps are appended, not substituted.
#[test]
fn inherited_cflags_survive_a_remapped_nested_build() {
    let nested = nested_runtime_env(&ambient(
        Some("--remap-path-prefix=/repo=/faberlang"),
        None,
        Some("-isysroot /sdk"),
        Some("-arch arm64"),
    ));
    let cflags = &nested
        .iter()
        .find(|(key, _)| key == "CFLAGS")
        .expect("CFLAGS")
        .1;
    assert!(
        cflags.starts_with("-isysroot /sdk "),
        "inherited CFLAGS come first: {cflags}"
    );
    assert!(
        cflags.contains("-fdebug-prefix-map=/repo=/faberlang")
            && cflags.contains("-ffile-prefix-map=/repo=/faberlang"),
        "prefix maps are appended: {cflags}"
    );
    let target = &nested
        .iter()
        .find(|(key, _)| key == "TARGET_CFLAGS")
        .expect("TARGET_CFLAGS")
        .1;
    assert!(
        target.starts_with("-arch arm64 "),
        "inherited TARGET_CFLAGS come first: {target}"
    );
}

/// Without outer remaps the nested env is empty: the caller's removal of
/// the rustflag variables leaves exactly a bare nested build.
#[test]
fn without_remaps_the_nested_env_is_empty() {
    assert!(nested_runtime_env(&ambient(None, None, None, None)).is_empty());
    assert!(
        nested_runtime_env(&ambient(
            Some("--cfg=verbose"),
            Some("-Cdebuginfo=2"),
            Some("-isysroot /sdk"),
            None,
        ))
        .is_empty()
    );
}

/// The plain `RUSTFLAGS` fallback still parses both spellings of the
/// remap flag (checkouts whose cargo predates the encoded form).
#[test]
fn plain_rustflags_remaps_are_parsed_in_both_spellings() {
    let nested = nested_runtime_env(&ambient(
        None,
        Some("--remap-path-prefix=/repo=/faberlang --remap-path-prefix /reg=/cargo/registry"),
        None,
        None,
    ));
    let encoded = &nested
        .iter()
        .find(|(key, _)| key == "CARGO_ENCODED_RUSTFLAGS")
        .expect("CARGO_ENCODED_RUSTFLAGS")
        .1;
    let flags: Vec<&str> = encoded.split('\u{1f}').collect();
    assert_eq!(
        flags,
        vec![
            "--remap-path-prefix=/repo=/faberlang",
            "--remap-path-prefix=/reg=/cargo/registry",
        ]
    );
}

#[test]
fn display_version_appends_edge_when_head_is_ahead_of_shipped_release() {
    assert_eq!(
        resolve_display_version("1.37.0", None, Some("aaaa"), Some("bbbb")),
        "1.37.0+edge"
    );
    assert_eq!(
        resolve_display_version("1.37.0", Some(""), Some("aaaa"), Some("bbbb")),
        "1.37.0+edge"
    );
}

#[test]
fn display_version_stays_plain_for_exact_release_unreleased_branch_or_non_git() {
    // Rebuilding the exact tagged release commit stays plain.
    assert_eq!(
        resolve_display_version("1.37.0", None, Some("aaaa"), Some("aaaa")),
        "1.37.0"
    );
    // Cutting an unreleased version (e.g. release/v1.38.0 before tagging) has no shipped commit.
    assert_eq!(
        resolve_display_version("1.38.0", None, Some("aaaa"), None),
        "1.38.0"
    );
    // Source builds outside a git checkout stay plain.
    assert_eq!(
        resolve_display_version("1.37.0", None, None, Some("bbbb")),
        "1.37.0"
    );
    assert_eq!(
        resolve_display_version("1.37.0", None, None, None),
        "1.37.0"
    );
}

#[test]
fn display_version_channel_override_wins_and_never_duplicates_edge() {
    assert_eq!(
        resolve_display_version("1.37.0", Some("edge"), None, None),
        "1.37.0+edge"
    );
    assert_eq!(
        resolve_display_version("1.37.0", Some(" EDGE "), Some("aaaa"), Some("aaaa")),
        "1.37.0+edge"
    );
    assert_eq!(
        resolve_display_version("1.37.0", Some("stable"), Some("aaaa"), Some("bbbb")),
        "1.37.0"
    );
    assert_eq!(
        resolve_display_version("1.37.0", Some("release"), Some("aaaa"), Some("bbbb")),
        "1.37.0"
    );
    assert_eq!(
        resolve_display_version("1.37.0+edge", Some("edge"), None, None),
        "1.37.0+edge"
    );
    assert_eq!(
        resolve_display_version("1.37.0+meta", Some("edge"), None, None),
        "1.37.0+meta.edge"
    );
}

#[test]
fn pinned_release_manifest_matches_only_shipped_version_with_real_digest() {
    let pinned = "\
schemaVersion: \"1\"
releaseIntent:
  component: faber
  version: \"1.37.0\"
  channel: candidate
pinnedInputs:
  source:
    - name: faber
      commit: b839392ac7947e45a24a80cd72f692a575a89c82
  packs:
    - name: launcher
      component: faber
      version: \"1.37.0\"
      digest: sha256:bfd33d83c756bb44e18b1dd1891711986ae16851027df9c37c973a0d1ee9c817
";
    assert!(release_manifest_is_pinned_for_version(pinned, "1.37.0"));
    assert!(!release_manifest_is_pinned_for_version(pinned, "1.38.0"));

    let provisional = pinned.replace(
        "sha256:bfd33d83c756bb44e18b1dd1891711986ae16851027df9c37c973a0d1ee9c817",
        "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    );
    assert!(!release_manifest_is_pinned_for_version(
        &provisional,
        "1.37.0"
    ));
    assert!(!release_manifest_is_pinned_for_version("", "1.37.0"));
}
