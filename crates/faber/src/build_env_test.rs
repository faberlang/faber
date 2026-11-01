use crate::build_env::{AmbientEnv, nested_runtime_env};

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
