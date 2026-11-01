//! Environment forwarding for the nested runtime-archive builds.
//!
//! Shared between the build script (`build.rs` runs the nested `cargo build`
//! for the `prebuilt-*-runtime` archives) and the unit tests that pin the
//! forwarding contract. Everything here is a pure function of the ambient
//! environment values; the build script reads the process environment into
//! [`AmbientEnv`] and calls [`nested_runtime_env`].

/// The ambient environment values the nested env is derived from.
#[derive(Default)]
pub(crate) struct AmbientEnv {
    pub encoded_rustflags: Option<String>,
    pub rustflags: Option<String>,
    pub cflags: Option<String>,
    pub target_cflags: Option<String>,
}

/// The `--remap-path-prefix=OLD=NEW` pairs of the outer build's rustflags,
/// or an empty vector when the outer build sets none.
///
/// Cargo does not hand `RUSTFLAGS` itself to build scripts; it exposes the
/// effective flags as `CARGO_ENCODED_RUSTFLAGS` (flags separated by `\u{1f}`).
/// Both the `--remap-path-prefix=X` and `--remap-path-prefix X` spellings are
/// recognized; every other flag stays with the outer build. The encoded form
/// splits on the separator only, so a remap whose path contains a space stays
/// one flag; the plain `RUSTFLAGS` form is whitespace-split by cargo itself,
/// so a spaced path is already unrepresentable there.
pub(crate) fn outer_remap_pairs(ambient: &AmbientEnv) -> Vec<(String, String)> {
    let outer: Vec<String> = if let Some(encoded) = &ambient.encoded_rustflags {
        encoded
            .split('\u{1f}')
            .filter(|flag| !flag.is_empty())
            .map(str::to_string)
            .collect()
    } else if let Some(rustflags) = &ambient.rustflags {
        rustflags.split_whitespace().map(str::to_string).collect()
    } else {
        Vec::new()
    };
    let mut remaps = Vec::new();
    let mut flags = outer.iter().peekable();
    while let Some(flag) = flags.next() {
        if let Some(value) = flag
            .strip_prefix("--remap-path-prefix=")
            .and_then(|value| value.split_once('='))
        {
            remaps.push((value.0.to_string(), value.1.to_string()));
        } else if flag == "--remap-path-prefix" {
            if let Some(value) = flags.peek().and_then(|next| next.split_once('=')) {
                remaps.push((value.0.to_string(), value.1.to_string()));
            }
        }
    }
    remaps
}

/// Environment for a nested runtime-archive build (the `runtime/llvm` and
/// `runtime/clif` static archives embedded by the `prebuilt-*-runtime`
/// features).
///
/// The outer build's rustc flags belong to the outer build, so the caller
/// clears `RUSTFLAGS` and `CARGO_ENCODED_RUSTFLAGS` from the nested build —
/// with one exception: the outer `--remap-path-prefix` flags must reach the
/// nested build too, because the built archive is embedded byte-for-byte into
/// the shipped binary and an unremapped checkout or registry path inside it
/// (a panic location, or a C crate's DWARF) would leak into the release
/// binary (`scripta/scan-release-leakage`). The remaps are forwarded as
/// `CARGO_ENCODED_RUSTFLAGS` (the separator form, so a path containing a
/// space stays one flag) and as `-fdebug-prefix-map`/`-ffile-prefix-map` C
/// flags for the C and assembly objects the runtime's C crates (for example
/// `ring`'s pregenerated assembly) compile through their build scripts. The
/// inherited `CFLAGS`/`TARGET_CFLAGS` (an SDK's `-isysroot`, say) are kept
/// and the prefix maps are appended. With no outer remaps the nested env is
/// empty: the nested build is exactly a bare one.
pub(crate) fn nested_runtime_env(ambient: &AmbientEnv) -> Vec<(String, String)> {
    let remaps = outer_remap_pairs(ambient);
    if remaps.is_empty() {
        return Vec::new();
    }
    let mut encoded_flags = Vec::new();
    let mut maps = String::new();
    for (old, new) in &remaps {
        encoded_flags.push(format!("--remap-path-prefix={old}={new}"));
        if !maps.is_empty() {
            maps.push(' ');
        }
        maps.push_str(&format!("-fdebug-prefix-map={old}={new}"));
        maps.push(' ');
        maps.push_str(&format!("-ffile-prefix-map={old}={new}"));
    }
    let with_inherited = |inherited: Option<&String>| {
        let mut flags = inherited
            .map(String::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        if !flags.is_empty() && !maps.is_empty() {
            flags.push(' ');
        }
        flags.push_str(&maps);
        flags
    };
    vec![
        (
            "CARGO_ENCODED_RUSTFLAGS".to_string(),
            encoded_flags.join("\u{1f}"),
        ),
        (
            "CFLAGS".to_string(),
            with_inherited(ambient.cflags.as_ref()),
        ),
        (
            "TARGET_CFLAGS".to_string(),
            with_inherited(ambient.target_cflags.as_ref()),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
