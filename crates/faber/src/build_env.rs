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
        } else if flag == "--remap-path-prefix"
            && let Some(value) = flags.peek().and_then(|next| next.split_once('='))
        {
            remaps.push((value.0.to_string(), value.1.to_string()));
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
    use std::fmt::Write as _;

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
        write!(&mut maps, "-fdebug-prefix-map={old}={new}")
            .expect("writing prefix maps to a String cannot fail");
        maps.push(' ');
        write!(&mut maps, "-ffile-prefix-map={old}={new}")
            .expect("writing prefix maps to a String cannot fail");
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
