//! Environment overrides for the runtime archives embedded by `build.rs`.
//!
//! The build script supplies a snapshot in `AmbientEnv`, clears the nested command's Rust flag
//! variables, and applies `nested_runtime_env` before launching Cargo. This module only constructs
//! strings: it neither reads the process environment nor starts a build. Tests in
//! `build_env_test.rs` use the same implementation through the library target.
//!
//! Only path remaps cross the Rust flag boundary; unrelated outer-build flags must not affect
//! the separately built runtime. C flag overrides preserve inherited settings and append matching
//! prefix maps. Missing or malformed remap flags are ignored, not diagnosed; an empty override
//! list means to leave the remaining inherited environment alone.

/// Snapshot of outer-build flags; `None` means the variable was absent.
///
/// Values are supplied by the caller, not fetched here. `build.rs` converts non-Unicode
/// environment values lossily before constructing this record.
#[derive(Default)]
pub(crate) struct AmbientEnv {
    /// `CARGO_ENCODED_RUSTFLAGS`, separated by U+001F. Even `Some("")` takes precedence over
    /// `rustflags`; this is Cargo's effective outer-build flag stream.
    pub encoded_rustflags: Option<String>,
    /// Whitespace-split `RUSTFLAGS`, consulted only when the encoded form is `None`.
    pub rustflags: Option<String>,
    /// Inherited `CFLAGS`; surrounding whitespace is trimmed when constructing an override.
    pub cflags: Option<String>,
    /// Inherited `TARGET_CFLAGS`, preserved independently of `cflags`.
    pub target_cflags: Option<String>,
}

/// Extract the outer build's `--remap-path-prefix=OLD=NEW` pairs in encounter order.
///
/// Cargo exposes effective flags to build scripts through `CARGO_ENCODED_RUSTFLAGS`; this wins
/// whenever present, including an empty value. Its U+001F separators preserve spaces within one
/// flag. Only when it is absent does the whitespace-split `RUSTFLAGS` fallback apply; that fallback
/// does not interpret shell quotes.
///
/// Both `--remap-path-prefix=X=Y` and `--remap-path-prefix X=Y` are recognized. Values split at
/// their first `=`; empty sides and repeated mappings are preserved without path validation.
/// Unrelated flags and remap spellings without a value containing `=` are ignored. No matches
/// produce an empty vector; no environment is mutated.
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

/// Construct overrides for a nested runtime-archive build, without applying them.
///
/// The caller must remove `RUSTFLAGS` and `CARGO_ENCODED_RUSTFLAGS` from the nested command first.
/// Other Rust flags belong to the outer build, but path remaps must survive because the archive
/// is embedded byte-for-byte in the shipped binary. Otherwise runtime panic locations or native
/// debug information can disclose the build's source paths.
///
/// When remaps exist, returns exactly three entries in order: `CARGO_ENCODED_RUSTFLAGS` containing
/// only remaps, then `CFLAGS` and `TARGET_CFLAGS` containing their inherited values followed by
/// `-fdebug-prefix-map` and `-ffile-prefix-map` options. Rust flags use U+001F separators. The C
/// options are space-joined without quoting; preservation of whitespace-containing paths through
/// downstream C build scripts is not verified here.
///
/// With no remaps this returns an empty vector, not a request to clear C flags: the command keeps
/// its inherited C environment. This function does not validate compiler support for these flags.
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
