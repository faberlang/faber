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

use std::fmt::Write as _;

/// The ambient environment values the nested env is derived from.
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
#[allow(dead_code)] // Exercised directly by Unix unit tests; build.rs uses `nested_runtime_env_for_target`.
pub(crate) fn nested_runtime_env(ambient: &AmbientEnv) -> Vec<(String, String)> {
    nested_runtime_env_for_target(ambient, "")
}

/// Target-aware variant of [`nested_runtime_env`].
///
/// On `*-windows-msvc` targets, MSVC `cl.exe` does not understand GCC/Clang's `-fdebug-prefix-map`
/// / `-ffile-prefix-map` flags and instead trims source paths with `/d1trimfile:<prefix>`.
pub(crate) fn nested_runtime_env_for_target(
    ambient: &AmbientEnv,
    target: &str,
) -> Vec<(String, String)> {
    let remaps = outer_remap_pairs(ambient);
    if remaps.is_empty() {
        return Vec::new();
    }
    let is_msvc = target.contains("-windows-msvc");
    let mut encoded_flags = Vec::new();
    let mut maps = String::new();
    for (old, new) in &remaps {
        encoded_flags.push(format!("--remap-path-prefix={old}={new}"));
        if is_msvc {
            // Only forward Windows-native prefixes (not MSYS `/d/...` or `\\?\...` forms) to `cl.exe`.
            if !old.starts_with(r"\\?\") && (old.contains(':') || old.contains('\\')) {
                if !maps.is_empty() {
                    maps.push(' ');
                }
                if old.contains(' ') {
                    write!(&mut maps, "\"/d1trimfile:{old}\"").ok();
                } else {
                    write!(&mut maps, "/d1trimfile:{old}").ok();
                }
            }
        } else {
            if !maps.is_empty() {
                maps.push(' ');
            }
            write!(&mut maps, "-fdebug-prefix-map={old}={new}").ok();
            write!(&mut maps, " -ffile-prefix-map={old}={new}").ok();
        }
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

/// Strip host directory prefixes in-place from a Windows COFF static library (`.lib`).
///
/// MSVC `lib.exe` (invoked by `cc` for native C dependencies like `libsqlite3-sys` and `ring`)
/// records full absolute `.o` paths in the COFF archive `//` longnames table, and `cl.exe` can
/// emit full source paths in COFF `IMAGE_SYM_CLASS_FILE` (`.file`) auxiliary symbol records.
/// Because `faber_rt_clif.lib` is embedded raw inside `faber.exe`, those paths would otherwise
/// trip `scan-release-leakage`.
///
/// Every replacement happens strictly in-place with NUL padding, preserving the exact archive
/// size, member offsets, `/<offset>` longname indices, COFF linker symbol tables, and object
/// symbol indices. Returns the number of paths sanitized.
#[allow(dead_code)] // Used by `build.rs` on Windows MSVC targets and tested on all hosts.
pub(crate) fn sanitize_coff_archive_paths(bytes: &mut [u8]) -> usize {
    const MAGIC: &[u8; 8] = b"!<arch>\n";
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return 0;
    }
    let mut sanitized = 0;
    let mut offset = MAGIC.len();
    while offset + 60 <= bytes.len() {
        let header = &bytes[offset..offset + 60];
        if &header[58..60] != b"`\n" {
            break;
        }
        let name = &header[0..16];
        let Ok(size_str) = std::str::from_utf8(&header[48..58]) else {
            break;
        };
        let Ok(size) = size_str.trim().parse::<usize>() else {
            break;
        };
        let body_start = offset + 60;
        let Some(body_end) = body_start.checked_add(size) else {
            break;
        };
        if body_end > bytes.len() {
            break;
        }
        let is_longnames = name == b"//              ";
        let is_linker_member = name == b"/               "
            || name == b"/SYM64/         "
            || name.starts_with(b"__.SYMDEF");
        if is_longnames {
            sanitized += sanitize_coff_longnames(&mut bytes[body_start..body_end]);
        } else if !is_linker_member {
            sanitized += sanitize_coff_object_file_symbols(&mut bytes[body_start..body_end]);
        }
        // `ar` members are 2-byte aligned; odd-sized members are followed by a `\n` pad byte.
        offset = body_end + (size & 1);
    }
    sanitized
}

/// Sanitize NUL-terminated path strings inside a COFF `//` longnames table in-place.
fn sanitize_coff_longnames(table: &mut [u8]) -> usize {
    // Windows COFF `//` entries are NUL-terminated. Leave GNU `/\n` tables untouched.
    if !table.contains(&0) {
        return 0;
    }
    let mut count = 0;
    let mut start = 0;
    while start < table.len() {
        let end = table[start..]
            .iter()
            .position(|&b| b == 0)
            .map_or(table.len(), |rel| start + rel);
        if end > start && strip_dir_prefix_in_place(&mut table[start..end]) {
            count += 1;
        }
        start = end + 1;
    }
    count
}

/// Sanitize `IMAGE_SYM_CLASS_FILE` (`.file`, class `103`) auxiliary symbol records inside a COFF
/// `.obj` (both standard COFF and BigObj formats) in-place.
fn sanitize_coff_object_file_symbols(obj: &mut [u8]) -> usize {
    const IMAGE_SYM_CLASS_FILE: u8 = 103;
    const BIGOBJ_MAGIC: [u8; 16] = [
        0xc7, 0xa1, 0xba, 0xd1, 0xee, 0xba, 0xa9, 0x4b, 0xaf, 0x20, 0xfa, 0xf6, 0x6a, 0xa4, 0xdc,
        0xb8,
    ];
    if obj.len() < 20 {
        return 0;
    }
    let sig1 = u16::from_le_bytes([obj[0], obj[1]]);
    let sig2 = u16::from_le_bytes([obj[2], obj[3]]);
    let (sym_offset, num_syms, sym_size, class_offset, aux_offset) = if sig1 == 0 && sig2 == 0xFFFF
    {
        // AnonObjectHeaderBigobj (56-byte header, 20-byte symbols).
        if obj.len() < 56 {
            return 0;
        }
        let version = u16::from_le_bytes([obj[4], obj[5]]);
        if version < 2 || obj[12..28] != BIGOBJ_MAGIC {
            return 0;
        }
        let ptr = u32::from_le_bytes([obj[44], obj[45], obj[46], obj[47]]) as usize;
        let count = u32::from_le_bytes([obj[48], obj[49], obj[50], obj[51]]) as usize;
        (ptr, count, 20usize, 18usize, 19usize)
    } else {
        // Standard COFF FileHeader (20-byte header, 18-byte symbols).
        let ptr = u32::from_le_bytes([obj[8], obj[9], obj[10], obj[11]]) as usize;
        let count = u32::from_le_bytes([obj[12], obj[13], obj[14], obj[15]]) as usize;
        (ptr, count, 18usize, 16usize, 17usize)
    };
    if sym_offset == 0 || num_syms == 0 {
        return 0;
    }
    let Some(table_bytes) = num_syms.checked_mul(sym_size) else {
        return 0;
    };
    let Some(table_end) = sym_offset.checked_add(table_bytes) else {
        return 0;
    };
    if table_end > obj.len() {
        return 0;
    }

    let mut sanitized = 0;
    let mut index = 0;
    while index < num_syms {
        let entry_start = sym_offset + index * sym_size;
        let storage_class = obj[entry_start + class_offset];
        let num_aux = obj[entry_start + aux_offset] as usize;
        if storage_class == IMAGE_SYM_CLASS_FILE && num_aux > 0 && index + 1 + num_aux <= num_syms {
            let aux_start = entry_start + sym_size;
            let aux_end = aux_start + num_aux * sym_size;
            let aux = &mut obj[aux_start..aux_end];
            let str_end = aux.iter().position(|&b| b == 0).unwrap_or(aux.len());
            if strip_dir_prefix_in_place(&mut aux[..str_end]) {
                sanitized += 1;
            }
        }
        index += 1 + num_aux;
    }
    sanitized
}

/// Replace `path` bytes in-place with just its basename, NUL-padding the remainder.
/// Returns `true` if a directory separator was present and stripped.
fn strip_dir_prefix_in_place(slot: &mut [u8]) -> bool {
    let Some(last_sep) = slot.iter().rposition(|&b| b == b'\\' || b == b'/') else {
        return false;
    };
    let base_start = last_sep + 1;
    let base_len = slot.len() - base_start;
    if base_len == 0 {
        return false;
    }
    slot.copy_within(base_start.., 0);
    slot[base_len..].fill(0);
    true
}

/// Provisional placeholder digest committed on a release branch before the launcher binary is
/// built and pinned. A manifest carrying this digest is an unreleased candidate, not a shipped
/// release.
const PROVISIONAL_LAUNCHER_DIGEST: &str =
    "sha256:0000000000000000000000000000000000000000000000000000000000000000";

/// Compute the user-facing display version (`<version>` or `<version>+edge`).
///
/// An explicit `channel_override` (`FABER_BUILD_CHANNEL`) takes precedence when non-empty:
/// - `"edge"` (case-insensitive) appends `+edge` (or `.edge` if build metadata already exists).
/// - `"stable"` or `"release"` (case-insensitive) keeps `pkg_version` verbatim.
///
/// Without an explicit override, compares `head_commit` against `shipped_release_commit` (resolved
/// from the `faber/v<pkg_version>` git tag, or from a pinned `release-manifest.yaml` when the tag
/// is absent in a partial clone):
/// - When `shipped_release_commit` is known and differs from `head_commit`, returns `<version>+edge`.
/// - Otherwise (cutting an unreleased version before its tag exists, rebuilding the exact tagged
///   release commit, or building outside git), returns `pkg_version` verbatim.
pub(crate) fn resolve_display_version(
    pkg_version: &str,
    channel_override: Option<&str>,
    head_commit: Option<&str>,
    shipped_release_commit: Option<&str>,
) -> String {
    let channel = channel_override
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let is_edge = match channel {
        Some(value) if value.eq_ignore_ascii_case("edge") => true,
        Some(value)
            if value.eq_ignore_ascii_case("stable") || value.eq_ignore_ascii_case("release") =>
        {
            false
        }
        _ => match (
            head_commit.map(str::trim).filter(|value| !value.is_empty()),
            shipped_release_commit
                .map(str::trim)
                .filter(|value| !value.is_empty()),
        ) {
            (Some(head), Some(release)) => head != release,
            _ => false,
        },
    };
    if !is_edge {
        return pkg_version.to_owned();
    }
    if let Some((_, build)) = pkg_version.split_once('+') {
        if build.split('.').any(|part| part == "edge") {
            return pkg_version.to_owned();
        }
        return format!("{pkg_version}.edge");
    }
    format!("{pkg_version}+edge")
}

/// Return `true` when `release-manifest.yaml` declares `pkg_version` as its `releaseIntent.version`
/// and already carries a non-provisional `sha256:` launcher pack digest.
///
/// WHY: Persistent CI/dev lanes fetch `origin/main` without `--tags`, so a clone can sit hundreds
/// of commits past `faber/vX.Y.Z` without that tag in `.git/refs/tags`. A pinned launcher digest
/// in `release-manifest.yaml` proves `X.Y.Z` already shipped, whereas a `release/vX.Y.Z` branch
/// being built before publication still holds the all-zero provisional digest.
pub(crate) fn release_manifest_is_pinned_for_version(
    manifest_text: &str,
    pkg_version: &str,
) -> bool {
    let mut section = "";
    let mut in_packs = false;
    let mut in_launcher_pack = false;
    let mut version_matches = false;
    let mut launcher_digest_pinned = false;

    for raw_line in manifest_text.lines() {
        let line = raw_line.trim_end();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();
        if indent == 0 {
            section = trimmed.strip_suffix(':').unwrap_or("");
            in_packs = false;
            in_launcher_pack = false;
            continue;
        }
        if section == "releaseIntent" && indent == 2 {
            if let Some(value) = trimmed.strip_prefix("version:") {
                version_matches = strip_yaml_scalar(value) == pkg_version;
            }
            continue;
        }
        if section == "pinnedInputs" {
            if indent == 2 {
                in_packs = trimmed == "packs:";
                in_launcher_pack = false;
                continue;
            }
            if !in_packs {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("- ") {
                in_launcher_pack = rest
                    .strip_prefix("name:")
                    .is_some_and(|value| strip_yaml_scalar(value) == "launcher");
            } else if in_launcher_pack && let Some(value) = trimmed.strip_prefix("digest:") {
                let digest = strip_yaml_scalar(value);
                launcher_digest_pinned = is_pinned_sha256_digest(digest);
            }
        }
    }
    version_matches && launcher_digest_pinned
}

fn strip_yaml_scalar(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
        .unwrap_or(trimmed)
}

fn is_pinned_sha256_digest(digest: &str) -> bool {
    if digest == PROVISIONAL_LAUNCHER_DIGEST {
        return false;
    }
    digest
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}
