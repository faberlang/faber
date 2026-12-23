use crate::build_env::{
    AmbientEnv, nested_runtime_env, nested_runtime_env_for_host_and_target,
    nested_runtime_env_for_target, release_manifest_is_pinned_for_version, resolve_display_version,
    sanitize_coff_archive_paths,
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

#[test]
fn msvc_nested_runtime_env_uses_d1trimfile_and_skips_posix_and_unc_paths() {
    let nested = nested_runtime_env_for_target(
        &ambient(
            Some(
                "--remap-path-prefix=/d/a/faber/faber=/faberlang\u{1f}--remap-path-prefix=D:\\a\\faber\\faber=/faberlang\u{1f}--remap-path-prefix=\\\\?\\D:\\a\\faber\\faber=/faberlang\u{1f}--remap-path-prefix=C:\\Users\\runner\\.cargo\\registry=/cargo/registry",
            ),
            None,
            Some("/O2"),
            None,
        ),
        "x86_64-pc-windows-msvc",
    );
    let cflags = &nested
        .iter()
        .find(|(key, _)| key == "CFLAGS")
        .expect("CFLAGS")
        .1;
    assert!(
        cflags.starts_with("/O2 "),
        "inherited CFLAGS kept: {cflags}"
    );
    assert!(
        cflags.contains("/d1trimfile:D:\\a\\faber\\faber"),
        "native root trimmed: {cflags}"
    );
    assert!(
        cflags.contains("/d1trimfile:C:\\Users\\runner\\.cargo\\registry"),
        "registry root trimmed: {cflags}"
    );
    assert!(
        !cflags.contains("-fdebug-prefix-map")
            && !cflags.contains("/d/a/faber")
            && !cflags.contains("\\\\?\\"),
        "non-MSVC flags omitted: {cflags}"
    );
}

#[test]
fn cross_msvc_from_unix_nested_runtime_env_uses_clang_cl_prefix_maps() {
    let nested = nested_runtime_env_for_host_and_target(
        &ambient(
            Some(
                "--remap-path-prefix=/work/faber=/faberlang\u{1f}--remap-path-prefix=/home/user/.cargo/registry=/cargo/registry\u{1f}--remap-path-prefix=/my repo/faber=/faberlang",
            ),
            None,
            Some("/O2"),
            None,
        ),
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
    );
    let cflags = &nested
        .iter()
        .find(|(key, _)| key == "CFLAGS")
        .expect("CFLAGS")
        .1;
    assert_eq!(
        cflags, "/O2",
        "host-visible CFLAGS must not carry /clang: flags: {cflags}"
    );
    let target_cflags = &nested
        .iter()
        .find(|(key, _)| key == "TARGET_CFLAGS")
        .expect("TARGET_CFLAGS")
        .1;
    assert!(
        target_cflags.contains("/clang:-fdebug-prefix-map=/work/faber=/faberlang")
            && target_cflags.contains("/clang:-ffile-prefix-map=/work/faber=/faberlang"),
        "repo root mapped via /clang: in TARGET_CFLAGS: {target_cflags}"
    );
    assert!(
        target_cflags
            .contains("/clang:-fdebug-prefix-map=/home/user/.cargo/registry=/cargo/registry")
            && target_cflags
                .contains("/clang:-ffile-prefix-map=/home/user/.cargo/registry=/cargo/registry"),
        "registry root mapped via /clang: in TARGET_CFLAGS: {target_cflags}"
    );
    assert!(
        target_cflags.contains("\"/clang:-fdebug-prefix-map=/my repo/faber=/faberlang\"")
            && target_cflags.contains("\"/clang:-ffile-prefix-map=/my repo/faber=/faberlang\""),
        "spaced path quoted with /clang: in TARGET_CFLAGS: {target_cflags}"
    );
    assert!(
        !target_cflags.contains("/d1trimfile:"),
        "clang-cl cross-compile must not emit /d1trimfile:: {target_cflags}"
    );
}

fn push_ar_member(archive: &mut Vec<u8>, name: &str, body: &[u8]) {
    let mut header = [b' '; 60];
    header[..name.len()].copy_from_slice(name.as_bytes());
    let size_text = format!("{}", body.len());
    header[48..48 + size_text.len()].copy_from_slice(size_text.as_bytes());
    header[58] = b'`';
    header[59] = b'\n';
    archive.extend_from_slice(&header);
    archive.extend_from_slice(body);
    if body.len() % 2 == 1 {
        archive.push(b'\n');
    }
}

fn synthetic_coff_obj(file_symbol_path: &str, objname_path: &str) -> Vec<u8> {
    // Build a `.debug$S` CodeView C13 section containing `DEBUG_S_SYMBOLS` -> `S_OBJNAME` (`0x1101`)
    // and `DEBUG_S_STRINGTABLE` (`0xF3`), mirroring what MSVC `cl.exe` emits even without `/Zi`.
    let mut debug_s = Vec::new();
    debug_s.extend_from_slice(&4u32.to_le_bytes()); // CV_SIGNATURE_C13

    let mut objname_rec = Vec::new();
    objname_rec.extend_from_slice(&0x1101u16.to_le_bytes()); // S_OBJNAME
    objname_rec.extend_from_slice(&0u32.to_le_bytes()); // signature
    objname_rec.extend_from_slice(objname_path.as_bytes());
    objname_rec.push(0);
    while (objname_rec.len() + 2) % 4 != 0 {
        objname_rec.push(0);
    }
    let mut sym_sub = Vec::new();
    sym_sub.extend_from_slice(&(objname_rec.len() as u16).to_le_bytes());
    sym_sub.extend_from_slice(&objname_rec);

    debug_s.extend_from_slice(&0x0000_00F1u32.to_le_bytes()); // DEBUG_S_SYMBOLS
    debug_s.extend_from_slice(&(sym_sub.len() as u32).to_le_bytes());
    debug_s.extend_from_slice(&sym_sub);
    while debug_s.len() % 4 != 0 {
        debug_s.push(0);
    }

    let mut str_sub = vec![0u8];
    str_sub.extend_from_slice(b"D:\\a\\faber\\faber\\runtime\\clif\\helper.c\0");
    debug_s.extend_from_slice(&0x0000_00F3u32.to_le_bytes()); // DEBUG_S_STRINGTABLE
    debug_s.extend_from_slice(&(str_sub.len() as u32).to_le_bytes());
    debug_s.extend_from_slice(&str_sub);

    // 20-byte COFF header + 1 section header (40 bytes) = 60 bytes before raw section data.
    let raw_ptr: usize = 20 + 40;
    let sym_ptr: usize = raw_ptr + debug_s.len();
    let path_bytes = file_symbol_path.as_bytes();
    let aux_slots = path_bytes.len().div_ceil(18).max(1);
    let num_syms = 1 + aux_slots;

    let mut obj = vec![0u8; 20];
    // Machine = AMD64 (0x8664), NumberOfSections = 1
    obj[0..2].copy_from_slice(&0x8664u16.to_le_bytes());
    obj[2..4].copy_from_slice(&1u16.to_le_bytes());
    obj[8..12].copy_from_slice(&(sym_ptr as u32).to_le_bytes());
    obj[12..16].copy_from_slice(&(num_syms as u32).to_le_bytes());

    let mut sec_hdr = [0u8; 40];
    sec_hdr[0..8].copy_from_slice(b".debug$S");
    sec_hdr[16..20].copy_from_slice(&(debug_s.len() as u32).to_le_bytes());
    sec_hdr[20..24].copy_from_slice(&(raw_ptr as u32).to_le_bytes());
    obj.extend_from_slice(&sec_hdr);
    obj.extend_from_slice(&debug_s);

    let mut file_sym = [0u8; 18];
    file_sym[..5].copy_from_slice(b".file");
    file_sym[16] = 103; // IMAGE_SYM_CLASS_FILE
    file_sym[17] = aux_slots as u8;
    obj.extend_from_slice(&file_sym);

    let mut aux = vec![0u8; aux_slots * 18];
    aux[..path_bytes.len()].copy_from_slice(path_bytes);
    obj.extend_from_slice(&aux);
    obj
}

#[test]
fn sanitize_coff_archive_strips_longname_debug_s_and_file_symbol_directories_in_place() {
    let mut archive = b"!<arch>\n".to_vec();
    // First linker member `/` must remain untouched.
    let linker_body = b"\x00\x00\x00\x01\x00\x00\x01\x00sym\0";
    push_ar_member(&mut archive, "/", linker_body);

    // COFF `//` longnames table with Windows backslash, forward-slash, and bare entries.
    let entry1 = b"D:\\a\\faber\\faber\\target\\x86_64-pc-windows-msvc\\release\\sqlite3.o\0";
    let entry2 = b"C:/cargo/registry/src/ring/curve25519.o\0";
    let entry3 = b"already_bare.o\0";
    let mut longnames = Vec::new();
    let offset1 = longnames.len();
    longnames.extend_from_slice(entry1);
    let offset2 = longnames.len();
    longnames.extend_from_slice(entry2);
    let offset3 = longnames.len();
    longnames.extend_from_slice(entry3);
    push_ar_member(&mut archive, "//", &longnames);

    // COFF `.obj` member carrying a `.file` symbol + `.debug$S` `S_OBJNAME` and string table.
    let obj = synthetic_coff_obj(
        "C:\\cargo\\registry\\src\\ring-0.17.14\\crypto\\curve25519.c",
        "D:\\a\\faber\\faber\\target\\x86_64-pc-windows-msvc\\release\\build\\ring\\out\\curve25519.o",
    );
    push_ar_member(&mut archive, &format!("/{offset1}"), &obj);

    let original_len = archive.len();
    let sanitized = sanitize_coff_archive_paths(&mut archive);
    assert_eq!(
        sanitized, 5,
        "expected 2 longnames + 1 S_OBJNAME + 1 DEBUG_S_STRINGTABLE + 1 COFF .file symbol"
    );
    assert_eq!(archive.len(), original_len, "archive size must not change");

    let text = String::from_utf8_lossy(&archive);
    assert!(!text.contains("D:\\a\\faber"), "repo path leaked");
    assert!(!text.contains("registry"), "registry path leaked");
    assert!(text.contains("sqlite3.o\0"), "sqlite3 basename preserved");
    assert!(
        text.contains("curve25519.o\0"),
        "curve25519.o basename preserved"
    );
    assert!(
        text.contains("curve25519.c\0"),
        "curve25519.c .file symbol preserved"
    );
    assert!(
        text.contains("helper.c\0"),
        "helper.c string table basename preserved"
    );

    // Verify `/<offset>` boundaries inside `//` still start at the exact original offsets.
    let longnames_header_pos = archive
        .windows(16)
        .position(|w| w == b"//              ")
        .expect("longnames header");
    let longnames_body =
        &archive[longnames_header_pos + 60..longnames_header_pos + 60 + longnames.len()];
    assert!(longnames_body[offset1..].starts_with(b"sqlite3.o\0"));
    assert!(longnames_body[offset2..].starts_with(b"curve25519.o\0"));
    assert!(longnames_body[offset3..].starts_with(b"already_bare.o\0"));
}
