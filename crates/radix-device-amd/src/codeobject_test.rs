#![allow(
    clippy::cast_possible_truncation,
    reason = "the test writer emits lengths below 32 into one-byte MessagePack fields"
)]

use super::*;

/// A real code object: `llc -mcpu=gfx942` + `ld.lld -shared` of
/// `fixtures/scale_noop.ll` (two kernels, code object v6 metadata with the
/// compiler's hidden arguments).
pub(crate) const FIXTURE: &[u8] = include_bytes!("fixtures/scale_noop_gfx942.hsaco");

/// One kernel's arguments: `(value_kind, offset, size)`.
type Args<'a> = &'a [(&'a str, u32, u32)];

// A tiny MessagePack writer and ELF wrapper: enough to build malformed and
// unusual images the compiler would never emit.
pub(crate) mod build {
    pub fn str_(out: &mut Vec<u8>, text: &str) {
        assert!(text.len() < 32);
        out.push(0xa0 | text.len() as u8);
        out.extend_from_slice(text.as_bytes());
    }
    pub fn uint(out: &mut Vec<u8>, value: u32) {
        out.push(0xce);
        out.extend_from_slice(&value.to_be_bytes());
    }
    pub fn map(out: &mut Vec<u8>, len: u8) {
        out.push(0x80 | len);
    }
    pub fn array(out: &mut Vec<u8>, len: u8) {
        out.push(0x90 | len);
    }

    /// Metadata for kernels `(name, [(kind, offset, size)])`.
    pub fn metadata(target: Option<&str>, kernels: &[(&str, super::Args<'_>)]) -> Vec<u8> {
        let mut out = Vec::new();
        map(&mut out, if target.is_some() { 2 } else { 1 });
        str_(&mut out, "amdhsa.kernels");
        array(&mut out, kernels.len() as u8);
        for (name, args) in kernels {
            map(&mut out, 2);
            str_(&mut out, ".name");
            str_(&mut out, name);
            str_(&mut out, ".args");
            array(&mut out, args.len() as u8);
            for (kind, offset, size) in *args {
                map(&mut out, 3);
                str_(&mut out, ".value_kind");
                str_(&mut out, kind);
                str_(&mut out, ".offset");
                uint(&mut out, *offset);
                str_(&mut out, ".size");
                uint(&mut out, *size);
            }
        }
        if let Some(target) = target {
            str_(&mut out, "amdhsa.target");
            // Longer than a fixstr: use str8.
            out.push(0xd9);
            out.push(target.len() as u8);
            out.extend_from_slice(target.as_bytes());
        }
        out
    }

    /// One note (`AMDGPU`, type `kind`) wrapping `desc`.
    pub fn note(kind: u32, desc: &[u8]) -> Vec<u8> {
        let name = b"AMDGPU\0";
        let mut out = Vec::new();
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(name);
        out.push(0);
        out.extend_from_slice(desc);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out
    }

    /// A 64-bit little-endian ELF with one `PT_NOTE` holding `notes`.
    pub fn elf(machine: u16, notes: &[u8]) -> Vec<u8> {
        elf_with_flags(machine, 0, notes)
    }

    /// As [`elf`], with `e_flags` set (the low byte is `EF_AMDGPU_MACH`).
    pub fn elf_with_flags(machine: u16, flags: u32, notes: &[u8]) -> Vec<u8> {
        let mut out = vec![0_u8; 64 + 56];
        out[48..52].copy_from_slice(&flags.to_le_bytes());
        out[..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[5] = 1;
        out[18..20].copy_from_slice(&machine.to_le_bytes());
        out[32..40].copy_from_slice(&64_u64.to_le_bytes());
        out[54..56].copy_from_slice(&56_u16.to_le_bytes());
        out[56..58].copy_from_slice(&1_u16.to_le_bytes());
        out[64..68].copy_from_slice(&4_u32.to_le_bytes());
        out[72..80].copy_from_slice(&120_u64.to_le_bytes());
        out[96..104].copy_from_slice(&(notes.len() as u64).to_le_bytes());
        out.extend_from_slice(notes);
        out
    }

    /// A complete synthetic code object.
    pub fn object(target: Option<&str>, kernels: &[(&str, super::Args<'_>)]) -> Vec<u8> {
        elf(224, &note(32, &metadata(target, kernels)))
    }
}

#[test]
fn a_real_code_object_yields_explicit_argument_sizes_only() {
    let object = parse(FIXTURE).unwrap();
    assert_eq!(object.mach, 0x4c);
    assert_eq!(
        object.target.as_deref(),
        Some("amdgcn-amd-amdhsa-unknown-gfx942")
    );
    assert_eq!(object.processor(), Some("gfx942"));
    // `scale(out: ptr, in: ptr, n: i32, extent: i64)` plus 20 hidden arguments
    // the compiler adds: only the four explicit ones are the signature.
    assert_eq!(object.kernels["scale"].param_sizes, vec![8, 8, 4, 8]);
    assert_eq!(object.global_buffers["scale"], vec![0, 1]);
    assert_eq!(object.kernels["noop"].param_sizes, Vec::<u32>::new());
    assert_eq!(object.kernels.len(), 2);
}

#[test]
fn arguments_are_ordered_by_kernel_argument_offset_not_metadata_order() {
    let image = build::object(
        None,
        &[(
            "k",
            &[
                ("by_value", 8, 4),
                ("hidden_block_count_x", 12, 4),
                ("global_buffer", 0, 8),
            ],
        )],
    );
    let object = parse(&image).unwrap();
    assert_eq!(object.kernels["k"].param_sizes, vec![8, 4]);
    assert_eq!(object.global_buffers["k"], vec![0]);
    assert_eq!(object.target, None);
    assert_eq!(object.processor(), None);
}

#[test]
fn the_target_names_the_processor_without_features_and_generic_targets_name_none() {
    for target in [
        "amdgcn-amd-amdhsa--gfx90a:xnack+",
        "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-",
        "amdgcn-amd-amdhsa-unknown-gfx90a",
    ] {
        let image = build::object(Some(target), &[("k", &[])]);
        assert_eq!(
            parse(&image).unwrap().processor(),
            Some("gfx90a"),
            "{target}"
        );
    }
    let image = build::object(Some("amdgcn-amd-amdhsa--gfx9-generic"), &[("k", &[])]);
    assert_eq!(parse(&image).unwrap().processor(), None);
}

#[test]
fn a_non_elf_image_and_a_foreign_elf_are_rejected() {
    let text = parse(b".version 8.7\n.target sm_80\n").unwrap_err();
    assert_eq!(text.class, AmdErrorClass::Rejected);
    let mut x86 = build::elf(62, &build::note(32, &build::metadata(None, &[])));
    let error = parse(&x86).unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert!(error.args.contains(&("elf_machine", "62".to_owned())));
    assert!(
        error
            .args
            .contains(&("expected_elf_machine", "224".to_owned()))
    );
    // 32-bit and big-endian ELF classes are refused, not misread.
    x86[4] = 1;
    assert_eq!(parse(&x86).unwrap_err().class, AmdErrorClass::Rejected);
}

#[test]
fn an_offload_bundle_is_unsupported_not_malformed() {
    let error = parse(b"__CLANG_OFFLOAD_BUNDLE__\0\0\0\0").unwrap_err();
    assert_eq!(error.class, AmdErrorClass::UnsupportedNotYet);
}

#[test]
fn a_code_object_without_metadata_is_rejected() {
    let other_note = build::note(1, b"abcd");
    let error = parse(&build::elf(224, &other_note)).unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert!(
        error
            .args
            .contains(&("missing_note", "NT_AMDGPU_METADATA".to_owned()))
    );
}

#[test]
fn malformed_metadata_never_panics_and_is_rejected() {
    // Every truncation of a real metadata note is a clean failure.
    let metadata = build::metadata(
        Some("amdgcn-amd-amdhsa--gfx942"),
        &[("k", &[("global_buffer", 0, 8)])],
    );
    for cut in 0..metadata.len() {
        let image = build::elf(224, &build::note(32, &metadata[..cut]));
        let result = parse(&image);
        assert!(result.is_err(), "a metadata cut at {cut} must not parse");
    }
    // Truncating the ELF itself, byte by byte, never panics.
    for cut in (0..FIXTURE.len()).step_by(97) {
        let _ = parse(&FIXTURE[..cut]);
    }
    // A hostile length: an array claiming more elements than the note holds.
    let mut hostile = vec![0x81, 0xae];
    hostile.extend_from_slice(b"amdhsa.kernels");
    hostile.extend_from_slice(&[0xdd, 0xff, 0xff, 0xff, 0xff]);
    let error = parse(&build::elf(224, &build::note(32, &hostile))).unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    // Nesting past the limit.
    let nested = vec![0x91; 64];
    let error = parse(&build::elf(224, &build::note(32, &nested))).unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
}

#[test]
fn a_kernel_argument_missing_its_size_is_rejected_not_defaulted() {
    let mut metadata = Vec::new();
    build::map(&mut metadata, 1);
    build::str_(&mut metadata, "amdhsa.kernels");
    build::array(&mut metadata, 1);
    build::map(&mut metadata, 2);
    build::str_(&mut metadata, ".name");
    build::str_(&mut metadata, "k");
    build::str_(&mut metadata, ".args");
    build::array(&mut metadata, 1);
    build::map(&mut metadata, 2);
    build::str_(&mut metadata, ".value_kind");
    build::str_(&mut metadata, "by_value");
    build::str_(&mut metadata, ".offset");
    build::uint(&mut metadata, 0);
    let error = parse(&build::elf(224, &build::note(32, &metadata))).unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert!(error.args.contains(&("kernel", "k".to_owned())));
    assert!(error.args.contains(&("missing_field", ".size".to_owned())));
}

#[test]
fn the_elf_machine_names_the_processor_when_the_metadata_has_no_target() {
    let metadata = build::metadata(None, &[("k", &[])]);
    for (flags, expected) in [
        (0x54c, Some("gfx942")),
        (0x41, Some("gfx1100")),
        (0x53f, Some("gfx90a")),
        // Unlisted machines (a generic target) are unknown, not guessed.
        (0x51, None),
        (0, None),
    ] {
        let image = build::elf_with_flags(224, flags, &build::note(32, &metadata));
        assert_eq!(
            parse(&image).unwrap().processor(),
            expected,
            "e_flags {flags:#x}"
        );
    }
    // The metadata target, when present, wins over the machine field.
    let with_target = build::metadata(Some("amdgcn-amd-amdhsa--gfx90a"), &[("k", &[])]);
    let image = build::elf_with_flags(224, 0x4c, &build::note(32, &with_target));
    assert_eq!(parse(&image).unwrap().processor(), Some("gfx90a"));
}

#[test]
fn check_target_refuses_only_a_known_mismatch() {
    let object = parse(FIXTURE).unwrap();
    assert!(check_target(&object, Some("gfx942")).is_ok());
    assert!(check_target(&object, Some("gfx942:sramecc+:xnack-")).is_ok());
    let error = check_target(&object, Some("gfx90a")).unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert!(
        error
            .args
            .contains(&("code_object_processor", "gfx942".to_owned()))
    );
    assert!(
        error
            .args
            .contains(&("device_processor", "gfx90a".to_owned()))
    );
    // An unknown or unparsable device leaves the decision to the runtime.
    assert!(check_target(&object, None).is_ok());
    assert!(check_target(&object, Some("gfx9-generic")).is_ok());
    let unknown = build::elf_with_flags(224, 0x51, &build::note(32, &build::metadata(None, &[])));
    assert!(check_target(&parse(&unknown).unwrap(), Some("gfx90a")).is_ok());
}
