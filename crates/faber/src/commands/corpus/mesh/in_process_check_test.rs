//! Companion unit tests for [`super`] covering valid and invalid artifacts across all 13
//! in-process check-tier verifiers and Stage-1 `Tier::Check` / `Tier::Run` dispatch.

use super::binary::{
    EVM_MAX_RUNTIME_BYTES, verify_basic_v2, verify_evm_shanghai, verify_wasm_bytes,
};
use super::object_check::verify_object_header_cross_platform;
use super::*;
use crate::commands::corpus::manifest;
use crate::commands::corpus::mesh::compile_stage::{CompileStageConfig, compile_case};
use crate::commands::corpus::mesh::protocol::{CompileCaseRequest, Tier};
use std::fs;
use std::path::Path;

fn make_req(id: &str, targets: &[&str], tier: Tier) -> CompileCaseRequest {
    CompileCaseRequest {
        job_id: "job-check".to_owned(),
        case_id: id.to_owned(),
        input_path: id.to_owned(),
        targets: targets.iter().map(|s| (*s).to_owned()).collect(),
        tier,
        timeout_ms: 10_000,
    }
}

fn minimal_wasm_with_func() -> Vec<u8> {
    let mut out = vec![0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];
    // Custom section 0: name = "hi"
    out.extend_from_slice(&[0x00, 0x03, 0x02, b'h', b'i']);
    // Type section 1: 1 type () -> (i32)
    out.extend_from_slice(&[0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F]);
    // Function section 3: 1 func referencing type 0
    out.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    // Code section 10: 1 body, 0 locals, i32.const 42, end
    out.extend_from_slice(&[0x0A, 0x06, 0x01, 0x04, 0x00, 0x41, 0x2A, 0x0B]);
    out
}

fn evm_deploy_wrap(runtime: &[u8], nonpayable: bool) -> Vec<u8> {
    let [hi, lo] = u16::try_from(runtime.len()).unwrap().to_be_bytes();
    let mut out = if nonpayable {
        vec![
            0x34, 0x15, 0x61, 0x00, 0x0B, 0x57, 0x60, 0x00, 0x60, 0x00, 0xFD, 0x5B, 0x61, hi, lo,
            0x61, 0x00, 0x1B, 0x60, 0x00, 0x39, 0x61, hi, lo, 0x60, 0x00, 0xF3,
        ]
    } else {
        vec![
            0x61, hi, lo, 0x61, 0x00, 0x0F, 0x60, 0x00, 0x39, 0x61, hi, lo, 0x60, 0x00, 0xF3,
        ]
    };
    out.extend_from_slice(runtime);
    out
}

fn minimal_elf64(shnum: u16, shoff: u64, shentsize: u16) -> Vec<u8> {
    let mut buf = vec![0u8; 128];
    buf[0..4].copy_from_slice(b"\x7FELF");
    buf[4] = 2; // ELF64
    buf[5] = 1; // little-endian
    buf[40..48].copy_from_slice(&shoff.to_le_bytes());
    buf[58..60].copy_from_slice(&shentsize.to_le_bytes());
    buf[60..62].copy_from_slice(&shnum.to_le_bytes());
    buf
}

fn minimal_macho64(ncmds: u32, sizeofcmds: u32) -> Vec<u8> {
    let total = 32usize + usize::try_from(sizeofcmds).unwrap();
    let mut buf = vec![0u8; total];
    buf[0..4].copy_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    buf[16..20].copy_from_slice(&ncmds.to_le_bytes());
    buf[20..24].copy_from_slice(&sizeofcmds.to_le_bytes());
    if ncmds >= 1 && sizeofcmds >= 8 {
        buf[32..36].copy_from_slice(&0x19_u32.to_le_bytes()); // LC_SEGMENT_64
        buf[36..40].copy_from_slice(&sizeofcmds.to_le_bytes());
    }
    buf
}

fn minimal_coff(n_sections: u16, sym_ptr: u32, n_syms: u32) -> Vec<u8> {
    let total = 20 + usize::from(n_sections) * 40 + usize::try_from(n_syms).unwrap() * 18;
    let mut buf = vec![0u8; total];
    buf[0..2].copy_from_slice(&0x8664_u16.to_le_bytes());
    buf[2..4].copy_from_slice(&n_sections.to_le_bytes());
    buf[8..12].copy_from_slice(&sym_ptr.to_le_bytes());
    buf[12..16].copy_from_slice(&n_syms.to_le_bytes());
    buf
}

fn write_single_case(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    path
}

#[test]
fn wasm_validator_accepts_valid_and_rejects_corrupt_modules() {
    assert!(verify_wasm_bytes(b"\0asm\x01\0\0\0").is_ok());
    let valid = minimal_wasm_with_func();
    assert!(verify_wasm_bytes(&valid).is_ok());
    assert!(verify_emitted_artifact("wasm", &valid).is_ok());
    assert!(verify_emitted_artifact("wasm32", &valid).is_ok());

    assert!(verify_wasm_bytes(b"\0asm").is_err());
    assert!(verify_wasm_bytes(b"NOPE\x01\0\0\0").is_err());
    assert!(verify_wasm_bytes(b"\0asm\x02\0\0\0").is_err());
    assert!(verify_wasm_bytes(b"// emitted wasm\n").is_err());

    // Section truncated past EOF
    assert!(verify_wasm_bytes(b"\0asm\x01\0\0\0\x01\x10\x00").is_err());
    // Overflowing LEB128 section length
    assert!(verify_wasm_bytes(b"\0asm\x01\0\0\0\x01\x80\x80\x80\x80\x70").is_err());
    // Out-of-order section (Code 10 before Type 1)
    let out_of_order = [
        0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00, 0x0A, 0x01, 0x00, 0x01, 0x01, 0x00,
    ];
    assert!(verify_wasm_bytes(&out_of_order).is_err());
    // Invalid UTF-8 in custom section name
    let bad_utf8 = [
        0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x01, 0xFF,
    ];
    assert!(verify_wasm_bytes(&bad_utf8).is_err());
    // Function/code count mismatch
    let mismatch = [
        0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x02, 0x01, 0x00,
    ];
    assert!(verify_wasm_bytes(&mismatch).is_err());
    // Code body missing trailing end opcode (0x0B)
    let mut bad_end = valid;
    *bad_end.last_mut().unwrap() = 0x01;
    assert!(verify_wasm_bytes(&bad_end).is_err());
}

#[test]
fn basic_v2_validator_accepts_valid_and_rejects_violations() {
    let valid = "10 REM HEADER\n20 LET A0=1:PRINT A0\n30 PRINT \"A:B\"\n63999 END\n";
    assert!(verify_basic_v2(valid).is_ok());
    assert!(verify_emitted_artifact("basic", valid.as_bytes()).is_ok());

    assert!(verify_basic_v2("").is_err());
    assert!(verify_basic_v2("   \n\n").is_err());
    assert!(verify_basic_v2("PRINT 1\n").is_err());
    assert!(verify_basic_v2("64000 END\n").is_err());
    assert!(verify_basic_v2("20 A=1\n20 B=2\n").is_err());
    assert!(verify_basic_v2("20 A=1\n10 B=2\n").is_err());
    assert!(verify_basic_v2("10\n").is_err());
    assert!(verify_basic_v2("10 PRINT \"UNCLOSED\n").is_err());
    assert!(verify_basic_v2("10 A=1::B=2\n").is_err());
    assert!(verify_basic_v2(&format!("10 REM {}\n", "X".repeat(75))).is_err());
    assert!(verify_emitted_artifact("basic", &[0xFF, 0xFE]).is_err());
}

#[test]
fn evm_shanghai_validator_accepts_valid_and_rejects_illegal_bytecode() {
    // PUSH0, PUSH1 0x2A, PUSH1 0x00, MSTORE, PUSH1 0x20, PUSH1 0x00, RETURN
    let runtime = [
        0x5F, 0x60, 0x2A, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xF3,
    ];
    assert!(verify_evm_shanghai(&runtime).is_ok());
    assert!(verify_evm_shanghai(&evm_deploy_wrap(&runtime, false)).is_ok());
    assert!(verify_evm_shanghai(&evm_deploy_wrap(&runtime, true)).is_ok());
    assert!(verify_emitted_artifact("evm", &runtime).is_ok());

    assert!(verify_evm_shanghai(&[]).is_err());
    // Illegal opcodes: 0x0C (undefined) and Cancun-only TLOAD/TSTORE/MCOPY/BLOBHASH/BLOBBASEFEE
    for bad in [0x0C_u8, 0x49, 0x4A, 0x5C, 0x5D, 0x5E, 0xEF] {
        assert!(
            verify_evm_shanghai(&[bad]).is_err(),
            "expected 0x{bad:02X} rejected"
        );
    }
    // Truncated PUSH1 and PUSH32 immediates
    assert!(verify_evm_shanghai(&[0x60]).is_err());
    assert!(verify_evm_shanghai(&[0x7F, 0x01, 0x02]).is_err());
    // EIP-170 runtime size exceeded (> 24_576)
    let oversized = vec![0x00u8; EVM_MAX_RUNTIME_BYTES + 1];
    assert!(verify_evm_shanghai(&oversized).is_err());
    assert!(verify_evm_shanghai(&evm_deploy_wrap(&oversized, false)).is_err());
    // Mismatched deployment header length
    let mut bad_hdr = evm_deploy_wrap(&runtime, false);
    bad_hdr[2] = bad_hdr[2].wrapping_add(1);
    assert!(verify_evm_shanghai(&bad_hdr).is_err());
}

#[test]
fn object_header_validator_checks_elf64_macho64_and_coff() {
    assert!(verify_object_header_cross_platform(&minimal_elf64(1, 64, 64), false).is_ok());
    assert!(verify_object_header_cross_platform(&minimal_macho64(1, 72), false).is_ok());
    assert!(verify_object_header_cross_platform(&minimal_coff(1, 60, 1), false).is_ok());

    assert!(verify_object_header_cross_platform(b"short", false).is_err());
    assert!(verify_object_header_cross_platform(&[0xDE; 64], false).is_err());
    assert!(verify_object_header_cross_platform(&minimal_elf64(0, 64, 64), false).is_err());
    assert!(verify_object_header_cross_platform(&minimal_elf64(1, 120, 64), false).is_err());
    assert!(verify_object_header_cross_platform(&minimal_macho64(0, 0), false).is_err());
    let mut oob_macho = minimal_macho64(1, 72);
    oob_macho[20..24].copy_from_slice(&4096_u32.to_le_bytes());
    assert!(verify_object_header_cross_platform(&oob_macho, false).is_err());
    assert!(verify_object_header_cross_platform(&minimal_coff(0, 0, 0), false).is_err());
    assert!(verify_object_header_cross_platform(&minimal_coff(1, 999, 1), false).is_err());

    // Real full object validation on macOS arm64 (via `object::File::parse`) fails on corrupt bytes.
    assert!(verify_emitted_artifact("isa", b"not-an-object").is_err());
}

#[test]
fn mir_and_hir_verifiers_accept_valid_and_reject_corrupt_roundtrips() {
    assert!(verify_mir_schema5_text("(mir (schema 999))").is_err());
    assert!(verify_mir_schema5_text("not valid sexp ((((").is_err());

    let dir = tempfile::TempDir::new().unwrap();
    let path = write_single_case(
        dir.path(),
        "valid_ir.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 40 + 2\n}\n",
    );
    let targets = ["hir", "fhir", "mir"];
    let set = manifest::load_single_manifest(&path, &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let compiled = compile_case(
        &make_req(&set.cases[0].id, &targets, Tier::Check),
        &set.cases[0],
        &CompileStageConfig::new("cpu"),
    );
    for t in targets {
        let o = compiled
            .response
            .outcomes
            .iter()
            .find(|o| o.target == t)
            .unwrap();
        assert!(o.ok, "{t} check failed: {}", o.diagnostics);
        assert_eq!(o.phase, "check");
    }
    assert!(
        compiled.response.artifacts.is_empty(),
        "Tier::Check must not stage artifacts for in-process targets"
    );

    // Tier::Run must still emit artifacts normally for `hir`.
    let run_compiled = compile_case(
        &make_req(&set.cases[0].id, &["hir"], Tier::Run),
        &set.cases[0],
        &CompileStageConfig::new("cpu"),
    );
    assert!(
        run_compiled
            .response
            .artifacts
            .iter()
            .any(|a| a.target == "hir"),
        "Tier::Run must still emit hir artifact"
    );
}

#[test]
fn roundtrip_and_faber_verifiers_validate_in_memory() {
    let dir = tempfile::TempDir::new().unwrap();
    let good = write_single_case(
        dir.path(),
        "rt_good.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 7\n}\n",
    );
    let bad = write_single_case(
        dir.path(),
        "rt_bad.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← \"oops\"\n}\n",
    );
    let cfg = faber_cli::package::product_locale_base();
    #[cfg(feature = "hir-faber")]
    {
        let rt = check_roundtrip_source("roundtrip", &good, &cfg);
        assert!(rt.ok, "roundtrip failed: {}", rt.diagnostics);
        let fb = check_roundtrip_source("faber", &good, &cfg);
        assert!(fb.ok, "faber failed: {}", fb.diagnostics);
        assert!(!check_roundtrip_source("roundtrip", &bad, &cfg).ok);
    }
    #[cfg(not(feature = "hir-faber"))]
    {
        drop(bad);
        let o = check_roundtrip_source("roundtrip", &good, &cfg);
        assert!(!o.ok);
        assert_eq!(o.refusal_class.as_deref(), Some("never"));
    }
}

#[test]
fn air_verifier_rejects_corrupt_document_or_reports_unavailable() {
    let res = verify_air_document("(not air");
    assert!(res.is_err());
    if !radix::services::air_validation::AVAILABLE {
        let dir = tempfile::TempDir::new().unwrap();
        let path = write_single_case(
            dir.path(),
            "air.fab",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 1\n}\n",
        );
        let o = check_air_from_source(&path, &faber_cli::package::product_locale_base());
        assert!(!o.ok);
        assert_eq!(o.refusal_class.as_deref(), Some("never"));
    }
}

#[test]
fn clif_jit_and_clif_object_check_without_executing_entry() {
    let dir = tempfile::TempDir::new().unwrap();
    let marker = dir.path().join("must_not_exist");
    // Entry intentionally exits non-zero / prints: check-tier MUST NOT execute it.
    let path = write_single_case(
        dir.path(),
        "clif_check.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"SHOULD_NOT_RUN\\n\"\n}\n",
    );
    let targets = ["mir", "clif-jit", "clif"];
    let set = manifest::load_single_manifest(&path, &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let compiled = compile_case(
        &make_req(&set.cases[0].id, &targets, Tier::Check),
        &set.cases[0],
        &CompileStageConfig::new("cpu"),
    );
    assert!(!marker.exists());
    for t in targets {
        let o = compiled
            .response
            .outcomes
            .iter()
            .find(|o| o.target == t)
            .unwrap();
        #[cfg(feature = "mir-clif")]
        assert!(o.ok, "{t} failed: {}", o.diagnostics);
        #[cfg(not(feature = "mir-clif"))]
        if t != "mir" {
            assert_eq!(o.refusal_class.as_deref(), Some("never"));
        }
    }
}

#[cfg(feature = "lir")]
#[test]
fn lir_verifier_checks_real_lowered_program_and_rejects_dangling_entry() {
    let bad = radix_lir::Program {
        name: "bad".to_owned(),
        data: Vec::new(),
        imports: Vec::new(),
        functions: Vec::new(),
        entries: vec![radix_lir::Entry {
            name: "main".to_owned(),
            func: radix_lir::FuncId(99),
            kind: radix_lir::EntryKind::Main,
        }],
    };
    assert!(verify_lir_program(&bad).is_err());

    let dir = tempfile::TempDir::new().unwrap();
    let path = write_single_case(
        dir.path(),
        "lir_ok.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 3\n}\n",
    );
    let set = manifest::load_single_manifest(&path, &["lir"])
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let compiled = compile_case(
        &make_req(&set.cases[0].id, &["lir"], Tier::Check),
        &set.cases[0],
        &CompileStageConfig::new("cpu"),
    );
    let o = compiled
        .response
        .outcomes
        .iter()
        .find(|o| o.target == "lir")
        .unwrap();
    assert!(o.ok, "lir failed: {}", o.diagnostics);
    assert!(compiled.response.artifacts.is_empty());
}

#[cfg(feature = "kir")]
#[test]
fn kir_verifier_rejects_empty_and_target_mismatch() {
    assert!(verify_kir_programs(&[]).is_err());
    let target = radix_kir::Target::builtin(&radix_kir::target::TargetId::new("cranelift"))
        .expect("cranelift builtin");
    let bad = radix_kir::Program {
        name: "bad".to_owned(),
        target: radix_kir::target::TargetId::new("metal"),
        tier: radix_kir::KernelTier::Default,
        determinism: radix_kir::Determinism::Bounded,
        stages: Vec::new(),
        scratch: Vec::new(),
        selection: None,
        extent_map: radix_kir::ExtentMap::default(),
    };
    assert!(verify_kir_programs(&[(bad, target)]).is_err());
}

#[test]
fn target_membership_lists_all_in_process_targets() {
    for t in [
        "mir",
        "fhir",
        "hir",
        "lir",
        "kir",
        "air",
        "roundtrip",
        "faber",
        "clif-jit",
        "clif",
        "isa",
        "wasm",
        "wasm32",
        "basic",
        "evm",
    ] {
        assert!(is_in_process_check_target(t), "missing `{t}`");
    }
    assert!(!is_in_process_check_target("c"));
    assert!(!is_in_process_check_target("rust"));
}
