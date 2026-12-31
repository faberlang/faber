use super::*;
use crate::commands::corpus::mesh::protocol::{ArtifactContent, ArtifactFile, TargetJobRequest};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

#[cfg(unix)]
fn write_mock_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    let content = format!("#!/bin/sh\n{body}\n");
    std::fs::write(&path, content).unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

fn absent_all() -> ToolOverrides {
    ToolOverrides {
        opt: Some(None),
        llvm_as: Some(None),
        tint: Some(None),
        naga: Some(None),
        ptxas: Some(None),
        stablehlo_opt: Some(None),
        mlir_opt: Some(None),
    }
}

fn text_req(job_id: &str, target: &str, filename: &str, body: &str) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: format!("case-{job_id}"),
        target: target.to_owned(),
        tier: Tier::Check,
        entry: filename.to_owned(),
        files: vec![ArtifactFile {
            path: filename.to_owned(),
            content: ArtifactContent::Text(body.to_owned()),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 5_000,
    }
}

fn bytes_req(job_id: &str, target: &str, filename: &str, body: Vec<u8>) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: format!("case-{job_id}"),
        target: target.to_owned(),
        tier: Tier::Check,
        entry: filename.to_owned(),
        files: vec![ArtifactFile {
            path: filename.to_owned(),
            content: ArtifactContent::Bytes(body),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 5_000,
    }
}

fn make_minimal_hsaco_elf64() -> Vec<u8> {
    // 64B ELF header + 1 program header (56B) + 1 section header (64B) + 16B payload.
    let phoff = 64usize;
    let shoff = phoff + 56;
    let data_off = shoff + 64;
    let total = data_off + 16;
    let mut b = vec![0u8; total];
    b[0..4].copy_from_slice(b"\x7fELF");
    b[4] = 2; // ELFCLASS64
    b[5] = 1; // ELFDATA2LSB
    b[6] = 1; // EV_CURRENT
    b[7] = 64; // ELFOSABI_AMDGPU_HSA
    b[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    b[18..20].copy_from_slice(&224u16.to_le_bytes()); // EM_AMDGPU
    b[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    b[32..40].copy_from_slice(&(phoff as u64).to_le_bytes());
    b[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    b[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    b[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    b[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    b[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    b[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
    b[62..64].copy_from_slice(&0u16.to_le_bytes()); // e_shstrndx
    // PT_LOAD segment pointing to data_off..data_off+16.
    b[phoff..phoff + 4].copy_from_slice(&1u32.to_le_bytes());
    b[phoff + 8..phoff + 16].copy_from_slice(&(data_off as u64).to_le_bytes());
    b[phoff + 32..phoff + 40].copy_from_slice(&16u64.to_le_bytes());
    // SHT_PROGBITS section pointing to data_off..data_off+16.
    b[shoff + 4..shoff + 8].copy_from_slice(&1u32.to_le_bytes());
    b[shoff + 24..shoff + 32].copy_from_slice(&(data_off as u64).to_le_bytes());
    b[shoff + 32..shoff + 40].copy_from_slice(&16u64.to_le_bytes());
    b
}

#[test]
fn absent_toolkits_omit_external_capabilities_but_keep_amd_elf() {
    let checker = GpuIrChecker::probe_with_overrides(&absent_all());
    let caps = checker.capabilities();
    assert_eq!(caps.len(), 1);
    assert_eq!(caps[0].target, "amd");
    assert_eq!(caps[0].toolchain_id, "amd:elf64");
    assert_eq!(caps[0].tiers, vec![Tier::Check]);

    for missing in ["llvm", "wgsl", "cuda", "stablehlo"] {
        let resp = checker.check(&text_req("j-miss", missing, "main.txt", ""));
        assert!(!resp.ok);
        assert_eq!(resp.refusal_class.as_deref(), Some("unavailable"));
        assert_eq!(resp.refusal_feature.as_deref(), Some(missing));
    }
    let amd_ll = checker.check(&text_req("j-amd-ll", "amd", "k.ll", "define void @f() {}"));
    assert!(!amd_ll.ok);
    assert_eq!(amd_ll.refusal_class.as_deref(), Some("unavailable"));
    assert_eq!(amd_ll.refusal_feature.as_deref(), Some("amd:llvm-ir"));
}

#[test]
fn amd_hsaco_elf64_validation_accepts_valid_and_rejects_malformed() {
    let checker = GpuIrChecker::probe_with_overrides(&absent_all());
    let valid = make_minimal_hsaco_elf64();
    let ok = checker.check(&bytes_req("amd-ok", "amd", "k.hsaco", valid.clone()));
    assert!(ok.ok, "unexpected failure: {}", ok.diagnostics);
    assert_eq!(ok.exit_code, Some(0));

    let short = checker.check(&bytes_req(
        "amd-short",
        "amd",
        "k.hsaco",
        b"\x7fELF".to_vec(),
    ));
    assert!(!short.ok);
    assert!(short.diagnostics.contains("too short"));

    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(!validate_hsaco_elf64(&bad_magic).is_ok());

    let mut wrong_machine = valid.clone();
    wrong_machine[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    let err = validate_hsaco_elf64(&wrong_machine).unwrap_err();
    assert!(err.contains("EM_AMDGPU"));

    let mut bad_class = valid.clone();
    bad_class[4] = 1; // ELFCLASS32
    assert!(validate_hsaco_elf64(&bad_class).is_err());

    let mut oob_sec = valid.clone();
    let shoff = 64 + 56;
    oob_sec[shoff + 32..shoff + 40].copy_from_slice(&999u64.to_le_bytes());
    let err = validate_hsaco_elf64(&oob_sec).unwrap_err();
    assert!(err.contains("bounds"));

    let mut oob_ph = valid;
    oob_ph[64 + 32..64 + 40].copy_from_slice(&999u64.to_le_bytes());
    assert!(
        validate_hsaco_elf64(&oob_ph)
            .unwrap_err()
            .contains("bounds")
    );
}

#[test]
fn path_traversal_artifact_is_rejected() {
    assert!(validate_relative_path("../escape.ll").is_err());
    assert!(validate_relative_path("/etc/passwd").is_err());
    assert!(validate_relative_path("").is_err());
    assert_eq!(
        validate_relative_path("sub/./main.ll").unwrap(),
        PathBuf::from("sub/main.ll")
    );
}

#[cfg(unix)]
#[test]
fn mock_tools_verify_preference_order_and_pass_fail_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let ok_opt = write_mock_script(
        dir.path(),
        "opt",
        "if [ \"$1\" != \"-passes=verify\" ] || [ \"$2\" != \"-disable-output\" ]; then echo bad-args >&2; exit 2; fi; grep -qx VALID \"$3\"",
    );
    let ok_llvm_as = write_mock_script(
        dir.path(),
        "llvm-as",
        "if [ \"$1\" != \"-o\" ] || [ \"$2\" != \"/dev/null\" ]; then echo bad-args >&2; exit 2; fi; grep -qx VALID \"$3\"",
    );
    let ok_tint = write_mock_script(
        dir.path(),
        "tint",
        "if [ \"$1\" != \"--validate\" ]; then echo bad-args >&2; exit 2; fi; grep -qx VALID \"$2\"",
    );
    let ok_naga = write_mock_script(dir.path(), "naga", "grep -qx VALID \"$1\"");
    let ok_ptxas = write_mock_script(
        dir.path(),
        "ptxas",
        "if [ \"$1\" != \"--gpu-name\" ] || [ \"$2\" != \"sm_80\" ] || [ \"$3\" != \"-o\" ] || [ \"$4\" != \"/dev/null\" ]; then echo bad-args >&2; exit 2; fi; grep -qx VALID \"$5\"",
    );
    let ok_shlo = write_mock_script(dir.path(), "stablehlo-opt", "grep -qx VALID \"$1\"");
    let ok_mlir = write_mock_script(dir.path(), "mlir-opt", "grep -qx VALID \"$1\"");

    // Primary tools win over fallbacks.
    let primary = GpuIrChecker::probe_with_overrides(&ToolOverrides {
        opt: Some(Some(ok_opt)),
        llvm_as: Some(Some(ok_llvm_as.clone())),
        tint: Some(Some(ok_tint)),
        naga: Some(Some(ok_naga.clone())),
        ptxas: Some(Some(ok_ptxas)),
        stablehlo_opt: Some(Some(ok_shlo)),
        mlir_opt: Some(Some(ok_mlir.clone())),
    });
    let ids: BTreeSet<(String, String)> = primary
        .capabilities()
        .into_iter()
        .map(|c| (c.target, c.toolchain_id))
        .collect();
    assert!(ids.contains(&("llvm".to_owned(), "llvm:opt".to_owned())));
    assert!(ids.contains(&("wgsl".to_owned(), "wgsl:tint".to_owned())));
    assert!(ids.contains(&("cuda".to_owned(), "cuda:ptxas".to_owned())));
    assert!(ids.contains(&("amd".to_owned(), "amd:elf64+opt".to_owned())));
    assert!(ids.contains(&("stablehlo".to_owned(), "stablehlo:stablehlo-opt".to_owned())));

    for (target, ext) in [
        ("llvm", "k.ll"),
        ("wgsl", "k.wgsl"),
        ("cuda", "k.ptx"),
        ("amd", "k.ll"),
        ("stablehlo", "k.mlir"),
    ] {
        let pass = primary.check(&text_req("p", target, ext, "VALID"));
        assert!(pass.ok, "{target} failed: {}", pass.diagnostics);
        assert_eq!(pass.exit_code, Some(0));

        let fail = primary.check(&text_req("f", target, ext, "INVALID"));
        assert!(!fail.ok, "{target} unexpectedly passed");
        assert_eq!(fail.exit_code, Some(1));
    }

    // Fallback tools engage cleanly when primaries are absent.
    let fallback = GpuIrChecker::probe_with_overrides(&ToolOverrides {
        opt: Some(None),
        llvm_as: Some(Some(ok_llvm_as)),
        tint: Some(None),
        naga: Some(Some(ok_naga)),
        ptxas: Some(None),
        stablehlo_opt: Some(None),
        mlir_opt: Some(Some(ok_mlir)),
    });
    let fb_ids: BTreeSet<(String, String)> = fallback
        .capabilities()
        .into_iter()
        .map(|c| (c.target, c.toolchain_id))
        .collect();
    assert!(fb_ids.contains(&("llvm".to_owned(), "llvm:llvm-as".to_owned())));
    assert!(fb_ids.contains(&("wgsl".to_owned(), "wgsl:naga".to_owned())));
    assert!(fb_ids.contains(&("amd".to_owned(), "amd:elf64+llvm-as".to_owned())));
    assert!(fb_ids.contains(&("stablehlo".to_owned(), "stablehlo:mlir-opt".to_owned())));
    assert!(!fb_ids.iter().any(|(t, _)| t == "cuda"));

    assert!(
        fallback
            .check(&text_req("fb-ll", "llvm", "a.ll", "VALID"))
            .ok
    );
    assert!(
        fallback
            .check(&text_req("fb-wg", "wgsl", "a.wgsl", "VALID"))
            .ok
    );
    assert!(
        fallback
            .check(&text_req("fb-sh", "stablehlo", "a.mlir", "VALID"))
            .ok
    );
    assert!(
        fallback
            .check(&text_req("fb-am", "amd", "a.ll", "VALID"))
            .ok
    );

    // Timeout enforcement.
    let slow = write_mock_script(dir.path(), "slow-opt", "sleep 5");
    let slow_checker = GpuIrChecker::probe_with_overrides(&ToolOverrides {
        opt: Some(Some(slow)),
        ..absent_all()
    });
    let mut req = text_req("t1", "llvm", "slow.ll", "VALID");
    req.timeout_ms = 80;
    let t0 = Instant::now();
    let resp = slow_checker.check(&req);
    assert!(!resp.ok);
    assert_eq!(resp.phase, "timeout");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "timeout took {:?}",
        t0.elapsed()
    );
}

#[cfg(unix)]
#[test]
fn mock_concurrent_jobs_do_not_drop_events() {
    let dir = tempfile::tempdir().unwrap();
    let script = write_mock_script(
        dir.path(),
        "par-opt",
        "grep -q PASS \"$3\" && { echo ok-out; exit 0; } || { echo bad-err >&2; exit 3; }",
    );
    let checker = std::sync::Arc::new(GpuIrChecker::probe_with_overrides(&ToolOverrides {
        opt: Some(Some(script)),
        ..absent_all()
    }));
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let c = std::sync::Arc::clone(&checker);
            std::thread::spawn(move || {
                let expect_ok = i % 2 == 0;
                let body = if expect_ok { "PASS" } else { "FAIL" };
                let resp = c.check(&text_req(&format!("par-{i}"), "llvm", "m.ll", body));
                assert_eq!(resp.ok, expect_ok, "job {i}: {resp:?}");
                if expect_ok {
                    assert!(String::from_utf8_lossy(&resp.stdout).contains("ok-out"));
                } else {
                    assert!(resp.diagnostics.contains("bad-err"));
                    assert_eq!(resp.exit_code, Some(3));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn host_probed_verifiers_classify_valid_and_malformed_inputs() {
    let checker = GpuIrChecker::probe();
    let targets: BTreeSet<String> = checker
        .capabilities()
        .into_iter()
        .map(|c| c.target)
        .collect();
    assert!(targets.contains("amd"));

    if targets.contains("llvm") {
        let valid_ll =
            "define i32 @add(i32 %a, i32 %b) {\n  %s = add i32 %a, %b\n  ret i32 %s\n}\n";
        let bad_ll = "define i32 @bad() {\n  ret i64 0\n}\n";
        assert!(
            checker
                .check(&text_req("h-ll-ok", "llvm", "ok.ll", valid_ll))
                .ok
        );
        assert!(
            !checker
                .check(&text_req("h-ll-bad", "llvm", "bad.ll", bad_ll))
                .ok
        );
    }
    if targets.contains("wgsl") {
        let valid_wgsl = "@compute @workgroup_size(1) fn main() {}\n";
        let bad_wgsl = "fn main( { broken\n";
        assert!(
            checker
                .check(&text_req("h-wg-ok", "wgsl", "ok.wgsl", valid_wgsl))
                .ok
        );
        assert!(
            !checker
                .check(&text_req("h-wg-bad", "wgsl", "bad.wgsl", bad_wgsl))
                .ok
        );
    }
    if targets.contains("stablehlo") {
        let valid_mlir = "module {\n  func.func @id(%x: i32) -> i32 { return %x : i32 }\n}\n";
        let bad_mlir = "module { func.func @broken( }\n";
        assert!(
            checker
                .check(&text_req("h-ml-ok", "stablehlo", "ok.mlir", valid_mlir))
                .ok
        );
        assert!(
            !checker
                .check(&text_req("h-ml-bad", "stablehlo", "bad.mlir", bad_mlir))
                .ok
        );
    }
}
