//! End-to-end CLI verification for signed `.fab` inputs (`+++ signature` trailers).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

use radix::program::ir_cache::{
    ArtifactTier, CachedIrSectionSpec, CachedSectionDigest, ProjectionRefusalReason,
    STORE_V2_RELATIVE_ROOT, Sha256Hex, SignedInputPolicy, SourceProjectionPlan,
    inspect_signature_trailer, merge_cached_sections,
};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const SAMPLE_SIG_PAYLOAD: &str = "version = 1\nkey = \"faberlang-release-2026-12\"\nrole = \"publisher\"\ncreated = \"2026-12-13T17:00:00Z\"\nsignature = \"AAAA\"\n";

fn read_dir_bytes(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        out.insert(name, fs::read(entry.path()).unwrap());
    }
    out
}

fn write_wasm_plugin(dir: &Path) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n  printf 'wasm-signed-ok'\nfi\n"
    );
    let path = dir.join("faber-emit-wasm");
    fs::write(&path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn faber_cmd(plugin_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    let paths = [plugin_dir, Path::new("/usr/bin"), Path::new("/bin")];
    cmd.env("FABER_BARE_PLUGIN_DIR", plugin_dir);
    cmd.env("HOME", plugin_dir);
    cmd.env("PATH", std::env::join_paths(paths).unwrap());
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd
}

fn write_signed_package(root: &Path) -> (String, String, String) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"signedpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();

    let helper_unsigned =
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed { return 42 }\n";
    let helper_digest = handroll::sha256_hex(helper_unsigned.as_bytes());
    let helper_signed = format!(
        "{helper_unsigned}\n+++ signature ed25519 sha256:{helper_digest}\n{SAMPLE_SIG_PAYLOAD}"
    );
    fs::write(src.join("helper.fab"), &helper_signed).unwrap();

    let main_unsigned = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\" let helper\nimport from \"norma:console\" let console\nmain {\n  console.print(\"§\"(helper.value()))\n}\n";
    let main_digest = handroll::sha256_hex(main_unsigned.as_bytes());
    let future_hex = "cd".repeat(64);
    let main_signed = format!(
        "{main_unsigned}\n+++ signature ed25519 sha256:{main_digest}\n{SAMPLE_SIG_PAYLOAD}\n+++ signature ml-dsa-65 sha512:{future_hex}\n{SAMPLE_SIG_PAYLOAD}"
    );
    fs::write(src.join("main.fab"), &main_signed).unwrap();

    (helper_unsigned.to_owned(), helper_digest, helper_signed)
}

#[test]
fn signed_package_wasm_build_matches_clean_and_preserves_exact_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let plugin_dir = tmp.path().join("plugin");
    let pkg = tmp.path().join("pkg");
    let out_clean = tmp.path().join("out-clean");
    let out_cached = tmp.path().join("out-cached");
    let out_warm = tmp.path().join("out-warm");
    let out_bypass = tmp.path().join("out-bypass");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir);

    let (helper_unsigned, helper_digest, helper_signed) = write_signed_package(&pkg);
    let helper_path = pkg.join("src/helper.fab");
    let main_path = pkg.join("src/main.fab");
    let helper_sha_before = handroll::sha256_hex(&fs::read(&helper_path).unwrap());
    let main_sha_before = handroll::sha256_hex(&fs::read(&main_path).unwrap());
    let store_root = pkg.join(STORE_V2_RELATIVE_ROOT);

    // 1. Bypass build (--no-ir-cache): succeeds, creates no cache store, preserves exact signed bytes.
    fs::create_dir_all(&out_clean).unwrap();
    let clean = faber_cmd(&plugin_dir)
        .args([
            "build",
            "--target",
            "wasm",
            "--package",
            "--no-ir-cache",
            "-o",
        ])
        .arg(&out_clean)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        clean.status.success(),
        "clean build exit={} stderr={}",
        clean.status,
        String::from_utf8_lossy(&clean.stderr)
    );
    let clean_outputs = read_dir_bytes(&out_clean);
    assert!(
        !clean_outputs.is_empty(),
        "expected emitted output in out_clean"
    );
    assert!(!store_root.exists(), "--no-ir-cache must not create store");
    assert_eq!(
        handroll::sha256_hex(&fs::read(&helper_path).unwrap()),
        helper_sha_before
    );
    assert_eq!(
        handroll::sha256_hex(&fs::read(&main_path).unwrap()),
        main_sha_before
    );

    // 2. Default cold build: identical output/stderr/exit, exact bytes preserved.
    fs::create_dir_all(&out_cached).unwrap();
    let cold_counts_path = tmp.path().join("cold-counts.json");
    let cached = faber_cmd(&plugin_dir)
        .env(PHASE_COUNTS_ENV, &cold_counts_path)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&out_cached)
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(cached.status.code(), clean.status.code());
    assert_eq!(cached.stderr, clean.stderr);
    assert_eq!(read_dir_bytes(&out_cached), clean_outputs);
    let cold_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&cold_counts_path).unwrap()).unwrap();
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert_eq!(
        handroll::sha256_hex(&fs::read(&helper_path).unwrap()),
        helper_sha_before
    );
    assert_eq!(
        handroll::sha256_hex(&fs::read(&main_path).unwrap()),
        main_sha_before
    );

    // 3. Default warm build: exact hit, identical output, exact bytes preserved.
    fs::create_dir_all(&out_warm).unwrap();
    let warm_counts_path = tmp.path().join("warm-counts.json");
    let warm = faber_cmd(&plugin_dir)
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&out_warm)
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(warm.status.code(), clean.status.code());
    assert_eq!(warm.stderr, clean.stderr);
    assert_eq!(read_dir_bytes(&out_warm), clean_outputs);
    let warm_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&warm_counts_path).unwrap()).unwrap();
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["ir_cache"]["blobs_written"], 0);
    assert_eq!(warm_counts["preflight"]["analyses"], 0);
    assert_eq!(
        handroll::sha256_hex(&fs::read(&helper_path).unwrap()),
        helper_sha_before
    );
    assert_eq!(
        handroll::sha256_hex(&fs::read(&main_path).unwrap()),
        main_sha_before
    );

    // 4. Bypass build against seeded store: identical output, exact bytes preserved.
    fs::create_dir_all(&out_bypass).unwrap();
    let bypass = faber_cmd(&plugin_dir)
        .args([
            "build",
            "--target",
            "wasm",
            "--package",
            "--no-ir-cache",
            "-o",
        ])
        .arg(&out_bypass)
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(bypass.status.code(), clean.status.code());
    assert_eq!(bypass.stderr, clean.stderr);
    assert_eq!(read_dir_bytes(&out_bypass), clean_outputs);
    assert_eq!(
        handroll::sha256_hex(&fs::read(&helper_path).unwrap()),
        helper_sha_before
    );
    assert_eq!(
        handroll::sha256_hex(&fs::read(&main_path).unwrap()),
        main_sha_before
    );

    // 5. Projection layer enforces SignedInputPolicy::Refuse on exact signed input bytes.
    let section = CachedIrSectionSpec::new(
        ArtifactTier::Hir,
        CachedSectionDigest::Unstamped,
        "(hir)".to_owned(),
    );
    let refused = merge_cached_sections(
        helper_signed.as_bytes(),
        std::slice::from_ref(&section),
        &SourceProjectionPlan::dual_out_of_place(),
    )
    .unwrap_err();
    assert_eq!(
        refused,
        ProjectionRefusalReason::SignedInputRefused {
            signature_count: 1,
            unsigned_prefix_bytes: helper_unsigned.len(),
            unsigned_prefix_sha256: Sha256Hex::parse("helper", &helper_digest).unwrap(),
        }
    );

    // 6. Unsigned out-of-place copy never carries the old signature onto modified bytes.
    let mut copy_plan = SourceProjectionPlan::dual_out_of_place();
    copy_plan.signed_input_policy = SignedInputPolicy::AllowUnsignedOutOfPlaceCopy;
    let output = merge_cached_sections(helper_signed.as_bytes(), &[section], &copy_plan).unwrap();
    assert!(output.stripped_signatures_from_copy);
    let merged_str = std::str::from_utf8(&output.merged_bytes).unwrap();
    assert!(inspect_signature_trailer(merged_str).unwrap().is_none());
}

#[test]
fn misplaced_section_after_signature_fails_with_e1977() {
    let tmp = tempfile::tempdir().unwrap();
    let plugin_dir = tmp.path().join("plugin");
    let pkg = tmp.path().join("pkg");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::create_dir_all(pkg.join("src")).unwrap();
    write_wasm_plugin(&plugin_dir);

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"badtrailer\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    let zero_hex = "0".repeat(64);
    let bad_source = format!(
        "+++ faber\nmain {{}}\n\n+++ signature ed25519 sha256:{zero_hex}\nversion = 1\n\n+++ license mit\nMIT\n"
    );
    let main_path = pkg.join("src/main.fab");
    fs::write(&main_path, &bad_source).unwrap();
    let sha_before = handroll::sha256_hex(&fs::read(&main_path).unwrap());

    let clean = faber_cmd(&plugin_dir)
        .args([
            "build",
            "--target",
            "wasm",
            "--package",
            "--no-ir-cache",
            "-o",
        ])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!clean.status.success());
    let stderr_clean = String::from_utf8_lossy(&clean.stderr);
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(stderr_clean.contains("E1977"), "stderr={stderr_clean}");

    let cached = faber_cmd(&plugin_dir)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(cached.status.code(), clean.status.code());
    assert_eq!(cached.stderr, clean.stderr);
    assert!(!pkg.join(STORE_V2_RELATIVE_ROOT).exists());
    assert_eq!(
        handroll::sha256_hex(&fs::read(&main_path).unwrap()),
        sha_before
    );
}
