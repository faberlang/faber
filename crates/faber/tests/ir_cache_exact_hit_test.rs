//! End-to-end tests for opt-in v1 IR cache exact-hit serving before preflight (D4, #331).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;
use std::process::Command;

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";

struct MockPluginOpts<'a> {
    omit_local: bool,
    compact_hir: bool,
    hir_schema: u32,
    supports_rational: bool,
    sentinel: Option<&'a Path>,
    dump_dir: Option<&'a Path>,
    refuse_message: Option<&'a str>,
    emit_stdout: &'a str,
}

impl Default for MockPluginOpts<'_> {
    fn default() -> Self {
        Self {
            omit_local: true,
            compact_hir: false,
            hir_schema: radix_hir_fhir::SCHEMA_VERSION,
            supports_rational: false,
            sentinel: None,
            dump_dir: None,
            refuse_message: None,
            emit_stdout: "wasm-ok",
        }
    }
}

fn write_wasm_plugin(dir: &Path, opts: &MockPluginOpts<'_>) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":{},"package_compact_hir":{},"supports_rational":{},"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        opts.omit_local, opts.compact_hir, opts.supports_rational, opts.hir_schema
    );
    let touch = opts.sentinel.map_or_else(String::new, |path| {
        format!("  printf 'launch\\n' >> '{}'\n", path.display())
    });
    let dump = opts.dump_dir.map_or_else(String::new, |path| {
        format!(
            "  mkdir -p '{dump}'\n  cp \"$2\"/* '{dump}/'\n",
            dump = path.display()
        )
    });
    let action = if let Some(msg) = opts.refuse_message {
        format!("  printf '{{\"severity\":\"error\",\"message\":\"{msg}\"}}\\n' >&2\n  exit 1\n")
    } else {
        format!("  printf '%s' '{}'\n", opts.emit_stdout)
    };
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n{touch}{dump}{action}fi\n"
    );
    let path = dir.join("faber-emit-wasm");
    fs::write(&path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn write_diamond_package(root: &Path, base_val: i64) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(
        src.join("shared.fab"),
        format!("+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int {{ return {base_val} }}\n"),
    )
    .unwrap();
    fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn left_val() → int { return shared.base() + 1 }\n",
    )
    .unwrap();
    fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn right_val() → int { return shared.base() + 3 }\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" let left\nimport from \"./right\" let right\nimport from \"norma:console\" let console\nmain {\n  let int total ← left.left_val() + right.right_val()\n  console.print(\"§\"(total))\n}\n",
    )
    .unwrap();
}

fn faber_cmd(plugin_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    let paths = [plugin_dir, Path::new("/usr/bin"), Path::new("/bin")];
    cmd.env("HOME", plugin_dir);
    cmd.env("PATH", std::env::join_paths(paths).unwrap());
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd.env_remove(IR_CACHE_ENV);
    cmd.env_remove(IR_CACHE_BYPASS_ENV);
    cmd
}

fn read_counts(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn read_dir_bytes(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        out.insert(name, fs::read(entry.path()).unwrap());
    }
    out
}

fn normalize_package_json(bytes: &[u8]) -> serde_json::Value {
    let mut value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    if let Some(modules) = value
        .get_mut("modules")
        .and_then(serde_json::Value::as_array_mut)
    {
        for module in modules.iter_mut() {
            if let Some(providers) = module
                .get_mut("providers")
                .and_then(serde_json::Value::as_array_mut)
            {
                providers.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
        }
        modules.sort_by(|left, right| {
            left.get("source")
                .and_then(serde_json::Value::as_str)
                .cmp(&right.get("source").and_then(serde_json::Value::as_str))
        });
    }
    value
}

/// Assert two transport directories contain identical document bytes and equivalent `package.json`
/// metadata (persisted generations canonically sort `modules` by `source` and `providers` records).
fn assert_transport_dir_equivalent(
    actual: &BTreeMap<String, Vec<u8>>,
    expected: &BTreeMap<String, Vec<u8>>,
) {
    let actual_keys: Vec<_> = actual.keys().collect();
    let expected_keys: Vec<_> = expected.keys().collect();
    assert_eq!(actual_keys, expected_keys, "transport file sets differ");
    for (name, actual_bytes) in actual {
        let expected_bytes = &expected[name];
        if name == "package.json" {
            assert_eq!(
                normalize_package_json(actual_bytes),
                normalize_package_json(expected_bytes),
                "package.json metadata differs"
            );
        } else {
            assert_eq!(
                actual_bytes, expected_bytes,
                "transport document `{name}` bytes differ"
            );
        }
    }
}

fn cache_root(pkg: &Path) -> std::path::PathBuf {
    pkg.join("target/faber/ir/v1")
}

fn count_lines(path: &Path) -> usize {
    fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

fn blob_file_path(
    root: &Path,
    digest: &radix::program::ir_cache::PayloadDigest,
) -> std::path::PathBuf {
    let hex = digest.sha256.as_str();
    root.join("blobs")
        .join(&hex[..2])
        .join(format!("{hex}.blob"))
}

fn find_first_blob_file(blobs_dir: &Path) -> std::path::PathBuf {
    let mut stack = vec![blobs_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                return path;
            }
        }
    }
    panic!("no blob files found under {}", blobs_dir.display());
}

#[test]
fn reduced_wasm_diamond_cold_vs_warm_hit_and_directory_parity() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    let baseline_dump = dir.path().join("dump-baseline");
    let cold_dump = dir.path().join("dump-cold");
    let warm_dump = dir.path().join("dump-warm");
    let sentinel = dir.path().join("launches");

    // 1. Default (opt-in disabled): unchanged behavior, no cache directory created.
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            dump_dir: Some(&baseline_dump),
            ..Default::default()
        },
    );
    let baseline_counts_path = dir.path().join("baseline.json");
    let baseline_out = faber_cmd(&plugin_dir)
        .env(PHASE_COUNTS_ENV, &baseline_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        baseline_out.status.success(),
        "baseline failed: {}",
        String::from_utf8_lossy(&baseline_out.stderr)
    );
    assert!(
        baseline_out.stderr.is_empty(),
        "diamond fixture must be warning-free, got: {}",
        String::from_utf8_lossy(&baseline_out.stderr)
    );
    assert!(
        !cache_root(&pkg).exists(),
        "cache must stay disabled by default"
    );
    let baseline_counts = read_counts(&baseline_counts_path);
    assert_eq!(baseline_counts["ir_cache"]["enabled"], false);
    assert_eq!(baseline_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(baseline_counts["ir_cache"]["generations_published"], 0);
    assert_eq!(baseline_counts["preflight"]["analyses"], 1);
    assert_eq!(baseline_counts["prepare"]["analyses"], 0);
    assert_eq!(baseline_counts["prepare"]["hir_snapshots_encoded"], 4);

    // 2. Cold opt-in run: populates cache.
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            dump_dir: Some(&cold_dump),
            ..Default::default()
        },
    );
    let cold_counts_path = dir.path().join("cold.json");
    let cold_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &cold_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        cold_out.status.success(),
        "cold failed: {}",
        String::from_utf8_lossy(&cold_out.stderr)
    );
    assert_eq!(cold_out.stdout, baseline_out.stdout);
    assert_eq!(cold_out.stderr, baseline_out.stderr);
    let cold_counts = read_counts(&cold_counts_path);
    assert_eq!(cold_counts["ir_cache"]["enabled"], true);
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert_eq!(cold_counts["ir_cache"]["blobs_written"], 5);
    assert_eq!(cold_counts["ir_cache"]["blobs_deduped"], 0);
    assert_eq!(cold_counts["ir_cache"]["blobs_replaced_corrupt"], 0);
    assert_eq!(cold_counts["preflight"]["analyses"], 1);
    assert_eq!(cold_counts["prepare"]["analyses"], 0);
    assert_eq!(cold_counts["prepare"]["hir_snapshots_encoded"], 4);
    assert_eq!(cold_counts["prepare"]["hir_omitted_local_edges"], 4);
    assert_eq!(cold_counts["transport"]["document_writes"], 4);
    assert_eq!(cold_counts["transport"]["manifest_writes"], 1);
    assert!(
        cold_counts["transport"]["transport_bytes_written"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(cold_counts["plugin"]["launches"], 1);

    // 2b. Warm opt-in run with unchanged emitter binary: L1 zero-spawn hit.
    let emit_l1_counts_path = dir.path().join("emit-l1.json");
    let emit_l1_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &emit_l1_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        emit_l1_out.status.success(),
        "emit L1 warm failed: {}",
        String::from_utf8_lossy(&emit_l1_out.stderr)
    );
    assert_eq!(emit_l1_out.stdout, baseline_out.stdout);
    assert_eq!(emit_l1_out.stderr, baseline_out.stderr);
    let emit_l1_counts = read_counts(&emit_l1_counts_path);
    assert_eq!(emit_l1_counts["ir_cache"]["enabled"], true);
    assert_eq!(emit_l1_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(emit_l1_counts["ir_cache"]["exact_misses"], 0);
    assert_eq!(emit_l1_counts["ir_cache"]["generations_published"], 0);
    assert_eq!(emit_l1_counts["ir_cache"]["blobs_written"], 0);
    assert_eq!(emit_l1_counts["ir_cache"]["blobs_deduped"], 0);
    assert_eq!(emit_l1_counts["ir_cache"]["blobs_replaced_corrupt"], 0);
    assert_eq!(emit_l1_counts["preflight"]["analyses"], 0);
    assert_eq!(emit_l1_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(emit_l1_counts["prepare"]["analyses"], 0);
    assert_eq!(emit_l1_counts["prepare"]["modules_analyzed"], 0);
    assert_eq!(emit_l1_counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(emit_l1_counts["decodes"]["hir_document_decodes"], 0);
    assert_eq!(emit_l1_counts["decodes"]["hir_artifact_validations"], 0);
    assert_eq!(emit_l1_counts["transport"]["document_writes"], 0);
    assert_eq!(emit_l1_counts["transport"]["manifest_writes"], 0);
    assert_eq!(emit_l1_counts["transport"]["transport_bytes_written"], 0);
    assert_eq!(emit_l1_counts["plugin"]["launches"], 0);
    assert_eq!(count_lines(&sentinel), 2);

    // 3. Warm opt-in run with updated emitter script (changes emitter_sha256, invalidating L1
    // `outputs/`): falls back to L2 transport staging, skips BOTH preflight AND prepare/HIR encode,
    // and invokes plugin once with transport directory parity.
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            dump_dir: Some(&warm_dump),
            ..Default::default()
        },
    );
    let warm_counts_path = dir.path().join("warm.json");
    let warm_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        warm_out.status.success(),
        "warm failed: {}",
        String::from_utf8_lossy(&warm_out.stderr)
    );
    assert_eq!(warm_out.stdout, baseline_out.stdout);
    assert_eq!(warm_out.stderr, baseline_out.stderr);
    let warm_counts = read_counts(&warm_counts_path);
    assert_eq!(warm_counts["ir_cache"]["enabled"], true);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["ir_cache"]["exact_misses"], 0);
    assert_eq!(warm_counts["ir_cache"]["generations_published"], 0);
    assert_eq!(warm_counts["ir_cache"]["blobs_written"], 0);
    assert_eq!(warm_counts["ir_cache"]["blobs_deduped"], 0);
    assert_eq!(warm_counts["ir_cache"]["blobs_replaced_corrupt"], 0);
    assert_eq!(warm_counts["preflight"]["analyses"], 0);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm_counts["prepare"]["analyses"], 0);
    assert_eq!(warm_counts["prepare"]["modules_analyzed"], 0);
    assert_eq!(warm_counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(warm_counts["decodes"]["hir_document_decodes"], 0);
    assert_eq!(warm_counts["decodes"]["hir_artifact_validations"], 0);
    assert_eq!(warm_counts["transport"]["document_writes"], 4);
    assert_eq!(warm_counts["transport"]["manifest_writes"], 1);
    assert_eq!(
        warm_counts["transport"]["transport_bytes_written"],
        cold_counts["transport"]["transport_bytes_written"]
    );
    assert_eq!(warm_counts["plugin"]["launches"], 1);
    assert_eq!(count_lines(&sentinel), 3);

    // Transport directory parity: every staged file (package.json + module-*.fab) matches cold.
    let baseline_files = read_dir_bytes(&baseline_dump);
    let cold_files = read_dir_bytes(&cold_dump);
    let warm_files = read_dir_bytes(&warm_dump);
    assert_eq!(cold_files, baseline_files);
    assert_transport_dir_equivalent(&warm_files, &cold_files);
    // Pins must be cleaned up after plugin exit.
    let pins_dir = cache_root(&pkg).join("pins");
    let remaining_pins: Vec<_> = fs::read_dir(&pins_dir)
        .map(|it| it.collect::<Result<Vec<_>, _>>().unwrap())
        .unwrap_or_default();
    assert!(
        remaining_pins.is_empty(),
        "expected no lingering pins: {remaining_pins:?}"
    );

    // 4. Build route populates cold, serves L1 zero-spawn warm hit with byte-exact directory
    // parity, and still stages L2 transport when `outputs/` is absent.
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let build_cold_counts = dir.path().join("build-cold.json");
    let build_cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &build_cold_counts)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        build_cold.status.success(),
        "build cold failed: {}",
        String::from_utf8_lossy(&build_cold.stderr)
    );
    let bc = read_counts(&build_cold_counts);
    assert_eq!(bc["ir_cache"]["exact_hits"], 0);
    assert_eq!(bc["ir_cache"]["generations_published"], 1);
    assert_eq!(bc["plugin"]["launches"], 1);
    let build_cold_files = read_dir_bytes(&out_dir);

    let build_warm_dir = dir.path().join("out-warm");
    fs::create_dir_all(&build_warm_dir).unwrap();
    let build_warm_counts = dir.path().join("build-warm.json");
    let build_warm = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &build_warm_counts)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&build_warm_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        build_warm.status.success(),
        "build warm failed: {}",
        String::from_utf8_lossy(&build_warm.stderr)
    );
    assert_eq!(build_warm.stderr, build_cold.stderr);
    let bw = read_counts(&build_warm_counts);
    assert_eq!(bw["ir_cache"]["exact_hits"], 1);
    assert_eq!(bw["ir_cache"]["exact_misses"], 0);
    assert_eq!(bw["ir_cache"]["blobs_written"], 0);
    assert_eq!(bw["ir_cache"]["generations_published"], 0);
    assert_eq!(bw["preflight"]["analyses"], 0);
    assert_eq!(bw["prepare"]["analyses"], 0);
    assert_eq!(bw["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(bw["transport"]["document_writes"], 0);
    assert_eq!(bw["transport"]["manifest_writes"], 0);
    assert_eq!(bw["transport"]["transport_bytes_written"], 0);
    assert_eq!(bw["transport"]["persisted_writes"], 1);
    assert_eq!(bw["plugin"]["launches"], 0);
    assert_eq!(read_dir_bytes(&build_warm_dir), build_cold_files);
    assert_eq!(count_lines(&sentinel), 4);

    // Removing `outputs/` forces L2 transport staging on the build route with byte-exact parity.
    fs::remove_dir_all(cache_root(&pkg).join("outputs")).unwrap();
    let build_l2_dir = dir.path().join("out-l2");
    fs::create_dir_all(&build_l2_dir).unwrap();
    let build_l2_counts = dir.path().join("build-l2.json");
    let build_l2 = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &build_l2_counts)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&build_l2_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        build_l2.status.success(),
        "build L2 failed: {}",
        String::from_utf8_lossy(&build_l2.stderr)
    );
    assert_eq!(build_l2.stderr, build_cold.stderr);
    let bl2 = read_counts(&build_l2_counts);
    assert_eq!(bl2["ir_cache"]["exact_hits"], 1);
    assert_eq!(bl2["ir_cache"]["exact_misses"], 0);
    assert_eq!(bl2["ir_cache"]["blobs_written"], 0);
    assert_eq!(bl2["ir_cache"]["generations_published"], 0);
    assert_eq!(bl2["preflight"]["analyses"], 0);
    assert_eq!(bl2["prepare"]["analyses"], 0);
    assert_eq!(bl2["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(bl2["transport"]["document_writes"], 4);
    assert_eq!(bl2["transport"]["manifest_writes"], 1);
    assert_eq!(bl2["transport"]["persisted_writes"], 1);
    assert_eq!(bl2["plugin"]["launches"], 1);
    assert_eq!(read_dir_bytes(&build_l2_dir), build_cold_files);
    assert_eq!(count_lines(&sentinel), 5);
    let remaining_pins: Vec<_> = fs::read_dir(&pins_dir)
        .map(|it| it.collect::<Result<Vec<_>, _>>().unwrap())
        .unwrap_or_default();
    assert!(
        remaining_pins.is_empty(),
        "expected no lingering pins: {remaining_pins:?}"
    );
}

#[test]
fn capability_and_schema_changes_force_miss_or_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    // Populate with pretty, reduced HIR.
    write_wasm_plugin(&plugin_dir, &MockPluginOpts::default());
    let cold_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold_out.status.success());

    // Switch package_compact_hir -> true: must miss and produce compact payload.
    let compact_dump = dir.path().join("dump-compact");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            compact_hir: true,
            dump_dir: Some(&compact_dump),
            ..Default::default()
        },
    );
    let compact_counts_path = dir.path().join("compact.json");
    let compact_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &compact_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(compact_out.status.success());
    let compact_counts = read_counts(&compact_counts_path);
    assert_eq!(compact_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(compact_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(compact_counts["preflight"]["analyses"], 1);
    assert_eq!(compact_counts["prepare"]["analyses"], 0);

    // Switch package_omit_local_providers -> false: must miss and emit full carriage.
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            omit_local: false,
            ..Default::default()
        },
    );
    let full_counts_path = dir.path().join("full.json");
    let full_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &full_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(full_out.status.success());
    let full_counts = read_counts(&full_counts_path);
    assert_eq!(full_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(full_counts["ir_cache"]["exact_misses"], 1);
    assert!(
        full_counts["prepare"]["hir_provider_snapshots_encoded"]
            .as_u64()
            .unwrap()
            > compact_counts["prepare"]["hir_provider_snapshots_encoded"]
                .as_u64()
                .unwrap(),
        "full carriage must encode more provider snapshots than reduced carriage: full={full_counts}, compact={compact_counts}"
    );
    assert_eq!(full_counts["prepare"]["hir_omitted_local_edges"], 0);
    assert_eq!(full_counts["ir_cache"]["generations_published"], 0);

    // Switch HIR schema version to an incompatible value: must refuse before plugin launch.
    let sentinel = dir.path().join("schema-sentinel");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            hir_schema: radix_hir_fhir::SCHEMA_VERSION + 1,
            sentinel: Some(&sentinel),
            ..Default::default()
        },
    );
    let schema_counts_path = dir.path().join("schema.json");
    let schema_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &schema_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!schema_out.status.success());
    assert!(!sentinel.exists(), "plugin must not run on schema mismatch");
    let schema_counts = read_counts(&schema_counts_path);
    assert_eq!(schema_counts["plugin"]["launches"], 0);
}

#[test]
fn output_collision_rejected_before_plugin_on_cold_and_warm() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    let sentinel = dir.path().join("collision-sentinel");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            ..Default::default()
        },
    );

    // Cold collision against non-entry module src/shared.fab.
    let collide_dir = dir.path().join("collide");
    fs::create_dir_all(&collide_dir).unwrap();
    symlink(pkg.join("src/shared.fab"), collide_dir.join("pkg.wasm")).unwrap();
    let cold_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&collide_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!cold_out.status.success());
    assert!(!sentinel.exists(), "plugin must not run on cold collision");
    assert!(
        String::from_utf8_lossy(&cold_out.stderr).contains("overwrite"),
        "{}",
        String::from_utf8_lossy(&cold_out.stderr)
    );

    // Populate warm cache via clean build directory.
    let clean_dir = dir.path().join("clean");
    fs::create_dir_all(&clean_dir).unwrap();
    let ok_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&clean_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(ok_out.status.success());
    assert!(
        cache_root(&pkg).join("head.json").exists(),
        "expected clean build to populate cache before warm collision test"
    );
    assert_eq!(count_lines(&sentinel), 1);

    // Warm collision against src/shared.fab: rejected BEFORE plugin launch!
    let warm_counts_path = dir.path().join("warm-collide.json");
    let warm_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["build", "--target", "wasm", "--package", "-o"])
        .arg(&collide_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!warm_out.status.success());
    assert_eq!(
        count_lines(&sentinel),
        1,
        "plugin must not run on warm collision"
    );
    let warm_counts = read_counts(&warm_counts_path);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(warm_counts["plugin"]["launches"], 0);
    assert!(
        String::from_utf8_lossy(&warm_out.stderr).contains("overwrite"),
        "{}",
        String::from_utf8_lossy(&warm_out.stderr)
    );
}

#[test]
fn tampered_cached_blob_falls_back_safely_and_heals() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);
    let sentinel = dir.path().join("tamper-launches");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            ..Default::default()
        },
    );

    let cold_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold_out.status.success());
    assert_eq!(count_lines(&sentinel), 1);

    // Pick a deterministic HIR module blob so admission metadata validation still succeeds.
    let store = radix::program::ir_cache::GenerationStore::new(cache_root(&pkg));
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = radix::program::ir_cache::load_validated_package_metadata(&pinned).unwrap();
    let hir_blob_digest = meta.admission_record.manifest_metadata.modules[0]
        .payload_digest
        .clone();
    drop(pinned);
    let hir_blob_path = blob_file_path(&cache_root(&pkg), &hir_blob_digest);
    let original_hir_bytes = fs::read(&hir_blob_path).unwrap();
    let mut tampered_hir_bytes = original_hir_bytes.clone();
    tampered_hir_bytes[0] ^= 0xff;
    fs::write(&hir_blob_path, &tampered_hir_bytes).unwrap();

    // 1. Corrupt HIR blob WITH L1 `outputs/` intact: independently verified L1 artifact is served
    // directly with zero plugin launch and byte-exact parity.
    let l1_counts_path = dir.path().join("l1-with-corrupt-hir.json");
    let l1_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &l1_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        l1_out.status.success(),
        "L1 hit with corrupt HIR blob failed: {}",
        String::from_utf8_lossy(&l1_out.stderr)
    );
    assert_eq!(l1_out.stdout, cold_out.stdout);
    assert_eq!(l1_out.stderr, cold_out.stderr);
    let l1_counts = read_counts(&l1_counts_path);
    assert_eq!(l1_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(l1_counts["transport"]["document_writes"], 0);
    assert_eq!(l1_counts["plugin"]["launches"], 0);
    assert_eq!(count_lines(&sentinel), 1);

    // 2. Corrupt HIR blob WITHOUT `outputs/`: fails closed, rebuilds cleanly, and heals blob.
    fs::remove_dir_all(cache_root(&pkg).join("outputs")).unwrap();
    let heal_counts_path = dir.path().join("heal.json");
    let heal_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &heal_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        heal_out.status.success(),
        "tamper fallback without outputs failed: {}",
        String::from_utf8_lossy(&heal_out.stderr)
    );
    assert_eq!(heal_out.stdout, cold_out.stdout);
    assert_eq!(heal_out.stderr, cold_out.stderr);
    let heal_counts = read_counts(&heal_counts_path);
    assert_eq!(heal_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(heal_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(heal_counts["ir_cache"]["generations_published"], 1);
    assert!(
        heal_counts["ir_cache"]["blobs_replaced_corrupt"]
            .as_u64()
            .unwrap()
            >= 1,
        "expected corrupt HIR blob replacement: {heal_counts}"
    );
    assert_eq!(heal_counts["preflight"]["analyses"], 1);
    assert_eq!(heal_counts["prepare"]["analyses"], 0);
    assert_eq!(heal_counts["plugin"]["launches"], 1);
    assert_eq!(count_lines(&sentinel), 2);
    assert_eq!(fs::read(&hir_blob_path).unwrap(), original_hir_bytes);

    // Subsequent run: L1 zero-spawn hit again!
    let warm_counts_path = dir.path().join("warm-after-heal.json");
    let warm_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm_out.status.success());
    assert_eq!(warm_out.stdout, cold_out.stdout);
    assert_eq!(warm_out.stderr, cold_out.stderr);
    let warm_counts = read_counts(&warm_counts_path);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["preflight"]["analyses"], 0);
    assert_eq!(warm_counts["prepare"]["analyses"], 0);
    assert_eq!(warm_counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(warm_counts["transport"]["document_writes"], 0);
    assert_eq!(warm_counts["plugin"]["launches"], 0);
    assert_eq!(count_lines(&sentinel), 2);

    // 3. Corrupt `outputs/` blob: falls back to L2 HIR transport + plugin emission, matches
    // clean output byte-for-byte, and heals the corrupt L1 blob.
    let output_blob_path = find_first_blob_file(&cache_root(&pkg).join("outputs/blobs"));
    let original_output_blob = fs::read(&output_blob_path).unwrap();
    let mut tampered_output_blob = original_output_blob.clone();
    tampered_output_blob[0] ^= 0xff;
    fs::write(&output_blob_path, &tampered_output_blob).unwrap();

    let out_blob_counts_path = dir.path().join("corrupt-output-blob.json");
    let out_blob_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &out_blob_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        out_blob_out.status.success(),
        "corrupt output blob fallback failed: {}",
        String::from_utf8_lossy(&out_blob_out.stderr)
    );
    assert_eq!(out_blob_out.stdout, cold_out.stdout);
    assert_eq!(out_blob_out.stderr, cold_out.stderr);
    let out_blob_counts = read_counts(&out_blob_counts_path);
    assert_eq!(out_blob_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(out_blob_counts["preflight"]["analyses"], 0);
    assert_eq!(out_blob_counts["prepare"]["analyses"], 0);
    assert_eq!(out_blob_counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(out_blob_counts["transport"]["document_writes"], 4);
    assert_eq!(out_blob_counts["transport"]["manifest_writes"], 1);
    assert_eq!(out_blob_counts["plugin"]["launches"], 1);
    assert_eq!(count_lines(&sentinel), 3);
    assert_eq!(fs::read(&output_blob_path).unwrap(), original_output_blob);

    // 4. Corrupt `outputs/` index: falls back to L2 HIR transport + plugin emission, matches
    // clean output byte-for-byte, and restores L1 zero-spawn hits.
    let index_dir = cache_root(&pkg).join("outputs/index");
    let index_path = fs::read_dir(&index_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_file())
        .expect("expected emitted output index file");
    fs::write(&index_path, b"{corrupt-index").unwrap();

    let out_index_counts_path = dir.path().join("corrupt-output-index.json");
    let out_index_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &out_index_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        out_index_out.status.success(),
        "corrupt output index fallback failed: {}",
        String::from_utf8_lossy(&out_index_out.stderr)
    );
    assert_eq!(out_index_out.stdout, cold_out.stdout);
    assert_eq!(out_index_out.stderr, cold_out.stderr);
    let out_index_counts = read_counts(&out_index_counts_path);
    assert_eq!(out_index_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(out_index_counts["preflight"]["analyses"], 0);
    assert_eq!(out_index_counts["prepare"]["analyses"], 0);
    assert_eq!(out_index_counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(out_index_counts["transport"]["document_writes"], 4);
    assert_eq!(out_index_counts["transport"]["manifest_writes"], 1);
    assert_eq!(out_index_counts["plugin"]["launches"], 1);
    assert_eq!(count_lines(&sentinel), 4);

    let final_l1_counts_path = dir.path().join("final-l1.json");
    let final_l1_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &final_l1_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(final_l1_out.status.success());
    assert_eq!(final_l1_out.stdout, cold_out.stdout);
    assert_eq!(final_l1_out.stderr, cold_out.stderr);
    let final_l1_counts = read_counts(&final_l1_counts_path);
    assert_eq!(final_l1_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(final_l1_counts["transport"]["document_writes"], 0);
    assert_eq!(final_l1_counts["plugin"]["launches"], 0);
    assert_eq!(count_lines(&sentinel), 4);
}

#[test]
fn plugin_refusal_prevents_premature_publication_and_no_stale_success() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    // Cold run with plugin refusal: must not publish cache or duplicate diagnostics.
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            refuse_message: Some("mock-refusal-boom"),
            ..Default::default()
        },
    );
    let refuse_counts_path = dir.path().join("refuse-cold.json");
    let refuse_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &refuse_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!refuse_out.status.success());
    let stderr = String::from_utf8_lossy(&refuse_out.stderr);
    assert_eq!(
        stderr.matches("mock-refusal-boom").count(),
        1,
        "expected exactly one refusal diagnostic: {stderr}"
    );
    assert!(
        !cache_root(&pkg).join("head.json").exists(),
        "must not publish cache generation on plugin refusal"
    );
    let refuse_counts = read_counts(&refuse_counts_path);
    assert_eq!(refuse_counts["ir_cache"]["generations_published"], 0);

    // Clean cold run publishes generation.
    write_wasm_plugin(&plugin_dir, &MockPluginOpts::default());
    let clean_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(clean_out.status.success());
    assert!(cache_root(&pkg).join("head.json").exists());

    // Warm run with refusing plugin: still invokes plugin, reproduces refusal cleanly.
    let sentinel = dir.path().join("warm-refuse-sentinel");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            refuse_message: Some("mock-warm-refusal"),
            ..Default::default()
        },
    );
    let warm_refuse_counts_path = dir.path().join("refuse-warm.json");
    let warm_refuse_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_refuse_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!warm_refuse_out.status.success());
    let warm_stderr = String::from_utf8_lossy(&warm_refuse_out.stderr);
    assert_eq!(
        warm_stderr.matches("mock-warm-refusal").count(),
        1,
        "expected exactly one refusal diagnostic: {warm_stderr}"
    );
    assert_eq!(count_lines(&sentinel), 1);
    let wr_counts = read_counts(&warm_refuse_counts_path);
    assert_eq!(wr_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(wr_counts["preflight"]["analyses"], 0);
    assert_eq!(wr_counts["prepare"]["analyses"], 0);
    assert_eq!(wr_counts["plugin"]["launches"], 1);
}

#[test]
fn bypass_env_neither_consumes_nor_populates_cache() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);
    write_wasm_plugin(&plugin_dir, &MockPluginOpts::default());

    // Cold with bypass: must not create cache.
    let bypass1_counts_path = dir.path().join("bypass1.json");
    let bypass1 = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(IR_CACHE_BYPASS_ENV, "1")
        .env(PHASE_COUNTS_ENV, &bypass1_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(bypass1.status.success());
    assert!(!cache_root(&pkg).exists(), "bypass must not populate cache");
    let b1 = read_counts(&bypass1_counts_path);
    assert_eq!(b1["ir_cache"]["enabled"], false);
    assert_eq!(b1["ir_cache"]["exact_hits"], 0);
    assert_eq!(b1["ir_cache"]["generations_published"], 0);
    assert_eq!(b1["ir_cache"]["last_miss_reason"], "bypassed");
    assert_eq!(b1["preflight"]["analyses"], 1);
    assert_eq!(b1["prepare"]["analyses"], 0);

    // Populate warm cache.
    let cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold.status.success());
    assert!(cache_root(&pkg).join("head.json").exists());

    // Warm with bypass: must not consume cache.
    let bypass2_counts_path = dir.path().join("bypass2.json");
    let bypass2 = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(IR_CACHE_BYPASS_ENV, "1")
        .env(PHASE_COUNTS_ENV, &bypass2_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(bypass2.status.success());
    let b2 = read_counts(&bypass2_counts_path);
    assert_eq!(b2["ir_cache"]["exact_hits"], 0);
    assert_eq!(b2["ir_cache"]["generations_published"], 0);
    assert_eq!(b2["ir_cache"]["last_miss_reason"], "bypassed");
    assert_eq!(b2["preflight"]["analyses"], 1);
    assert_eq!(b2["prepare"]["analyses"], 0);
}

#[test]
fn source_edit_invalidates_warm_cache_and_serves_updated_document() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    let dump1 = dir.path().join("dump-v1");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&dump1),
            ..Default::default()
        },
    );
    let cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold.status.success());

    // Same-byte-length source edit (2 -> 7).
    write_diamond_package(&pkg, 7);
    let dump2 = dir.path().join("dump-v2");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&dump2),
            ..Default::default()
        },
    );
    let miss_counts_path = dir.path().join("edit-miss.json");
    let miss = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &miss_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(miss.status.success());
    let mc = read_counts(&miss_counts_path);
    assert_eq!(mc["ir_cache"]["exact_hits"], 0);
    assert_eq!(mc["ir_cache"]["exact_misses"], 1);
    assert_eq!(mc["ir_cache"]["generations_published"], 1);
    assert_eq!(mc["preflight"]["analyses"], 1);
    assert_eq!(mc["prepare"]["analyses"], 0);
    assert_ne!(read_dir_bytes(&dump1), read_dir_bytes(&dump2));

    // Following run hits warm and delivers v2 bytes!
    let dump3 = dir.path().join("dump-v3");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&dump3),
            ..Default::default()
        },
    );
    let warm_counts_path = dir.path().join("edit-warm.json");
    let warm = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm.status.success());
    let wc = read_counts(&warm_counts_path);
    assert_eq!(wc["ir_cache"]["exact_hits"], 1);
    assert_eq!(wc["preflight"]["analyses"], 0);
    assert_eq!(wc["prepare"]["analyses"], 0);
    assert_eq!(wc["prepare"]["hir_snapshots_encoded"], 0);
    assert_transport_dir_equivalent(&read_dir_bytes(&dump3), &read_dir_bytes(&dump2));
}

#[test]
fn warning_bearing_build_publishes_and_replays_exact_warnings() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"warnpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nmain { let int unused_val ← 42 }\n",
    )
    .unwrap();
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, &MockPluginOpts::default());

    let bypass_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(IR_CACHE_BYPASS_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(bypass_out.status.success());
    assert!(!bypass_out.stderr.is_empty());
    assert!(!cache_root(&pkg).join("head.json").exists());

    let cold_counts = dir.path().join("warn-cold.json");
    let cold_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &cold_counts)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold_out.status.success());
    assert_eq!(cold_out.stdout, bypass_out.stdout);
    assert_eq!(cold_out.stderr, bypass_out.stderr);
    assert!(cache_root(&pkg).join("head.json").exists());
    let cold = read_counts(&cold_counts);
    assert_eq!(cold["ir_cache"]["enabled"], true);
    assert_eq!(cold["ir_cache"]["generations_published"], 1);
    assert_eq!(cold["ir_cache"]["exact_hits"], 0);

    let warm_counts = dir.path().join("warn-warm.json");
    let warm_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm_out.status.success());
    assert_eq!(warm_out.stdout, bypass_out.stdout);
    assert_eq!(warm_out.stderr, bypass_out.stderr);
    let warm = read_counts(&warm_counts);
    assert_eq!(warm["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm["preflight"]["analyses"], 0);
    assert_eq!(warm["prepare"]["analyses"], 0);
}

#[test]
fn w0046_warning_bearing_exact_hit_incremental_skip_and_corrupt_replay_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"w0046pkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[check]\ncomplexity-budget = 0\n",
    )
    .unwrap();
    let shared_src = "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base(int n) → int {\n  if n ≻ 0 { return n + 1 }\n  if n ≺ 0 { return n - 1 }\n  return 2\n}\n";
    let left_src = "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn left_val() → int { return shared.base(2) + 1 }\n";
    let right_src = "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn right_val() → int { return shared.base(3) + 3 }\n";
    let main_src = "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" let left\nimport from \"./right\" let right\nimport from \"norma:console\" let console\nmain {\n  let int total ← left.left_val() + right.right_val()\n  console.print(\"§\"(total))\n}\n";
    fs::write(src.join("shared.fab"), shared_src).unwrap();
    fs::write(src.join("left.fab"), left_src).unwrap();
    fs::write(src.join("right.fab"), right_src).unwrap();
    fs::write(src.join("main.fab"), main_src).unwrap();

    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, &MockPluginOpts::default());

    let clean_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(IR_CACHE_BYPASS_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(clean_out.status.success());
    assert!(String::from_utf8_lossy(&clean_out.stderr).contains("W0046"));

    // Cold populate publishes warning-bearing generation with replay blob.
    let cold_counts = dir.path().join("w0046-cold.json");
    let cold_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &cold_counts)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold_out.status.success());
    assert_eq!(cold_out.stderr, clean_out.stderr);
    assert_eq!(cold_out.stdout, clean_out.stdout);
    let cold = read_counts(&cold_counts);
    assert_eq!(cold["ir_cache"]["generations_published"], 1);

    // Warm exact hit replays W0046 identically with zero analyses.
    let warm_counts = dir.path().join("w0046-warm.json");
    let warm_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm_out.status.success());
    assert_eq!(warm_out.stderr, clean_out.stderr);
    assert_eq!(warm_out.stdout, clean_out.stdout);
    let warm = read_counts(&warm_counts);
    assert_eq!(warm["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm["preflight"]["analyses"], 0);
    assert_eq!(warm["prepare"]["analyses"], 0);

    // Corrupt replay blob -> fails closed to cold analysis with byte-identical warnings.
    let store = radix::program::ir_cache::GenerationStore::new(cache_root(&pkg));
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = radix::program::ir_cache::load_validated_package_metadata(&pinned).unwrap();
    let replay_digest = meta
        .admission_record
        .diagnostic_replay_digest
        .clone()
        .expect("diagnostic replay digest persisted");
    drop(pinned);
    let shard = &replay_digest.sha256.as_str()[..2];
    let blob_path = cache_root(&pkg)
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", replay_digest.sha256));
    fs::write(&blob_path, b"corrupt-replay").unwrap();

    let recover_counts = dir.path().join("w0046-recover.json");
    let recover_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &recover_counts)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(recover_out.status.success());
    assert_eq!(recover_out.stderr, clean_out.stderr);
    assert_eq!(recover_out.stdout, clean_out.stdout);
    let recover = read_counts(&recover_counts);
    assert_eq!(recover["ir_cache"]["exact_hits"], 0);
    assert_eq!(recover["ir_cache"]["exact_misses"], 1);
    assert_eq!(recover["ir_cache"]["generations_published"], 1);

    // Incremental skipped unit: edit body of right.fab (clean sibling) while shared.fab stays
    // unchanged with W0046.
    fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn right_val() → int { return shared.base(4) + 5 }\n",
    )
    .unwrap();
    let clean_inc = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(IR_CACHE_BYPASS_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(clean_inc.status.success());
    assert!(String::from_utf8_lossy(&clean_inc.stderr).contains("W0046"));

    let inc_counts = dir.path().join("w0046-inc.json");
    let inc_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &inc_counts)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(inc_out.status.success());
    assert_eq!(inc_out.stdout, clean_inc.stdout);
    assert_eq!(inc_out.stderr, clean_inc.stderr);
}

#[test]
fn preflight_error_never_invokes_plugin_and_never_serves_stale_cache() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    let sentinel = dir.path().join("preflight-sentinel");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            sentinel: Some(&sentinel),
            ..Default::default()
        },
    );

    // Populate a valid warm cache first.
    let ok = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(ok.status.success());
    assert!(cache_root(&pkg).join("head.json").exists());
    assert_eq!(count_lines(&sentinel), 1);

    // Introduce a compile error in shared.fab: must miss, fail preflight, and NOT launch plugin.
    fs::write(
        pkg.join("src/shared.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int { return \"not-an-int\" }\n",
    )
    .unwrap();
    let err_counts_path = dir.path().join("err.json");
    let err_out = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &err_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!err_out.status.success());
    assert!(
        err_out.stdout.is_empty(),
        "must not emit stale stdout on preflight failure"
    );
    assert_eq!(
        count_lines(&sentinel),
        1,
        "plugin must not launch on preflight failure"
    );
    let err_counts = read_counts(&err_counts_path);
    assert_eq!(err_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(err_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(err_counts["ir_cache"]["generations_published"], 0);
    assert_eq!(err_counts["preflight"]["analyses"], 1);
    assert_eq!(err_counts["prepare"]["analyses"], 0);
    assert_eq!(err_counts["plugin"]["launches"], 0);
}

#[test]
fn same_mtime_same_length_source_edit_invalidates_warm_cache() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    let dump1 = dir.path().join("dump-v1");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&dump1),
            ..Default::default()
        },
    );
    let cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold.status.success());

    // Capture exact byte length and modification timestamp of src/shared.fab.
    let shared_path = pkg.join("src/shared.fab");
    let orig_meta = fs::metadata(&shared_path).unwrap();
    let orig_len = orig_meta.len();
    let orig_mtime = orig_meta.modified().unwrap();

    // Edit `2` -> `7` (identical byte length) and restore the exact original mtime.
    let orig_text = fs::read_to_string(&shared_path).unwrap();
    let updated_text = orig_text.replace("return 2", "return 7");
    assert_eq!(updated_text.len() as u64, orig_len);
    fs::write(&shared_path, updated_text).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&shared_path)
        .unwrap()
        .set_modified(orig_mtime)
        .unwrap();
    let after_meta = fs::metadata(&shared_path).unwrap();
    assert_eq!(after_meta.len(), orig_len);
    assert_eq!(after_meta.modified().unwrap(), orig_mtime);

    let dump2 = dir.path().join("dump-v2");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&dump2),
            ..Default::default()
        },
    );
    let miss_counts_path = dir.path().join("same-mtime-miss.json");
    let miss = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &miss_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(miss.status.success());
    let mc = read_counts(&miss_counts_path);
    assert_eq!(mc["ir_cache"]["exact_hits"], 0);
    assert_eq!(mc["ir_cache"]["exact_misses"], 1);
    assert_eq!(mc["ir_cache"]["generations_published"], 1);
    assert_eq!(mc["preflight"]["analyses"], 1);
    assert_eq!(mc["prepare"]["analyses"], 0);
    assert_ne!(read_dir_bytes(&dump1), read_dir_bytes(&dump2));

    // Following build hits warm cleanly and serves v2.
    let dump3 = dir.path().join("dump-v3");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&dump3),
            ..Default::default()
        },
    );
    let warm_counts_path = dir.path().join("same-mtime-warm.json");
    let warm = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm.status.success());
    let wc = read_counts(&warm_counts_path);
    assert_eq!(wc["ir_cache"]["exact_hits"], 1);
    assert_eq!(wc["ir_cache"]["blobs_written"], 0);
    assert_eq!(wc["preflight"]["analyses"], 0);
    assert_eq!(wc["prepare"]["analyses"], 0);
    assert_eq!(wc["prepare"]["hir_snapshots_encoded"], 0);
    assert_transport_dir_equivalent(&read_dir_bytes(&dump3), &read_dir_bytes(&dump2));
}

#[test]
fn interrupted_publication_dangling_tmp_files_do_not_break_cold_or_warm() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    // Seed dangling truncated files in target/faber/ir/v1/tmp before cold populate.
    let tmp_dir = cache_root(&pkg).join("tmp");
    fs::create_dir_all(&tmp_dir).unwrap();
    fs::write(tmp_dir.join("aborted-blob.part"), b"(truncated").unwrap();
    fs::write(
        tmp_dir.join("aborted-head.json.tmp"),
        b"{\"schema_version\":",
    )
    .unwrap();

    let cold_dump = dir.path().join("dump-cold");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&cold_dump),
            ..Default::default()
        },
    );
    let cold_counts_path = dir.path().join("tmp-cold.json");
    let cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &cold_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        cold.status.success(),
        "cold with dangling tmp failed: {}",
        String::from_utf8_lossy(&cold.stderr)
    );
    let cc = read_counts(&cold_counts_path);
    assert_eq!(cc["ir_cache"]["generations_published"], 1);

    // Add another dangling temp file before warm hit; warm hit must still succeed cleanly.
    fs::write(tmp_dir.join("aborted-gen.json.tmp"), b"partial-generation").unwrap();
    let warm_dump = dir.path().join("dump-warm");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&warm_dump),
            ..Default::default()
        },
    );
    let warm_counts_path = dir.path().join("tmp-warm.json");
    let warm = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm.status.success());
    let wc = read_counts(&warm_counts_path);
    assert_eq!(wc["ir_cache"]["exact_hits"], 1);
    assert_eq!(wc["ir_cache"]["blobs_written"], 0);
    assert_eq!(wc["preflight"]["analyses"], 0);
    assert_eq!(wc["prepare"]["analyses"], 0);
    assert_eq!(wc["prepare"]["hir_snapshots_encoded"], 0);
    assert_transport_dir_equivalent(&read_dir_bytes(&warm_dump), &read_dir_bytes(&cold_dump));
}

#[test]
fn concurrent_cold_writers_converge_without_error_or_mixed_transport() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    // Mock plugin copies its transport directory to a per-PID folder so concurrent runs never clash.
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let dumps_root = dir.path().join("dumps");
    fs::create_dir_all(&dumps_root).unwrap();
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n  d='{dumps}'/run-$$\n  mkdir -p \"$d\"\n  cp \"$2\"/* \"$d/\"\n  printf 'wasm-ok'\nfi\n",
        dumps = dumps_root.display()
    );
    let plugin_path = plugin_dir.join("faber-emit-wasm");
    fs::write(&plugin_path, script).unwrap();
    fs::set_permissions(&plugin_path, fs::Permissions::from_mode(0o755)).unwrap();

    // Launch 4 concurrent writers racing on an empty store.
    let workers = 4;
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(workers));
    let mut handles = Vec::new();
    for idx in 0..workers {
        let pkg = pkg.clone();
        let plugin_dir = plugin_dir.clone();
        let counts_path = dir.path().join(format!("worker-{idx}.json"));
        let barrier = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let out = faber_cmd(&plugin_dir)
                .env(IR_CACHE_ENV, "1")
                .env(PHASE_COUNTS_ENV, &counts_path)
                .args(["emit", "--target", "wasm", "--package"])
                .arg(&pkg)
                .output()
                .unwrap();
            (out, read_counts(&counts_path))
        }));
    }
    let mut first_stdout = None;
    for handle in handles {
        let (out, counts) = handle.join().unwrap();
        assert!(
            out.status.success(),
            "concurrent writer failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stderr.is_empty());
        if let Some(ref expected) = first_stdout {
            assert_eq!(&out.stdout, expected);
        } else {
            first_stdout = Some(out.stdout);
        }
        assert_eq!(counts["plugin"]["launches"], 1);
    }

    // Every captured transport directory must be mutually equivalent.
    let mut dump_dirs: Vec<_> = fs::read_dir(&dumps_root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    dump_dirs.sort();
    assert_eq!(dump_dirs.len(), workers);
    let baseline = read_dir_bytes(&dump_dirs[0]);
    for dump in &dump_dirs[1..] {
        assert_transport_dir_equivalent(&read_dir_bytes(dump), &baseline);
    }

    // Subsequent sequential run must hit warm with zero analyses/encodes/blob writes.
    let warm_counts_path = dir.path().join("concurrent-warm.json");
    let warm = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(warm.status.success());
    let wc = read_counts(&warm_counts_path);
    assert_eq!(wc["ir_cache"]["exact_hits"], 1);
    assert_eq!(wc["ir_cache"]["blobs_written"], 0);
    assert_eq!(wc["preflight"]["analyses"], 0);
    assert_eq!(wc["prepare"]["analyses"], 0);
    assert_eq!(wc["prepare"]["hir_snapshots_encoded"], 0);
}

#[test]
fn clean_during_active_reader_preserves_pinned_generation_until_exit() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_diamond_package(&pkg, 2);

    // Populate cache first with a normal plugin.
    let cold_dump = dir.path().join("dump-cold");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&cold_dump),
            ..Default::default()
        },
    );
    let cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["emit", "--target", "wasm", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(cold.status.success());

    // Replace plugin with one that signals `ready`, waits for `release`, then copies its transport dir.
    let ready = dir.path().join("reader-ready");
    let release = dir.path().join("reader-release");
    let warm_dump = dir.path().join("dump-warm");
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n  printf 'ready\\n' > '{ready}'\n  while [ ! -f '{release}' ]; do sleep 0.02; done\n  mkdir -p '{warm_dump}'\n  cp \"$2\"/* '{warm_dump}/'\n  printf 'wasm-ok'\nfi\n",
        ready = ready.display(),
        release = release.display(),
        warm_dump = warm_dump.display(),
    );
    let plugin_path = plugin_dir.join("faber-emit-wasm");
    fs::write(&plugin_path, script).unwrap();
    fs::set_permissions(&plugin_path, fs::Permissions::from_mode(0o755)).unwrap();

    let warm_counts_path = dir.path().join("clean-during-read.json");
    let pkg_clone = pkg.clone();
    let plugin_dir_clone = plugin_dir.clone();
    let counts_clone = warm_counts_path.clone();
    let reader = std::thread::spawn(move || {
        faber_cmd(&plugin_dir_clone)
            .env(IR_CACHE_ENV, "1")
            .env(PHASE_COUNTS_ENV, &counts_clone)
            .args(["emit", "--target", "wasm", "--package"])
            .arg(&pkg_clone)
            .output()
            .unwrap()
    });

    // Wait until plugin is actively executing with a pinned generation.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ready.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for plugin ready signal"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let pins_dir = cache_root(&pkg).join("pins");
    let active_pins: Vec<_> = fs::read_dir(&pins_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert!(
        !active_pins.is_empty(),
        "expected active reader pin while plugin runs"
    );

    // Run clean_store while the reader pin is active: pinned generation and head must survive.
    let store = radix::program::ir_cache::GenerationStore::new(cache_root(&pkg));
    let during = radix::program::ir_cache::clean_store(&store, std::time::Duration::ZERO).unwrap();
    assert!(
        during.pinned_generations_preserved >= 1,
        "expected pinned generation preserved: {during:?}"
    );
    assert!(
        !during.head_removed,
        "pinned head generation must not be removed during active read: {during:?}"
    );

    // Release reader and verify clean hit with exact transport parity.
    fs::write(&release, b"go").unwrap();
    let warm = reader.join().unwrap();
    assert!(
        warm.status.success(),
        "warm reader failed: {}",
        String::from_utf8_lossy(&warm.stderr)
    );
    let wc = read_counts(&warm_counts_path);
    assert_eq!(wc["ir_cache"]["exact_hits"], 1);
    assert_eq!(wc["ir_cache"]["blobs_written"], 0);
    assert_eq!(wc["preflight"]["analyses"], 0);
    assert_eq!(wc["prepare"]["analyses"], 0);
    assert_eq!(wc["prepare"]["hir_snapshots_encoded"], 0);
    assert_transport_dir_equivalent(&read_dir_bytes(&warm_dump), &read_dir_bytes(&cold_dump));

    // After reader exits, pin is removed and clean_store reclaims head and blobs.
    let remaining_pins: Vec<_> = fs::read_dir(&pins_dir)
        .map(|it| it.collect::<Result<Vec<_>, _>>().unwrap())
        .unwrap_or_default();
    assert!(
        remaining_pins.is_empty(),
        "expected no lingering pins after exit: {remaining_pins:?}"
    );
    let after = radix::program::ir_cache::clean_store(&store, std::time::Duration::ZERO).unwrap();
    assert!(
        after.head_removed,
        "expected head reclaimed after unpin: {after:?}"
    );
    assert!(
        after.blobs_removed >= 5,
        "expected blobs reclaimed: {after:?}"
    );
}
