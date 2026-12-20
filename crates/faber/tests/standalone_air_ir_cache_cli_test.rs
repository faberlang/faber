#![cfg(feature = "device")]
//! End-to-end CLI tests for opt-in `FABER_IR_CACHE=1` standalone AIR caching (#611).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";
const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const STORE_REL: &str = "target/faber/ir/v2";

const RECORD_AIR_FIXTURE: &str = concat!(
    "+++ toml\n",
    "locale = \"en\"\n",
    "\n",
    "+++ faber\n",
    "type Weights = record<w: tf32[2], b: tf32[2]>\n",
    "@ faber { lane = \"air\" }\n",
    "fn loss(Weights m) → f32 {\n",
    "    return (m.w + m.b).sum()\n",
    "}\n",
);

const MIXED_HOST_AIR_FIXTURE: &str = concat!(
    "+++ toml\n",
    "locale = \"en\"\n",
    "\n",
    "+++ faber\n",
    "@ faber { lane = \"air\" }\n",
    "fn scale_sum(tf32[2] x) → f32 {\n",
    "    return (x + x).sum()\n",
    "}\n",
    "\n",
    "main {\n",
    "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
    "    let _ out ← scale_sum(x)\n",
    "}\n",
);

const EXACT_MATH_FIXTURE: &str = concat!(
    "+++ toml\n",
    "locale = \"en\"\n",
    "\n",
    "+++ faber\n",
    "@ faber { lane = \"air\" }\n",
    "fn scaled(tf32[2] x) → tf32[2] {\n",
    "    return x * (1.0 / 3.0)\n",
    "}\n",
);

fn run_faber(
    args: &[&str],
    cache_enabled: Option<&str>,
    bypass: Option<&str>,
    counts_path: Option<&Path>,
) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    cmd.args(args)
        .stdin(Stdio::null())
        .env_remove(IR_CACHE_ENV)
        .env_remove(IR_CACHE_BYPASS_ENV)
        .env_remove(PHASE_COUNTS_ENV);
    if let Some(value) = cache_enabled {
        cmd.env(IR_CACHE_ENV, value);
    }
    if let Some(value) = bypass {
        cmd.env(IR_CACHE_BYPASS_ENV, value);
    }
    if let Some(path) = counts_path {
        cmd.env(PHASE_COUNTS_ENV, path);
    }
    cmd.output().expect("spawn faber binary")
}

fn read_counts(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(path).expect("read phase counts")).expect("parse phase counts")
}

fn find_blob_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() {
        return;
    }
    for entry in fs::read_dir(dir).expect("read blobs dir") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            find_blob_files(&path, out);
        } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("blob") {
            out.push(path);
        }
    }
}

#[test]
fn standalone_air_default_without_opt_in_touches_no_cache() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("loss.fab");
    fs::write(&entry, RECORD_AIR_FIXTURE).expect("write fixture");
    let entry_arg = entry.to_str().expect("utf-8");

    let output = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        None,
        None,
        None,
    );
    assert!(
        output.status.success(),
        "default emit failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.starts_with("+++ sexp air\n"));
    assert!(stdout.contains("(schema 1)"));
    assert!(stdout.contains("(record "), "{stdout}");
    assert!(stdout.contains("(device false)"), "{stdout}");
    assert!(!dir.path().join(STORE_REL).exists());
}

#[test]
fn standalone_air_cold_publish_warm_hit_and_bypass() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("loss.fab");
    let counts = dir.path().join("counts.json");
    fs::write(&entry, RECORD_AIR_FIXTURE).expect("write fixture");
    let entry_arg = entry.to_str().expect("utf-8");

    let baseline = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        None,
        None,
        None,
    );
    assert!(baseline.status.success());
    let expected = baseline.stdout;
    assert!(!dir.path().join(STORE_REL).exists());

    // Cold opt-in run: miss and publish.
    let cold = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        cold.status.success(),
        "cold cached emit failed:\n{}",
        String::from_utf8_lossy(&cold.stderr)
    );
    assert_eq!(cold.stdout, expected);
    let cold_counts = read_counts(&counts);
    assert_eq!(cold_counts["ir_cache"]["enabled"], true);
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert!(dir.path().join(STORE_REL).join("heads/air.json").is_file());

    // Warm opt-in run: verified cache hit and byte-identical output.
    let warm = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        warm.status.success(),
        "warm cached emit failed:\n{}",
        String::from_utf8_lossy(&warm.stderr)
    );
    assert_eq!(warm.stdout, expected);
    let warm_counts = read_counts(&counts);
    assert_eq!(warm_counts["ir_cache"]["enabled"], true);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["ir_cache"]["exact_misses"], 0);
    assert_eq!(warm_counts["ir_cache"]["generations_published"], 0);

    // Operator bypass over populated store: does not hit or publish.
    let bypass = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        Some("1"),
        Some(&counts),
    );
    assert!(bypass.status.success());
    assert_eq!(bypass.stdout, expected);
    let bypass_counts = read_counts(&counts);
    assert_eq!(bypass_counts["ir_cache"]["enabled"], true);
    assert_eq!(bypass_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(bypass_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(bypass_counts["ir_cache"]["generations_published"], 0);
    assert_eq!(bypass_counts["ir_cache"]["last_miss_reason"], "bypassed");

    // Bypass in a clean directory creates no cache store.
    let clean_dir = tempfile::tempdir().expect("clean tempdir");
    let clean_entry = clean_dir.path().join("loss.fab");
    fs::write(&clean_entry, RECORD_AIR_FIXTURE).expect("write clean fixture");
    let clean_bypass = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            clean_entry.to_str().expect("utf-8"),
        ],
        Some("1"),
        Some("1"),
        None,
    );
    assert!(clean_bypass.status.success());
    assert_eq!(clean_bypass.stdout, expected);
    assert!(!clean_dir.path().join(STORE_REL).exists());
}

#[test]
fn standalone_air_library_mode_cold_then_warm_hit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("mixed.fab");
    let counts = dir.path().join("counts.json");
    fs::write(&entry, MIXED_HOST_AIR_FIXTURE).expect("write mixed fixture");
    let entry_arg = entry.to_str().expect("utf-8");

    // Strict module rejects host main{} and creates no cache store.
    let strict = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(!strict.status.success());
    assert!(!dir.path().join(STORE_REL).exists());

    // Library mode cold publish -> warm hit with byte-identical output.
    let cold = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--library",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        cold.status.success(),
        "library emit failed:\n{}",
        String::from_utf8_lossy(&cold.stderr)
    );
    let cold_counts = read_counts(&counts);
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);

    let warm = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--library",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(warm.status.success());
    assert_eq!(warm.stdout, cold.stdout);
    let warm_counts = read_counts(&counts);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["ir_cache"]["generations_published"], 0);
}

#[test]
fn canonical_air_caches_while_refresh_and_package_routes_do_not() {
    let dir = tempfile::tempdir().expect("tempdir");
    let exact_entry = dir.path().join("exact.fab");
    let counts = dir.path().join("counts.json");
    fs::write(&exact_entry, EXACT_MATH_FIXTURE).expect("write exact fixture");
    let exact_arg = exact_entry.to_str().expect("utf-8");

    let uncached = run_faber(&["emit", "--target", "air", exact_arg], None, None, None);
    assert!(uncached.status.success());
    assert!(!dir.path().join(STORE_REL).exists());

    // Cold opt-in run of `emit --target air`: publishes canonical AIR graph.
    let cold = run_faber(
        &["emit", "--target", "air", exact_arg],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(cold.status.success());
    assert_eq!(cold.stdout, uncached.stdout);
    let cold_counts = read_counts(&counts);
    assert_eq!(cold_counts["ir_cache"]["enabled"], true);
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert!(dir.path().join(STORE_REL).join("heads/air.json").is_file());

    // Warm opt-in run: hits cleanly with byte-identical output.
    let warm = run_faber(
        &["emit", "--target", "air", exact_arg],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(warm.status.success());
    assert_eq!(warm.stdout, uncached.stdout);
    let warm_counts = read_counts(&counts);
    assert_eq!(warm_counts["ir_cache"]["enabled"], true);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["ir_cache"]["exact_misses"], 0);
    assert_eq!(warm_counts["ir_cache"]["generations_published"], 0);

    // Operator bypass over populated store does not hit or publish.
    let bypassed = run_faber(
        &["emit", "--target", "air", exact_arg],
        Some("1"),
        Some("1"),
        Some(&counts),
    );
    assert!(bypassed.status.success());
    assert_eq!(bypassed.stdout, uncached.stdout);
    let bypass_counts = read_counts(&counts);
    assert_eq!(bypass_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(bypass_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(bypass_counts["ir_cache"]["generations_published"], 0);
    assert_eq!(bypass_counts["ir_cache"]["last_miss_reason"], "bypassed");

    // Verify in-place `--cache` (AuthoredExact dual refresh) never touches the IR store.
    let refresh_dir = tempfile::tempdir().expect("refresh tempdir");
    let refresh_entry = refresh_dir.path().join("exact.fab");
    fs::write(&refresh_entry, EXACT_MATH_FIXTURE).expect("write refresh fixture");
    let refresh = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--cache",
            refresh_entry.to_str().expect("utf-8"),
        ],
        Some("1"),
        None,
        None,
    );
    assert!(refresh.status.success());
    assert!(!refresh_dir.path().join(STORE_REL).exists());

    // Package AIR routes remain refused and write nothing to the IR store.
    let pkg_dir = tempfile::tempdir().expect("pkg tempdir");
    fs::write(
        pkg_dir.path().join("faber.toml"),
        "[package]\nname = \"air_pkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::create_dir_all(pkg_dir.path().join("src")).expect("create src");
    fs::write(pkg_dir.path().join("src/main.fab"), RECORD_AIR_FIXTURE).expect("write main");
    let pkg_arg = pkg_dir.path().to_str().expect("utf-8");

    let pkg_exact = run_faber(
        &["emit", "--target", "air", "--package", pkg_arg],
        Some("1"),
        None,
        None,
    );
    assert!(!pkg_exact.status.success());
    assert!(!pkg_dir.path().join(STORE_REL).exists());

    let pkg_standalone = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--package",
            pkg_arg,
        ],
        Some("1"),
        None,
        None,
    );
    assert!(!pkg_standalone.status.success());
    assert!(!pkg_dir.path().join(STORE_REL).exists());
}

#[test]
fn canonical_and_standalone_air_share_cache_and_preserve_admission() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("loss.fab");
    let counts = dir.path().join("counts.json");
    fs::write(&entry, RECORD_AIR_FIXTURE).expect("write fixture");
    let entry_arg = entry.to_str().expect("utf-8");

    // 1. Canonical emit publishes once; strict and library standalone routes hit the same slot.
    let canon = run_faber(
        &["emit", "--target", "air", entry_arg],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        canon.status.success(),
        "canonical emit failed:\n{}",
        String::from_utf8_lossy(&canon.stderr)
    );
    assert_eq!(read_counts(&counts)["ir_cache"]["generations_published"], 1);

    let strict_hit = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        strict_hit.status.success(),
        "strict standalone emit failed:\n{}",
        String::from_utf8_lossy(&strict_hit.stderr)
    );
    assert_eq!(strict_hit.stdout, canon.stdout);
    let strict_counts = read_counts(&counts);
    assert_eq!(strict_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(strict_counts["ir_cache"]["generations_published"], 0);

    let lib_hit = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--library",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(lib_hit.status.success());
    assert_eq!(lib_hit.stdout, canon.stdout);
    let lib_counts = read_counts(&counts);
    assert_eq!(lib_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(lib_counts["ir_cache"]["generations_published"], 0);

    // Transform-flag and body mutations miss cleanly (zero false hits).
    let det = run_faber(
        &["emit", "--target", "air", "--deterministic", entry_arg],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(det.status.success());
    let det_counts = read_counts(&counts);
    assert_eq!(det_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(det_counts["ir_cache"]["generations_published"], 1);

    fs::write(&entry, RECORD_AIR_FIXTURE.replace("m.w + m.b", "m.w - m.b"))
        .expect("update fixture");
    let edited = run_faber(
        &["emit", "--target", "air", entry_arg],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(edited.status.success());
    assert_ne!(edited.stdout, canon.stdout);
    let edited_counts = read_counts(&counts);
    assert_eq!(edited_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(edited_counts["ir_cache"]["generations_published"], 1);

    // 2. Unadmitted host-entry module caches canonically and hits --library, yet strict refuses.
    let mixed_dir = tempfile::tempdir().expect("mixed tempdir");
    let mixed = mixed_dir.path().join("mixed.fab");
    let mixed_counts = mixed_dir.path().join("counts.json");
    fs::write(&mixed, MIXED_HOST_AIR_FIXTURE).expect("write mixed fixture");
    let mixed_arg = mixed.to_str().expect("utf-8");

    let mixed_canon = run_faber(
        &["emit", "--target", "air", mixed_arg],
        Some("1"),
        None,
        Some(&mixed_counts),
    );
    assert!(mixed_canon.status.success());
    assert_eq!(
        read_counts(&mixed_counts)["ir_cache"]["generations_published"],
        1
    );

    let mixed_strict = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            mixed_arg,
        ],
        Some("1"),
        None,
        Some(&mixed_counts),
    );
    assert!(
        !mixed_strict.status.success(),
        "strict standalone route must refuse unadmitted host-entry module even when cached"
    );

    let mixed_lib = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--library",
            mixed_arg,
        ],
        Some("1"),
        None,
        Some(&mixed_counts),
    );
    assert!(mixed_lib.status.success());
    assert_eq!(mixed_lib.stdout, mixed_canon.stdout);
    assert_eq!(read_counts(&mixed_counts)["ir_cache"]["exact_hits"], 1);

    let mixed_canon_hit = run_faber(
        &["emit", "--target", "air", mixed_arg],
        Some("1"),
        None,
        Some(&mixed_counts),
    );
    assert!(mixed_canon_hit.status.success());
    assert_eq!(read_counts(&mixed_counts)["ir_cache"]["exact_hits"], 1);
}

#[test]
fn standalone_air_transform_profile_and_source_invalidation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("loss.fab");
    let counts = dir.path().join("counts.json");
    fs::write(&entry, RECORD_AIR_FIXTURE).expect("write fixture");
    let entry_arg = entry.to_str().expect("utf-8");

    // Default strict profile cold publish -> warm hit.
    let base_cold = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(base_cold.status.success());
    assert_eq!(read_counts(&counts)["ir_cache"]["generations_published"], 1);

    // Transform profile change (--deterministic) misses and publishes independently.
    let det_cold = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--deterministic",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(det_cold.status.success());
    let det_counts = read_counts(&counts);
    assert_eq!(det_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(det_counts["ir_cache"]["generations_published"], 1);

    // Transform profile change (--safe) misses and publishes independently.
    let safe_cold = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            "--safe",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(safe_cold.status.success());
    let safe_counts = read_counts(&counts);
    assert_eq!(safe_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(safe_counts["ir_cache"]["generations_published"], 1);

    // Prior default profile remains independently hittable.
    let base_hit = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(base_hit.status.success());
    assert_eq!(base_hit.stdout, base_cold.stdout);
    assert_eq!(read_counts(&counts)["ir_cache"]["exact_hits"], 1);

    // Source mutation invalidates cleanly and recomputes different AIR.
    let updated = RECORD_AIR_FIXTURE.replace("m.w + m.b", "m.w - m.b");
    fs::write(&entry, updated).expect("update fixture");
    let after_edit = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(after_edit.status.success());
    assert_ne!(after_edit.stdout, base_cold.stdout);
    let edit_counts = read_counts(&counts);
    assert_eq!(edit_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(edit_counts["ir_cache"]["generations_published"], 1);

    let after_edit_hit = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(after_edit_hit.status.success());
    assert_eq!(after_edit_hit.stdout, after_edit.stdout);
    assert_eq!(read_counts(&counts)["ir_cache"]["exact_hits"], 1);
}

#[test]
fn standalone_air_dependency_invalidation_and_body_only_hit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let provider = dir.path().join("provider.fab");
    let consumer = dir.path().join("consumer.fab");
    let counts = dir.path().join("counts.json");

    fs::write(
        &provider,
        "@ public\nfn double(int x) → int {\n    return x + x\n}\n",
    )
    .expect("write provider");
    let consumer_src = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"./provider\" let provider\n",
        "@ faber { lane = \"air\" }\n",
        "fn scale_sum(tf32[2] x) → f32 {\n",
        "    return (x + x).sum()\n",
        "}\n",
    );
    fs::write(&consumer, consumer_src).expect("write consumer");
    let consumer_arg = consumer.to_str().expect("utf-8");

    // Cold publish.
    let v1 = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            consumer_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        v1.status.success(),
        "consumer cold emit failed:\n{}",
        String::from_utf8_lossy(&v1.stderr)
    );
    assert_eq!(read_counts(&counts)["ir_cache"]["generations_published"], 1);

    // Body-only provider edit preserves exported interface digest -> cache hit.
    fs::write(
        &provider,
        "# body-only edit\n@ public\nfn double(int x) → int {\n    let int y ← x * 2\n    return y\n}\n",
    )
    .expect("rewrite provider body");
    let v2 = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            consumer_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(v2.status.success());
    assert_eq!(v2.stdout, v1.stdout);
    let v2_counts = read_counts(&counts);
    assert_eq!(v2_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(v2_counts["ir_cache"]["generations_published"], 0);

    // Public interface mutation changes dependency digest -> cache miss & republish.
    fs::write(
        &provider,
        "@ public\nfn double(int x) → int {\n    return x + x\n}\n\n@ public\nfn extra() → int {\n    return 1\n}\n",
    )
    .expect("rewrite provider interface");
    let v3 = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            consumer_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(v3.status.success());
    assert_eq!(v3.stdout, v1.stdout);
    let v3_counts = read_counts(&counts);
    assert_eq!(v3_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(v3_counts["ir_cache"]["generations_published"], 1);
}

#[test]
fn standalone_air_corrupt_blob_and_head_fail_closed_and_recover() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("loss.fab");
    let counts = dir.path().join("counts.json");
    fs::write(&entry, RECORD_AIR_FIXTURE).expect("write fixture");
    let entry_arg = entry.to_str().expect("utf-8");

    let cold = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(cold.status.success());
    let expected = cold.stdout;

    // Locate the AIR payload blob (decoding its v2 envelope) and corrupt it on disk.
    let mut blobs = Vec::new();
    find_blob_files(&dir.path().join(STORE_REL).join("blobs"), &mut blobs);
    assert!(blobs.len() >= 2, "expected payload and metadata blobs");
    let payload_blob = blobs
        .iter()
        .find(|path| {
            let Ok(mut file) = fs::File::open(path) else {
                return false;
            };
            let Ok(meta) = file.metadata() else {
                return false;
            };
            radix::program::ir_cache::decode_v2_to_vec(
                &mut file,
                meta.len(),
                radix::program::ir_cache::BlobEnvelopeLimits::default(),
                None,
            )
            .is_ok_and(|(_header, decoded)| decoded == expected)
        })
        .expect("locate payload blob")
        .clone();
    fs::write(&payload_blob, b"+++ sexp air\ncorrupted-on-disk\n").expect("corrupt payload blob");

    let recovered = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(
        recovered.status.success(),
        "recovery emit failed:\n{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    assert_eq!(recovered.stdout, expected);
    let rec_counts = read_counts(&counts);
    assert_eq!(rec_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(rec_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(rec_counts["ir_cache"]["generations_published"], 1);

    // Subsequent run hits cleanly after repair across both canonical and standalone routes.
    let hit = run_faber(
        &["emit", "--target", "air", entry_arg],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(hit.status.success());
    assert_eq!(hit.stdout, expected);
    assert_eq!(read_counts(&counts)["ir_cache"]["exact_hits"], 1);

    let standalone_hit = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(standalone_hit.status.success());
    assert_eq!(standalone_hit.stdout, expected);
    assert_eq!(read_counts(&counts)["ir_cache"]["exact_hits"], 1);

    // Corrupt heads/air.json -> fail closed and recompute byte-identical AIR.
    fs::write(
        dir.path().join(STORE_REL).join("heads/air.json"),
        b"{not-json",
    )
    .expect("corrupt heads/air.json");
    let head_recovered = run_faber(
        &[
            "emit",
            "--target",
            "air",
            "--internal-standalone-air",
            entry_arg,
        ],
        Some("1"),
        None,
        Some(&counts),
    );
    assert!(head_recovered.status.success());
    assert_eq!(head_recovered.stdout, expected);
    let head_rec_counts = read_counts(&counts);
    assert_eq!(head_rec_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(head_rec_counts["ir_cache"]["generations_published"], 1);
}
