//! End-to-end CLI differential tests for G1 linked compile-time read tracking and folded
//! republication gating under `FABER_IR_CACHE=1` (`#601`, `#345`).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";

fn write_wasm_plugin(dir: &Path, dump_dir: Option<&Path>) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"host_float_widen":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let dump = dump_dir.map_or_else(String::new, |path| {
        format!(
            "  mkdir -p '{dump}'\n  cp \"$2\"/* '{dump}/'\n",
            dump = path.display()
        )
    });
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n{dump}  printf 'wasm-ok'\nfi\n"
    );
    let path = dir.join("faber-emit-wasm");
    fs::write(&path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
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

fn run_emit(
    plugin_dir: &Path,
    pkg: &Path,
    counts_path: &Path,
    cache_mode: &str,
) -> serde_json::Value {
    let mut cmd = faber_cmd(plugin_dir);
    cmd.env(PHASE_COUNTS_ENV, counts_path);
    match cache_mode {
        "enabled" => {
            cmd.env(IR_CACHE_ENV, "1");
        }
        "bypass" => {
            cmd.env(IR_CACHE_ENV, "1");
            cmd.env(IR_CACHE_BYPASS_ENV, "1");
        }
        _ => {}
    }
    let out = cmd
        .args(["emit", "--target", "wasm", "--package"])
        .arg(pkg)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "emit failed (cache_mode={cache_mode}): {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&fs::read(counts_path).unwrap()).unwrap()
}

fn load_module_bytes_by_source(dir: &Path) -> (serde_json::Value, BTreeMap<String, Vec<u8>>) {
    let pkg_json: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("package.json")).unwrap()).unwrap();
    let mut by_source = BTreeMap::new();
    for module in pkg_json["modules"].as_array().unwrap() {
        let source = module["source"].as_str().unwrap().to_owned();
        let doc = module["document"].as_str().unwrap();
        let bytes = fs::read(dir.join(doc)).unwrap();
        by_source.insert(source, bytes);
    }
    (pkg_json, by_source)
}

fn normalize_package_json(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(modules) = value["modules"].as_array_mut() {
        for module in modules.iter_mut() {
            if let Some(obj) = module.as_object_mut() {
                obj.insert(
                    "document".to_owned(),
                    serde_json::Value::String("<doc>".to_owned()),
                );
            }
            if let Some(imports) = module["imports"].as_array_mut() {
                imports.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
            if let Some(providers) = module["providers"].as_array_mut() {
                providers.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
        }
        modules.sort_by(|a, b| a["source"].as_str().cmp(&b["source"].as_str()));
    }
    value
}

fn assert_transport_byte_exact(cached_dir: &Path, clean_dir: &Path) {
    let (cached_json, cached_mods) = load_module_bytes_by_source(cached_dir);
    let (clean_json, clean_mods) = load_module_bytes_by_source(clean_dir);
    assert_eq!(
        normalize_package_json(cached_json),
        normalize_package_json(clean_json),
        "package.json metadata diverged between cached and clean builds"
    );
    assert_eq!(
        cached_mods.keys().collect::<Vec<_>>(),
        clean_mods.keys().collect::<Vec<_>>(),
        "module source set diverged between cached and clean builds"
    );
    for (source, clean_bytes) in &clean_mods {
        assert_eq!(
            cached_mods.get(source),
            Some(clean_bytes),
            "module `{source}` transport bytes diverged between cached and clean builds"
        );
    }
}

fn write_comptime_package(root: &Path, leaf_expr: &str, provider_expr: &str, unrelated_val: i64) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"ctdemo\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(
        src.join("helper.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn leaf() → int {{ return {leaf_expr} }}\n"
        ),
    )
    .unwrap();
    fs::write(
        src.join("provider.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\nimport from \"./helper\" let helper\n@ public\nfn compute() → int {{ return {provider_expr} }}\n"
        ),
    )
    .unwrap();
    fs::write(
        src.join("fold.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./provider\" let provider\n@ public\nconst int ANSWER = comptime {\n  return provider.compute()\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("unrelated.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn untouched() → int {{ return {unrelated_val} }}\n"
        ),
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./fold\" let fold\nimport from \"./unrelated\" let unrelated\nimport from \"norma:console\" let console\nconst int TOP = fold.ANSWER + 1\nmain {\n  console.print(\"§\"(TOP + unrelated.untouched()))\n}\n",
    )
    .unwrap();
}

#[test]
fn cli_comptime_reads_noop_unrelated_value_preserving_transitive_and_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_cached = dir.path().join("plugin_cached");
    let plugin_clean = dir.path().join("plugin_clean");
    let dump_cached = dir.path().join("dump_cached");
    let dump_clean = dir.path().join("dump_clean");
    let pkg = dir.path().join("pkg");
    let counts = dir.path().join("counts.json");
    fs::create_dir_all(&plugin_cached).unwrap();
    fs::create_dir_all(&plugin_clean).unwrap();
    write_wasm_plugin(&plugin_cached, Some(&dump_cached));
    write_wasm_plugin(&plugin_clean, Some(&dump_clean));

    write_comptime_package(&pkg, "5", "helper.leaf() + 10", 7);

    // 1. Cold build populates cache with Complete comptime_reads manifest on src/fold.fab.
    let cold = run_emit(&plugin_cached, &pkg, &counts, "enabled");
    assert_eq!(cold["ir_cache"]["generations_published"].as_u64(), Some(1));
    assert_eq!(cold["ir_cache"]["exact_hits"].as_u64(), Some(0));

    let clean_base = run_emit(&plugin_clean, &pkg, &counts, "bypass");
    assert_eq!(clean_base["ir_cache"]["exact_hits"].as_u64(), Some(0));
    assert_eq!(
        clean_base["ir_cache"]["generations_published"].as_u64(),
        Some(0)
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // 2. No-op build hits L1/L2 exact cache with zero module analyses and zero plugin launches.
    let _ = fs::remove_dir_all(&dump_cached);
    let noop = run_emit(&plugin_cached, &pkg, &counts, "enabled");
    assert_eq!(noop["ir_cache"]["exact_hits"].as_u64(), Some(1));
    assert_eq!(noop["preflight"]["modules_analyzed"].as_u64(), Some(0));
    assert_eq!(noop["plugin"]["launches"].as_u64(), Some(0));

    // 3. Unrelated module edit reuses helper, provider, and fold (3 modules).
    let _ = fs::remove_dir_all(&dump_cached);
    let _ = fs::remove_dir_all(&dump_clean);
    write_comptime_package(&pkg, "5", "helper.leaf() + 10", 99);
    let unrelated = run_emit(&plugin_cached, &pkg, &counts, "enabled");
    assert_eq!(unrelated["ir_cache"]["exact_hits"].as_u64(), Some(0));
    assert_eq!(
        unrelated["ir_cache"]["transport_modules_reused"].as_u64(),
        Some(3),
        "expected helper, provider, and fold to reuse cached transport blobs: {unrelated}"
    );
    assert_eq!(
        unrelated["ir_cache"]["generations_published"].as_u64(),
        Some(1)
    );
    let _ = run_emit(&plugin_clean, &pkg, &counts, "bypass");
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // 4. Value-preserving edit to provider (10 -> 2 + 8, ANSWER still 15):
    //    provider and fold re-evaluate; helper, unrelated, and downstream main reuse (3 modules).
    let _ = fs::remove_dir_all(&dump_cached);
    let _ = fs::remove_dir_all(&dump_clean);
    write_comptime_package(&pkg, "5", "helper.leaf() + 2 + 8", 99);
    let value_preserving = run_emit(&plugin_cached, &pkg, &counts, "enabled");
    assert_eq!(value_preserving["ir_cache"]["exact_hits"].as_u64(), Some(0));
    assert_eq!(
        value_preserving["ir_cache"]["transport_modules_reused"].as_u64(),
        Some(3),
        "expected helper, unrelated, and main to remain reusable on value-preserving edit: {value_preserving}"
    );
    assert_eq!(
        value_preserving["ir_cache"]["generations_published"].as_u64(),
        Some(1)
    );
    let _ = run_emit(&plugin_clean, &pkg, &counts, "bypass");
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // 5. Value-changing edit to transitively read helper (5 -> 9, ANSWER 15 -> 19):
    //    helper, provider, fold, and downstream main invalidate; only unrelated reuses (1 module).
    let _ = fs::remove_dir_all(&dump_cached);
    let _ = fs::remove_dir_all(&dump_clean);
    write_comptime_package(&pkg, "9", "helper.leaf() + 2 + 8", 99);
    let value_changing = run_emit(&plugin_cached, &pkg, &counts, "enabled");
    assert_eq!(value_changing["ir_cache"]["exact_hits"].as_u64(), Some(0));
    assert_eq!(
        value_changing["ir_cache"]["transport_modules_reused"].as_u64(),
        Some(1),
        "expected only unrelated to reuse when transitive helper changes folded value: {value_changing}"
    );
    assert_eq!(
        value_changing["ir_cache"]["generations_published"].as_u64(),
        Some(1)
    );
    let _ = run_emit(&plugin_clean, &pkg, &counts, "bypass");
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // 6. Verify persisted comptime_reads manifest republished ANSWER = 19, then inject an
    //    Incomplete manifest into the store and confirm fail-closed cold fallback (0 false hits).
    let store_root = pkg.join(radix::program::ir_cache::STORE_V2_RELATIVE_ROOT);
    let store = radix::program::ir_cache::GenerationStore::for_v2_route(
        store_root.clone(),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = radix::program::ir_cache::load_validated_package_metadata(&pinned).unwrap();
    let fold_entry = meta
        .admission_record
        .manifest_metadata
        .modules
        .iter()
        .find(|m| m.source == "src/fold.fab")
        .unwrap();
    let fold_manifest = fold_entry.comptime_reads.as_ref().unwrap();
    assert_eq!(
        fold_manifest.folded_exports.get("ANSWER"),
        Some(&radix::program::ir_cache::MetadataPresence::Known(
            radix::program::ir_cache::SummaryConstValue::Int(19)
        ))
    );
    // Inject an Incomplete comptime_reads manifest into the admission blob to prove fail-closed.
    let adm_artifact = pinned
        .manifest()
        .artifacts
        .iter()
        .find(|a| {
            a.display_name.as_deref()
                == Some(radix::program::ir_cache::ADMISSION_RECORD_DISPLAY_NAME)
        })
        .unwrap()
        .clone();
    drop(pinned);
    let sha = adm_artifact.payload_digest.sha256.as_str();
    let blob_path = store_root
        .join("blobs")
        .join(&sha[..2])
        .join(format!("{sha}.blob"));
    let mut adm_file = fs::File::open(&blob_path).unwrap();
    let adm_len = adm_file.metadata().unwrap().len();
    let (_header, adm_raw) = radix::program::ir_cache::decode_v2_to_vec(
        &mut adm_file,
        adm_len,
        radix::program::ir_cache::BlobEnvelopeLimits::default(),
        None,
    )
    .unwrap();
    let mut adm_json: serde_json::Value = serde_json::from_slice(&adm_raw).unwrap();
    for m in adm_json["manifest_metadata"]["modules"]
        .as_array_mut()
        .unwrap()
    {
        if m["source"] == "src/fold.fab" {
            m["comptime_reads"]["validity"] = serde_json::json!({
                "status": "incomplete",
                "reasons": [{"kind": "dynamic_or_untracked_read", "module": "src/fold.fab", "detail": "injected"}]
            });
        }
    }
    let tampered =
        radix::program::ir_cache::encode_v2_envelope(&serde_json::to_vec(&adm_json).unwrap())
            .unwrap();
    fs::write(&blob_path, tampered.bytes).unwrap();

    let _ = fs::remove_dir_all(&dump_cached);
    let fail_closed = run_emit(&plugin_cached, &pkg, &counts, "enabled");
    assert_eq!(fail_closed["ir_cache"]["exact_hits"].as_u64(), Some(0));
    assert_eq!(
        fail_closed["ir_cache"]["transport_modules_reused"].as_u64(),
        Some(0)
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);
}
